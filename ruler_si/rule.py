"""The per-comparison rule of Ruler-SI.

A comparison pits a candidate harness against its reference on a sequence of tasks. ``d_t = x_t - y_t`` is the paired
score difference on task t (scores in [0, 1]). After j tasks

    S_j = sum_{t<=j} d_t,   V_j = j/(j-1) * sum_{t<=j} (d_t - mean d)^2,   z_j = S_j / sqrt(V_j),

so z_j measures the evidence in the comparison's own noise units. The comparison is checked every 10 tasks and at its
cap J. At a check before the cap:

1. early rejection (from 30 tasks on): reject when ``z_j < j * delta / sqrt(V_j) - c_beta``, i.e. when even a true gain
   of delta is implausible given the evidence. The margin targets a rejection probability of beta at a true gain of
   delta under a Gaussian approximation. This check is skipped when the sample variance is zero.
2. learned stop gate: stop when the predicted probability that continuing to the cap changes the decision is at most tau,
   and take the optimizer's own (native) decision on the tasks seen so far.

At the cap the native rule decides on all J tasks: accept iff the paired gain is positive (``'gt'``) or non-negative
(``'ge'``).

Two interfaces: :func:`replay` evaluates one comparison on many task orders at once (vectorised; used for the decision
replay and for calibration), and :class:`Comparison` runs one comparison task by task inside a live search.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from .constants import N_FUTILITY, TAU
from .gate import GateModel, look_features, mean_p_change
from .schedule import schedule

#: Stop reasons.
WHY_FUTILITY, WHY_CAP, WHY_GATE_REJECT, WHY_GATE_ACCEPT, WHY_NO_BUDGET = 2, 3, 4, 5, 6


def native_accept(gain_sum, rule: str = 'gt'):
    """The optimizer's own acceptance rule on a paired gain sum."""
    if rule == 'gt':
        return gain_sum > 0
    if rule == 'ge':
        return gain_sum >= 0
    raise ValueError(f'unknown native rule {rule!r}')


# ----------------------------------------------------------------------------------------------------------------------
# Vectorised replay over task orders
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class Looks:
    """Evidence of one comparison at its looks, for O task orders."""
    cap: int
    looks: np.ndarray       # (K,)
    lines: np.ndarray       # (K,)
    c_beta: float
    G: np.ndarray           # (O, K) S_j
    D: np.ndarray           # (O, K) sum |d_t|
    V: np.ndarray           # (O, K) V_j
    alt: np.ndarray         # (O, K) cumulative minimum detectable gain j * delta
    gl: np.ndarray          # (O,)  S_J at the cap
    h0_ref: bool


def evidence(d: np.ndarray, delta, h0_ref: bool) -> Looks:
    """``d``: (O, J) paired differences in each order's task sequence, J = the cap. ``delta``: minimum detectable gain per task
    (fraction units), a scalar or one value per order."""
    d = np.atleast_2d(np.asarray(d, float))
    O, cap = d.shape
    sc = schedule(cap)
    idx = sc.looks - 1
    n = np.arange(1, cap + 1, dtype=float)
    S, Q = np.cumsum(d, 1), np.cumsum(d * d, 1)
    V = np.where(n > 1, n / np.maximum(n - 1, 1) * np.maximum(0.0, Q - S ** 2 / n), 0.0)
    dl = np.broadcast_to(np.asarray(delta, float).reshape(-1, 1), (O, cap))
    alt = np.cumsum(dl, 1)
    return Looks(cap, sc.looks, sc.lines, sc.c_beta, S[:, idx], np.cumsum(np.abs(d), 1)[:, idx], V[:, idx], alt[:, idx],
                 S[:, -1], bool(h0_ref))


def structure(ev: Looks, rule: str = 'gt') -> Dict[str, np.ndarray]:
    """First early-rejection look ``f`` (K if none), gate-eligible looks, provisional and cap decisions, and the
    indicators used by the calibration loss."""
    K = len(ev.looks)
    v = ev.V
    sd = np.sqrt(np.where(v > 0, v, 1.0))
    z = ev.G / sd
    fut = (v > 0) & (ev.looks >= N_FUTILITY)[None, :] & (ev.looks < ev.cap)[None, :] & (z < ev.alt / sd - ev.c_beta)
    f = np.where(fut.any(1), fut.argmax(1), K)
    within = (np.arange(K)[None, :] < f[:, None]) & (ev.looks < ev.cap)[None, :]
    prov = native_accept(ev.G, rule)
    fin = native_accept(ev.gl, rule)
    e = prov != fin[:, None]
    s = np.flip(np.maximum.accumulate(np.flip(e & within, 1), 1), 1) & within
    return {'K': K, 'f': f, 'within': within, 'prov': prov, 'fin': fin, 'e': e, 's': s}


def gate_scores(ev: Looks, models: Sequence[GateModel], st: Dict[str, np.ndarray]) -> np.ndarray:
    """P(continuing changes the decision) at each look; +inf where the gate may not stop."""
    F = look_features(ev.G, ev.D, ev.V, ev.looks, ev.lines, ev.cap, ev.alt, ev.c_beta, ev.h0_ref)
    return np.where(st['within'], mean_p_change(models, F), np.inf)


def evaluate(ev: Looks, st: Dict[str, np.ndarray], P: np.ndarray, taus) -> Dict[str, np.ndarray]:
    """The rule on every order for every threshold in ``taus``. Returns (O, len(taus)) arrays.

    ``acc`` decision, ``used`` tasks evaluated, ``uidx`` look index of the stop, ``why`` stop reason, ``hit`` gate stop,
    ``fst`` early rejection; calibration indicators ``loss`` (gate stop whose decision differs from the cap decision),
    ``lstar`` (gate stop and some eligible look from the stop on disagrees with the cap decision; monotone in tau) and
    ``fut_err`` (early rejection of a comparison the cap would accept).
    """
    taus = np.atleast_1d(np.asarray(taus, float))
    O, K = P.shape
    m = np.minimum.accumulate(P, 1)
    cnt = (m[:, :, None] > taus[None, None, :]).sum(1)
    hit = cnt < K
    gi = np.minimum(cnt, K - 1)
    ar = np.arange(O)[:, None]
    f = st['f'][:, None]
    fst = ~hit & (f < K)
    fin = st['fin'][:, None]
    acc = np.where(hit, st['prov'][ar, gi], np.where(fst, False, fin))
    uidx = np.where(hit, gi, np.where(fst, np.minimum(f, K - 1), K - 1))
    why = np.where(hit, np.where(acc, WHY_GATE_ACCEPT, WHY_GATE_REJECT), np.where(fst, WHY_FUTILITY, WHY_CAP))
    return {'acc': acc, 'uidx': uidx, 'used': ev.looks[uidx], 'why': why, 'hit': hit, 'fst': fst,
            'loss': hit & st['e'][ar, gi], 'lstar': hit & st['s'][ar, gi], 'fut_err': fst & fin}


def replay(d, delta, h0_ref: bool, rule: str = 'gt', gate: Optional[Sequence[GateModel]] = None, tau: float = TAU):
    """One comparison on O task orders at one threshold. ``d``: (O, J) paired differences, J = cap.

    Returns ``acc``, ``used``, ``why`` (each (O,)). ``gate=None`` uses the deployed gate; ``gate=[]`` turns it off.
    """
    ev = evidence(d, delta, h0_ref)
    st = structure(ev, rule)
    models = [GateModel.default()] if gate is None else list(gate)
    P = gate_scores(ev, models, st) if models else np.full(st['within'].shape, np.inf)
    out = evaluate(ev, st, P, [tau])
    return {k: out[k][:, 0] for k in ('acc', 'used', 'why')}


# ----------------------------------------------------------------------------------------------------------------------
# Streaming interface for a live search
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class Decision:
    accept: bool
    used: int
    why: int


class Comparison:
    """One candidate-versus-reference comparison, fed one task at a time.

    >>> c = Comparison(cap=150, delta=0.036, h0_ref=True)
    >>> for x, y in outcomes:              # candidate and reference scores on the next task of the sequence
    ...     dec = c.add(x, y)
    ...     if dec is not None:
    ...         break
    """

    def __init__(self, cap: int, delta: float, h0_ref: bool, rule: str = 'gt', gate: Optional[GateModel] = None,
                 tau: float = TAU, use_gate: bool = True):
        if cap < 1:
            raise ValueError('cap must be at least 1')
        self.sc = schedule(cap)
        self.cap, self.delta, self.h0_ref, self.rule, self.tau = cap, float(delta), bool(h0_ref), rule, tau
        self.gate = (gate or GateModel.default()) if use_gate else None
        self.diffs = []
        self.decision: Optional[Decision] = None
        self._k = 0

    @property
    def n(self) -> int:
        return len(self.diffs)

    def add(self, x: float, y: float) -> Optional[Decision]:
        """Record the paired outcome of the next task; returns the decision once the comparison stops."""
        if self.decision is not None:
            raise RuntimeError('comparison already decided')
        self.diffs.append(float(x) - float(y))
        if self.n == self.sc.looks[self._k]:
            self.decision = self._check(self._k)
            self._k += 1
        return self.decision

    def _check(self, k: int) -> Optional[Decision]:
        d = np.array(self.diffs)
        n = len(d)
        G = float(d.sum())
        if n == self.cap:
            return Decision(bool(native_accept(G, self.rule)), n, WHY_CAP)
        V = n / (n - 1) * max(0.0, float((d * d).sum()) - G * G / n) if n > 1 else 0.0
        alt = float(np.cumsum(np.full(n, self.delta))[-1])
        sd = math.sqrt(V) if V > 0 else 1.0
        if V > 0 and n >= N_FUTILITY and G / sd < alt / sd - self.sc.c_beta:
            return Decision(False, n, WHY_FUTILITY)
        if self.gate is not None:
            F = look_features(np.array([G]), np.array([np.abs(d).sum()]), np.array([V]), np.array([n]),
                              self.sc.lines[k:k + 1], self.cap, np.array([alt]), self.sc.c_beta, self.h0_ref)
            if float(self.gate.p_change(F)[0]) <= self.tau:
                acc = bool(native_accept(G, self.rule))
                return Decision(acc, n, WHY_GATE_ACCEPT if acc else WHY_GATE_REJECT)
        return None

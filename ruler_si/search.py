"""Ruler-SI over a whole search: the online minimum detectable gain, the budget account and one comparison after another.

:func:`replay_run` re-decides every comparison of a recorded search on each of its task orders. Each order is an
independent replicate of the search with its own budget account and its own online estimate of sigma_d.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .budget import Account
from .constants import K_SIGMA, N_SIGMA_TASKS, TAU
from .data import Run
from .gate import GateModel
from .noise import online_sigma_sequence, min_detectable_gain
from .rule import WHY_NO_BUDGET, evaluate, evidence, gate_scores, native_accept, structure

def sigma_per_comparison(run: Run, k: int = K_SIGMA, n_tasks: int = N_SIGMA_TASKS) -> List[np.ndarray]:
    """Online sigma_d used by each comparison, per task order (first ``k`` comparisons, first ``n_tasks`` tasks each,
    in search order)."""
    first = [c.d[c.order[:, :n_tasks]] for c in run.comparisons]
    return online_sigma_sequence(first, k)


def delta_per_comparison(run: Run, **kw) -> List[np.ndarray]:
    return [min_detectable_gain(s, int(run.meta['n_pool'])) for s in sigma_per_comparison(run, **kw)]


class _Evaluator:
    """Evaluates comparison j at a given cap on every task order (memoised)."""

    def __init__(self, run: Run, deltas, models: Sequence[GateModel], taus):
        self.run, self.deltas, self.models, self.taus = run, deltas, list(models), np.atleast_1d(taus)
        self.memo = {}

    def __call__(self, j: int, cap: int):
        if (j, cap) not in self.memo:
            c = self.run.comparisons[j]
            ev = evidence(c.d[c.order[:, :cap]], self.deltas[j], c.h0_ref)
            st = structure(ev, self.run.native_rule)
            P = gate_scores(ev, self.models, st) if self.models else np.full(st['within'].shape, np.inf)
            self.memo[(j, cap)] = (ev, st, evaluate(ev, st, P, self.taus))
        return self.memo[(j, cap)]


def replay_run(run: Run, gate: Optional[Sequence[GateModel]] = None, tau: float = TAU,
               account: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Ruler-SI decisions for every (task order, comparison) of a recorded search.

    ``account``: ``'ledger'`` walks the shared budget account (caps can exceed the native sample when the balance pays);
    ``'none'`` caps every comparison at its native sample. Defaults to the run's own setting.
    Returns (O, J) arrays ``acc``, ``used``, ``why``, ``cap``, ``tok``.
    """
    models = [GateModel.default()] if gate is None else list(gate)
    O, J = run.O, run.J
    E = _Evaluator(run, delta_per_comparison(run), models, [tau])
    mode = account or run.meta.get('account', 'none')
    out = {'acc': np.zeros((O, J), bool), 'used': np.zeros((O, J), np.int64), 'why': np.zeros((O, J), np.int8),
           'cap': np.zeros((O, J), np.int64), 'tok': np.zeros((O, J))}
    ct = [np.cumsum(np.nan_to_num(c.tok)[c.order], 1) for c in run.comparisons]
    if mode == 'none':
        for j, c in enumerate(run.comparisons):
            caps = np.minimum(c.n_nat, c.order.shape[1])
            for cap in np.unique(caps):
                m = caps == cap
                _, _, e = E(j, int(cap))
                out['acc'][m, j], out['used'][m, j], out['why'][m, j] = e['acc'][m, 0], e['used'][m, 0], e['why'][m, 0]
                out['cap'][m, j] = cap
        for j in range(J):
            u = out['used'][:, j]
            out['tok'][:, j] = np.where(u > 0, ct[j][np.arange(O), np.maximum(u, 1) - 1], 0.0)
        return out
    if mode != 'ledger':
        raise ValueError(f'unknown account mode {mode!r}')
    credits = run.credits
    tasks = [[c.task[c.order[o]] for c in run.comparisons] for o in range(O)]
    for o in range(O):
        acct, credited = Account(), set()
        for j, c in enumerate(run.comparisons):
            for r in sorted(credits):
                if r <= c.round and r not in credited:
                    credited.add(r)
                    acct.credit(credits[r])
            seq = tasks[o][j].tolist()
            nn = int(c.n_nat[o])
            ref = None if c.h0_ref else c.ref
            cap = acct.plan_cap(c.name, ref, seq, nn)[0]
            out['cap'][o, j] = cap
            u = 0
            if cap == 0:
                out['why'][o, j] = WHY_NO_BUDGET
            else:
                _, _, e = E(j, cap)
                u = int(e['used'][o, 0])
                out['acc'][o, j], out['used'][o, j], out['why'][o, j] = bool(e['acc'][o, 0]), u, int(e['why'][o, 0])
                out['tok'][o, j] = ct[j][o, u - 1]
            acct.settle(c.name, ref, seq[:u], nn)
    return out


def native_run(run: Run) -> Dict[str, np.ndarray]:
    """The optimizer's own rule: decides on its ``n_nat`` own tasks. Uses the recorded verdict ``host_acc`` when present
    (some optimizers decide on more than the paired gain, e.g. a recorded journal verdict)."""
    O, J = run.O, run.J
    out = {'acc': np.zeros((O, J), bool), 'used': np.zeros((O, J), np.int64), 'tok': np.zeros((O, J))}
    for j, c in enumerate(run.comparisons):
        nn = c.n_nat
        ar = np.arange(O)
        out['used'][:, j] = nn
        out['tok'][:, j] = np.cumsum(np.nan_to_num(c.tok)[c.order], 1)[ar, nn - 1]
        out['acc'][:, j] = native_accept(np.cumsum(c.d[c.order], 1)[ar, nn - 1], run.native_rule)
    if 'host_acc' in run.labels:
        out['acc'] = run.labels['host_acc'].astype(bool)
    return out

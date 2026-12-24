"""Conformal risk control for the gate threshold tau (see the paper's appendix).

A gate stop at a threshold tau incurs a loss when it, or any later eligible check before the cap, disagrees with the
decision at the cap; an early rejection of a comparison that the cap would accept also incurs a loss. Each loss is weighted
by the comparison's gain at the cap in units of delta, clipped at ``LOSS_CLIP``. Calibration runs are completed
searches, so the loss unit uses each setting's delta estimated from all comparisons of its calibration runs
(:func:`setting_sigma`); the decisions themselves use the online delta, as in deployment. This loss is non-decreasing in tau. With
n calibration runs and per-run mean losses R_i(tau), the chosen threshold is the largest tau on the grid with

    n / (n + 1) * mean_i R_i(tau) + LOSS_CLIP / (n + 1) <= epsilon.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional, Sequence

import numpy as np

from .constants import EPSILON, LOSS_CLIP, N_SIGMA_TASKS
from .data import Run
from .gate import GateModel
from .rule import evaluate, evidence, gate_scores, structure
from .noise import min_detectable_gain
from .search import delta_per_comparison


def tau_grid() -> np.ndarray:
    """Calibration thresholds from 1e-4 to 0.5, preceded by a gate-off control (-1)."""
    g = set(np.round(np.geomspace(1e-4, 0.5, 61), 7)) | {0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3}
    return np.array([-1.0] + sorted(float(x) for x in g))


def setting_key(run: Run):
    return run.meta.get('backbone'), run.meta.get('benchmark')


def setting_sigma(runs: Sequence[Run], n_tasks: int = N_SIGMA_TASKS) -> Dict[tuple, float]:
    """Per (backbone, benchmark): pooled within-comparison SD of the paired differences on the first ``n_tasks`` tasks
    of every comparison and task order of the given runs."""
    ss, df = defaultdict(float), defaultdict(int)
    for r in runs:
        for c in r.comparisons:
            b = c.d[c.order[:, :n_tasks]]
            ss[setting_key(r)] += float(((b - b.mean(1, keepdims=True)) ** 2).sum())
            df[setting_key(r)] += b.shape[0] * (b.shape[1] - 1)
    return {k: float(np.sqrt(ss[k] / df[k])) for k in ss}


def run_loss_curve(run: Run, taus, gate: Optional[Sequence[GateModel]] = None,
                   loss_sigma: Optional[float] = None, clip: float = LOSS_CLIP) -> np.ndarray:
    """Mean monotone loss per (comparison, task order) of one run at every threshold; comparisons capped at their
    native sample. ``loss_sigma``: sigma_d of the loss unit (default: the decisions' own delta)."""
    models = [GateModel.default()] if gate is None else list(gate)
    deltas = delta_per_comparison(run)
    unit = None if loss_sigma is None else float(min_detectable_gain(loss_sigma, int(run.meta['n_pool'])))
    total, n = np.zeros(len(taus)), 0
    for j, c in enumerate(run.comparisons):
        for cap in np.unique(np.minimum(c.n_nat, c.order.shape[1])):
            m = np.minimum(c.n_nat, c.order.shape[1]) == cap
            dl = np.asarray(deltas[j], float)[m]
            ev = evidence(c.d[c.order[m, :cap]], dl, c.h0_ref)
            du = dl if unit is None else unit
            st = structure(ev, run.native_rule)
            e = evaluate(ev, st, gate_scores(ev, models, st), taus)
            with np.errstate(divide='ignore', invalid='ignore'):
                w = np.minimum(np.abs(ev.gl) / cap / du, clip)
            w = np.where(np.isnan(w), 0.0, w)
            fut_pot = (st['f'] < st['K']) & st['fin']
            total += (np.maximum(e['lstar'], fut_pot[:, None]) * w[:, None]).sum(0)
            n += int(m.sum())
    return total / n


def calibrate(curves: np.ndarray, taus, epsilon: float = EPSILON, clip: float = LOSS_CLIP):
    """``curves``: (n_runs, len(taus)) per-run loss curves. Returns (tau, index, bound curve); tau None if infeasible."""
    curves = np.asarray(curves)
    n = len(curves)
    bound = n / (n + 1) * curves.mean(0) + clip / (n + 1)
    ok = np.nonzero(bound <= epsilon + 1e-15)[0]
    if not len(ok):
        return None, None, bound
    i = int(ok.max())
    return float(np.asarray(taus)[i]), i, bound

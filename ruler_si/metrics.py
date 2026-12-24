"""Decision-replay metrics (Section 4 of the paper).

For every (task order, comparison) the reserved tasks give a truth class (0 significantly better, 1 significantly worse,
2 neither, 3 no reserved outcome) and the candidate's gain in points, split into two halves A and B for cross-fitting.

- Gain captured: cross-fitted gain of the accepted candidates, ``0.5 * (gA + gB)``, divided by the gain of a reference
  that sees all data the rule may see plus one reserved half and accepts every positive gain (evaluated on the other half).
- Recall: share of significantly better candidates accepted. FAR: share of significantly worse candidates accepted.
- Tokens: executor tokens spent on candidate evaluations, relative to the optimizer's own rule.

Runs are pooled by summing numerators and denominators (ratio of sums); confidence intervals bootstrap whole runs.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .data import Run

COLS = ('acc_better', 'acc_worse', 'acc_null', 'acc_unknown', 'episodes', 'value', 'cross', 'tasks', 'tokens')
DEN = ('oracle', 'n_value', 'better', 'worse', 'host_eps', 'host_tok', 'pairs')
METRICS = ('gain_captured', 'recall', 'far', 'tokens_vs_native', 'episodes_vs_native', 'value_pp')


def run_sums(run: Run, dec: Dict[str, np.ndarray]) -> np.ndarray:
    """Nine sums of one rule's decisions on one run (columns ``COLS``)."""
    L = run.labels
    a, cls = dec['acc'].astype(bool), L['cls']
    gain = np.nan_to_num(L['gain']) * ~np.isnan(L['gain'])
    cross = 0.5 * (np.nan_to_num(L['gA']) + np.nan_to_num(L['gB']))
    S = np.zeros(9)
    for c in range(4):
        S[c] = (a & (cls == c)).sum()
    S[4] = dec['used'].sum()
    S[5] = (a * gain).sum()
    S[6] = (a * cross).sum()
    S[7] = dec['used'].sum()
    S[8] = dec['tok'].sum()
    return S


def run_denominators(run: Run, native: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Oracle value (two cross-fitting directions), counts per class, and the native rule's episodes and tokens."""
    L = run.labels
    ref = 0.0
    for gl, gv, nl in ((L['gA'], L['gB'], L['nA']), (L['gB'], L['gA'], L['nB'])):
        has = ~np.isnan(gv)
        acc = (L['sD'] + np.nan_to_num(gl) * nl / 100 > 0) & has
        ref += 0.5 * (np.nan_to_num(gv) * acc).sum()
    cls = L['cls']
    return {'oracle': float(ref), 'n_value': float((cls != 3).sum()), 'better': float((cls == 0).sum()),
            'worse': float((cls == 1).sum()), 'host_eps': float(native['used'].sum()), 'host_tok': float(native['tok'].sum()),
            'pairs': float(cls.size)}


def metrics(S: np.ndarray, den: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Metrics from summed columns (``S[..., 9]``) and summed denominators (same leading shape)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'gain_captured': S[..., 6] / den['oracle'], 'recall': S[..., 0] / den['better'],
                'far': S[..., 1] / den['worse'], 'tokens_vs_native': S[..., 8] / den['host_tok'],
                'episodes_vs_native': S[..., 4] / den['host_eps'], 'value_pp': S[..., 5] / den['n_value']}


def pooled(rows: Sequence[np.ndarray], dens: Sequence[Dict[str, float]]) -> Dict[str, float]:
    S = np.sum(rows, 0)
    D = {k: sum(d[k] for d in dens) for k in DEN}
    return {k: float(v) for k, v in metrics(S, D).items()}


def bootstrap(rules: Dict[str, List[np.ndarray]], dens: Sequence[Dict[str, float]], B: int = 2000, seed: int = 20261202):
    """Resample whole runs with replacement (the same resamples for every rule). Returns per rule and metric the point
    estimate, the 95% interval, and the (B,) bootstrap draws."""
    G = len(dens)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, (B, G))
    D = {k: np.array([d[k] for d in dens]) for k in DEN}
    Db = {k: v[idx].sum(1) for k, v in D.items()}
    out = {}
    for name, rows in rules.items():
        S = np.asarray(rows)
        pt = metrics(S.sum(0), {k: v.sum() for k, v in D.items()})
        bt = metrics(S[idx].sum(1), Db)
        out[name] = {k: {'point': float(pt[k]), 'ci': [float(np.nanpercentile(bt[k], 2.5)), float(np.nanpercentile(bt[k], 97.5))],
                         'draws': bt[k]} for k in METRICS}
    return out


def difference_ci(boot, a: str, b: str, metric: str):
    """Point estimate and 95% interval of rule ``a`` minus rule ``b`` on the same resamples."""
    x, y = boot[a][metric], boot[b][metric]
    d = x['draws'] - y['draws']
    return x['point'] - y['point'], [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]

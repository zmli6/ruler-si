"""Search records for the decision replay (format: docs/data_format.md).

A run is one search of one optimizer. Each comparison j stores its task universe (candidate and reference scores and the
candidate's executor tokens per task) and, for each of O task orders, the sequence in which the tasks are offered to a
validation rule: the optimizer's own ``n_nat`` tasks first, then any extension tasks. Reserved tasks that no rule sees
provide the outcome labels (``cls``, ``gain``, ``gA``, ``gB``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ComparisonRecord:
    name: str
    ref: Optional[str]          # reference version; None when the reference is the initial harness H0
    h0_ref: bool
    round: int                  # position in the search; credits with round <= this are available
    task: np.ndarray            # (n,) task index into Run.tasks
    x: np.ndarray               # (n,) candidate score per task
    y: np.ndarray               # (n,) reference score per task
    tok: np.ndarray             # (n,) candidate executor tokens per task (NaN = unknown, counted as 0)
    order: np.ndarray           # (O, L) task sequence per order, indices into the comparison's tasks
    n_nat: np.ndarray           # (O,) the optimizer's own sample size

    @property
    def d(self) -> np.ndarray:
        return self.x - self.y


@dataclass
class Run:
    run_id: str
    meta: dict
    comparisons: List[ComparisonRecord]
    labels: Dict[str, np.ndarray]   # (O, J) arrays: cls, gain, gA, gB, sD, nA, nB, host_acc

    @property
    def O(self) -> int:
        return int(self.meta['O'])

    @property
    def J(self) -> int:
        return len(self.comparisons)

    @property
    def native_rule(self) -> str:
        return self.meta.get('native_rule', 'gt')

    @property
    def credits(self) -> Dict[int, float]:
        return {int(k): float(v) for k, v in self.meta.get('credits', {}).items()}


def load_run(path) -> Run:
    """``path``: the run's .json (or .npz, or the path without suffix)."""
    p = Path(path)
    stem = p.with_suffix('') if p.suffix in ('.json', '.npz') else p
    meta = json.loads(stem.with_suffix('.json').read_text())
    z = np.load(stem.with_suffix('.npz'))
    comps = []
    for j, c in enumerate(meta['comparisons']):
        comps.append(ComparisonRecord(c['name'], c.get('ref'), bool(c['h0_ref']), int(c.get('round', j + 1)),
                                      z[f'c{j}_task'], z[f'c{j}_x'].astype(float), z[f'c{j}_y'].astype(float),
                                      z[f'c{j}_tok'].astype(float), z[f'c{j}_order'].astype(np.int64),
                                      z[f'c{j}_n_nat'].astype(np.int64)))
    labels = {k: z[k] for k in ('cls', 'gain', 'gA', 'gB', 'sD', 'nA', 'nB', 'host_acc') if k in z.files}
    return Run(meta['run_id'], meta, comps, labels)


def load_dir(directory, order_file: Optional[str] = None) -> List[Run]:
    """All runs in a directory, in the order listed by ``order_file`` (a JSON list of run ids) if given."""
    d = Path(directory)
    ids = json.loads(Path(order_file).read_text()) if order_file else sorted(p.stem for p in d.glob('*.json'))
    return [load_run(d / f'{i}.json') for i in ids]

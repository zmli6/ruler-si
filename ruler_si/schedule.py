"""Look schedule of a comparison with cap J: where it is checked, the early-rejection margin c_beta, and the
O'Brien-Fleming lines used as a gate feature.

The constants depend only on the cap. They come from Monte Carlo simulations (numpy ``default_rng(3)``, 200,000 paths);
values for caps 1..300 are cached in ``assets/schedule.json`` and larger caps are simulated on first use.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Tuple

import numpy as np

from .constants import BETA, LOOK_EVERY

_REPS, _SEED, _BISECT = 200_000, 3, 40


def looks_for(cap: int, every: int = LOOK_EVERY) -> np.ndarray:
    """Every ``every`` tasks below the cap, plus the cap itself."""
    return np.array(sorted(set(range(every, cap, every)) | {cap}), dtype=np.int64)


def _increments(looks: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(_SEED)
    return rng.standard_normal((_REPS, len(looks))) * np.sqrt(np.diff(np.concatenate([[0], looks])))


def simulate_c_beta(cap: int, beta: float = BETA, every: int = LOOK_EVERY) -> float:
    """Early-rejection margin: a standard random walk observed at the looks dips below -c with probability <= beta."""
    looks = np.arange(every, cap + 1, every)
    if not len(looks) or looks[-1] != cap:
        looks = np.append(looks, cap)
    z = np.cumsum(_increments(looks), 1) / np.sqrt(looks)
    lo, hi = 0.5, 4.0
    for _ in range(_BISECT):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (z.min(1) < -mid).mean() > beta else (lo, mid)
    return round(hi, 4)


def simulate_obf_c(looks, alpha: float = 0.10) -> float:
    """Two-sided O'Brien-Fleming constant for the given looks."""
    looks = np.array(sorted(looks), float)
    m = (np.abs(np.cumsum(_increments(looks), 1) / np.sqrt(looks)) / np.sqrt(looks[-1] / looks)).max(1)
    lo, hi = 0.5, 5.0
    for _ in range(_BISECT):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (m >= mid).mean() > alpha else (lo, mid)
    return hi


@lru_cache(maxsize=1)
def _table():
    with resources.files(__package__).joinpath('assets/schedule.json').open() as f:
        return {int(k): v for k, v in json.load(f)['caps'].items()}


@dataclass(frozen=True)
class Schedule:
    cap: int
    looks: np.ndarray      # (K,) task counts at which the comparison is checked
    lines: np.ndarray      # (K,) O'Brien-Fleming lines (gate feature only)
    c_beta: float          # early-rejection margin


@lru_cache(maxsize=None)
def schedule(cap: int) -> Schedule:
    if cap < 1:
        raise ValueError('cap must be at least 1')
    looks = looks_for(cap)
    t = _table().get(cap)
    c_beta, obf = (t['c_beta'], t['obf_c']) if t is not None else (simulate_c_beta(cap), simulate_obf_c(tuple(looks)))
    lines = np.array([obf * math.sqrt(int(looks[-1]) / int(n)) for n in looks])
    return Schedule(cap, looks, lines, c_beta)


def as_tuple(s: Schedule) -> Tuple[np.ndarray, np.ndarray, float]:
    return s.looks, s.lines, s.c_beta

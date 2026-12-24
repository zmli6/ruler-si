"""The target gain delta of early rejection, estimated online from the first comparisons of a search.

sigma_d is the standard deviation of per-task paired score differences between a candidate and its reference. Ruler-SI
estimates it inside the search: comparison ``j`` (0-based, in search order) uses the pooled within-comparison standard
deviation of the paired differences on the first ``N_SIGMA_TASKS`` tasks of comparisons ``0..j`` while ``j < K_SIGMA``,
and of comparisons ``0..K_SIGMA-1`` afterwards. Every comparison evaluates at least ``N_SIGMA_TASKS`` tasks before its
first check, so the estimate only uses outcomes that have already been observed.

If all pooled differences are equal (typically all zero), sigma_hat = 0 and delta = 0, and the estimate stays 0 after it
freezes. Early rejection then drops a candidate only when even its upper bound ``mean(d) + c_beta * s_j / sqrt(j)`` falls
below zero, i.e. when it is clearly worse than its reference; the learned gate and the native rule apply unchanged.

delta (called the target gain in the paper) is the minimum detectable gain on the full search pool, ``delta = Q_ALPHA * sigma_d / sqrt(n_pool)``
(fraction units: scores in [0, 1]).
"""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from .constants import K_SIGMA, N_SIGMA_TASKS, Q_ALPHA


def pooled_sd(blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Pooled within-block standard deviation.

    ``blocks``: arrays of paired differences with the tasks on the last axis (leading axes, e.g. task orders, broadcast).
    Each block is centred on its own mean; the squared deviations are summed over all blocks and divided by the summed
    degrees of freedom ``sum(n_b - 1)``.
    """
    ss = sum(((b - b.mean(-1, keepdims=True)) ** 2).sum(-1) for b in blocks)
    df = sum(b.shape[-1] - 1 for b in blocks)
    if df <= 0:
        raise ValueError('need at least one block with two or more tasks')
    return np.sqrt(ss / df)


def min_detectable_gain(sigma_d, n_pool: int, q: float = Q_ALPHA):
    """Minimum detectable gain on ``n_pool`` tasks, ``q * sigma_d / sqrt(n_pool)`` (fraction units)."""
    return q * np.asarray(sigma_d, dtype=float) / math.sqrt(n_pool)


def online_sigma_sequence(first_blocks: Sequence[np.ndarray], k: int = K_SIGMA) -> List[np.ndarray]:
    """sigma_d used by each comparison of a search, given every comparison's first-task block in search order."""
    return [pooled_sd(first_blocks[:j + 1] if j < k else first_blocks[:k]) for j in range(len(first_blocks))]


class OnlineSigma:
    """Streaming estimate of sigma_d for a live search (one task order).

    Call :meth:`sigma_for` once a comparison has observed its first ``n_tasks`` paired differences; the returned value is
    used for the whole comparison. It is 0 when all pooled differences are equal (see the module docstring).
    """

    def __init__(self, n_tasks: int = N_SIGMA_TASKS, k: int = K_SIGMA):
        self.n_tasks, self.k = n_tasks, k
        self.blocks: List[np.ndarray] = []

    def sigma_for(self, first_diffs: Sequence[float]) -> float:
        """sigma_d for a new comparison whose first ``n_tasks`` paired differences are ``first_diffs``."""
        block = np.asarray(first_diffs, dtype=float)
        if block.ndim != 1 or not 2 <= len(block) <= self.n_tasks:
            raise ValueError(f'expected the first {self.n_tasks} paired differences (fewer only if the cap is smaller)')
        if len(self.blocks) < self.k:
            self.blocks.append(block)
            return float(pooled_sd(self.blocks))
        return float(pooled_sd(self.blocks[:self.k]))

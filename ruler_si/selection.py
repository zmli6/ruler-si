"""Final selection at the end of a search.

Every candidate is scored by the lower confidence bound of its mean paired gain over H0 on the search tasks it was
evaluated on (as a candidate or as a reference). Candidates that a comparison rejected early (early rejection or a gate
rejection) are ineligible. The eligible candidate with the highest bound is deployed; ties go to more tasks, then to the
earlier candidate. H0 is deployed only when no candidate is eligible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional

from .constants import Q_ALPHA
from .rule import WHY_FUTILITY, WHY_GATE_REJECT


def lcb(diffs, q: float = Q_ALPHA) -> float:
    """mean - q * sd / sqrt(n) of paired differences (sd with n - 1 in the denominator; 0 for n == 1)."""
    n = len(diffs)
    if n == 0:
        raise ValueError('no tasks')
    S = float(sum(diffs))
    V = n / (n - 1) * max(0.0, float(sum(x * x for x in diffs)) - S * S / n) if n > 1 else 0.0
    return (S - q * math.sqrt(V)) / n


@dataclass
class Selector:
    """Collects outcomes during a search. ``h0``: H0's score per search task."""
    h0: Dict[Hashable, float]
    order: List[Hashable] = field(default_factory=list)
    scores: Dict[Hashable, Dict[Hashable, float]] = field(default_factory=dict)
    blocked: set = field(default_factory=set)

    def record(self, version: Hashable, task: Hashable, score: float) -> None:
        """A search-task outcome of a non-H0 version (first outcome per task kept)."""
        self.scores.setdefault(version, {}).setdefault(task, float(score))

    def comparison(self, cand: Hashable, why: int) -> None:
        """Register a finished comparison of ``cand`` with its stop reason."""
        if cand not in self.order:
            self.order.append(cand)
        if why in (WHY_FUTILITY, WHY_GATE_REJECT):
            self.blocked.add(cand)

    def bounds(self) -> Dict[Hashable, tuple]:
        out = {}
        for c in self.order:
            d = [x - self.h0[t] for t, x in self.scores.get(c, {}).items() if t in self.h0]
            if d:
                out[c] = (lcb(d), len(d))
        return out

    def select(self) -> Optional[Hashable]:
        """The version to deploy, or None for H0."""
        b = self.bounds()
        el = [(-b[c][0], -b[c][1], i, c) for i, c in enumerate(self.order) if c in b and c not in self.blocked]
        return min(el)[3] if el else None

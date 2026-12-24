"""The shared budget account of a search.

Ruler-SI never spends more evaluation episodes than the optimizer's own rule. Each comparison brings the optimizer's
native allowance (``n_nat`` episodes); the optimizer's other evaluations (e.g. the initial harness's validation run,
training rollouts) are credited when they occur. A comparison may extend beyond its native sample when the balance pays
for it, and a comparison that stops early returns its unused allowance to the balance.

Episodes are counted per (harness version, task) key and each key is paid once per search: a version already evaluated on
a task (as a candidate or as a reference) costs nothing there again. References that are the initial harness H0 are
never re-run (their outcomes come from H0's own evaluation).
"""
from __future__ import annotations

from typing import Hashable, Iterable, List, Optional, Sequence, Tuple


class Account:
    def __init__(self, balance: float = 0.0):
        self.balance = float(balance)
        self.paid = set()

    def credit(self, episodes: float) -> None:
        self.balance += float(episodes)

    @staticmethod
    def _keys(cand: Hashable, ref: Optional[Hashable], task: Hashable) -> List[Tuple]:
        return [(cand, task)] + ([(ref, task)] if ref is not None else [])

    def plan_cap(self, cand: Hashable, ref: Optional[Hashable], tasks: Sequence, n_nat: int) -> Tuple[int, int]:
        """Cap of a comparison: the longest prefix of ``tasks`` (the optimizer's own ``n_nat`` tasks first, then the
        extension) that the native allowance plus the balance pays for. ``ref=None`` when the reference is H0.

        Returns (cap, own tasks within the cap). The extension is reachable only once every own task fits.
        """
        avail = n_nat + self.balance
        planned = set()
        cum = own = ext = 0
        for i, t in enumerate(tasks):
            new = [k for k in self._keys(cand, ref, t) if k not in self.paid and k not in planned]
            if cum + len(new) > avail or (i >= n_nat and own < n_nat):
                break
            cum += len(new)
            planned.update(new)
            if i < n_nat:
                own += 1
            else:
                ext += 1
        return own + ext, own

    def settle(self, cand: Hashable, ref: Optional[Hashable], tasks_used: Iterable, n_nat: int) -> int:
        """Pay the keys of the tasks the comparison used and return the rest of its allowance to the balance.
        Returns the episodes newly paid."""
        new = {k for t in tasks_used for k in self._keys(cand, ref, t)} - self.paid
        self.paid |= new
        self.balance += n_nat - len(new)
        return len(new)

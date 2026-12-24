"""Ruler-SI inside a live search.

:class:`RulerSISearch` replaces an optimizer's validation step. The optimizer proposes a candidate and a reference (its
parent or the initial harness H0) and hands over its own validation tasks; Ruler-SI decides how many of them to run and
whether to accept the candidate, and at the end selects the harness to deploy.

    search = RulerSISearch(n_pool=300, h0_scores=h0)          # H0's score on every search-pool task
    search.credit(150)                                         # episodes the optimizer spends outside comparisons
    dec = search.compare('v3', ref='v1', tasks=own_tasks + extension, n_nat=len(own_tasks), run=evaluate)
    ...
    best = search.select()                                     # None means: keep H0

``run(version, task) -> score in [0, 1]`` evaluates a harness version on one task. Each (version, task) outcome is
evaluated at most once per search and reused afterwards.
"""
from __future__ import annotations

from typing import Callable, Dict, Hashable, Optional, Sequence

from .budget import Account
from .constants import K_SIGMA, N_SIGMA_TASKS, TAU
from .gate import GateModel
from .noise import OnlineSigma, min_detectable_gain
from .rule import WHY_NO_BUDGET, Comparison, Decision
from .selection import Selector


class RulerSISearch:
    def __init__(self, n_pool: int, h0_scores: Dict[Hashable, float], native_rule: str = 'gt',
                 gate: Optional[GateModel] = None, tau: float = TAU, n_sigma_tasks: int = N_SIGMA_TASKS, k_sigma: int = K_SIGMA):
        self.n_pool, self.h0, self.native_rule, self.tau = n_pool, dict(h0_scores), native_rule, tau
        self.gate = gate or GateModel.default()
        self.sigma = OnlineSigma(n_sigma_tasks, k_sigma)
        self.account = Account()
        self.selector = Selector(self.h0)
        self.cache: Dict[tuple, float] = {}
        self.log = []

    def credit(self, episodes: float) -> None:
        self.account.credit(episodes)

    def _score(self, version, task, run) -> float:
        if version is None:
            return float(self.h0[task])
        if (version, task) not in self.cache:
            self.cache[(version, task)] = float(run(version, task))
            self.selector.record(version, task, self.cache[(version, task)])
        return self.cache[(version, task)]

    def compare(self, cand: Hashable, ref: Optional[Hashable], tasks: Sequence[Hashable], n_nat: int,
                run: Callable[[Hashable, Hashable], float]) -> Decision:
        """One comparison. ``ref=None`` when the reference is H0. ``tasks``: the optimizer's own ``n_nat`` tasks first,
        then optional extension tasks from the search pool."""
        cap = self.account.plan_cap(cand, ref, tasks, n_nat)[0]
        if cap == 0:
            dec = Decision(False, 0, WHY_NO_BUDGET)
        else:
            seq = list(tasks[:cap])
            head = min(self.sigma.n_tasks, cap)
            d = [self._score(cand, t, run) - self._score(ref, t, run) for t in seq[:head]]
            delta = float(min_detectable_gain(self.sigma.sigma_for(d), self.n_pool))
            comp = Comparison(cap, delta, h0_ref=ref is None, rule=self.native_rule, gate=self.gate, tau=self.tau)
            dec = None
            for i, t in enumerate(seq):
                x = self._score(cand, t, run)
                y = self._score(ref, t, run)
                dec = comp.add(x, y)
                if dec is not None:
                    break
        self.account.settle(cand, ref, list(tasks[:dec.used]), n_nat)
        self.selector.comparison(cand, dec.why)
        self.log.append({'candidate': cand, 'reference': ref, 'accept': dec.accept, 'tasks': dec.used, 'why': dec.why})
        return dec

    def select(self) -> Optional[Hashable]:
        """The harness to deploy (None = H0)."""
        return self.selector.select()

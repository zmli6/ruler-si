import numpy as np
import pytest

from ruler_si import Account, Comparison, OnlineSigma, Selector, lcb, pooled_sd, replay
from ruler_si.noise import online_sigma_sequence, min_detectable_gain
from ruler_si.rule import WHY_CAP, WHY_FUTILITY, WHY_GATE_REJECT
from ruler_si.schedule import schedule, simulate_c_beta, simulate_obf_c


def test_pooled_sd_single_block_is_sample_sd():
    x = np.random.default_rng(0).integers(-1, 2, 10).astype(float)
    assert pooled_sd([x]) == pytest.approx(np.std(x, ddof=1))


def test_online_sigma_is_stepwise_and_freezes_after_k():
    rng = np.random.default_rng(1)
    blocks = [rng.integers(-1, 2, 10).astype(float) for _ in range(6)]
    seq = online_sigma_sequence(blocks, k=3)
    assert seq[0] == pytest.approx(pooled_sd(blocks[:1]))
    assert seq[1] == pytest.approx(pooled_sd(blocks[:2]))
    assert all(s == pytest.approx(pooled_sd(blocks[:3])) for s in seq[2:])
    live = OnlineSigma()
    assert [live.sigma_for(b) for b in blocks] == pytest.approx(seq)


def test_equal_differences_give_zero_delta_and_reject_only_clear_losers():
    zero = [np.zeros(10) for _ in range(3)]
    later = np.r_[np.ones(5), -np.ones(5)]
    assert online_sigma_sequence(zero + [later], k=3) == pytest.approx([0.0, 0.0, 0.0, 0.0])
    live = OnlineSigma()
    assert [live.sigma_for(b) for b in zero + [later]] == pytest.approx([0.0] * 4)
    assert min_detectable_gain(0.0, 300) == 0.0
    small_gain = np.tile(np.r_[1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0], 15)[None, :]
    out = replay(small_gain, 0.0, True, gate=[])
    assert (out['why'][0], int(out['used'][0])) == (WHY_CAP, 150)
    loser = np.tile(np.r_[-1.0, 0.0, 0.0, -1.0, 0.0], 30)[None, :150]
    out = replay(loser, 0.0, True, gate=[])
    assert out['why'][0] == WHY_FUTILITY and not out['acc'][0]


def test_min_detectable_gain():
    assert min_detectable_gain(0.3153, 300) == pytest.approx(0.035679553815595844, rel=1e-12)


@pytest.mark.parametrize('cap', [90, 124, 150])
def test_cached_schedule_matches_simulation(cap):
    s = schedule(cap)
    assert s.c_beta == simulate_c_beta(cap)
    assert s.lines[-1] == pytest.approx(simulate_obf_c(tuple(s.looks)))


@pytest.mark.parametrize('seed', range(12))
def test_streaming_matches_vectorised(seed):
    rng = np.random.default_rng(seed)
    cap = int(rng.choice([45, 90, 124, 150]))
    p = rng.uniform(0.2, 0.8)
    shift = rng.uniform(-0.15, 0.15)
    rule = 'ge' if seed % 2 else 'gt'
    h0 = bool(seed % 3)
    O = 20
    x = (rng.random((O, cap)) < p + shift).astype(float)
    y = (rng.random((O, cap)) < p).astype(float)
    delta = 0.04
    for use_gate in (True, False):
        v = replay(x - y, delta, h0, rule, gate=None if use_gate else [])
        for o in range(O):
            c = Comparison(cap, delta, h0, rule, use_gate=use_gate)
            dec = None
            for t in range(cap):
                dec = c.add(x[o, t], y[o, t])
                if dec is not None:
                    break
            assert (dec.accept, dec.used, dec.why) == (bool(v['acc'][o]), int(v['used'][o]), int(v['why'][o]))


def test_clear_loser_is_rejected_early():
    d = np.tile(np.r_[-1.0, 0.0, 0.0, -1.0, 0.0], 30)[None, :150]
    out = replay(d, 0.04, True)
    assert out['why'][0] in (WHY_FUTILITY, WHY_GATE_REJECT) and out['used'][0] < 150 and not out['acc'][0]


def test_without_gate_a_tie_runs_to_the_cap():
    d = np.tile(np.r_[1.0, -1.0], 45)[None, :]
    out = replay(d, 0.0, True, gate=[])
    assert (out['why'][0], out['used'][0], bool(out['acc'][0])) == (WHY_CAP, 90, False)
    assert bool(replay(d, 0.0, True, rule='ge', gate=[])['acc'][0])


def test_account_pays_each_key_once_and_refunds():
    a = Account()
    a.credit(5)
    assert a.plan_cap('v1', None, list(range(20)), n_nat=10) == (15, 10)
    a.settle('v1', None, range(8), n_nat=10)
    assert a.balance == 7
    # v2 against v1: v1's first 8 tasks are paid; tasks 8.. need both keys
    cap, own = a.plan_cap('v2', 'v1', list(range(20)), n_nat=10)
    assert (cap, own) == (12, 10)   # budget 17: tasks 0-7 cost 1 key, tasks 8-11 cost 2


def test_selection_lcb_and_eligibility():
    h0 = {t: 0.0 for t in range(10)}
    s = Selector(h0)
    for t in range(10):
        s.record('a', t, 1.0 if t < 6 else 0.0)
        s.record('b', t, 1.0 if t < 9 else 0.0)
    s.comparison('a', WHY_CAP)
    s.comparison('b', WHY_GATE_REJECT)
    assert s.select() == 'a'
    assert lcb([1.0] * 4) == 1.0
    s2 = Selector(h0)
    s2.comparison('b', WHY_FUTILITY)
    assert s2.select() is None


def test_session_runs_a_search_and_pays_each_evaluation_once():
    from ruler_si.session import RulerSISearch
    rng = np.random.default_rng(7)
    tasks = list(range(300))
    skill = {'H0': 0.5, 'v1': 0.62, 'v2': 0.45, 'v3': 0.66}
    table = {(v, t): float(rng.random() < p) for v, p in skill.items() for t in tasks}
    calls = []

    def run(v, t):
        calls.append((v, t))
        return table[(v, t)]
    s = RulerSISearch(n_pool=300, h0_scores={t: table[('H0', t)] for t in tasks})
    s.credit(150)
    for cand, ref in (('v1', None), ('v2', 'v1'), ('v3', 'v1')):
        order = list(rng.permutation(tasks))
        dec = s.compare(cand, ref, order, n_nat=150, run=run)
        assert 10 <= dec.used <= 300
    assert len(calls) == len(set(calls))
    assert s.account.balance >= 0
    assert s.select() in (None, 'v1', 'v2', 'v3')

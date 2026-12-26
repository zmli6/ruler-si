# Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement

**[Project](https://zmli6.github.io/project/ruler-si/)** · **[Hugging Face Dataset](https://huggingface.co/datasets/zmli/ruler-si)**

*How can an optimizer adapt its evaluation budget to each revision while preserving decision quality?*

Evaluation noise varies across models and benchmarks. Even within the same setting, validation decisions stabilize at different rates. In our Meta-Harness analysis, decisions on clearly worse candidates agree with the full-budget decision 95% of the time after just 30 of 150 tasks. Near-neutral candidates require 140 tasks to reach the same level of agreement.

**Ruler-SI** is a plug-in validation framework for agent self-improvement. It rejects unpromising revisions early and stops comparisons when additional evaluations are unlikely to change the decision. This leaves more tasks for close comparisons while preserving the optimizer's candidate generation procedure.

This repository provides the validation framework, the trained stopping gate, and scripts for decision replay and threshold calibration. The accompanying data also include repeated evaluations of the initial harness and test trajectories for final selection.

## Adaptive validation

**Noise-aware comparison.** Ruler-SI evaluates a candidate and its reference on the same tasks. After $j$ tasks, it normalizes the mean paired score difference $\bar d_j$ by its estimated standard error, $z_j = \bar d_j / (s_j / \sqrt{j})$, where $s_j$ is the sample standard deviation of the differences. It checks the comparison every 10 tasks and at the budget limit $J$.

**Early rejection.** Ruler-SI estimates a target gain $\delta = 1.96\,\hat\sigma_d / \sqrt{n_E}$, where $n_E$ is the search pool size. The estimate $\hat\sigma_d$ is the pooled within-comparison standard deviation of paired differences on the first 10 tasks of each of the first three comparisons. Ruler-SI updates the estimate as these observations become available and fixes it after the third comparison. Starting at 30 tasks and before reaching $J$, Ruler-SI rejects a candidate if

$$
\bar d_j + c_\beta \frac{s_j}{\sqrt{j}} < \delta.
$$

The margin $c_\beta$ accounts for repeated checks. When $s_j = 0$, Ruler-SI skips this check. A candidate can be accepted even if its observed gain is below $\delta$.

**Learned stopping gate.** A logistic regression model estimates the probability that the optimizer's current decision will agree with its decision at $J$. If the predicted probability of reversal is at most $\tau = 0.0595$, Ruler-SI returns the optimizer's decision on the tasks evaluated so far. If neither check stops the comparison, the optimizer decides at $J$.

**Shared evaluation budget.** Each comparison receives the optimizer's native evaluation budget. Unused evaluations return to a shared account, which can also receive credits for evaluations outside comparisons. The account charges each harness–task pair once. A task therefore costs one evaluation when the reference score is available and two when both scores are missing. Later comparisons can draw on the balance to evaluate additional tasks.

**Final selection.** For each candidate that was not rejected early, Ruler-SI computes a lower confidence bound on its mean paired gain over the initial harness $H_0$.

$$
\mathrm{LCB}(H) = \bar d(H) - 1.96 \frac{s(H)}{\sqrt{n(H)}}.
$$

Here $n(H)$ is the number of search tasks on which the candidate was evaluated. Ruler-SI selects the candidate with the highest bound and retains $H_0$ if no candidate is eligible.

## Installation

The package requires Python 3.9 or later and NumPy. From the repository root, run

```bash
python -m pip install -e .
```

To install the test dependencies and run the tests, use

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

## Integration with an optimizer

The optimizer supplies a candidate, a reference, and an ordered list of tasks. Place the optimizer's own validation tasks first, followed by any additional tasks available for that comparison. The following example assumes an existing optimizer, an evaluation function, and a mapping from every task in the search pool to its score under $H_0$.

```python
from ruler_si.session import RulerSISearch

search = RulerSISearch(n_pool=len(h0_scores), h0_scores=h0_scores, native_rule="gt")

for candidate, reference, validation_tasks, extra_tasks in optimizer.proposals():
    decision = search.compare(
        cand=candidate,
        ref=reference,
        tasks=[*validation_tasks, *extra_tasks],
        n_nat=len(validation_tasks),
        run=evaluate,
    )
    optimizer.feedback(candidate, accept=decision.accept)

selected = search.select()
```

- `evaluate(version, task)` returns a score in $[0, 1]$. Use `None` for a reference to $H_0$. A return value of `None` from `select()` also denotes $H_0$.
- Set `native_rule="gt"` to accept a positive paired gain or `"ge"` to accept a nonnegative gain, as in TextGrad.
- `decision.used` gives the number of tasks evaluated. If the optimizer allocates evaluations outside comparisons, call `search.credit(episodes)` when that allowance becomes available.

## Reproducing the experiments

Place the accompanying `data/` directory next to `scripts/`. The [data format](docs/data_format.md) describes the paired scores, task orders, token counts, and reserved outcomes for each recorded search.

### Decision replay

The replay covers 79 native searches and 911 candidate comparisons across Meta-Harness, HarnessFix, TextGrad, and SkillOpt. Each search is replayed under 200 task orders shared by both validation rules. The benchmarks are HotpotQA, HoVer, BFCL, and WebShop. The backbone models are Qwen3-14B and GPT-6 Luna.

```bash
python scripts/replay.py --runs data/runs --order data/order.json \
    --gate-overrides data/gate_overrides.json --out results/replay.json
```

The script reproduces the native and Ruler-SI rows of Table 2 and reports 95% bootstrap intervals over search runs. For each of the 16 searches used to train the gate, `gate_overrides.json` supplies a model trained without that search. Compare the per-run sums and denominators in `results/replay.json` with `data/expected.json`.

| Validation rule | Gain captured ↑ | Recall ↑ | False acceptance rate ↓ | Relative evaluation tokens ↓ |
| --- | ---: | ---: | ---: | ---: |
| Native rule | 87.2% | 87.1% | 8.3% | 1.00× |
| Ruler-SI | 88.9% | 82.3% | 6.2% | 0.55× |

**Gain captured** measures the gain retained by a validation rule relative to an empirical oracle. The oracle combines the evaluation tasks with one half of the reserved tasks to decide which candidates to accept. It accepts candidates with positive paired gain on this combined sample and measures the resulting gain on the other half. The halves then exchange roles, and the two estimates are averaged. Neither validation rule sees the reserved outcomes.

**Recall** and **false acceptance rate** measure how often a rule accepts significantly better and significantly worse candidates, respectively. As in Appendix B.3, we omit recall for HarnessFix alone because too few candidates are significantly better. **Relative evaluation tokens** compare the backbone tokens spent on candidate evaluations with those spent by the native rule.

The replay holds candidate comparisons fixed. Table 1 reports a separate end-to-end experiment in which each rule guides subsequent candidate generation. The release does not include the end-to-end search logs.

### Calibration of the stopping threshold

The gate was trained on GPT-6 Luna searches with Meta-Harness and HarnessFix. We calibrated its stopping threshold on 31 separate Qwen3-14B searches with the same optimizers. TextGrad and SkillOpt were held out from both stages.

```bash
python scripts/calibrate_tau.py --runs data/runs --order data/calibration.json
```

The script applies conformal risk control to the weighted disagreement with full-budget decisions. Stopping decisions use the online noise estimate from each search. For loss normalization, calibration uses a common scale for each model–benchmark setting. At a risk limit of $\varepsilon = 0.0975$, the selected threshold is $\tau = 0.0595$ with a corrected empirical risk bound of $0.0965$.

### Agent trajectories

The separate `trajectories/` directory contains two sets of agent–environment interactions.

| Directory | Experiment | Contents |
| --- | --- | --- |
| `h0_repeats/` | Evaluation noise (Figure 2) | Eight evaluations of the same initial harness on identical tasks for each of five backbone models and four benchmarks. |
| `final_selection/` | Final selection on identical candidates (Section 4.3) | Test trajectories for the selected harnesses and their initial references across three seeds. `selections.csv` maps each rule and search run to its chosen harness. |

## Implementation

| Component | Source |
| --- | --- |
| Validation during search | [session.py](ruler_si/session.py), [rule.py](ruler_si/rule.py) |
| Online noise estimation and early rejection | [noise.py](ruler_si/noise.py), [schedule.py](ruler_si/schedule.py) |
| Learned stopping gate and calibration | [gate.py](ruler_si/gate.py), [trained gate](ruler_si/assets/gate.json), [crc.py](ruler_si/crc.py) |
| Shared evaluation budget and final selection | [budget.py](ruler_si/budget.py), [selection.py](ruler_si/selection.py) |
| Decision replay and metrics | [search.py](ruler_si/search.py), [metrics.py](ruler_si/metrics.py) |

## Citation

```bibtex
@misc{rulersi,
  title = {{Ruler-SI}: Noise-Calibrated Adaptive Validation for Agent Self-Improvement}
}
```

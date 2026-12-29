<p align="center">
  <img src="docs/assets/ruli.png" width="108" alt="Ruli holding a ruler">
</p>
<h1 align="center">Ruler-SI</h1>
<p align="center">
  <strong>Noise-Calibrated Adaptive Validation for Agent Self-Improvement</strong>
</p>
<p align="center">
  <a href="https://zmli6.github.io/project/ruler-si/">🌐 Project</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.43788">📄 Paper</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/zmli/ruler-si">🤗 Experimental Data</a> &nbsp;·&nbsp;
  <a href="#quick-start">🚀 Quick start</a> &nbsp;·&nbsp;
  <a href="#results">📊 Results</a>
</p>

**How many tasks does it take to tell whether an agent has improved?** Clear regressions often show up early. Small gains take more evidence to distinguish from noise.

Ruler-SI plugs into your optimizer’s validation step. It stops early on clear decisions and saves tasks for closer calls. Across four optimizers and four benchmarks, this cut **evaluation tokens by 35%** in end-to-end search on both models.

## How it works

[![Ruler-SI compares revisions on shared tasks, reallocates saved evaluations, and selects a final revision using a lower confidence bound.](docs/assets/framework.png)](docs/assets/framework.png)

1. **Measure the noise.** Compare both versions on the same tasks. A consistent lead carries more weight.
2. **Check every ten tasks.** Stop when a revision looks weak or the decision looks stable. Reuse the saved budget.
3. **Choose what to deploy.** Rank revisions by the lower confidence bound on their gains to account for uncertainty.

<details>
<summary><strong>📐 See the stopping rules and equations</strong></summary>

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

</details>

## Results

### End-to-end search

Each optimizer proposed new revisions based on its previous decisions. With Ruler-SI, both models used **65% of the usual evaluation tokens** and achieved comparable test gains.

| Backbone | Native gain | Ruler-SI gain | Tokens saved |
| :--- | ---: | ---: | ---: |
| Qwen3-14B | +5.54 ± 0.5 | **+5.96 ± 0.6** | 35% |
| GPT-6 Luna | +6.77 ± 1.5 | **+7.79 ± 0.5** | 35% |

Gains are percentage points over the initial agent, reported as mean ± standard deviation across two runs. Token savings are relative to each optimizer’s usual validation rule.

### Decision replay

We replayed **911 candidate comparisons** from **79 searches** with 200 task orders per search. On Meta-Harness, Ruler-SI reached similar decision quality with **70 tasks per comparison instead of about 117**.

[![Gain captured for Meta-Harness, HarnessFix, TextGrad and SkillOpt, plus a Meta-Harness comparison showing 41% fewer tasks at similar gain.](docs/assets/decision-quality.png)](docs/assets/decision-quality.png)

At the same token budget, Ruler-SI captured more gain than fixed sampling and the strongest statistical gate on all four optimizers. Compared with native validation, it accepted fewer harmful revisions but also missed some beneficial ones.

| Validation rule | Gain captured ↑ | Recall ↑ | False acceptance ↓ | Evaluation tokens ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Native rule | 87.2% | **87.1%** | 8.3% | 1.00× |
| **Ruler-SI** | **88.9%** | 82.3% | **6.2%** | **0.55×** |

<details>
<summary><strong>🔍 How to read the metrics</strong></summary>

**Gain captured** compares the gain a rule retains with the gain of an empirical oracle. A score above 100% is possible because the oracle also estimates gains from a finite sample. The oracle combines the evaluation tasks with one half of the reserved tasks to decide which candidates to accept. It accepts candidates with positive paired gain on this combined sample and measures the resulting gain on the other half. The halves then exchange roles, and the two estimates are averaged. Neither validation rule sees the reserved outcomes.

**Recall** and **false acceptance rate** measure how often a rule accepts significantly better and significantly worse candidates, respectively. As in Appendix B.3, we omit recall for HarnessFix alone because too few candidates are significantly better. **Relative evaluation tokens** compare the backbone tokens spent on candidate evaluations with those spent by the native rule.

</details>

<details>
<summary><strong>📈 When do decisions stabilize?</strong></summary>

<p align="center">
  <img src="docs/assets/stability.png" width="490" alt="Agreement with the full decision reaches 95% after 30 tasks for clearly worse revisions, 90 for clearly better revisions and 140 for near ties.">
</p>

We shuffled the task order 200 times for each comparison. The open circles mark the first check at which decisions agreed with the full 150-task decision at least 95% of the time. The closer the candidates, the more useful those last few tasks become.

</details>

## Quick start

From the repository root, install Ruler-SI with Python 3.9 or later. The package includes the trained stopping gate.

```bash
python -m pip install -e .
```

Try two synthetic revisions against the same baseline. This example runs locally with no model calls or data downloads.

```python
from ruler_si.session import RulerSISearch

tasks = list(range(150))
baseline = {t: int(t % 2 == 0) for t in tasks}

def evaluate(version, task):
    # The baseline passes 5 out of 10 tasks. These revisions pass 8 or 5.
    return int(task % 10 < {"strong": 8, "tie": 5}[version])

for version in ("strong", "tie"):
    search = RulerSISearch(n_pool=len(tasks), h0_scores=baseline)
    decision = search.compare(
        cand=version, ref=None, tasks=tasks, n_nat=len(tasks), run=evaluate
    )
    print(f"{version}: accepted={decision.accept}, tasks={decision.used}")
```

```text
strong: accepted=True, tasks=40
tie: accepted=False, tasks=150
```

<details>
<summary><strong>🔌 Connect your own optimizer</strong></summary>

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

</details>

## Reproduce the experiments

Download the [replay data](https://huggingface.co/datasets/zmli/ruler-si/tree/main/data) into `data/` next to `scripts/`. The [data format guide](docs/data_format.md) explains the paired scores, task orders, token counts, and reserved outcomes.

### Replay the recorded searches

```bash
python scripts/replay.py --runs data/runs --order data/order.json \
    --gate-overrides data/gate_overrides.json --out results/replay.json
```

This command reproduces the two rows of the [decision replay table](#decision-replay) with 95% bootstrap intervals over searches. Compare the per-run sums and denominators in `results/replay.json` with `data/expected.json`. Each of the 16 gate-training searches uses a gate trained without that search.

The replay holds candidate comparisons fixed across HotpotQA, HoVer, BFCL, and WebShop. In the end-to-end experiment, each validation rule influences which candidates the optimizer proposes next.

<details>
<summary><strong>🎚️ Calibrate the stopping threshold</strong></summary>

The gate was trained on GPT-6 Luna searches with Meta-Harness and HarnessFix. We calibrated its stopping threshold on 31 separate Qwen3-14B searches with the same optimizers. TextGrad and SkillOpt were held out from both stages.

```bash
python scripts/calibrate_tau.py --runs data/runs --order data/calibration.json
```

The script applies conformal risk control to the weighted disagreement with full-budget decisions. Stopping decisions use the online noise estimate from each search. For loss normalization, calibration uses a common scale for each model–benchmark setting. At a risk limit of $\varepsilon = 0.0975$, the selected threshold is $\tau = 0.0595$ with a corrected empirical risk bound of $0.0965$.

</details>

<details>
<summary><strong>🗂️ Explore the agent trajectories</strong></summary>

The [trajectories directory](https://huggingface.co/datasets/zmli/ruler-si/tree/main/trajectories) contains two sets of agent–environment interactions.

| Directory | Experiment | Contents |
| --- | --- | --- |
| `h0_repeats/` | Evaluation noise (Figure 2) | Eight evaluations of the same initial harness on identical tasks for each of five backbone models and four benchmarks. |
| `final_selection/` | Final selection on identical candidates (Section 4.3) | Test trajectories for the selected harnesses and their initial references across three seeds. `selections.csv` maps each rule and search run to its chosen harness. |

</details>

## Implementation

| Component | Source |
| --- | --- |
| Validation during search | [session.py](ruler_si/session.py), [rule.py](ruler_si/rule.py) |
| Online noise estimation and early rejection | [noise.py](ruler_si/noise.py), [schedule.py](ruler_si/schedule.py) |
| Learned stopping gate and calibration | [gate.py](ruler_si/gate.py), [trained gate](ruler_si/assets/gate.json), [crc.py](ruler_si/crc.py) |
| Shared evaluation budget and final selection | [budget.py](ruler_si/budget.py), [selection.py](ruler_si/selection.py) |
| Decision replay and metrics | [search.py](ruler_si/search.py), [metrics.py](ruler_si/metrics.py) |

<details>
<summary><strong>🧪 Run the tests</strong></summary>

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

</details>

## Citation

```bibtex
@misc{li2026rulersinoisecalibratedadaptivevalidation,
  title = {{Ruler-SI}: Noise-Calibrated Adaptive Validation
           for Agent Self-Improvement},
  author = {Li, Ziming and Huang, Jiatan and Guo, Xiaoguang and
            Wu, Xiao-ming and Wang, Zehong and Ye, Yanfang and
            Zhang, Chuxu},
  year = {2026},
  eprint = {2612.43788},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.43788}
}
```

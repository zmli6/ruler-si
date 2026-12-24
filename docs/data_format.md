# Run records for the decision replay

One recorded search = one run = two files with the same stem: `<run_id>.json` (metadata) and `<run_id>.npz` (arrays).
`ruler_si.data.load_run` reads them; `scripts/replay.py` reads a directory of them.

## Metadata (`<run_id>.json`)

| field | type | meaning |
|---|---|---|
| `run_id` | str | unique id |
| `optimizer`, `backbone`, `benchmark` | str | descriptive; used to group results |
| `n_pool` | int | size of the search pool; the minimum detectable gain is `1.96 * sigma_d / sqrt(n_pool)` |
| `native_rule` | `"gt"` / `"ge"` | the optimizer's own acceptance rule: paired gain `> 0` or `>= 0` |
| `account` | `"none"` / `"ledger"` | `none`: every comparison is capped at the optimizer's own sample; `ledger`: the shared budget account sets the cap (it can extend a comparison beyond the native sample) |
| `O` | int | number of task orders (independent replicates of the search) |
| `comparisons` | list | one entry per comparison, in search order: `name` (candidate version), `ref` (reference version, `null` for the initial harness), `h0_ref` (bool), `round` (1-based position, matches `credits`) |
| `credits` | {round: episodes} | the optimizer's other evaluation episodes, credited to the account before the comparison with that round (`ledger` only) |
| `tasks` | list of str | task ids; `c{j}_task` indexes into it |

## Arrays (`<run_id>.npz`)

Per comparison `j` (n = size of its task universe, L = length of the offered sequence):

| key | shape, dtype | meaning |
|---|---|---|
| `c{j}_task` | (n,) int32 | task index into `tasks` |
| `c{j}_x`, `c{j}_y` | (n,) float | candidate and reference score per task, in [0, 1] |
| `c{j}_tok` | (n,) float | candidate executor tokens per task (NaN = unknown, counted as 0) |
| `c{j}_order` | (O, L) int16 | per task order, the sequence offered to the rule (indices into the comparison's tasks): the optimizer's own `n_nat` tasks first, then extension tasks |
| `c{j}_n_nat` | (O,) int16 | the optimizer's own sample size |

Per run, (O, J) arrays from the reserved tasks that no rule sees:

| key | dtype | meaning |
|---|---|---|
| `cls` | int8 | truth class: 0 significantly better (paired t >= 2), 1 significantly worse (<= -2), 2 neither, 3 no reserved outcome |
| `gain` | float | candidate gain on the reserved tasks, in points |
| `gA`, `gB` | float | gain on reserved halves A and B, in points (NaN if empty) |
| `nA`, `nB` | int16 | sizes of the halves |
| `sD` | float | sum of paired differences over every task the rule may see |
| `host_acc` | bool | the optimizer's own verdict (optional; recomputed from the native sample when absent) |

# B1.9 report-only diagnostics on the scored set (spec 18)

Run late, after the `frozen-v2` tag and before any v2b model run, on the 129 tasks of the task file. Report-only and **not confirmatory**: none rejects a task, changes an oracle or changes a score (preregistration B1.9). All B1.9 items use only `stability` seeds. Produced by `python analysis/b19_diagnostics.py summarize`; the per-unit records are in `raw/`.

## Reliability audit and expected-score ceiling

`set_diagnostics.reliability_audit`, m = 100 stability traces per config, the oracle and every config passing the registered rule within 10% of its oracle-seed cost.

| quantity | value |
|---|---|
| expected-score ceiling (mean over tasks of the best expected score) | 0.924 |
| oracle's expected score, P(>= 4 of 5) (mean) | 0.838 |
| oracle per-trace pass rate, mean / median | 0.878 / 0.930 |
| tasks whose oracle p-hat < 0.8 | 35 |
| tasks whose oracle 95% CI lies below 0.8 | 15 |
| tasks where a near-oracle config beats the oracle's expected score | 57 |
| tasks with ceiling 0 | 0 |
| configs audited per task (mean) | 98.4 |

## Chance-constrained oracle arm

`set_diagnostics.chance_constrained_oracle`: the cheapest config whose Clopper-Pearson 95% lower bound on its per-trace pass probability is >= 0.8 over 30 stability traces (>= 29 passes).

| quantity | value |
|---|---|
| tasks with such a config | 121 of 129 |
| same config as the registered oracle | 47 |
| its cost / the oracle's cost on the same traces, median (min, max) | 1.000 (0.931, 2.448) |
| costlier than the registered oracle | 53 |
| registered oracle itself meets the bound | 61 |

## Robustness-arm re-solve `shift45`

The oracle re-solved on every task with the validation check (kept: >= 4 of 5 validation passes); the registered baselines re-graded on the kept tasks. Not a registered arm's label; report-only.

| quantity | value |
|---|---|
| kept / infeasible / weak (validation < 4 of 5) | 84 / 13 / 32 of 129 |
| re-solved oracle same as frozen / changed (of those with a config) | 23 / 93 |
| re-solved oracle on another GPU | 41 |
| kept oracles by GPU | A10 39, A100-40GB 22, L4 5, L40S 17, T4 1 |
| Kendall tau-a vs identity, 14 competitors (all baselines) | 0.714 (0.733) |
| largest rank shift (competitors) | 4 |
| template_probe-queueing_v2 [95% CI, 42 cells] | +0.024 [-0.109, +0.156] |
| plan_probe-queueing_v2 [95% CI, 42 cells] | +0.021 [-0.075, +0.117] |

## Robustness-arm re-solve `latall-x1.05`

The oracle re-solved on every task with the validation check (kept: >= 4 of 5 validation passes); the registered baselines re-graded on the kept tasks. Not a registered arm's label; report-only.

| quantity | value |
|---|---|
| kept / infeasible / weak (validation < 4 of 5) | 91 / 6 / 32 of 129 |
| re-solved oracle same as frozen / changed (of those with a config) | 59 / 64 |
| re-solved oracle on another GPU | 30 |
| kept oracles by GPU | A10 33, A100-40GB 29, L4 2, L40S 27 |
| Kendall tau-a vs identity, 14 competitors (all baselines) | 0.802 (0.850) |
| largest rank shift (competitors) | 4 |
| template_probe-queueing_v2 [95% CI, 46 cells] | +0.106 [-0.016, +0.228] |
| plan_probe-queueing_v2 [95% CI, 46 cells] | +0.066 [-0.052, +0.185] |


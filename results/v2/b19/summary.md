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

## Oracle re-solves (alternative-oracle noise floor)

`set_diagnostics.resolve_spread`, n = 10 re-solves per task on stability seed sets 100 + 5j + i, each scored as an answer on stability set 0..4 against the registered oracle.

| quantity | value |
|---|---|
| share of re-solves choosing a different config (mean over tasks) | 0.528 |
| tasks whose 10 re-solves all match / all differ from the oracle | 15 / 13 |
| noise floor: mean score of an alternative oracle | 0.731 |
| mean of each task's worst re-solve score | 0.374 |
| share of re-solves scoring 0 / with no passing config | 0.257 / 0.006 |
| oracle-cost range across re-solves / registered cost, median (max) | 0.073 (0.681) |

## Chance-constrained oracle arm

`set_diagnostics.chance_constrained_oracle`: the cheapest config whose Clopper-Pearson 95% lower bound on its per-trace pass probability is >= 0.8 over 30 stability traces (>= 29 passes).

| quantity | value |
|---|---|
| tasks with such a config | 121 of 129 |
| same config as the registered oracle | 47 |
| its cost / the oracle's cost on the same traces, median (min, max) | 1.000 (0.931, 2.448) |
| costlier than the registered oracle | 53 |
| registered oracle itself meets the bound | 61 |

## Seed-set bootstrap intervals on scores

`set_diagnostics.score_intervals`: 5 alternative held-out-sized stability seed sets, two-way bootstrap over tasks and seed sets (2000 replicates, seed 0). No model output exists yet, so the answers are the registered search baselines and the frozen oracle config.

| answers | tasks | committed held-out mean | stability-set mean [95% CI] |
|---|---|---|---|
| oracle | 129 | 0.791 | 0.836 [0.780, 0.884] |
| dev_exhaustive | 129 | 0.582 | 0.616 [0.540, 0.690] |
| template_probe | 129 | 0.517 | 0.522 [0.447, 0.597] |
| template_probe_long | 129 | 0.492 | 0.510 [0.434, 0.583] |
| plan_probe | 129 | 0.506 | 0.503 [0.429, 0.574] |
| queueing_v2 | 129 | 0.347 | 0.377 [0.307, 0.448] |
| sibling | 125 | 0.349 | 0.350 [0.277, 0.421] |
| gpbo | 129 | 0.223 | 0.224 [0.183, 0.268] |
| tpe_warm | 129 | 0.223 | 0.224 [0.192, 0.259] |
| queueing | 129 | 0.185 | 0.213 [0.155, 0.274] |
| random | 129 | 0.201 | 0.204 [0.177, 0.232] |
| fixed_template | 129 | 0.217 | 0.203 [0.140, 0.272] |
| tpe | 129 | 0.200 | 0.201 [0.174, 0.230] |
| local | 129 | 0.170 | 0.183 [0.129, 0.240] |
| constant | 129 | 0.100 | 0.122 [0.072, 0.176] |
| local_rs | 129 | 0.095 | 0.104 [0.086, 0.123] |
| reference_rule | 129 | 0.024 | 0.023 [0.004, 0.046] |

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


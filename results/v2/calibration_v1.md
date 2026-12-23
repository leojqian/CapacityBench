# Planner v2 and plan_probe calibration on v1 (Amendment A, Task 11)

**Tuned on v1 only, frozen before any v2 model run.** Input: `data/tasks.jsonl` (24 v1 tasks); `data/v2` is never read. Each cell is the mean v1 score over tasks on the 5 held-out traces, with the number of tasks passed.

Command: `python analysis/calibrate_v1.py --tasks data/tasks.jsonl --out-dir results/v2`

## queueing (v1 formula, unchanged)

| arm | mean score (passed) |
|---|---|
| queueing | 0.0417 (1/24) |

## queueing_v2 by margin (p95 x margin <= target)

| margin | mean score (passed) |
|---|---|
| 1 | 0.2233 (7/24) |
| 1.1 | 0.2975 (9/24) |
| 1.25 | 0.3021 (9/24) |
| 1.5 | 0.1990 (6/24) |
| 2 | 0.1137 (3/24) |

## plan_probe (budget 8 dev probes) by margin x delta

| margin | delta=0 | delta=0.05 | delta=0.1 | delta=0.2 |
|---|---|---|---|---|
| 1 | 0.2233 (7/24) | 0.2233 (7/24) | 0.2233 (7/24) | 0.2233 (7/24) |
| 1.1 | 0.2975 (9/24) | 0.2975 (9/24) | 0.2975 (9/24) | 0.2975 (9/24) |
| 1.25 | 0.3021 (9/24) | 0.3021 (9/24) | 0.3021 (9/24) | 0.3021 (9/24) |
| 1.5 | 0.1990 (6/24) | 0.1990 (6/24) | 0.1990 (6/24) | 0.1990 (6/24) |
| 2 | 0.1137 (3/24) | 0.1137 (3/24) | 0.1137 (3/24) | 0.1137 (3/24) |

plan_probe chose queueing_v2's own config in 476 of 480 task x margin x delta rows.

## Chosen values

- `analytic.PLANNER_MARGIN = 1.25`: highest mean v1 score of queueing_v2 (0.3021); ties to the smaller margin.
- `search.DELTA_STAR = 0`: highest mean v1 score of plan_probe at margin 1.25 (0.3021); ties to the smaller delta.

Rule fixed in the plan before running (Amendment A, Task 11, step 5). Grid: margin in {1, 1.1, 1.25, 1.5, 2}, delta in {0, 0.05, 0.1, 0.2}.
Per-task rows: `results/v2/calibration_v1.csv`.

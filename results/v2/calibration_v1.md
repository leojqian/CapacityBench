# Planner v2 and plan_probe calibration on v1 (Amendment A, Task 11)

**Tuned on v1 only, frozen before any v2 model run.** Input: `data/tasks.jsonl` (24 v1 tasks); `data/v2` is never read. Each cell is the mean v1 score over tasks on the 5 held-out traces, with the number of tasks passed.

**The planner had two v1-only development passes.** Pass 1 implemented the plan's Step 3-4. After its calibration (plan_probe identical to queueing_v2; diagnosed blind spots), Step 5b added distinct-prediction probing, on-demand start billing with keep-alive, and a residual-service p95 term, then re-ran the same grid. The tuned values come from pass 2.

Command: `python analysis/calibrate_v1.py --tasks data/tasks.jsonl --out-dir results/v2`

## Pass 1 (commit 8b08fb3; rows in `results/v2/calibration_v1_pass1.csv`)

| arm | mean score (passed) |
|---|---|
| queueing (v1 formula, unchanged) | 0.0417 (1/24) |

queueing_v2 by margin (p95 x margin <= target):

| margin | mean score (passed) |
|---|---|
| 1 | 0.2233 (7/24) |
| 1.1 | 0.2975 (9/24) |
| 1.25 | 0.3021 (9/24) |
| 1.5 | 0.1990 (6/24) |
| 2 | 0.1137 (3/24) |

plan_probe (budget 8 dev probes) by margin x delta:

| margin | delta=0 | delta=0.05 | delta=0.1 | delta=0.2 |
|---|---|---|---|---|
| 1 | 0.2233 (7/24) | 0.2233 (7/24) | 0.2233 (7/24) | 0.2233 (7/24) |
| 1.1 | 0.2975 (9/24) | 0.2975 (9/24) | 0.2975 (9/24) | 0.2975 (9/24) |
| 1.25 | 0.3021 (9/24) | 0.3021 (9/24) | 0.3021 (9/24) | 0.3021 (9/24) |
| 1.5 | 0.1990 (6/24) | 0.1990 (6/24) | 0.1990 (6/24) | 0.1990 (6/24) |
| 2 | 0.1137 (3/24) | 0.1137 (3/24) | 0.1137 (3/24) | 0.1137 (3/24) |

plan_probe chose queueing_v2's own config in 476 of 480 task x margin x delta rows.
The rule would pick margin 1.25 (queueing_v2 0.3021) and delta 0 (plan_probe 0.3021).

## Pass 2 (this code; rows in `results/v2/calibration_v1.csv`)

| arm | mean score (passed) |
|---|---|
| queueing (v1 formula, unchanged) | 0.0417 (1/24) |

queueing_v2 by margin (p95 x margin <= target):

| margin | mean score (passed) |
|---|---|
| 1 | 0.4409 (11/24) |
| 1.1 | 0.5108 (13/24) |
| 1.25 | 0.3397 (9/24) |
| 1.5 | 0.3679 (10/24) |
| 2 | 0.1218 (4/24) |

plan_probe (budget 8 dev probes) by margin x delta:

| margin | delta=0 | delta=0.05 | delta=0.1 | delta=0.2 |
|---|---|---|---|---|
| 1 | 0.5507 (14/24) | 0.5506 (14/24) | 0.5507 (14/24) | 0.5507 (14/24) |
| 1.1 | 0.6138 (16/24) | 0.6138 (16/24) | 0.6138 (16/24) | 0.6138 (16/24) |
| 1.25 | 0.4390 (12/24) | 0.4304 (12/24) | 0.4304 (12/24) | 0.4390 (12/24) |
| 1.5 | 0.4312 (12/24) | 0.4312 (12/24) | 0.4029 (11/24) | 0.4312 (12/24) |
| 2 | 0.1498 (5/24) | 0.1498 (5/24) | 0.1216 (4/24) | 0.1498 (5/24) |

plan_probe chose queueing_v2's own config in 240 of 480 task x margin x delta rows.
The rule would pick margin 1.1 (queueing_v2 0.5108) and delta 0 (plan_probe 0.6138).

## Chosen values (from pass 2)

- `analytic.PLANNER_MARGIN = 1.1`: highest mean v1 score of queueing_v2; ties to the smaller margin.
- `search.DELTA_STAR = 0`: highest mean v1 score of plan_probe at margin 1.1; ties to the smaller delta.

Rule fixed in the plan before running (Amendment A, Task 11, step 5). Grid: margin in {1, 1.1, 1.25, 1.5, 2}, delta in {0, 0.05, 0.1, 0.2}.

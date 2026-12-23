# CapacityBench v2: pre-registration

Written before any v2 model result exists. Hypotheses below are fixed at this commit; anything changed later goes in the Deviations table.

## Scope

- Tasks: `data/v2/tasks.jsonl`, sha256 `4fa4b7c83930f9fe69e28e2d66b5bfaff6ff72113b40ca71a52fc649868d56c1` (96 tasks).
- Models: the 6 models in `models_v2.txt`.
- 3 epochs, both modes (`oneshot`, `loadtest`).
- Grader and code: the commit to be tagged `frozen-v2`.
- Budget-matched search baselines: `results/v2/search_baselines.csv`, computed before any model ran.

## Data seen before registration

No v2 model result exists at registration. The following v1 (hackathon) results, from the 24 v1 tasks and not the v2 tasks, were seen before this document was written:

- Budget-matched search baselines (budget 8), mean score: `dev_exhaustive` 0.749, `random` 0.156, `tpe` 0.147, `local` 0.136.
- Analytic baselines: `queueing` 0.042 (1 of 24 pass), `constant` 0.000 (0 of 24).
- v1 Opus 5.5 `oneshot` mean score 0.909.
- Queueing planner: its `predict()` assumes full batches at `wait_ms=0` and models cold start only for burst traffic. The formula was fixed in the plan before it was run and was not tuned afterwards.
- V1 rehearsal. Before registration, the slack analysis was run on the v1 logs. Per-model Spearman(efficiency, `slack_ms`), loadtest / oneshot: Opus 5.5 +0.41 / +0.45; Haiku 5.5 +0.11 / +0.05; gpt-oss-20b -0.12 / -0.24; qwen3-30b-a3b -0.40 / +0.78 (n=4). The results are mixed and mostly positive. The originally planned V1 was one-sided (Spearman below 0). Because the rehearsal contradicted that direction, V1 is registered two-sided with no direction predicted.

## Confirmatory hypotheses

Holm correction across V1, V3, V4 and V5. Errored samples score 0. All CIs are 95%.

- **V1, zero slack (two-sided).** Null: over all valid passing LLM answers, Spearman(efficiency, `slack_ms`) = 0. Report the estimate and the task-cluster bootstrap CI. No direction is predicted.
- **V3, search baselines (two-sided).** Best `loadtest` model's mean score minus the best budget-matched search baseline's (the max over `random`, `local` and `tpe`). Report the paired CI over tasks. No direction is predicted.
- **V4, queueing planner (two-sided).** Best `oneshot` model minus `queueing`, as a paired CI over tasks.
- **V5, H5 replication.** Opus 5.5 minus Haiku 5.5 in `oneshot`. Confirmed if the CI excludes 0 and the difference is above 0.

## Exploratory (reported either way)

- **V2:** the Opus minus Haiku difference at +45 ms with shifted targets, from `analysis/sensitivity.py` on v2. Prediction: the CI includes 0 (a replication of the v1 post-hoc result).
- **V6:** Spearman across models between `oneshot` score and headroom-normalised gain is below 0.
- **V7:** `ranking_stability` at k = 24.
- **V8:** the `dev_exhaustive` pass rate.

## Exclusions

None beyond v1's rules (errored samples score 0).

## Deviations

| Date | Change | Reason |
|---|---|---|
| _(none at registration)_ | | |

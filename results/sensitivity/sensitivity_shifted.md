## Targets shifted by Δ

Same as above, except that each overhead is also added to the task's p95 target (idle budget, served fraction, seeds, traffic, grid and prices unchanged). This asks whether the ranking survives a slower world whose targets were set with the overhead in mind. 0 ms is identical to the first section (same tasks, the 24 frozen oracles and 720 logged scores reproduced there) and is not re-solved; "still pass" uses the logged 0 ms passes.

This file is the script's output only. The hand-written headline for this variant, and the 0 ms control on the same task subsets (computed by hand from the logs, not by `analysis/sensitivity.py`), are in `sensitivity.md`, section "Targets shifted by Δ".

### Oracles

- **45 ms:** 9 of 24 tasks infeasible (no grid config passes on >= 4 of 5 oracle seeds): burst-embed-small-t0.8-a4, diurnal-embed-small-t1.0-a1, burst-embed-small-t1.0-a0, steady-embed-small-t0.6-a1, diurnal-rerank-large-t0.6-a11, burst-embed-small-t0.6-a11, diurnal-embed-small-t0.6-r4-a3, diurnal-rerank-large-t0.6-r3-a2, burst-embed-small-t0.6-r0-a10; 13 of 15 feasible oracles changed config: steady-embed-small-t0.8-a4, steady-rerank-large-t0.8-a0, diurnal-embed-small-t0.8-a0, burst-rerank-large-t0.8-a1, steady-embed-small-t1.0-a1, steady-rerank-large-t1.0-a2, diurnal-rerank-large-t1.0-a5, burst-rerank-large-t1.0-a0, steady-rerank-large-t0.6-a2, diurnal-embed-small-t0.6-a1, burst-rerank-large-t0.6-a1, steady-embed-small-t0.6-r6-a0, steady-rerank-large-t0.6-r7-a5. Re-solve wall time 174 s.
- **90 ms:** 16 of 24 tasks infeasible (no grid config passes on >= 4 of 5 oracle seeds): diurnal-embed-small-t0.8-a0, diurnal-rerank-large-t0.8-a0, burst-embed-small-t0.8-a4, steady-embed-small-t1.0-a1, diurnal-embed-small-t1.0-a1, burst-embed-small-t1.0-a0, steady-embed-small-t0.6-a1, steady-rerank-large-t0.6-a2, diurnal-embed-small-t0.6-a1, diurnal-rerank-large-t0.6-a11, burst-embed-small-t0.6-a11, steady-rerank-large-t0.6-r7-a5, diurnal-embed-small-t0.6-r4-a3, diurnal-rerank-large-t0.6-r3-a2, burst-embed-small-t0.6-r0-a10, burst-rerank-large-t0.6-r1-a4; 8 of 8 feasible oracles changed config: steady-embed-small-t0.8-a4, steady-rerank-large-t0.8-a0, burst-rerank-large-t0.8-a1, steady-rerank-large-t1.0-a2, diurnal-rerank-large-t1.0-a5, burst-rerank-large-t1.0-a0, burst-rerank-large-t0.6-a1, steady-embed-small-t0.6-r6-a0. Re-solve wall time 163 s.

Infeasible tasks are excluded from every score at that overhead (all models alike).

### Scores (pre-registered models and modes)

Mean over tasks of the per-task mean over 3 epochs; 95% bootstrap CI over tasks (2000 resamples, seed 0), as in `analysis/report.py`. "Still pass" = share of the answers that passed at 0 ms (on tasks still feasible) that still pass.

| model | mode | overhead ms | tasks | pass rate [95% CI] | mean score [95% CI] | still pass |
|---|---|---|---|---|---|---|
| claude-opus-5-5 | loadtest | 45 | 15 | 0.267 [0.067, 0.533] | 0.251 [0.067, 0.487] | 29% (12/42) |
| claude-opus-5-5 | loadtest | 90 | 8 | 0.250 [0.000, 0.625] | 0.240 [0.000, 0.586] | 29% (6/21) |
| claude-haiku-5-5 | loadtest | 45 | 15 | 0.311 [0.133, 0.533] | 0.261 [0.120, 0.426] | 45% (14/31) |
| claude-haiku-5-5 | loadtest | 90 | 8 | 0.458 [0.167, 0.750] | 0.383 [0.158, 0.603] | 58% (11/19) |
| gpt-oss-20b | loadtest | 45 | 15 | 0.200 [0.044, 0.400] | 0.152 [0.042, 0.301] | 32% (9/28) |
| gpt-oss-20b | loadtest | 90 | 8 | 0.292 [0.042, 0.583] | 0.202 [0.042, 0.402] | 40% (6/15) |
| qwen3-30b-a3b | loadtest | 45 | 15 | 0.200 [0.044, 0.400] | 0.127 [0.037, 0.241] | 38% (6/16) |
| qwen3-30b-a3b | loadtest | 90 | 8 | 0.292 [0.083, 0.542] | 0.189 [0.052, 0.337] | 62% (5/8) |
| claude-opus-5-5 | oneshot | 45 | 15 | 0.333 [0.133, 0.600] | 0.326 [0.126, 0.585] | 35% (15/43) |
| claude-opus-5-5 | oneshot | 90 | 8 | 0.167 [0.000, 0.417] | 0.159 [0.000, 0.409] | 17% (4/24) |
| claude-haiku-5-5 | oneshot | 45 | 15 | 0.222 [0.067, 0.422] | 0.176 [0.051, 0.336] | 40% (10/25) |
| claude-haiku-5-5 | oneshot | 90 | 8 | 0.375 [0.125, 0.667] | 0.302 [0.109, 0.534] | 50% (8/16) |
| gpt-oss-20b | oneshot | 45 | 15 | 0.089 [0.022, 0.178] | 0.068 [0.014, 0.133] | 40% (4/10) |
| gpt-oss-20b | oneshot | 90 | 8 | 0.042 [0.000, 0.125] | 0.035 [0.000, 0.106] | 20% (1/5) |
| qwen3-30b-a3b | oneshot | 45 | 15 | 0.022 [0.000, 0.067] | 0.009 [0.000, 0.026] | 25% (1/4) |
| qwen3-30b-a3b | oneshot | 90 | 8 | 0.042 [0.000, 0.125] | 0.017 [0.000, 0.050] | 25% (1/4) |

### Does the conclusion survive?

- loadtest, 45 ms: model order by mean score is claude-haiku-5-5 > claude-opus-5-5 > gpt-oss-20b > qwen3-30b-a3b; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B does NOT hold.
- loadtest, 90 ms: model order by mean score is claude-haiku-5-5 > claude-opus-5-5 > gpt-oss-20b > qwen3-30b-a3b; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B does NOT hold.
- oneshot, 45 ms: model order by mean score is claude-opus-5-5 > claude-haiku-5-5 > gpt-oss-20b > qwen3-30b-a3b; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B holds.
- oneshot, 90 ms: model order by mean score is claude-haiku-5-5 > claude-opus-5-5 > gpt-oss-20b > qwen3-30b-a3b; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B does NOT hold.

H5 (Opus - Haiku, paired over tasks, same bootstrap as `report.py`):

| mode | overhead ms | tasks | diff | 95% CI | CI excludes 0 |
|---|---|---|---|---|---|
| loadtest | 45 | 15 | -0.009 | [-0.174, +0.156] | no |
| loadtest | 90 | 8 | -0.143 | [-0.384, +0.073] | no |
| oneshot | 45 | 15 | +0.150 | [-0.069, +0.394] | no |
| oneshot | 90 | 8 | -0.143 | [-0.351, +0.018] | no |

### Post-freeze addition (not pre-registered, not part of the numbers above)

| model | mode | overhead ms | tasks | pass rate [95% CI] | mean score [95% CI] | still pass |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | loadtest | 45 | 15 | 0.267 [0.089, 0.489] | 0.255 [0.068, 0.463] | 31% (12/39) |
| claude-sonnet-5-5 | loadtest | 90 | 8 | 0.208 [0.000, 0.500] | 0.202 [0.000, 0.481] | 28% (5/18) |
| claude-sonnet-5-5 | oneshot | 45 | 15 | 0.289 [0.089, 0.511] | 0.272 [0.079, 0.482] | 36% (13/36) |
| claude-sonnet-5-5 | oneshot | 90 | 8 | 0.250 [0.000, 0.500] | 0.247 [0.000, 0.500] | 32% (6/19) |

- Pre-registered logs: `/Users/leoqian/projects/dridteam/.claude/worktrees/impl/logs/` (later log wins per sample, as in report.py).
- Post-freeze logs: only `anthropic/claude-sonnet-5-5` from `/Users/leoqian/projects/dridteam/.claude/worktrees/impl/logs-extra/`; skipped: 2026-12-05T21-05-20-00-00_capacitybench_kaCqCqEATnvpaMJDHGeAak.eval: model openai-api/cbgptoss120/gpt-oss-120b (filtered out); 2026-12-05T21-05-20-00-00_capacitybench_6EEwZwe4gustzszThwy36m.eval: model openai-api/cbgptoss120/gpt-oss-120b (filtered out).

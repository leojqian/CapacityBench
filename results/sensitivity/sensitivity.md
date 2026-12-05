# Latency-overhead sensitivity

**Post-hoc sensitivity analysis, not pre-registered.** It was designed after the full run and after the Modal calibration, and it does not replace the pre-registered results in thesis A9.

## Headline (hand-written after the run, from the numbers below)

- **Control (0 ms):** re-solving reproduced the frozen oracle on 24 of 24 tasks, and re-grading reproduced every logged score and pass exactly: 720 of 720 answers (576 pre-registered, 144 post-freeze Sonnet 5.5). The machinery is sound.
- **A fixed per-batch overhead makes most tasks impossible as specified:** 20 of 24 tasks have no passing grid config at 45 ms, and 22 of 24 at 90 ms. The cause is that the p95 targets are absolute. The 12 embed-small tasks have p95 targets of 28-50 ms. That is below 45 ms plus the fastest batch latency (12 ms, batch 1 on A100), so no config can meet them. Most rerank-large tasks (targets 91-210 ms, batch latencies 50-350 ms) also fail once queueing is added. Only the loosest tasks survive. At 45 ms these are burst-rerank-large-t0.8-a1 (p95 target 895 ms), burst-rerank-large-t0.6-a1 (594 ms), burst-rerank-large-t1.0-a0 (210 ms) and steady-rerank-large-t1.0-a2 (167 ms). At 90 ms only the first two survive. All of their oracles changed.
- **So this analysis cannot tell whether the model ranking or H5 survives.** At 45 and 90 ms the score comparisons rest on 4 and 2 tasks. On those tasks the pre-registered order does not hold, and the Opus - Haiku difference is negative. With 2-4 tasks, though, the bootstrap CIs mean nothing: resampling 2 tasks gives at most 3 distinct means. We read them as evidence neither way. In particular, the "CI excludes 0" at 90 ms loadtest comes from 2 tasks and is not a finding.
- **What it does show:** the absolute p95 targets are tied to the simulator's latency tables. Suppose real Modal adds about 75-105 ms per batched call on GPUs, as it did on CPU sleep containers. Then most tasks as written would be infeasible on real Modal. The benchmark's claims are about the simulated world (thesis A6), and the task targets do not carry over to the platform as is. Testing ranking robustness would need targets that move with the overhead (for example p95 target + overhead). That variant was **not** run here.
- **Not included:** the post-freeze gpt-oss-120b run (`openai-api/cbgptoss120/gpt-oss-120b`). Its logs were still being written when this analysis loaded `logs-extra/` (16:08), and they finished at 16:14. Adding it would have meant re-solving or reusing the oracles, which did not fit the time left before the deadline. Its logs were skipped, as listed at the end.

## What we did

The Modal calibration (thesis A6) measured about 75-105 ms per batched call beyond the no-op round trip, on CPU sleep containers; the simulator does not model it, and GPU containers may add a different amount. We added a fixed overhead of 0, 45, 90 ms to every entry of every GPU's batch latency table (all else identical: seeds, traffic, targets, grid, prices, cold starts, trace hashes), re-solved the oracle on each perturbed task with the same branch-and-bound `solve`, and re-graded every logged answer with the grader's own `grade.grade` on the same 5 held-out traces (no fail-fast). Score = pass x min(1, new oracle held-out cost / answer held-out cost). Answers that were invalid, missing or errored score 0, as in the logged run. 0 ms is the control: it reproduced the frozen oracle for all 24 tasks and every logged score and pass exactly.

## Oracles

- **0 ms:** 0 of 24 tasks infeasible (no grid config passes on >= 4 of 5 oracle seeds); 0 of 24 feasible oracles changed config. Re-solve wall time 191 s.
- **45 ms:** 20 of 24 tasks infeasible (no grid config passes on >= 4 of 5 oracle seeds): steady-embed-small-t0.8-a4, steady-rerank-large-t0.8-a0, diurnal-embed-small-t0.8-a0, diurnal-rerank-large-t0.8-a0, burst-embed-small-t0.8-a4, steady-embed-small-t1.0-a1, diurnal-embed-small-t1.0-a1, diurnal-rerank-large-t1.0-a5, burst-embed-small-t1.0-a0, steady-embed-small-t0.6-a1, steady-rerank-large-t0.6-a2, diurnal-embed-small-t0.6-a1, diurnal-rerank-large-t0.6-a11, burst-embed-small-t0.6-a11, steady-embed-small-t0.6-r6-a0, steady-rerank-large-t0.6-r7-a5, diurnal-embed-small-t0.6-r4-a3, diurnal-rerank-large-t0.6-r3-a2, burst-embed-small-t0.6-r0-a10, burst-rerank-large-t0.6-r1-a4; 4 of 4 feasible oracles changed config: burst-rerank-large-t0.8-a1, steady-rerank-large-t1.0-a2, burst-rerank-large-t1.0-a0, burst-rerank-large-t0.6-a1. Re-solve wall time 252 s.
- **90 ms:** 22 of 24 tasks infeasible (no grid config passes on >= 4 of 5 oracle seeds): steady-embed-small-t0.8-a4, steady-rerank-large-t0.8-a0, diurnal-embed-small-t0.8-a0, diurnal-rerank-large-t0.8-a0, burst-embed-small-t0.8-a4, steady-embed-small-t1.0-a1, steady-rerank-large-t1.0-a2, diurnal-embed-small-t1.0-a1, diurnal-rerank-large-t1.0-a5, burst-embed-small-t1.0-a0, burst-rerank-large-t1.0-a0, steady-embed-small-t0.6-a1, steady-rerank-large-t0.6-a2, diurnal-embed-small-t0.6-a1, diurnal-rerank-large-t0.6-a11, burst-embed-small-t0.6-a11, steady-embed-small-t0.6-r6-a0, steady-rerank-large-t0.6-r7-a5, diurnal-embed-small-t0.6-r4-a3, diurnal-rerank-large-t0.6-r3-a2, burst-embed-small-t0.6-r0-a10, burst-rerank-large-t0.6-r1-a4; 2 of 2 feasible oracles changed config: burst-rerank-large-t0.8-a1, burst-rerank-large-t0.6-a1. Re-solve wall time 177 s.

Infeasible tasks are excluded from every score at that overhead (all models alike).

## Scores (pre-registered models and modes)

Mean over tasks of the per-task mean over 3 epochs; 95% bootstrap CI over tasks (2000 resamples, seed 0), as in `analysis/report.py`. "Still pass" = share of the answers that passed at 0 ms (on tasks still feasible) that still pass.

| model | mode | overhead ms | tasks | pass rate [95% CI] | mean score [95% CI] | still pass |
|---|---|---|---|---|---|---|
| claude-opus-5-5 | loadtest | 0 | 24 | 0.931 [0.819, 1.000] | 0.891 [0.784, 0.972] | 100% (67/67) |
| claude-opus-5-5 | loadtest | 45 | 4 | 0.250 [0.000, 0.750] | 0.250 [0.000, 0.750] | 25% (3/12) |
| claude-opus-5-5 | loadtest | 90 | 2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% (0/6) |
| claude-haiku-5-5 | loadtest | 0 | 24 | 0.708 [0.583, 0.819] | 0.627 [0.506, 0.732] | 100% (51/51) |
| claude-haiku-5-5 | loadtest | 45 | 4 | 0.500 [0.167, 0.833] | 0.451 [0.166, 0.736] | 60% (6/10) |
| claude-haiku-5-5 | loadtest | 90 | 2 | 0.500 [0.333, 0.667] | 0.434 [0.227, 0.641] | 50% (3/6) |
| gpt-oss-20b | loadtest | 0 | 24 | 0.542 [0.417, 0.667] | 0.474 [0.366, 0.579] | 100% (39/39) |
| gpt-oss-20b | loadtest | 45 | 4 | 0.250 [0.000, 0.750] | 0.161 [0.000, 0.484] | 38% (3/8) |
| gpt-oss-20b | loadtest | 90 | 2 | 0.167 [0.000, 0.333] | 0.124 [0.000, 0.248] | 25% (1/4) |
| qwen3-30b-a3b | loadtest | 0 | 24 | 0.375 [0.250, 0.500] | 0.318 [0.213, 0.436] | 100% (27/27) |
| qwen3-30b-a3b | loadtest | 45 | 4 | 0.500 [0.167, 0.833] | 0.363 [0.103, 0.623] | 80% (4/5) |
| qwen3-30b-a3b | loadtest | 90 | 2 | 0.333 [0.333, 0.333] | 0.180 [0.152, 0.207] | 50% (2/4) |
| claude-opus-5-5 | oneshot | 0 | 24 | 0.944 [0.861, 1.000] | 0.909 [0.823, 0.976] | 100% (68/68) |
| claude-opus-5-5 | oneshot | 45 | 4 | 0.250 [0.000, 0.750] | 0.250 [0.000, 0.750] | 25% (3/12) |
| claude-opus-5-5 | oneshot | 90 | 2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% (0/6) |
| claude-haiku-5-5 | oneshot | 0 | 24 | 0.500 [0.361, 0.639] | 0.424 [0.299, 0.548] | 100% (36/36) |
| claude-haiku-5-5 | oneshot | 45 | 4 | 0.417 [0.000, 0.833] | 0.355 [0.000, 0.710] | 50% (5/10) |
| claude-haiku-5-5 | oneshot | 90 | 2 | 0.333 [0.000, 0.667] | 0.270 [0.000, 0.540] | 33% (2/6) |
| gpt-oss-20b | oneshot | 0 | 24 | 0.153 [0.083, 0.236] | 0.120 [0.064, 0.183] | 100% (11/11) |
| gpt-oss-20b | oneshot | 45 | 4 | 0.167 [0.000, 0.333] | 0.121 [0.000, 0.242] | 67% (2/3) |
| gpt-oss-20b | oneshot | 90 | 2 | 0.167 [0.000, 0.333] | 0.142 [0.000, 0.283] | 50% (1/2) |
| qwen3-30b-a3b | oneshot | 0 | 24 | 0.056 [0.000, 0.153] | 0.023 [0.000, 0.059] | 100% (4/4) |
| qwen3-30b-a3b | oneshot | 45 | 4 | 0.083 [0.000, 0.250] | 0.032 [0.000, 0.096] | 25% (1/4) |
| qwen3-30b-a3b | oneshot | 90 | 2 | 0.167 [0.000, 0.333] | 0.092 [0.000, 0.185] | 33% (1/3) |

## Does the conclusion survive?

- loadtest, 0 ms: model order by mean score is claude-opus-5-5 > claude-haiku-5-5 > gpt-oss-20b > qwen3-30b-a3b; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B holds.
- loadtest, 45 ms: model order by mean score is claude-haiku-5-5 > qwen3-30b-a3b > claude-opus-5-5 > gpt-oss-20b; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B does NOT hold.
- loadtest, 90 ms: model order by mean score is claude-haiku-5-5 > qwen3-30b-a3b > gpt-oss-20b > claude-opus-5-5; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B does NOT hold.
- oneshot, 0 ms: model order by mean score is claude-opus-5-5 > claude-haiku-5-5 > gpt-oss-20b > qwen3-30b-a3b; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B holds.
- oneshot, 45 ms: model order by mean score is claude-haiku-5-5 > claude-opus-5-5 > gpt-oss-20b > qwen3-30b-a3b; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B does NOT hold.
- oneshot, 90 ms: model order by mean score is claude-haiku-5-5 > gpt-oss-20b > qwen3-30b-a3b > claude-opus-5-5; the pre-registered order Opus > Haiku > gpt-oss-20b > Qwen3-30B does NOT hold.

H5 (Opus - Haiku, paired over tasks, same bootstrap as `report.py`):

| mode | overhead ms | tasks | diff | 95% CI | CI excludes 0 |
|---|---|---|---|---|---|
| loadtest | 0 | 24 | +0.264 | [+0.150, +0.370] | yes |
| loadtest | 45 | 4 | -0.201 | [-0.498, +0.096] | no |
| loadtest | 90 | 2 | -0.434 | [-0.641, -0.227] | yes |
| oneshot | 0 | 24 | +0.485 | [+0.336, +0.634] | yes |
| oneshot | 45 | 4 | -0.105 | [-0.405, +0.089] | no |
| oneshot | 90 | 2 | -0.270 | [-0.540, +0.000] | no |

## Post-freeze addition (not pre-registered, not part of the numbers above)

| model | mode | overhead ms | tasks | pass rate [95% CI] | mean score [95% CI] | still pass |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | loadtest | 0 | 24 | 0.875 [0.764, 0.972] | 0.828 [0.717, 0.928] | 100% (63/63) |
| claude-sonnet-5-5 | loadtest | 45 | 4 | 0.250 [0.000, 0.750] | 0.245 [0.000, 0.736] | 33% (3/9) |
| claude-sonnet-5-5 | loadtest | 90 | 2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% (0/4) |
| claude-sonnet-5-5 | oneshot | 0 | 24 | 0.792 [0.667, 0.889] | 0.734 [0.616, 0.833] | 100% (57/57) |
| claude-sonnet-5-5 | oneshot | 45 | 4 | 0.417 [0.000, 0.833] | 0.414 [0.000, 0.829] | 42% (5/12) |
| claude-sonnet-5-5 | oneshot | 90 | 2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% (0/6) |

## Caveats

- A constant per-batch overhead is one simple model of the calibration gap; real overhead may vary with batch size, GPU and load. The calibration's overhead was measured on CPU sleep containers.
- The oracle is re-solved per overhead, so scores stay relative to the best config under the same simulator; the analysis asks whether the ranking survives a slower world, not what real Modal costs.

- Pre-registered logs: `/Users/leoqian/projects/dridteam/.claude/worktrees/impl/logs/` (later log wins per sample, as in report.py).
- Post-freeze logs: only `anthropic/claude-sonnet-5-5` from `/Users/leoqian/projects/dridteam/.claude/worktrees/impl/logs-extra/`; skipped: 2026-12-05T21-05-20-00-00_capacitybench_6EEwZwe4gustzszThwy36m.eval: model openai-api/cbgptoss120/gpt-oss-120b (filtered out); 2026-12-05T21-05-20-00-00_capacitybench_kaCqCqEATnvpaMJDHGeAak.eval: model openai-api/cbgptoss120/gpt-oss-120b (filtered out).

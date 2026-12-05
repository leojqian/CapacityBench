# Latency-overhead sensitivity

**Post-hoc sensitivity analysis, not pre-registered.** It was designed after the full run and after the Modal calibration, and it does not replace the pre-registered results in thesis A9.

## Headline (hand-written after the run, from the numbers below)

- **Control (0 ms):** re-solving reproduced the frozen oracle on 24 of 24 tasks, and re-grading reproduced every logged score and pass exactly: 720 of 720 answers (576 pre-registered, 144 post-freeze Sonnet 5.5). The machinery is sound.
- **Under a constant per-batch overhead, most targets as written cannot be met:** 20 of 24 tasks have no passing grid config at 45 ms, and 22 of 24 at 90 ms. The cause is that the p95 targets are absolute. The 12 embed-small tasks have p95 targets of 28-50 ms. That is below 45 ms plus the fastest batch latency (12 ms, batch 1 on A100), so no config can meet them. Most rerank-large tasks (targets 91-210 ms, batch latencies 50-350 ms) also fail once queueing is added. Only the loosest tasks survive. At 45 ms these are burst-rerank-large-t0.8-a1 (p95 target 895 ms), burst-rerank-large-t0.6-a1 (594 ms), burst-rerank-large-t1.0-a0 (210 ms) and steady-rerank-large-t1.0-a2 (167 ms). At 90 ms only the first two survive. All of their oracles changed.
- **So this analysis cannot tell whether the model ranking or H5 survives.** At 45 and 90 ms the score comparisons rest on 4 and 2 tasks. On those tasks the pre-registered order does not hold, and the Opus - Haiku difference is negative. With 2-4 tasks, though, the bootstrap CIs mean nothing: resampling 2 tasks gives at most 3 distinct means. We read them as evidence neither way. In particular, the "CI excludes 0" at 90 ms loadtest comes from 2 tasks and is not a finding.
- **What it does show:** the absolute p95 targets are tied to the synthetic latency tables. Under a constant per-batch overhead of 45 ms, 20 of 24 targets as written cannot be met. This is not a statement about real Modal. The 75-105 ms was measured on CPU sleep containers through Modal's function-call path, and the latency tables are synthetic. The benchmark's claims are about the simulated world (thesis A6). The section "Targets shifted by Δ" below tests ranking robustness with targets that move with the overhead.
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

## Targets shifted by Δ

Same as above, except that each overhead is also added to the task's p95 target (idle budget, served fraction, seeds, traffic, grid and prices unchanged). This asks whether the ranking survives a slower world whose targets were set with the overhead in mind. 0 ms is identical to the first section (same tasks, the 24 frozen oracles and 720 logged scores reproduced there) and is not re-solved; "still pass" uses the logged 0 ms passes.

### Headline for this section (hand-written after the run, from the numbers below)

- **Feasibility improves but stays partial.** Shifting the targets leaves 9 of 24 tasks infeasible at 45 ms (15 scored) and 16 of 24 at 90 ms (8 scored). The 9 tasks infeasible at 45 ms are 7 embed-small tasks and 2 diurnal rerank-large tasks. Why the shifted targets still cannot be met was not diagnosed here. A plausible cause is that a container's throughput, b / (latency + overhead), falls while max_containers and the idle budget stay fixed. This is untested. Nearly every feasible oracle changed: 13 of 15 at 45 ms, 8 of 8 at 90 ms.
- **Opus's lead over Haiku is no longer detectable (inconclusive at this power, not a reversal).** Opus - Haiku is -0.009 [-0.174, +0.156] (loadtest) and +0.150 [-0.069, +0.394] (oneshot) at 45 ms, and -0.143 [-0.384, +0.073] (loadtest) and -0.143 [-0.351, +0.018] (oneshot) at 90 ms. No CI excludes 0, and the 45 ms oneshot estimate is still positive.
- **The order Opus > Haiku > gpt-oss-20b > Qwen3-30B holds only in oneshot at 45 ms.** Elsewhere Haiku moves ahead of Opus. gpt-oss-20b > Qwen3-30B holds at every overhead in both modes.
- **The change of task subset alone does not explain it.** The same tasks at 0 ms, using the logged scores (ad hoc, computed from the logs with `report.task_means` / `report._paired`, not by this script), give H5 = +0.474 [+0.303, +0.659] oneshot and +0.307 [+0.198, +0.422] loadtest on the 15 tasks feasible at 45 ms. On the 8 tasks feasible at 90 ms they give +0.414 [+0.215, +0.628] oneshot and +0.166 [+0.076, +0.255] loadtest. Opus also scored 0.85-0.98 on those subsets at 0 ms. Other explanations remain open: the answers were chosen for the original latencies; the feasible tasks are not a random sample (7 of 12 embed-small and 6 of 12 tightness-0.6 tasks drop out at 45 ms, 10 and 10 at 90 ms); and the analysis is post hoc, with no correction for multiple comparisons.
- **Still pass:** Opus keeps 17-35% of its 0 ms passes (oneshot 35% at 45 ms, 17% at 90 ms; loadtest 29% at both). Haiku keeps 40-58%, gpt-oss-20b 20-40%, Qwen3-30B 25-62% (from few answers), and post-freeze Sonnet 28-36%. One interpretation, untested here: Opus picks configs close to the simulator's cheapest passing config, and these are the first to break when every batch is slower.
- **Reading:** the H5 result and the top of the ranking are conditional on the simulator's latency model. With a constant per-batch overhead of 45-90 ms, even with targets loosened by the same amount, Opus's advantage over Haiku is no longer detectable at this sample size. The open-weight models' relative order holds on point estimates only: the CIs overlap heavily, and each open-weight model passes only 1-9 answers per cell (1-4 in oneshot). As above, this is a statement about the simulated world with synthetic tables, not a measurement on real Modal.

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

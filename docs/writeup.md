# CapacityBench: write-up

Landing page: [`README.md`](../README.md). Limitations and disclosures: [`limitations.md`](limitations.md). Reproduction: [`reproduce.md`](reproduce.md). The spec and the source of every number: [`thesis.md`](thesis.md).

## What we measure

Infrastructure benchmarks grade whether a service works. The costly production mistakes are services that work but are sized wrong: too much capacity pays for idle GPUs, and too little misses the latency target when a burst arrives.

CapacityBench gives an agent a batched inference endpoint, a GPU menu with Modal's list prices, a description of its traffic, and three targets: p95 latency, served fraction and idle spend. The agent answers with Modal's own settings: the GPU, `@modal.batched(max_batch_size, wait_ms)`, `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window`.

A deterministic simulator runs the config on 5 traffic traces the agent never saw. It passes if it meets every target on at least 4. The score compares its cost with the *oracle*, the cheapest passing config on the grid:

`score = passed × min(1, oracle held-out cost ÷ agent held-out cost)`

A score of 1.0 means it passed at or below the oracle's cost; 0.5 means it passed at twice the cost. There are two modes: `oneshot` (plan from the spec alone) and `loadtest` (plus 8 load tests on one visible trace). We measure planning against a stated service model, not performance on real Modal.

## Why existing evals miss it

| Existing eval | Grades | Does not grade |
|---|---|---|
| devops-bench | Cluster state after a mid-task break | Latency or cost |
| InfraBench | Fixes for 12 incidents | Cost efficiency |
| CloudOpsBench | Fixes, cleanup and access without disruption | An SLO with a cost optimum |
| ITBench | SRE tasks | Provisioning cost |
| Terminal-Bench 4.1 | Command-line and software-engineering correctness | Non-functional targets |

Simulator-based config search (Vidur, inference-fleet-sim) and grading against a solver's optimum (ConstraintBench, OPT-Engine) both exist. After a brief search, we found no eval that brings them together for agents:

- **An exact optimum,** so the score is dollars left on the table, not just pass or fail.
- **Real serverless settings:** Modal's knobs, batching rule, buffer rule and list prices.
- **A budget of load tests** in `loadtest` mode, graded on traffic the agent never sees.
- **Non-LLM baselines** (naive, random, heuristic), so scores have a scale.
- **Frozen before scoring.** We tagged and hashed the tasks, grader, prompt and model list, and registered our hypotheses, before any scored run.

Details: [thesis A3](thesis.md#a3-what-exists-and-what-is-new).

## Tasks

- **24 tasks:** 3 traffic scenarios (`steady`, `diurnal`, `burst`) × 2 model profiles (`embed-small`, `rerank-large`) × target tightness. Each trace is 300 s of measured traffic after a 60 s warm-up.
- **A published grid of 5,184 configs:** 3 GPUs (T4, L4, A100-40GB) × `max_batch_size` {1, 4, 16, 32} × `wait_ms` {0, 20, 50, 100} × `min_containers` {0, 1, 2, 4} × `buffer_containers` {0, 1, 2} × `max_containers` {4, 8, 16} × `scaledown_window` {10, 60, 180} s. An off-grid answer scores 0.
- **Every task leaves room to separate agents:** the naive config fails or is at most 50% efficient, the over-provisioned one fails or is at most 40% efficient, and an estimated 1–40% of the grid passes. 141 of 199 generated tasks were rejected.
- **Scaling matters:** in 18 of 24 tasks the oracle's fleet peaks at 2–4 containers. There are 15 distinct oracle configs.
- **The prompt states the simulator's rules** for batching, autoscaling and billing ([thesis A5](thesis.md#a5-design)).

**Example:** `burst-rerank-large-t0.6-a1`. Near-zero traffic, then two bursts of about 101 requests per second. Targets: p95 ≤ 593.9 ms, served ≥ 99.5%, idle spend ≤ $0.28 per trace.

| | Oracle | A Qwen3-30B `oneshot` answer |
|---|---|---|
| GPU, batch, wait | L4, 32, 20 ms | L4, 16, 50 ms |
| warm / buffer / cap | 1 / 0 / 4 | 2 / 2 / 16 |
| scale-down window | 10 s | 60 s |
| Result | passes, score 1.0 | passes at about 3.5× the cost, score 0.29 |

## Grader

Code only, with no LLM in scoring.

- **Matches queueing theory.** With one container, the simulated mean latency is 302 ms against M/D/1's 300 ms. With four, the probability of waiting is 0.598 against Erlang C's 0.596, and the p95 queue wait is within 3.1%.
- **Exact oracle.** A branch-and-bound search over the full grid, with a lower bound valid by proof and checked on 1,178 passing configs (0 violations). A test checks that the pruned search returns what exhaustive search returns.
- **Nearest-rank p95,** so "p95 ≤ target" means exactly "at most 5% of requests over target", and stopping a failing simulation early never changes a verdict. NumPy's default interpolation would have broken this at 2,682 of 2,980 trace sizes.
- **No leakage.** The oracle is chosen on 5 oracle seeds and checked on 5 validation seeds. Agent and oracle are graded on the same 5 held-out traces, which neither saw. All 24 oracles pass at least 4 of 5 held-out traces (mean 4.83).
- **Reproducible.** NumPy is pinned. Every trace is sha256-hashed, and the grader refuses a mismatch (all 360 match). Re-running the report on the committed logs reproduces the results CSVs byte for byte, and re-grading all 720 logged answers matched every logged score.
- **Checked once against real Modal.** This was a consistency check: one burst trace, one run, 4 configs on CPU containers that sleep, so GPU speed is not tested. 11 of 12 per-target verdicts matched. The config at the p95 boundary disagreed on p95 (real 1,841 ms, simulated 1,185 ms). Three of the four overall matches are idle-spend fails, so this is weak evidence ([`results/calibration.md`](../results/calibration.md)).

## Results

Mean score, with a 95% bootstrap CI over the 24 tasks (3 runs per task, model and mode), under the stated service model. The four pre-registered models ran at tag `frozen-v1`. Two post-freeze models were added after we saw the first results. They used the same tasks, grader and prompt, and form a separate family for significance tests (`results/extended/`). Open-weight models were served on Modal with vLLM.

| Model | `oneshot` | `loadtest` |
|---|---|---|
| Claude Opus 5.5 | **0.909** [0.823, 0.976] | **0.891** [0.784, 0.972] |
| Claude Sonnet 5.5 (post-freeze) | 0.734 [0.616, 0.833] | 0.828 [0.717, 0.928] |
| Claude Haiku 5.5 | 0.424 [0.299, 0.548] | 0.627 [0.506, 0.732] |
| gpt-oss-20b | 0.120 [0.064, 0.183] | 0.474 [0.366, 0.579] |
| gpt-oss-120b (post-freeze) | 0.047 [0.009, 0.093] | 0.358 [0.228, 0.493] |
| Qwen3-30B-A3B | 0.023 [0.000, 0.059] | 0.318 [0.213, 0.436] |
| Baselines: heuristic · random · naive · over-provision | 0.058 · 0.020 · 0.000 · 0.000 | (no mode) |

![Mean score by model and mode, with 95% bootstrap CIs, next to the non-LLM baselines](../results/fig_score_by_model.png)

- **The benchmark separates models.** The pre-registered pair, Opus − Haiku, differs by +0.485 [0.336, 0.634] in `oneshot` and +0.264 [0.150, 0.370] in `loadtest` (p < 0.001 in both). Opus > Haiku > gpt-oss-20b > Qwen3-30B in both modes. Every other pre-registered pair is separated after Holm correction, except two `loadtest` pairs: Haiku vs gpt-oss-20b, and gpt-oss-20b vs Qwen3-30B (Holm p = 0.062 each). Among the post-freeze comparisons, Opus vs Sonnet in `loadtest` is not separated (Holm p = 0.108).
- **Load tests help the weaker models, not Opus.** Gain from `oneshot` to `loadtest`: Haiku +0.203, gpt-oss-20b +0.354, Qwen3-30B +0.295; Opus −0.018 [−0.152, 0.106].
- **Weaker models overclaim.** In `oneshot`, 85% (gpt-oss-20b) and 94% (Qwen3-30B) of the answers they predicted would pass failed, against 6% for Opus.
- **Agents lose by failing, not by overspending.** Median efficiency of passing answers was above 0.7 in 7 of 8 model × mode cells. For 35–78% of answers scoring below 1.0, no single setting changed to the oracle's value raised the score ([`results/attribution.md`](../results/attribution.md)).
- **gpt-oss-120b (post-freeze) scored below gpt-oss-20b,** separated after Holm in `oneshot` only (Holm p = 0.010; `loadtest` 0.065). 24 of its 72 `oneshot` answers were invalid, mostly off-grid.
- **Opus is near the ceiling:** it passes 68 of 72 `oneshot` samples.

| Pre-registered hypothesis | Verdict |
|---|---|
| H1: agents over-provision (median efficiency of passing answers < 0.7) | Not supported (above 0.7 in 7 of 8 cells) |
| H2: `burst` traffic has the lowest pass rate | Not supported (strictly lowest in 1 of 8 cells) |
| H3: `loadtest` beats `oneshot` for every model, more for stronger models | Not supported (not for Opus; weaker models gained more) |
| H4: agents overclaim (≥ 20% of predicted passes fail) | Supported in 5 of 8 cells |
| H5: Opus vs Haiku, paired CI excludes 0 | Supported in both modes, under the stated service model |
| H6: Opus `oneshot` beats the heuristic baseline | Yes, +0.851 [0.735, 0.949], but a low bar: the heuristic passes 2 of 24 tasks |

**Caveat.** The latency scale is synthetic. In a post-hoc check with every batch 45 or 90 ms slower and the targets raised to match (leaving 15 or 8 tasks), Opus's lead over Haiku is no longer detectable. That is inconclusive, not a reversal. All limitations and disclosures: [`limitations.md`](limitations.md).

Sources: `results/summary.csv`, `results/paired_diffs.csv`, `results/report_output.txt`, `results/extended/` and `results/sensitivity/`. Full tables: [thesis A9](thesis.md#a9-results-limitations-and-how-this-maps-to-the-judging-criteria).

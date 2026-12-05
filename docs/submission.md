# CapacityBench: submission-form answers

Paste-ready answers, one per form field. Every number is from `results/` (pre-registered), `results/extended/` (post-freeze models) or `results/sensitivity/` (post hoc), as in the README and `docs/writeup.md`.

### One-line summary

CapacityBench measures whether AI agents can size a Modal inference deployment for unseen traffic at least cost: under our stated service model, Opus lands near the optimum, while open-weight models mostly fail when planning from the spec alone, overclaim passes, and gpt-oss-20b often submits off-grid configs.

### Track

Systems

### GitHub repository

https://github.com/leojqian/CapacityBench

### Write-up

```markdown
## What we measure

Can an AI agent size a GPU deployment so it meets its targets at the lowest cost?

The agent gets an inference endpoint, a GPU menu with Modal's prices, a description of the traffic, and three targets: p95 latency, served fraction and idle spend. It answers with Modal's real settings: GPU, `@modal.batched(max_batch_size, wait_ms)`, `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window`.

We run that config in a deterministic simulator on 5 traffic traces the agent never saw. It passes if it meets every target on at least 4. Then we compare its cost with the oracle, the cheapest passing config on the grid:

`score = passed × min(1, oracle cost ÷ agent cost)`

1.0 means it passed as cheaply as the oracle. 0.5 means it passed at twice the cost. 0 means it failed.

There are two modes. In `oneshot`, the agent plans from the spec alone. In `loadtest`, it also gets 8 load tests on one trace it can see.

We measure planning against a stated service model, not performance on real Modal.

## Why existing evals miss it

Infra evals (devops-bench, InfraBench, CloudOpsBench, ITBench, Terminal-Bench) check whether a service works. In production, the expensive mistake is a service that works but is sized wrong. Too much capacity pays for idle GPUs. Too little misses latency when traffic spikes.

Config search by simulation (Vidur, inference-fleet-sim) and grading against a solver's optimum (ConstraintBench, OPT-Engine) both exist. After a brief search, we didn't find an eval that puts them together for agents:

- an exact optimum, so the score is in dollars, not just pass or fail;
- Modal's real settings and prices;
- a budget of load tests, graded on traffic the agent never sees;
- non-LLM baselines, so scores have a scale.

We froze and hashed the tasks, grader, prompt and model list, and registered our hypotheses, before the full run. A 6-task pilot came first; all 6 tasks stayed in the set.

## Tasks

24 tasks: 3 traffic patterns (steady, diurnal, burst) × 2 model profiles (a small embedder and a large reranker) × target tightness. Each trace is 300 s of traffic after a 60 s warm-up.

Answers come from a published grid of 5,184 configs. An off-grid answer scores 0.

We kept a task only if it separates agents: the naive config must fail or cost at least 2× the oracle, the over-provisioned config must fail or cost at least 2.5×, and an estimated 1–40% of the grid must pass. We threw out 141 of 199 generated tasks. In 18 of the 24, the oracle scales to 2–4 containers.

Example (`burst-rerank-large-t0.6-a1`): a reranker sits near idle, then gets two bursts of about 100 requests per second. The oracle runs one warm L4 with batch 32 and no buffer. One Qwen3-30B answer kept 2 warm containers plus 2 buffer containers. It passed, at 3.5× the cost, and scored 0.29.

## Grader

All code, no LLM.

- The simulator matches queueing theory: 302 vs 300 ms mean latency for M/D/1, and 0.598 vs 0.596 chance of waiting for Erlang C.
- The oracle is exact on the grid. A test checks the pruned search against exhaustive search.
- p95 is nearest-rank, so we can stop a failing simulation early without changing any verdict.
- The oracle is picked on its own seeds. Agent and oracle are graded on the same 5 held-out traces, which neither saw.
- Every trace is sha256-hashed, and the grader refuses a mismatch. Re-running our report on the committed logs gives the same results files, byte for byte.
- We checked the simulator against real Modal once: one trace, one run, 4 configs on CPU containers that sleep, so GPU speed isn't tested. 11 of 12 per-target verdicts matched; the config at the p95 boundary didn't. Three of the four overall matches are idle-spend fails, so this is a consistency check, not a validation.

## Results

Mean score with a 95% bootstrap CI over the 24 tasks, 3 runs each, under our stated service model. Post-freeze models were added after we saw the first results. They ran on the same tasks, grader and prompt, and are tested separately.

| Model | `oneshot` | `loadtest` |
|---|---|---|
| Claude Opus 5.5 | **0.909** [0.823, 0.976] | **0.891** [0.784, 0.972] |
| Claude Sonnet 5.5 (post-freeze) | 0.734 [0.616, 0.833] | 0.828 [0.717, 0.928] |
| Claude Haiku 5.5 | 0.424 [0.299, 0.548] | 0.627 [0.506, 0.732] |
| gpt-oss-20b | 0.120 [0.064, 0.183] | 0.474 [0.366, 0.579] |
| gpt-oss-120b (post-freeze) | 0.047 [0.009, 0.093] | 0.358 [0.228, 0.493] |
| Qwen3-30B-A3B | 0.023 [0.000, 0.059] | 0.318 [0.213, 0.436] |
| Heuristic baseline | 0.058 | (no mode) |

![Mean score by model and mode, with 95% bootstrap CIs](https://raw.githubusercontent.com/leojqian/CapacityBench/main/results/fig_score_by_model.png)

- **Opus beats Haiku,** our pre-registered comparison: +0.485 [0.336, 0.634] in `oneshot`, +0.264 [0.150, 0.370] in `loadtest`. The other pre-registered pairs also separate after Holm correction, except two `loadtest` pairs (Holm p 0.062). Post-freeze, Opus vs Sonnet in `loadtest` doesn't (Holm p 0.108).
- **Load tests help weaker models, not Opus:** +0.20 to +0.35 for Haiku, gpt-oss-20b and Qwen3-30B; −0.018 for Opus.
- **Open-weight models overclaim.** In `oneshot`, 85% (gpt-oss-20b) and 94% (Qwen3-30B) of the answers they said would pass failed. Opus: 6%.
- **We predicted agents would overspend. Mostly they don't.** Median efficiency of passing answers was above 0.7 in 7 of 8 model × mode cells. They lose by failing, often with several settings wrong at once.
- **gpt-oss-120b (post-freeze) scored below gpt-oss-20b,** significant after Holm in `oneshot` only. A third of its `oneshot` answers were invalid, mostly off-grid.
- **Opus is near the ceiling:** 68 of 72 `oneshot` runs pass.

Hypotheses: H1 (agents overspend) not supported. H2 (burst is hardest) not supported. H3 (load tests help every model, stronger ones more) not supported. H4 (agents overclaim) supported in 5 of 8 cells. H5 (Opus beats Haiku) supported in both modes. H6 (Opus beats the heuristic) yes, but the heuristic passes only 2 of 24 tasks.

**Caveat.** Our latency scale is synthetic. When we made every batch 45 or 90 ms slower and raised the targets to match, Opus's lead over Haiku was no longer detectable on the 15 or 8 tasks left. That's inconclusive, not a reversal.

More: [limitations and disclosures](https://github.com/leojqian/CapacityBench/blob/main/docs/limitations.md), [step-by-step reproduction](https://github.com/leojqian/CapacityBench/blob/main/docs/reproduce.md), [the spec and every number's source](https://github.com/leojqian/CapacityBench/blob/main/docs/thesis.md), [the repo](https://github.com/leojqian/CapacityBench).
```

### Models evaluated

claude-opus-5-5, claude-haiku-5-5, gpt-oss-20b, qwen3-30b-a3b, claude-sonnet-5-5, gpt-oss-120b

### Number of tasks

24

### Grader type

Code or unit tests. Scoring is a deterministic simulator plus an exact oracle; there is no LLM in grading, and the simulator and oracle are checked by unit tests against queueing theory and exhaustive search.

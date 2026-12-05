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

Can an AI agent configure a serverless inference endpoint that meets its targets on traffic it has never seen, at the lowest cost? The agent sets Modal's real knobs: GPU, `@modal.batched(max_batch_size, wait_ms)`, `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window`. It gets the GPU menu and prices, a description of the traffic, and three targets: p95 latency, served fraction and idle spend. A deterministic simulator runs the config on 5 traces the agent never saw; it passes if it meets every target on at least 4. Score = passed × min(1, oracle cost ÷ agent cost), where the oracle is the cheapest passing config on a published grid. Two modes: `oneshot` (plan from the spec alone) and `loadtest` (plus 8 load tests on one visible trace). We measure planning against a stated service model, not performance on real Modal.

## Why existing evals miss it

Infrastructure evals (devops-bench, InfraBench, CloudOpsBench, ITBench, Terminal-Bench) grade whether a service works. The costly production mistakes are services that work but are provisioned wrongly: too much capacity pays for idle GPUs, and too little misses the latency target. Simulator-based config search (Vidur) and solver-graded answers exist. After a brief search, we did not find an eval of agents on real serverless settings, scored by cost against an exact optimum, with a budget of load tests.

## Tasks

There are 24 tasks: 3 traffic patterns (steady, diurnal, burst) × 2 model profiles × target tightness. Answers must come from a grid of 5,184 configs; an off-grid answer scores 0. We kept a task only if naive and over-provisioned configs fail or are inefficient, and an estimated 1–40% of the grid passes. In 18 of 24 tasks the oracle scales to 2–4 containers. We froze and hashed the tasks, grader, prompt and model list, and registered our hypotheses, before any scored run. After a pilot, a rule set in advance swapped the 6 loosest tasks for tighter spares, chosen by difficulty for the non-LLM baselines, not by model scores. Two models are post-freeze: added after we froze the tasks, grader and model list and saw the first results; same tasks, grader and prompt; reported separately and not part of the pre-registered tests.

## Grader

Code only, no LLM. The simulator matches textbook queueing results: M/D/1 mean latency (302 vs 300 ms) and the Erlang C probability of waiting (0.598 vs 0.596). A test checks that the oracle's pruned search returns the same answer as exhaustive search. Nearest-rank p95 lets the oracle search stop failing simulations early without changing any verdict. Every trace is sha256-hashed; the grader refuses a mismatch. Re-running the report on the committed logs reproduces the three results CSVs (summary, paired differences, invalid causes) byte for byte, for the main and the post-freeze set. We checked the queueing, scaling and billing logic against real Modal in a consistency check: one trace, one run, four configs on CPU sleep containers, so GPU speed is not tested. 11 of 12 per-target verdicts matched, and the config at the p95 boundary disagreed on p95. Three of the four overall matches are idle-spend fails, and the oracle's real p95 margin was 6%.

## Results

Mean score with a 95% bootstrap CI over the 24 tasks (3 runs of each task per model and mode), under the stated service model.

| Model | oneshot | loadtest |
|---|---|---|
| Claude Opus 5.5 | 0.909 [0.823, 0.976] | 0.891 [0.784, 0.972] |
| Claude Sonnet 5.5 (post-freeze) | 0.734 [0.616, 0.833] | 0.828 [0.717, 0.928] |
| Claude Haiku 5.5 | 0.424 [0.299, 0.548] | 0.627 [0.506, 0.732] |
| gpt-oss-20b | 0.120 [0.064, 0.183] | 0.474 [0.366, 0.579] |
| gpt-oss-120b (post-freeze) | 0.047 [0.009, 0.093] | 0.358 [0.228, 0.493] |
| Qwen3-30B-A3B | 0.023 [0.000, 0.059] | 0.318 [0.213, 0.436] |
| Heuristic baseline | 0.058 | — |

- Under the stated service model, the pre-registered pair separates: Opus − Haiku +0.485 [0.336, 0.634] in `oneshot` and +0.264 [0.150, 0.370] in `loadtest`. The other pre-registered pairs are separated after Holm correction for multiple comparisons, except two `loadtest` pairs (Holm p 0.062). The post-freeze models are a separate p-value family; there, Opus vs Sonnet in `loadtest` is not separated after Holm (0.108).
- Load tests lift Haiku, gpt-oss-20b and Qwen3-30B (+0.20 to +0.35) and post-freeze gpt-oss-120b (+0.31), but not Opus (−0.018). Post-freeze Sonnet 5.5 gains +0.09, not separated from zero.
- Open-weight models overclaim. In `oneshot`, 85% (gpt-oss-20b) and 94% (Qwen3-30B) of the answers they predicted would pass failed, against 6% for Opus.
- Our pre-registered prediction that agents over-provision was not supported: they lose by failing, often with several settings wrong at once.
- Limits: Opus is near saturation (68 of 72 `oneshot` samples pass). The heuristic passes 2 of 24 tasks, so it is a low bar. The latency scale is synthetic. In a post-hoc sensitivity run, every batch was 45 or 90 ms slower and the targets were raised to match, leaving 15 or 8 tasks. On those, Opus's lead over Haiku is no longer detectable. That is inconclusive, not a reversal. Simulated p95 was 10–36% optimistic in the Modal check.
```

### Models evaluated

claude-opus-5-5, claude-haiku-5-5, gpt-oss-20b, qwen3-30b-a3b, claude-sonnet-5-5, gpt-oss-120b

### Number of tasks

24

### Grader type

Code or unit tests. Scoring is a deterministic simulator plus an exact oracle; there is no LLM in grading, and the simulator and oracle are checked by unit tests against queueing theory and exhaustive search.

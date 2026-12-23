# Round 1: is CapacityBench publishable? (2026-12-22)

**Question.** Is CapacityBench, as built at the hackathon (24 tasks, 6 models, two modes, results frozen at `frozen-v1`), viable as a paper at a top venue or a workshop if expanded? Is it novel and significant enough?

**Verdict.** Workshop-ready after a few weeks of CPU-only work. A competitive main-track paper (NeurIPS 2027 Evaluations & Datasets) only with real-hardware grounding. Full argument: [`report.md`](report.md).

## Method

Literature search over arXiv (API and full text), the web, conference proceedings and call-for-papers pages, through 2026-12-22. Six research passes; each wrote one file in [`notes/`](notes/):

| Pass | File | Scope |
|---|---|---|
| 1a | [`infra_agent_benchmarks.md`](notes/infra_agent_benchmarks.md) | Agent benchmarks for cloud, DevOps, SRE, AIOps and IaC; LLM agents in resource management |
| 1b | [`optimization_and_tuning.md`](notes/optimization_and_tuning.md) | LLMs graded against solver optima; LLMs as systems-config tuners; LLM vs BO at a matched budget |
| 1c | [`serving_systems_realism.md`](notes/serving_systems_realism.md) | Serving simulators and their sim-vs-real error; serverless autoscaling lineage; public traces |
| 1d | [`experimental_design_and_rigor.md`](notes/experimental_design_and_rigor.md) | Budgeted experimentation, agent overconfidence, benchmark-rigor checklists, pre-registration |
| 1e | [`venues_and_bars.md`](notes/venues_and_bars.md) | 2027 venues, deadlines, acceptance rates, E&D track requirements |
| 2 | [`closest_competitors_closeread.md`](notes/closest_competitors_closeread.md) | Full-text reads of the four closest preprints (ServerBench, NoeVera, A2Optimizer, arXiv 2610.16067) |

Pass 2 was added after pass 1 because two of the four closest preprints had only been read at abstract level.

## How the picture changed during the round

1. **Starting claim (thesis A3, 2026-12-05):** "first agent eval of capacity planning in Modal's settings", based on a brief search.
2. **After pass 1:** four preprints from 4 Nov to 5 Dec 2026 (ServerBench, NoeVera, A2Optimizer, KAIROS) and the BatchBench position paper had appeared since the hackathon search. The broad framing "agents + serving + cost under SLOs + held-out seeds" is taken (ServerBench). "Agent + simulator config search vs an exhaustive optimum and BO" is taken (NoeVera).
3. **After pass 2 (full-text reads):** none of the four pre-empts the specific combination. The claim that survives: the first benchmark grading LLM agents on **serverless provisioning and autoscaling configuration** against an **exact, chance-constrained, cost-minimising reference** on **held-out traffic**, with a no-tools condition and a budgeted load-test condition.
4. **Internal liabilities found by reading our own results against the field:** simulator p95 is 10–36% optimistic (field bar under 10%); H5 is not detectable at +45 ms; knob concentration in the frozen oracles (`max_containers` 4 in 23 of 24) makes a constant guess a live baseline; no budget-matched search baseline.

## Findings that drive the v2 plans

| Finding | Evidence | Plan task |
|---|---|---|
| Budget-matched random/TPE/local-search baselines are expected | NoeVera Table 1a; Rodrigues et al. 2606.21641; InferenceBench | Workshop plan, Tasks 1–2 |
| "A queueing calculator does this" is the first systems objection | inference-fleet-sim; Vidur-Search | Workshop plan, Task 2 |
| A constant guess may score well | thesis A8 knob-concentration table | Workshop plan, Tasks 2–3 |
| 24 tasks is small; task-count stability must be shown | ConstraintBench (200), NoeVera (72); arXiv 2607.12338 | Workshop plan, Tasks 3, 5 |
| Load-test gains are ceiling-confounded | Opus 0.909 `oneshot` | Workshop plan, Task 5 |
| Ranking fragility should be the pre-registered headline | sensitivity run; arXiv 2610.16067 framing | Workshop plan, Tasks 4, 6 |
| The gap is publicly recognised and may close soon | BatchBench 2605.12272 | Workshop plan, Task 8 (arXiv) |
| Real latency profiles, real-Modal validation at scale, real traces | Vidur < 9%, AlpaServe < 2% verdict error | Main-track plan, Tasks 1–4 |
| Code-execution ablation | Baek 2608.27296; OPT-Engine; GraphArena | Main-track plan, Task 6 |
| Probabilistic self-assessment | Barkan et al. 2512.24661; MarketBench | Main-track plan, Task 7 |

## Open questions this round did not settle

- OpenReview submissions under review (ICLR 2027, MLSys 2027) were not searched; a competing submission could exist.
- Most 2026 preprints have no confirmed venue; several older venue attributions came from memory and need checking before they are cited.
- No reviewer text for rejected small or simulator-only benchmarks was retrieved.
- The thesis is inconsistent on one count: A8 says 22 of 24 oracles use `scaledown_window_s` 10, A9 says 23. Fix before any write-up.

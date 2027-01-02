# Round 7: traffic realism validation (2026-12-23)

**Question.** How do we make sure CapacityBench's problem and task set is realistic and reflects real traffic patterns, and what does the literature say is the best way to check?

**Verdict.** The traffic is realistic only below about 10 req/s. Bursts pair high rates with gaps that never occur in real traffic. Steady traffic is too smooth. Diurnal is a compressed day. On the service side the latency tables are about 5.5x too slow, and the 75-105 ms per-call overhead measured on Modal is not modelled. Full argument, five options and a pre-registrable validation plan: [`report.md`](report.md).

## Method

Three literature strands and one empirical comparison, on 2026-12-23. One note per strand in [`notes/`](notes/):

- [`validation_methods.md`](notes/validation_methods.md): how workload and arrival generators are validated.
- [`trace_derived_construction.md`](notes/trace_derived_construction.md): building tasks from public traces, and the licensing and secrecy of derived traces.
- [`service_parameters.md`](notes/service_parameters.md): whether prices, latency, cold start and scale-down match Modal and comparable services.
- [`empirical_comparison.md`](notes/empirical_comparison.md): per-window statistics of every dev-seed task against 5,286 real 600-s windows (Azure Functions 2021, Azure LLM 2023 and 2024, BurstGPT, Mooncake), with the exact commands. The scripts are in [`scripts/`](scripts/).
  - Its generator-worktree HEAD `78219d8` is the pre-publication id of commit `37c4d05` (history rewritten 2026-12-28 to drop local paths). The notes file keeps the old id because its sha256 is pinned (`tests/test_realism.py`).

## Key findings

- **Burst tasks are the main defect.** None of 293 real windows at 10 req/s or more has a gap of 12 s or longer. Every synthetic burst window has 3-14 of them, at 5-472 req/s.
- **Steady is too smooth and diurnal is compressed.** At the same rates steady traffic has inter-arrival CV 1.0 against 1.68 in real windows. Diurnal squeezes a day's swing into one trace (IDC at 60 s of about 500-3,600, against 10).
- **No real data above 87 req/s.** 20 of 53 dev6 windows run above 100 req/s. The fastest real window is 87 req/s, and no public trace covers an embedding or reranker endpoint.
- **Prices match, latency and overhead do not.** GPU prices match Modal's list. The latency tables are about 5.5x slower than the measured bge-small curve, and 75-105 ms of per-call overhead is missing.
- **Realism and diversity pull against each other.** With realistic latencies a small embedder fits one container on the cheapest GPU, which gives the template rule more tasks. The report's order: fix the generator, re-base profiles on measured curves, shift toward compute-bound profiles, then add a labelled trace-derived stratum.
- **The literature gives methods, not thresholds.** Validation is by envelopes, calibrated distances and decision equivalence. The report proposes five layers, with thresholds that must be frozen before any result is seen.

## What it changed

Pending the owner's decision on the generator and the profiles. Nothing in the generator, the profiles, the preregistration or the redesign spec has been changed by this round.

## Open questions

- Which of the report's five options to adopt, and in what order, given that fixing realism may raise the template rule's score.
- Whether to re-base the service profiles on measured curves with the per-call overhead term, which changes `sim.py` and so is a v3 change.
- dev6 was a 53-task partial snapshot; the full draw has not been compared.
- Real data does not exist above 87 req/s, for embedders or rerankers, or from more than one provider in the 10-100 req/s class.
- The proposed thresholds in the validation plan are unfrozen proposals.

## How it relates to rounds 5 and 6

- **Round 5** ([trace length and keep-alive](../2026-12-23-trace-length-keepalive/README.md)) left a fit-check against public traces as an open test. This round runs it and answers it: the generator fails the check above about 10 req/s. It also qualifies round 5's 1200 rps cap: nothing real exists above 87 req/s, so tasks above it are extrapolated and must be labelled, not presented as realistic.
- **Round 6** ([normalised scoring](../2026-12-23-normalised-scoring/README.md)) is not contradicted. Its shortcut gate and Family 2 sit on whatever task set the generator produces, so any realism fix must be re-measured against the family-maximum gate.

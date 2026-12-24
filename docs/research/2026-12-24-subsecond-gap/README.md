# Round 8: sub-second traffic and gap variance (2026-12-24)

**Question.** Round 7 found steady traffic too smooth at 10-100 req/s. What process should replace it, how should the per-batch network gap be modelled so grading stays deterministic and the oracle's lower bound stays valid, and how do we validate both before anything is frozen?

**Verdict.** Add two optional, off-by-default layers. (1) A sub-second steady mode: Poisson input on a slow lognormal-OU rate multiplier applied by time change, optionally released at Gamma-jittered ticks (mean 20 ms), with the tick as the graded default only if it survives artifact tests. (2) A persistent per-container gap drawn once per container from a log-Student-t, keyed by trace seed and container ordinal, with the oracle's lower bound using the support floor. Validate by conditional mechanism checks, pooled PIT and a decision-equivalence check against a real-window bootstrap. Every rule is pre-registered in [Amendment B1](../../v2/preregistration.md) before any fit or Modal run. Full argument: [`report.md`](report.md).

## Method

One report and four notes, written 2026-12-24. Notes are the raw evidence and are not edited after the round closes:

- [`notes/subsecond_arrival_models.md`](notes/subsecond_arrival_models.md): 80 random 600-s windows at 10-100 req/s from the Azure LLM 2024 code and conversation streams at microsecond resolution; twelve candidate generators simulated against them. The analysis scripts are in [`notes/scripts/`](notes/scripts/); `real.py` and `tick.py` take `--trace-dir` (a directory holding `az24_code.csv` and `az24_conv.csv`), and `sim2.py` must be run from that folder because it reads `sim.py`.
- [`notes/per_instance_variability.md`](notes/per_instance_variability.md): the per-container gap measured on Modal and what the literature says about instance-to-instance variability.
- [`notes/stochastic_sim_grading.md`](notes/stochastic_sim_grading.md): common random numbers, keyed draws, the lower bound under a random service layer, and oracle stability.
- [`notes/review_literature_check.md`](notes/review_literature_check.md): three adversarial reviewers checked each recommendation against the literature (input modelling, simulation validation, simulation optimisation).

## Key findings

- **Real steady traffic is not a burstier Poisson.** It clumps inside about 1 ms (35% of gaps under 1 ms), shows a refractory deficit from about 6 to 80 ms, then slow modulation above 1 s. IDC falls from 2.4 at 10 ms to 1.46 at 1 s and then climbs to 10 at 60 s. Lag-1 of gaps is -0.12.
- **Real CV rises with rate** (Spearman 0.97): 1.15 at 10-25 req/s, 1.49 at 25-50, 1.83 at 50-100. The headline 1.68 therefore overstates burstiness at the 10-40 req/s where the rerank profiles run.
- **A Gamma renewal at shape 0.36 hits the headline numbers but fails the 1-s IDC** (2.9-3.1 against a real p95 of 1.99), so it is kept as a stress arm only.
- **The gap is a property of the container's region, not the driver's.** In us-west it spreads about 1.4x across containers, persists within a container (within-container SD 2-6 ms against about 9 ms between), and does not depend on GPU type. A fixed cost hurts fast GPUs most.
- **Keyed draws keep grading paired.** A per-trace table of 4096 values, container k using entry k, makes every draw a function of the trace seed and an entity key and never of event order. The lower bound stays admissible with the support floor, not the median.

## What it changed

- The research is recorded here; round 7's CV target of 1.68 is qualified (real CV rises with rate).
- [Redesign spec](../../v2/redesign-spec.md) R6 is amended with the owner's approval (2026-12-24): additive, off-by-default changes to `schema.py`, `traffic.py`, `sim.py`, `grade.py`, `oracle.py`, `search.py` and one block in `prompts_v2.py`.
- [Preregistration](../../v2/preregistration.md) section 3.2 (Amendment B1) fixes the modes, the fit, the default-mode rule, the gap and handler models, the bound, the sensitivity arms, the validation rules and the report-only diagnostics, and a Deviations row records it.
- The [implementation plan](../../superpowers/plans/2026-12-24-capacitybench-v2-subsecond-gap.md).

## Literature check

The review ([`notes/review_literature_check.md`](notes/review_literature_check.md)) kept the structure of every recommendation and overrode six details, listed in the box at the top of the report: the BMAP framing of the tick, the conditional tick default (it may be a pipeline artifact and equals the grid's `wait_ms` of 20 ms), the gap distribution (log-Student-t, location 134.0 ms, no 159 cap, about 1.1% truncation under the old bounds), the handler and straggler sensitivity arms, the validation statistics (conditional equivalence tests and pooled PIT in place of a point check), and the reliability audit (at least 100 stability seeds and 10 re-solves in place of 3). Several sources were checked only at abstract or snippet level; the review lists them.

## Open questions

- Does the 20 ms tick survive the artifact tests, and does Modal's input plane clump requests under a Poisson client? Until both are answered, tick is not the graded default.
  - Outcome: condition 1 failed (`tick_stable` false; `shared_phase` false), so Poisson+OU is the graded default; tick is a sensitivity arm.
- The gap evidence is nine containers from one provider and one region (us-west). At n = 9 about 20% of newly measured gaps are expected outside [111, 159] ms.
- Does `wait_ms` shift the gap (a CPU probe on one container alternating `wait_ms` 10 and 100 would settle it), and do payloads larger than 40 KB raise the median?
- Handler speed varies per host (0.90-1.11 of the median table on T4) and is a sensitivity arm, not part of the graded model.
- Real data does not exist above 87 req/s, for rerankers or embedders, or from a second provider. LLM traffic is a proxy.
- Model rankings (H5) may reorder under the new layers, as they did under the +45/90 ms latency check.

## How it relates to round 7

[Round 7](../2026-12-23-traffic-realism-validation/README.md) found that steady traffic is too smooth (CV 1.0 against 1.68) and set a CV target of 1.68. This round qualifies that target: real CV rises with rate, so the target is right at 50-100 req/s and too high at 10-40. It also adds the sub-second structure round 7 did not measure.

# Round 4: methodology re-audit of v2 before the tag (2026-12-23)

**Question.** After Amendment A and the hardening PR, how robust is CapacityBench v2, and what must change before `frozen-v2` is tagged? This re-checks the [round 2 audit](../2026-12-22-methodology-audit/report.md).

**Verdict.** Robust enough for a strong workshop paper, not yet "zero holes", and not enough for an ICML or NeurIPS main-track acceptance without the v3 realism work. Eleven fixes must land before the tag; ten more can run beside the scored run. Full argument: [`report.md`](report.md).

## Method

Four research passes on 2026-12-23, one note each in [`notes/`](notes/): [`peer_benchmarks_bar.md`](notes/peer_benchmarks_bar.md) (the bar set by peer benchmarks and venues), [`statistics_practice_2026.md`](notes/statistics_practice_2026.md) (the methods literature against the registered analysis), [`process_integrity.md`](notes/process_integrity.md) (the process and pre-registration record) and [`repo_status_vs_earlier_audit.md`](notes/repo_status_vs_earlier_audit.md) (a document-and-code review of the repository and the open-weight PR against the earlier audit).

## Key findings

- **The statistics and baselines are now a strength.** Slot-clustered inference, named V3/V4 arms, planner v2, `plan_probe`, GP-BO and a power table closed most of what the earlier audit ranked as blocking. Only 16.0% of 445 LLM benchmarks run any statistical test.
- **New defects sit in the model protocol.** `models_v2.txt` states rationales that are false against vendor documentation, for example effort `high` for Opus and Haiku where v1 ran at `medium`, and Qwen flags that do not match the model card.
- **The process record states falsehoods.** The pre-registration describes a world before the pilot, and the open-weight pilot and some serving fixes are unrecorded.
- **Four secondary statistical choices fall below the methods literature.** The percentile bootstrap should give way to an exact sign-flip test, and the estimand and floor/ceiling rule need registering.
- **Run forks are possible and invisible.** Nothing stops a second success log per (model, mode).
- **ICML 2027 depends on a code-enabled condition and some sim-vs-real evidence by 22 January.** Realism work is deferred to v3.

## What it changed

- The analysis rules added before the tag are recorded in the Deviations table of [`docs/v2/preregistration.md`](../../v2/preregistration.md) (the 2026-12-23 row that cites this re-audit): one success log per (model, mode), an infrastructure-error cap, the exact slot-cluster sign-flip test, the registered estimand and commands.
- Generation settings and serving: [`models_v2.txt`](../../../models_v2.txt) is the file the model-protocol fixes target.

## Contradictions with earlier rounds

- Updates [round 2](../2026-12-22-methodology-audit/report.md): most of its blocking items are closed, and the risk moved from statistics and baselines to the model protocol and the narrative record. Its count of "fourteen holes" becomes "eleven before the tag".
- Written alongside [round 3](../2026-12-23-redteam/README.md) on the same commit, from a different angle: it does not cover the template collapse (B1) or V2's mechanical interaction (B2).

## Open questions

- The two owner decisions it left open (cross-provider models; 48 cells) change frozen files.
- Its realism recommendations (real-Modal validation, real arrival traces, a code-enabled condition) are v3 work and are not started.
- Three claims were not verified against primary sources; see the report's conclusion.

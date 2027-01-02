# Round 12: rebuilding the graded profile tables (2026-12-28)

**Question.** B1.8a passed its mechanism check in all 10 GPU × load conditions, each host given its own in-run table. But the graded rerank-std tables put 6 of 10 conditions outside ±10% end to end. The A10 ran slow; T4, L4 and L40S ran fast, mostly at load 0.8. What does the literature recommend for:
1. pooling the per-host in-run calibrations into one graded table per GPU;
2. load-dependent service time;
3. rebuilding the tables from the runs that exposed the failure without circularity;
4. how published serving simulators build and validate their profile tables?

**Verdict.** Rebuild each table from the in-run batch timings of the 31 validation containers, and replace the O3 blocking gap with the in-run gap. Add no load term. Full argument: [`report.md`](report.md).

- **Cause.** Three offsets between how the tables and the validation runs were measured: an O3 gap 2–22 ms too short, a sweep handler 2–11% too slow (the A10 sweep ran in eu-west), and interpolation misses at b = 6, 12, 16. Host spread in-run is only 1–3% (log SD), so a fleet-median table costs under 1% of p95.
- **Load.** Same-batch handler time rises 1.2–1.3% from load 0.5 to 0.8 on T4 and A10 only, confounded with time (load 0.8 always ran second). A sensitivity arm, not a model term.
- **Circularity.** A table rebuilt from the 31 containers is calibration on them (Ferson et al.; Sargent; ICH E9). Freeze the algorithm by hash in a dated addendum before computing any result for the new tables. Keep the failed end-to-end row as the primary record. Report leave-one-container-out and cross-load error as internal evidence, and confirm only on fresh containers on a later day, with counterbalanced load order.
- **Precedents.** Vidur, Splitwise, INFaaS, Nexus and Clockwork each ship one table per GPU, the median of a few repetitions, and none validates on hosts it did not profile.

## Method

One report and four notes, written 2026-12-28. The decomposition in the report is the report writer's own computation from the stored file. It reproduces the registered mechanism ratios to within 0.001; the registered pipeline must recompute it before an addendum cites it.

- [`notes/pooling_host_calibrations.md`](notes/pooling_host_calibrations.md): random effects at small k (Hartung–Knapp, IntHout, Partlett & Riley, Gelman 2006), Kalibera & Jones, Jensen bias in queues (Whitt, Ankenman & Nelson).
- [`notes/load_dependent_service.md`](notes/load_dependent_service.md): NVIDIA throttling and measurement guidance, Vidur's CPU overhead, Clockwork's variance under concurrency, load-dependent service centres (Lazowska et al.).
- [`notes/recalibration_without_circularity.md`](notes/recalibration_without_circularity.md): Ferson et al., Sargent, Kleijnen et al., Balci, Steyerberg & Harrell, Roberts et al., Bates et al., Varoquaux, ICH E9, Gelman & Loken, Willroth & Atherton.
- [`notes/serving_simulator_precedents.md`](notes/serving_simulator_precedents.md): Vidur, Nexus, Splitwise, INFaaS, Frontier, DistServe, AlpaServe, Clockwork.

## Open questions

- **Gap and re-arm.** The round predates the re-arm probe of the same day (`data/measured/rearm_probe.json`). Modal re-arms `wait_ms` for a batch that queued while the container was busy, as the grader does. So the in-run gap measured on busy pairs with a partial next batch holds part of that wait, and a table fitted for the grader takes the gap net of it. The measured extra at wait 100 is 68–78 ms, not the full 100 ms the grader adds. Both points go to the rebuild design (preregistration Deviations, 2026-12-28).
- Region transport: every validation container ran in us-west, so any claim the rebuilt tables earn is scoped to us-west unless the fresh run samples a second region.
- No source gives a container count for re-validation; `analysis/validation_power.py` sizes it from the observed SDs.

**Relation to earlier rounds.** This round supersedes the source of the graded tables fixed by the profile measurement design (the sweep handler plus the O3 gap) for rerank-std. It keeps round 9's TOST at ±10% and round 11's attribution.

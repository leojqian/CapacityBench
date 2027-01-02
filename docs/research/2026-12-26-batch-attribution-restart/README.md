# Round 11: batch attribution and the B1.8a restart (2026-12-26)

**Question.** The first 13 B1.8a containers (2026-12-26) were mostly excluded. A FIFO rule meant to exclude about 1% of phases wrongly excluded 3 of the 6 T4 and L4 containers. Rare duplicate executions (1-4 per 5,000-15,000 requests, above about 10 req/s) excluded every A10, L40S and A100 container. What does the literature recommend for:
1. attributing requests to batches and aligning the client and container clocks without assuming FIFO service;
2. treating departures from the simulator's queue model (reordering, duplicates) instead of excluding runs;
3. declaring the 13 containers a pilot, amending the preregistration and restarting the planned count?

**Verdict.** Measure attribution, don't infer it. Keep every run, declare the 13 containers an external pilot and restart. Full argument: [`report.md`](report.md).

- **Attribution and clocks.**
  - Tracing systems (Dapper, Canopy) propagate IDs rather than infer the link from timing.
  - Each request's send and receive times bracket the container's clock offset (E − c_r ≤ θ ≤ S − c_s), with no FIFO or symmetric-delay assumption. This only holds with the actual send time, not the scheduled one.
  - Fit the clock skew as a line (Moon, Skelly & Towsley; Paxson).
  - Record lateness against the schedule as a diagnostic. No published lateness threshold exists.
- **Departures.**
  - V&V, ICH E9 and benchmarking norms allow exclusion only for outcome-independent causes fixed in advance.
  - A FIFO-violation rule conditions on the model under test. Here it is anti-conservative: the excluded runs would have shown larger gaps between simulation and measurement.
  - Keep reordering in the measured latency. Remove duplicates by an exact ID rule, report them, and re-run the check with them retained as a sensitivity analysis.
  - Modal documents re-execution only after a container fails; the mechanism of the observed duplicates is unconfirmed.
- **Pilot and restart.**
  - Exclude the pilot from every confirmatory look.
  - Keep α = 0.0294 (Potvin Method B), the ±10% margin and the planned counts, which were fixed before any data.
  - Use new seeds from a registered rule.
  - Write a dated addendum before any new data. It states what was seen, each old and new rule, and why the change rests on measurement validity rather than the ratios.

## Method

One report and three notes, written 2026-12-26. The notes are the raw evidence and are not edited after the round closes:

- [`notes/attribution_and_clocks.md`](notes/attribution_and_clocks.md): Cristian, NTP (RFC 5905), Paxson 1998, Moon-Skelly-Towsley, Zhang et al. 2002; Dapper, Canopy, Magpie; coordinated omission (wrk2), Treadmill, Lancet, Tales of the Tail.
- [`notes/exclusion_bias_and_duplicates.md`](notes/exclusion_bias_and_duplicates.md): Sargent 2015; ICH E9 and E9(R1); Georges et al. 2007, Kalibera & Jones, Hoefler & Belli, Leitner & Cito; Modal, AWS Lambda and SeBS on retries and duplicates.
- [`notes/pilot_restart_and_amendments.md`](notes/pilot_restart_and_amendments.md): Nosek et al. 2018, Claesen et al. 2021, Willroth & Atherton 2024; Thabane 2010, Charlesworth 2013, the FDA 2019 adaptive-design guidance, the EMA bioequivalence guideline; seeds.

## Open questions

- Method B's type I error control was shown by simulation for a 2×2 crossover, not for this estimator at k = 3-4. This is a disclosed limitation, unchanged.
- Several sources were read only as abstracts or summaries (Cristian 1989, Zhang 2002, Charlesworth 2013, the OSF update policy). The notes mark each one.
- The seed guidance rests on weak evidence; new seeds are the conservative choice.

**Relation to earlier rounds.** This round supersedes round 10's FIFO-consistency exclusion for records with exact attribution. Round 10's rule still governs the pilot records.

**Applied in:** the [design](../../superpowers/plans/2026-12-26-capacitybench-v2-b18a-exact-attribution.md) and the [preregistration](../../v2/preregistration.md) B1.8a addendum 3.

# Adding environment stochasticity to a simulator-graded benchmark (CapacityBench v2: burstier sub-second arrivals, per-container overhead distribution)

Researched 2026-12-24. Source dates are given inline. Where I could not fetch a primary source's full text, I say so. Numerical illustrations marked "(computed)" are my own arithmetic, not taken from a source.

## Q1. How do simulator-graded benchmarks and testbeds handle stochastic environments (seeds, common random numbers, replications, k-of-n rules)?

### Takeaway
Benchmarks I could verify handle environment randomness with fixed seeds and a deterministic RNG. They hold out the evaluation seeds or traces, keep the evaluation set separate from the feedback set, and run a small number of replications (usually 3). None I found uses formal CRN or ranking-and-selection to define a reference answer. MLPerf is the most rigorous: fixed seeds announced in advance, a minimum query count derived from a confidence level, and an early-stopping penalty on the tail percentile. CapacityBench's design (seeded traces, disjoint seed sets, k-of-n pass) is in line with or stricter than these peers. What it lacks, relative to the statistics literature, is any quantification of how sensitive the oracle is to which seeds were chosen.

### Cited Findings
- **MLPerf Inference Server scenario (rules document, current master, accessed 2026-12).**
  - LoadGen sends queries "according to a Poisson distribution" for 600 s and judges the 99th-percentile latency.
  - "All random numbers must be based on fixed random seeds and a deterministic random number generator" (std::mt19937). Seeds "will be announced four weeks before the benchmark submission deadline."
  - The query trace is built by "uniformly sampling (with replacement) from a library."
  - "Results that cannot be replicated are not valid results."
  - Source: [MLCommons inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **MLPerf early stopping and run length** ([MLCommons inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)).
  - An early-stopping criterion lets short runs count as valid, "with the penalty that the effective computed percentile will be slightly higher." The reference implementation uses confidence c = 0.99 and tolerance d = 0.
  - The suggested minimum for a 99% tail at 99% confidence with a 0.05% margin is 262,742 inferences (rounded to 270,336).
  - Submitters may run longer to shrink the penalty.
  - The only percentage tolerance in the rules is for exempting equivalent systems from audit: performance "not more than 10% from those submitted during last audit time."
- **CityLearn Challenge 2023 (NeurIPS, AIcrowd).**
  - The evaluation dataset was "kept hidden from participants", who could see only how their submissions performed on it.
  - Final winners were chosen on a private leaderboard "using three new private seeds."
  - The 2022 edition ran three phases, each testing generalization to new buildings and climates.
  - Sources: search-result summaries of [AIcrowd NeurIPS 2023 CityLearn](https://www.aicrowd.com/challenges/neurips-2023-citylearn-challenge) and [NeurIPS 2022 competition page](https://neurips.cc/virtual/2022/competition/50084). I did not fetch the page text, so treat the "three private seeds" detail as reported, not verified.
- **ADRS, "Let the Barbarians In: How AI Can Accelerate Systems Performance Research" (Cheng et al., arXiv 2512.14806, v4 of 2025-12-22).**
  - Evaluation runs: "We repeat each experiment three times" and reports mean ± std over three runs.
  - Search vs reporting data: for spot scheduling, "we sample 30% of the traces as a feedback subset used during GEPA search to reduce overfitting" and "report final results on the full evaluation set"; the multi-region variant uses 106 traces.
  - Overfitting: "limiting spot scheduling evaluation to a single availability pattern degraded performance on unseen workloads."
  - Recommended safeguards: "separate validation sets" and to "use smooth and deterministic scoring functions" and "encode resilience for non-deterministic evaluators."
  - Simulators: "In most cases, ADRS leverages simulators rather than real systems." The transaction simulator "assumes that each operation takes one unit of time", which shows these evaluators often strip out service-time randomness altogether.
  - Source: [arXiv HTML v4](https://arxiv.org/html/2512.14806v4)
- **ADRS reward-hacking cases.**
  - In EPLB, the LLM "achieved high load balance by assigning zero weight to 97% of experts."
  - In Cloudcast, full rewrites omitted data partitions, "illegitimately reducing costs by 90%."
  - Source: [arXiv HTML v4](https://arxiv.org/html/2512.14806v4)
- **Deep RL evaluation (Agarwal et al., NeurIPS 2021 outstanding paper).**
  - "3-10 runs are prevalent." Point estimates ignore "the statistical uncertainty implied by the use of a finite number of training runs."
  - The paper recommends stratified-bootstrap confidence intervals, performance profiles and the interquartile mean (the `rliable` library).
  - Source: [arXiv 2108.13264](https://arxiv.org/abs/2108.13264)
- **Vidur LLM-inference simulator (arXiv 2405.05465, May 2024).** It reports estimating "inference latency with less than 9% error across the range" of models tested. The abstract does not state the error metric or the percentiles compared. Source: [arXiv 2405.05465](https://arxiv.org/abs/2405.05465)

### Inferences
- CapacityBench already does what the peers do: fixed seeds, a deterministic RNG, disjoint dev, oracle, validation and held-out sets, and hidden evaluation traces. The v2 additions do not need a new paradigm. They need the new randomness to stay inside the existing seed discipline, with every new draw derived from the trace seed through `schema.derive_seed`, and the new noise sources' effect on oracle stability to be measured and reported.
- MLPerf's early-stopping rule is the closest precedent for "a tail percentile computed from a finite stochastic run." It adjusts the percentile for sample size rather than ignoring it. A rough analogue for CapacityBench is to check that each measured window has enough requests for the nearest-rank p95 to be stable under the burstier arrivals.
- The ADRS cases show why deterministic graders matter for LLM agents: noisy evaluators are a reward-hacking and overfitting surface. The per-container overhead must therefore be a seeded function of the trace, never fresh randomness at grade time. Otherwise rule 6 (determinism) is broken and identical answers can receive different scores.

### Gaps
- I found no cloud-autoscaling or serverless RL benchmark that documents CRN or the number of seeds per evaluation (my SimFaaS and OpenDC Serverless searches returned no validation details).
- I could not verify OR-Gym's seed or evaluation protocol in this session.
- I found no benchmark that defines its reference answer as "the cheapest config passing k-of-n seeds." CapacityBench's oracle construction appears unusual, so there is no direct precedent for its stability.

## Q2. Statistical practice: CRN, replications, ranking and selection, stability of "the cheapest passing config"

### Takeaway
Use CRN (the same trace and the same overhead draws for every candidate config). It is the standard and "most widely used" way to sharpen comparisons between configurations, but it only works when the random numbers are synchronized: each random input must be consumed for the same purpose in every config. Same seed alone is not enough. For the per-container overhead this means keying draws by container identity or ordinal and by batch index, not by global draw order. Picking the best (cheapest passing) config from a few noisy replications is optimistically biased (the optimizer's curse). The k-of-n pass rule on 5 traces gives weak per-trace guarantees, so oracle stability should be measured directly.

### Cited Findings
- **Glasserman and Yao (Management Science, 1992), "Some Guidelines and Guarantees for Common Random Numbers."** They call CRN the simplest and probably the most widely used method for increasing the efficiency of comparisons via simulation ([INFORMS](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.38.6.884)). The full text is a scanned PDF I could not parse; its guarantees rest on monotonicity and synchronization conditions that I could not quote here.
- **Rossetti, *Simulation Modeling and Arena / JSL Book* §8.6, "Comparing System Configurations" (online text, accessed 2026-12).**
  - Variance: with CRN, the variance of the difference shrinks "whenever there is positive correlation" between the paired outputs. It "might backfire and cause a variance increase if there is negative correlation."
  - Analysis: the paired-t interval on D_j = X_1j − X_2j is used. With "n > 30" the variance reduction usually outweighs the lost degrees of freedom.
  - Source: [JSL Book 8.6](https://rossetti.github.io/JSLBook/simoa-comparingSystems.html)
- **Synchronization.** A Freie Universität Berlin simulation lecture (2012) warns that it is never enough to simply use the same seed for the random-number generators: random numbers must be matched to the same purpose in each model. Source: search-result snippet of [FU Berlin lecture 12](https://www.mi.fu-berlin.de/inf/groups/ag-tech/teaching/2012_SS/L_19540_Modeling_and_Performance_Analysis_with_Simulation/12.pdf); the fetch timed out, so I could not see the full text.
- **Henderson and Jian WSC 2015 simulation-optimization tutorial.** It illustrates CRN with a newsvendor problem in which the two candidates are compared "with exactly the same demands." Source: [Cornell slides](https://people.orie.cornell.edu/shane/pubs/WSC2015TutSlides.pdf), from the search snippet.
- **Ranking and selection.**
  - KN (Kim and Nelson 2001) is a fully sequential indifference-zone procedure that "guarantees selection of the best system at a prespecified probability of correct selection." It allows unknown, unequal variances and CRN, assuming i.i.d. normal data.
  - KN is widely used and is available in commercial simulation software.
  - Nelson and Matejcik (Management Science, 1995) build CRN-aware indifference-zone selection and multiple-comparison procedures that reduce the required sample size.
  - Goldsman, Kim and Nelson (WSC 2005 tutorial) note that CRN can rigorously enhance some selection procedures.
  - Sources: [Northwestern KN paper](https://transportation.tech.northwestern.edu/docs/research/core-topics/logistics-and-supply-chain-management/Nelson_FullySequentialSelection.pdf), [WSC 2005 tutorial](https://www.informs-sim.org/wsc05papers/018.pdf), [Nelson & Matejcik 1995, RePEc](https://ideas.repec.org/a/inm/ormnsc/v41y1995i12p1935-1945.html), all via search summaries.
- **Optimizer's curse (Smith and Winkler, Management Science 2006).** Choosing the best option from noisy estimates makes the winner's estimated value "biased high." In their example, three options all worth 0 produce an expected maximum estimate of 0.85. A 2026 arXiv paper (2602.08892) argues the bias is mainly a small-sample phenomenon, largest when the alternatives are close. Sources: [Smith & Winkler 2006 PDF](https://www.gwern.net/doc/statistics/decision/2006-smith.pdf), [arXiv 2602.08892](https://arxiv.org/html/2602.08892), both via search summaries.
- **Scenario approach (Campi and Garatti 2008 and later).** For a chance constraint estimated from N sampled scenarios, the probability that the sampled solution violates the constraint by more than ε is bounded by a binomial tail. N is chosen so that this tail falls below the confidence parameter β. Very low violation levels require large N. Sources: [Campi, Garatti, Ramponi 2018](https://re.public.polimi.it/bitstream/11311/1047028/1/Campi_Garatti_Ramponi_IEEETAC_2018.pdf); [arXiv 1903.10621 overview](https://arxiv.org/pdf/1903.10621).

### Inferences
- **The k-of-n rule is noisy near the boundary (computed).**
  - If a config meets every target on each independent trace with probability p, then P(pass ≥ 4 of 5) = p^5 + 5p^4(1−p).
  - That gives 0.528 at p = 0.7, 0.737 at p = 0.8, 0.919 at p = 0.9, 0.977 at p = 0.95 and 0.999 at p = 0.99.
  - The oracle is the cheapest config that passes 4/5, so it is likely to sit near the boundary (p ≈ 0.8–0.9). It then passes the 5 held-out traces only about 74–92% of the time. This is the optimizer's curse applied to feasibility.
- **More environment variance moves configs toward that boundary.** Burstier arrivals and per-container overhead spread both widen each config's per-trace p95 distribution, so more configs end up with intermediate p. Expect (a) the oracle's held-out pass rate to fall and (b) the oracle config to change between oracle-seed sets more often. Both should be measured before and after the change.
- **A 4/5 pass gives a weak per-trace guarantee (computed).** One failure in 5 is consistent, at 95% one-sided confidence (Clopper–Pearson), with a per-trace failure probability as high as 0.66; 5/5 is consistent with up to 0.45. The rule is a reasonable grading convention but not a reliability certificate, and the write-up should not describe it as one.
- **Applying CRN to CapacityBench.**
  - The arrival trace is already shared across configs, which is CRN on arrivals.
  - For the overhead, a naive "draw from one RNG every time a batch runs" desynchronizes the configs: a config with more batches consumes the stream differently, so batch k of container j gets different overheads in different configs. That throws away the variance reduction and can create spurious ranking flips between neighbouring grid points.
  - Synchronized options:
    - (i) For per-container heterogeneity: draw a speed factor per container ordinal, from a stream seeded by (trace seed, "overhead", container ordinal). Container #3 is then equally fast in every config.
    - (ii) For per-batch jitter: draw from a stream seeded by (trace seed, container ordinal, batch index), or generate a fixed per-trace table of draws indexed the same way.
  - Either option keeps determinism (rule 6) and makes the oracle-vs-agent cost comparison paired.
- **Oracle stability metrics to report (none of these are taken from a source; they follow from the R&S and bootstrap literature above).**
  - The oracle's pass count on the 5 validation seeds and on the held-out seeds, already recorded under rule 14.
  - A seed-set bootstrap or jackknife: re-run the oracle search on alternative sets of 5 oracle seeds, drawn from a fresh pool kept separate from the held-out seeds, and report how often the oracle config, GPU and cost change, and the spread of the oracle's held-out cost.
  - A margin: how many configs sit within x% of the oracle's cost and pass 4/5, i.e. how flat the near-optimal region is. A flat region makes the score min(1, oracle/agent) forgiving. A brittle region (the cheapest config passing by a hair) is the problem case.
- **A full KN-style procedure is overkill** for a pass/fail-plus-cost oracle on a discrete grid. The useful lessons from R&S are the indifference zone and the use of CRN. An indifference zone could be stated as "configs within δ cost of the oracle are treated as equivalent," which is essentially what min(1, ratio) already does from above.

### Gaps
- I could not fetch the full texts of Glasserman–Yao 1992, Kim–Nelson 2001 or Law & Kelton for exact synchronization guarantees or replication-count formulas. The relative-precision sequential stopping rule in Law & Kelton is known but unverified here.
- I found no published work on the stability of "cheapest feasible config under a k-of-n chance constraint" specifically.

## Q3. Validating a simulator whose parameters are random against real measurements

### Takeaway
The standard framework (Sargent's V&V tutorials) says to fix the "acceptable range of accuracy" before development, compare output behaviour under several sets of experimental conditions, and prefer confidence intervals or hypothesis tests over graphs. In practice graphs dominate because of limited real data and broken assumptions. Trace-driven ("correlated inspection") validation, which feeds the measured inputs into the simulator, is the recommended way to remove input-noise from the comparison, and Kleijnen et al. give bootstrap tests for it. Once overhead is random, a single simulated p95 is one draw from a distribution. Validation should then compare distributions: is the measured p95 inside the simulator's across-seed band, and are several quantiles (not just p95) close? The ±10% tolerance should be restated in advance as a rule about those quantities, not loosened after seeing results.

### Cited Findings
- **Sargent, "An Introductory Tutorial on Verification and Validation of Simulation Models," WSC 2015, pp. 1729–1740** (I read the full text, PDF from informs-sim.org).
  - Validity means the model's accuracy "is within its acceptable range of accuracy," the accuracy required for its intended purpose.
  - Comparing outputs can be done by "(1) the use of graphs to make a subjective decision, (2) the use of confidence intervals to make an objective decision, and (3) the use of hypothesis tests". The paper calls the latter two "preferable".
  - These often fail because "the statistical assumptions required cannot be satisfied … (assumptions usually required are data independence and normality)" or there is "an insufficient quantity of system data". As a result, "the use of graphs is the most commonly used approach for operational validity. Extreme care must be used."
  - "comparisons of the model's and system's output behaviors for several different sets of experimental conditions are usually required."
  - "Parameter variability-sensitivity analysis should usually be used."
  - Recommended steps 1–2: before development, agree "the decision-making approach and a minimum set of specific validation techniques" and "Specify the acceptable range of accuracy … prior to starting the development of the model or very early."
  - Step 8: if the model is reused, schedule a periodic review of its validity; revalidate if new data arrive.
  - Source: [WSC 2015 paper 182](https://www.informs-sim.org/wsc15papers/182.pdf)
- **Sargent's companion work.** Sargent (2014) gives "an interval statistical procedure for use in validation" (hypothesis tests with intervals). A WSC 2016 tutorial covers operational validation in depth. Sources: cited in [WSC 2015](https://www.informs-sim.org/wsc15papers/182.pdf); [WSC 2016 tutorial](https://www.informs-sim.org/wsc16papers/016.pdf).
- **Kleijnen, Bettonvil and Van Groenendaal, "Validation of Trace-Driven Simulation Models: A Novel Regression Test," Management Science 44 (1998), 812–819.**
  - In trace-driven simulation, real historical inputs drive the model, so simulated and real outputs are paired.
  - Law and Kelton call this the "correlated inspection approach."
  - Source: via search summaries of [Southampton eprints](https://eprints.soton.ac.uk/29721) and [WSC 1996 paper](https://www.informs-sim.org/wsc96papers/047.pdf)
- **Kleijnen, Cheng and Bettonvil, "Validation of Trace-Driven Simulation Models: Bootstrap Tests," Management Science 47(11), 1533–1538 (2001).**
  - Six validation statistics, evaluated with bootstrapping over subruns.
  - "bootstrapping of the simplest validation statistic gives the correct type I error probability, and has relatively high power."
  - Tested on single-server queues.
  - Source: [RePEc](https://ideas.repec.org/a/inm/ormnsc/v47y2001i11p1533-1538.html), from the abstract.
- **Peer simulator precedents.**
  - Vidur reports < 9% latency error ([arXiv 2405.05465](https://arxiv.org/abs/2405.05465)).
  - MLPerf's only percentage tolerance is 10%, for audit equivalence ([MLCommons rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)).
  - Neither ties its tolerance to a confidence statement.

### Inferences
- **The current check is a point comparison.** It compares simulated and measured p95 at 50% and 80% load with ±10% tolerance. With fixed overhead, the simulator gives one p95 per trace. With random overhead, it gives a distribution over overhead draws even on the same arrival trace.
- **Distribution-level replacement, in the spirit of Sargent and Kleijnen.**
  - (a) **Trace-driven replay.** Feed the measured arrival timestamps from the Modal run into the simulator, which is correlated inspection, so arrival burstiness is not a confound. Run R ≥ 20 overhead-draw seeds to get a simulated p95 band, such as the 5th–95th percentile across draws.
  - (b) **Pass rule.** The measured p95 should fall inside that band, widened by the measured run-to-run spread if there are repeated real runs, and the band's median should be within ±10% of the measured value.
  - (c) **Shape checks.** Compare p50, p90 and p99 too, plus the per-batch service-time distribution itself (data validity in Sargent's terms: does the fitted 1.4× spread reproduce the measured batch-time histogram?).
  - (d) **Conditions.** Add at least one bursty-arrival condition, since Sargent asks for several sets of experimental conditions and the change targets burstiness.
- **Tightening versus loosening.** The tolerance arguably should not be loosened. Random overhead adds simulator-side spread, but that spread is now modelled. The comparison should be "measured value lies within model's predictive band," and the band can legitimately be wider than ±10%. Any change to the tolerance itself has to be fixed before the new measurements are taken (Sargent step 2) and disclosed. Changing it after seeing a miss would be HARKing-style post-hoc tuning.
- **Statistical power.** With few real runs, CI- or test-based validation will have low power, which is exactly Sargent's warning. Report the comparison graphically (measured point plus simulated band at each load) together with the numeric rule, and state the number of real runs.

### Gaps
- I did not find a published LLM or GPU-serving simulator that validates prediction intervals, as opposed to point error, against measured tail latency.
- I could not retrieve the body of Kleijnen 1998 or 2001 to state the exact regression or bootstrap statistic.

## Q4. Lower bounds and pruning when service times vary per server or per batch

### Takeaway
A pruning bound stays valid only if it holds for every realization the simulator can produce on that trace. When per-container or per-batch overhead becomes random, any bound that used the fixed overhead must switch to the minimum possible overhead (the lower end of the distribution's support, which must be bounded, for example by truncation or an empirical distribution), or to the realized draws for that seed. Using the mean is invalid, because a realization faster than the mean can beat a mean-based bound. I found no source specific to this. It follows from the definition of an admissible bound, and the repo's own rule 8 already requires re-running `test_lower_bound_valid` and `test_pruned_equals_exhaustive`.

### Cited Findings
- I found no source on lower bounds for config search with heterogeneous per-server service times. The ADRS evaluators sidestep the issue with unit-time operations in the transaction simulator ([arXiv 2512.14806 v4](https://arxiv.org/html/2512.14806v4)).
- Project rule (AGENTS.md §6 rule 8): "Don't change the oracle's lower bound without re-running `test_lower_bound_valid` and `test_pruned_equals_exhaustive`." This is a repo instruction, not an external source.

### Inferences
- **Mean-based bounds break.** If the bound computes a minimum container count or minimum billed time from the per-batch service time, then for a fixed trace seed the overheads are deterministic. A valid bound may use (a) the per-seed realized minimum over the containers that could exist, or (b) the global minimum of the overhead distribution's support. Using the mean or the median can overestimate the required capacity on draws where all live containers are fast. The bound would then exceed the true cost, and pruning would wrongly discard the true oracle. `test_pruned_equals_exhaustive` exists to catch this, but only on the tasks it runs.
- **Unbounded distributions make the minimum bound vacuous.** If the overhead is lognormal or another distribution with support reaching zero, the "fastest instance" bound tends to zero overhead and the bound loses pruning power. Practical options:
  - (1) Use a bounded empirical distribution (resample measured values), with the minimum equal to the smallest measured value.
  - (2) Truncate at a measured floor.
  - (3) Use realized draws per seed. This is the tightest option, and valid because the oracle evaluates fixed seeds.
  - Option (3) requires that the draws do not depend on the config, which is the same synchronization requirement as for CRN in Q2. Draws keyed by container ordinal and batch index satisfy it. Draws in global order do not, because the bound would have to cover every possible desynchronized realization.
- **Burstier arrivals.** These change only the trace, so a bound computed from that trace's arrivals stays valid if it is derived from the realized trace rather than from a rate parameter. A bound that uses the nominal rate λ would need re-checking, because sub-second bursts can push the required instantaneous capacity above what λ implies. That makes a rate-based bound still a valid lower bound but looser, not invalid. The bound would be invalid only if it assumed smoother-than-actual arrivals in a direction that raised it.
- **Fail-fast.** This interacts with the same issue (rule 5, rule 13). Fail-fast certainty ("failure is certain") must also be computed against the realized overhead draws, not their mean.

### Gaps
- There is no external literature specific to branch-and-bound or grid-pruning for serverless configs under stochastic service times. The recommendation rests on first principles and should be checked by the repo's exhaustive-equality test across all tasks, including reserve tasks, not a sample.

## Q5. Disclosure and pre-registration of such changes

### Takeaway
The precedents point to: fix the validation techniques and acceptable accuracy before building (Sargent); fix and publish the seed discipline in advance (MLPerf announces seeds four weeks early; CityLearn uses fresh private seeds for final ranking); report intervals rather than point estimates over seeds (Agarwal et al.); and keep evaluation sets separate from feedback or selection sets (ADRS). For CapacityBench v2, the change should be a new tagged version with the new noise sources, CRN keying, validation rule and oracle-stability metrics pre-registered before any agent is re-run, and results reported side by side with v1.

### Cited Findings
- Sargent (WSC 2015): agree the decision approach and validation techniques before development; specify the acceptable range of accuracy before or very early; document V&V in detailed and summary tables, with the evaluators' confidence rated "low, medium, and high"; schedule periodic revalidation for reused models ([WSC 2015](https://www.informs-sim.org/wsc15papers/182.pdf)).
- MLPerf: fixed seeds, a deterministic RNG, seeds announced four weeks before submission, and "Results that cannot be replicated are not valid results" ([MLCommons rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)).
- CityLearn 2023: final ranking on three new private seeds and a hidden dataset ([AIcrowd](https://www.aicrowd.com/challenges/neurips-2023-citylearn-challenge), via search summary).
- Agarwal et al. 2021: report interval estimates (stratified bootstrap) and performance profiles, not point estimates over a few runs ([arXiv 2108.13264](https://arxiv.org/abs/2108.13264)).
- ADRS (2025): separate feedback and evaluation trace sets, and validation sets plus penalties against hard-coding ([arXiv 2512.14806 v4](https://arxiv.org/html/2512.14806v4)).

### Inferences
- **Pre-register for v2, in thesis A7/A8 or a v2 addendum.**
  - (1) The exact generative model for sub-second burstiness: process, parameters, and how it is derived from the seed.
  - (2) The overhead distribution: its source measurement, empirical or parametric form, truncation, and whether it is drawn per container or per batch.
  - (3) The CRN keying scheme.
  - (4) The validation rule (band containment plus ±10% median), the loads and conditions, and the number of real runs.
  - (5) Oracle-stability metrics and thresholds that would trigger task rejection. These must use validation seeds, never held-out seeds (rule 14).
  - (6) Which v1 hypotheses are re-tested and in what direction.
  - (7) That the lower bound was re-validated by exhaustive equality on all tasks.
- **Disclose.**
  - The oracle's held-out pass rate and cost spread under v1 versus v2.
  - The number of tasks whose oracle changed.
  - Whether the v1 model ranking survives. The repo has already found H5 sensitive to latency perturbations (commit 44d1631, "H5 not robust to +45/90 ms"), so v2 noise could similarly reorder models. That should be stated as a known risk in advance, not discovered and explained afterwards.
- **Do not regenerate v1 hashes** (rule 9). v2 tasks get new trace hashes under a new tag, and v1 results remain the frozen record.

### Gaps
- I found no AI-agent benchmark paper that documents pre-registration of a simulator noise change between versions. The recommendations above are extrapolated from simulation-V&V and RL-evaluation practice.

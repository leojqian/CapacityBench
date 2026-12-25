# Sizing validation runs for a queueing simulator's p95 latency: TOST, Sargent's interval procedure, and alternatives

Scope: how long, or how many replications, a live measurement needs before a simulator's predicted p95 latency can be confirmed against the measured p95, and which test to use. The setting is a batched GPU inference endpoint under steady, Poisson-like load, measured on T4/L4 GPUs on Modal.

Toy simulations behind some of the inferences are saved beside this file: `q.py` (variability of p95 against run length) and `paired.py` (trace-driven compared with unpaired comparison). They ran with the project venv in this session (`.venv/bin/python -I q.py`, `.venv/bin/python -I paired.py`). Their numbers are labelled "own simulation" below, and they are not literature.

## Q1. What do Sargent, Balci, Kleijnen, Law and others recommend on sample size and power, and is there a standard formula?

### Takeaway
Sargent's interval procedure, the only simulation-validation procedure found that sizes samples explicitly, has no closed-form sample-size formula. You pick the range of accuracy [L, U] and the sample sizes by looking at plotted model builder's and model user's risk curves (noncentral t). It needs approximately NIID observations: replications or batch means. The standard closed-form sample-size formula comes from equivalence testing (Lakens 2017, normal approximation), and it applies to any approximately normal estimator, including a log-p95 ratio, once you know its standard error. Law argues against point-null hypothesis tests and for confidence intervals on the difference, judged against what matters for the decision.

### Cited Findings
- **Sargent's hypotheses.** Sargent, Goldsman and Yaacoub (WSC 2015) define D = µm − µs (model mean minus system mean) and test **H0: L ≤ D ≤ U against H1: D < L or D > U**. Validity is the null. They note that this "closed-interval form of the null hypothesis H0 is nonstandard" — [Sargent, Goldsman & Yaacoub, "Use of the interval statistical procedure for simulation model validation", WSC 2015, pp. 60–72](https://www.informs-sim.org/wsc15papers/005.pdf)
- **Risk definitions.** A Type I error (rejecting a valid model) is the **model builder's risk** α, and a Type II error (accepting an invalid model) is the **model user's risk** β (after Balci and Sargent 1981). "In model validation, the model user's risk is especially important and must be kept small." They also say that specifying both risks in advance "rarely occurs in model validation" — [same, p. 60–61](https://www.informs-sim.org/wsc15papers/005.pdf)
- **Data and test statistic.** The procedure needs model and system data that are "approximately Normal Independent and Identically Distributed (NIID)". For steady-state simulations these come from "either the method of replications or the method of batch means (see, e.g., Law 2014)". The statistic is a pooled two-sample t, T = (M̄ − S̄)/(Sp·√(1/nm + 1/ns)). The acceptance region is bounded by quantiles of the **noncentral t** with noncentrality L/(Sp·√(1/nm+1/ns)) and U/(Sp·√(1/nm+1/ns)). R code for β(δ) and the acceptance region is in their Appendix A — [same, §2.2 and App. A](https://www.informs-sim.org/wsc15papers/005.pdf)
- **Choosing sample sizes.** The 6-step procedure has no closed form:
  - Step 2: take initial samples and estimate the pooled variance.
  - Step 3: examine risk curves to choose α and β at L and U.
  - Step 4: "Evaluate the model builder's and the model user's risk curves using different (larger) sample sizes … selected from a set of feasible choices" and fix the Final Sample Sizes.
  - Step 5: collect the extra data and test.

  They also say risk curves "may help to obtain financial support in order to use larger sample sizes" — [same, Table 1 and §4](https://www.informs-sim.org/wsc15papers/005.pdf)
- **Worked example.** An M/G/1 system with lognormal service is validated against an M/M/1 model at ρ = 0.5, on mean time in system.
  - Batch means use a 750-customer truncation and 750-customer batches.
  - Initial samples are ns = 10 and nm = 15 batch means; final samples are ns = 15 and nm = 40, or 15 and 35.
  - The ranges of accuracy are ±1.0 minute, "10% of W of the M/M/1", where W is the mean time in system, about 10 min.
  - At the boundaries they chose β = 0.40, so α = 0.60: an exactly-at-the-margin model is rejected 60% of the time.
  - "Setting these values is usually difficult and there has been little scholarly research on how to do so."

  [same, §3](https://www.informs-sim.org/wsc15papers/005.pdf)
- **Scope: means only.** The procedure tests means: "validity of the mean behavior does not imply other measures such as variances or distributions are also valid. Each property … must be tested individually" — [same, §3.4](https://www.informs-sim.org/wsc15papers/005.pdf). The journal version is Sargent, "An interval statistical procedure for use in validation of simulation models", *Journal of Simulation* 9(3):232–237, 2015, doi:10.1057/jos.2014.30 — [RePEc](https://econpapers.repec.org/RePEc:taf:tjsmxx:v:9:y:2015:i:3:p:232-237)
- **Law's position.** Real and simulated outputs are "nonstationary … and autocorrelated … Thus, classical statistical tests based on IID observations are not directly applicable." "We question whether hypothesis tests, as compared with constructing confidence intervals for differences, are even the appropriate statistical approach. Since the model is only an approximation to the actual system, a null hypothesis that the system and model are the 'same' is clearly false." He prefers asking whether the differences are "significant enough to affect any conclusions." Classical approaches "are rarely applicable to our comparison problem!" He points to the inspection, confidence-interval and time-series approaches in Law (2015) — [Law, "How to build valid and credible simulation models", WSC 2019, §2.8 and §2.10](https://www.informs-sim.org/wsc19papers/146.pdf)
- **Law's practice examples.** Law reports validation in practice by relative difference, without a formal test. One model's throughput was within 1% of history; two defence models agreed within 3% and 6%, which gave "reasonable confidence" — [Law WSC 2019, Examples 8 and 11](https://www.informs-sim.org/wsc19papers/146.pdf)
- **TOST power formula (normal approximation, true difference 0).** n_L = 2(z_α + z_{β/2})²/Δ_L², per group, with standardized bounds Δ. It "calculates the required sample sizes based on the assumption that the true effect size is zero." TOST tests H01: Δ ≤ −Δ_L and H02: Δ ≥ Δ_U, which is equivalent to checking a 90% CI (1 − 2α) — [Lakens 2017, *Soc. Psychol. Personal. Sci.* 8(4):355–362](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906)
- **TOST bounds.** Lakens notes researchers sometimes set the bounds to "the smallest effect size they have sufficient power to detect". He offers this as a fallback, not as best practice — [Lakens 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906)
- **Exact TOST power.** Shieh (2016) gives exact power and sample-size calculations, with allocation and cost — [Shieh 2016, PLOS ONE](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5012670/). Schuirmann (1987, *J. Pharmacokinet. Biopharm.* 15:657–680) is the original TOST; it is cited via Lakens.
- **Relative margins on the log scale.** Bioequivalence, the domain where TOST with a relative margin is standard, tests the ratio of geometric means on the log scale. Bioequivalence is shown when the 90% CI for the ratio lies within 80–125%. That pair of limits is symmetric on the log scale (ln 1.25 = −ln 0.8) — [FDA, "Statistical Approaches to Establishing Bioequivalence" (2001)](https://www.hhs.gov/guidance/sites/default/files/hhs-guidance-documents/FDA/Statistical-Approaches-to-Establishing-Bioequivalence.pdf)

### Inferences
- **TOST and Sargent put the burden of proof on opposite sides.** TOST makes non-equivalence the null, so noisy data protect the user (an invalid model is rarely accepted) but punish the builder: an exact simulator fails, which is what you see now. Sargent makes validity the null, so noisy data favour the builder. Sargent's answer is to show the user's-risk curve rather than fix it. In your setting the measured uncertainty (±15–30%) exceeds the margin (±10%), so:
  - TOST fails even an exact simulator;
  - Sargent's test would usually "accept", with a user's-risk curve showing that a simulator 20–30% off would also often be accepted.

  Neither fixes the information shortfall. Sargent's procedure only makes the shortfall visible.
- **Applying Lakens' formula to p95.** Work on log p95 and let σ be the standard error of log(p95_sim / p95_meas), so that it absorbs the per-run noise. With true ratio 1, margin ±10% (ln 1.10 ≈ 0.095) and α = 0.05, the power is about 2Φ(0.095/σ − 1.645) − 1.
  - 80% power needs 0.095/σ ≥ 1.645 + 1.28, so σ ≤ ~3.3% (a 90% CI half-width ≤ ~5.4%).
  - 90% power needs σ ≤ ~2.9%.
  - If the true discrepancy is 5%, then (0.095 − 0.049)/σ ≥ 1.645 + 0.84, so σ ≤ ~1.9% for 80% power.

  This is my derivation from the Lakens normal approximation, not a published p95 formula.
- **Modal costs and the simulator side.** Using several replications in Sargent's procedure is closest to the batch-means or replications set-up he describes. With p95 you would use per-run (or per-batch) p95s or log p95s as the "NIID observations", not means. That is an extension of Sargent, not his stated use. Simulator replications are cheap, so nm can be made large. The binding size is ns, the number of independent live runs.

### Gaps
- No source found gives a closed-form sample-size formula specific to Sargent's interval test. The software and risk curves are the method. Balci & Sargent (1981, cost-risk analysis) were not retrieved.
- Kleijnen's 1999 WSC review and Robinson's validation guidance were not retrieved; nothing about sample size is cited from them.
- Law (2015, *Simulation Modeling and Analysis*, 5th ed., ch. 5) details the confidence-interval approach, but that text was not accessible. Only the WSC 2019 tutorial was read.
- No validation-literature source applies Sargent's or TOST's procedure to a quantile rather than a mean.

## Q2. How does the variance of a sample p95 of autocorrelated queueing output scale with run length and replications, and which estimators are recommended?

### Takeaway
Under short-range dependence the sample p-quantile obeys a CLT with variance σ_p²/n. Here σ_p² = p(1−p)·Σ_ℓ ρ_I(ℓ) / f(y_p)²: the IID quantile variance inflated by the summed autocorrelation of the indicator I(Y ≤ y_p). So precision improves as 1/√n in requests, or 1/√(number of independent replications), but with a load-dependent inflation that grows sharply with utilization. The current tools are FQUEST (fixed sample size) and Sequest/SQSTS (sequential) by Alexopoulos, Goldsman, Wilson and coauthors, built on batching, sectioning and standardized time series. Rough rule (own simulation): ±5% (90%) on p95 of sojourn time needs about 3–8 k requests at ρ ≈ 0.3–0.5 for near-deterministic service, and tens of thousands at ρ ≈ 0.7.

### Cited Findings
- **The quantile CLT.** CIs take the form ỹ_p(n) ± t·σ̂_p/√n, with variance parameter σ_p² ≡ lim n·Var(ỹ_p(n)). For the indicator process, σ_I²(y_p) = p(1−p)·Σ_ℓ ρ_I(ℓ; y_p), which is finite under short-range dependence. The quantile's variance parameter is the indicator's divided by f(y_p)². This holds under a geometric-moment-contraction condition, which has been established for M/M/1 waiting times and for G/G/1 with non-heavy-tailed service (Dingeç et al. 2022) — [Lolos, Alexopoulos, Goldsman, Dingeç, Mokashi & Wilson, "A fixed-sample-size method for estimating steady-state quantiles" (FQUEST), WSC 2023](https://www.informs-sim.org/wsc23papers/038.pdf)
- **FQUEST batch counts.** "32 batches typically suffice for effective estimation of the variance parameter σ_p², while fewer than 10 batches may result in unreliable CIs." FQUEST uses batch counts {32, 24, 16, 10} with von Neumann randomness and Shapiro–Wilk normality checks, and removes the first batch to absorb warm-up bias — [FQUEST, WSC 2023, §3](https://www.informs-sim.org/wsc23papers/038.pdf)
- **FQUEST results on M/M/1 waiting time (ρ = 0.8, heavily initialized, 1000 trials), p = 0.95, true y_p = 13.86.** Average 95% CI relative precision against sample size N:

  | N | 95% CI relative precision |
  |---|---|
  | 50,000 | 21.8% |
  | 100,000 | 13.7% |
  | 200,000 | 8.2% |
  | 500,000 | 4.6% |
  | 1,000,000 | 3.1% |

  Coverage was 96–97%. The same source notes that "the sequential SQSTS method … required an average sample size near 4 million to compute a 95% CI for the 0.99-quantile of this waiting-time process" — [FQUEST, Table 1](https://www.informs-sim.org/wsc23papers/038.pdf)
- **Sequest.** An automated sequential procedure for point and CI estimation of a steady-state quantile, combining batching and sectioning: Alexopoulos, Goldsman, Mokashi, Tien & Wilson, *Operations Research*, doi:10.1287/opre.2018.1829 — [INFORMS](https://pubsonline.informs.org/doi/pdf/10.1287/opre.2018.1829)
- **Related procedures.** Sequem (extreme quantiles via the maximum transformation, WSC 2015) and SQSTS (standardized time series, *J. Simulation* 18(6):988–1010, 2024) — [WSC 2015 paper](https://www.informs-sim.org/wsc15papers/048.pdf), [SQSTS (RePEc)](https://econpapers.repec.org/RePEc:taf:tjsmxx:v:18:y:2024:i:6:p:988-1010)
- **Sizing from the MLPerf rule.** MLPerf sizes runs by a binomial order-statistic argument on the count of over-latency queries; this treats queries as independent. For a 95th-percentile target at 99% confidence and 0.25% margin it suggests 50,425 queries, rounded to 57,344. For the 99th percentile it suggests 262,742, rounded to 270,336. The early-stopping rule (Appendix A.4, d = 0, c = 0.99) extends a run until the over-latency count supports the claim — [MLPerf Inference rules, §3 table and App. A](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
- **Own simulation (`q.py`; 300 replications, 2000-customer warm-up, `inverted_cdf` p95 of sojourn time, mean service 1).** "Requests for ±5%" is n·(half-width/5%)², averaged across the three n values.

  | Service | ρ | relSD at n = 600 | 90% half-width at n = 600 | relSD at n = 15,000 | Requests for ±5% (90%) |
  |---|---|---|---|---|---|
  | Deterministic (M/D/1) | 0.3 | 6.5% | 10.7% | 1.8% | ~3–5 k |
  | Deterministic (M/D/1) | 0.5 | 11.8% | 19.4% | 2.2% | ~7–9 k |
  | Deterministic (M/D/1) | 0.7 | 20.7% | 34.1% | 4.1% | ~28–32 k |
  | Exponential (M/M/1) | 0.3 | 10.7% | 17.6% | 2.1% | ~7 k |
  | Exponential (M/M/1) | 0.5 | 17.9% | 29.5% | 3.3% | ~18–23 k |
  | Exponential (M/M/1) | 0.7 | 27.9% | 45.8% | 6.0% | ~50–90 k |

  For comparison, the IID baseline for an exponential distribution is 1.645·√(p(1−p))/(f(y_p)·y_p) ≈ 2.4/√n relative half-width, so about 2.3 k IID samples for ±5% (my calculation).

### Inferences
- **Your measured ±15–30% (90%) at 300–900 requests matches the toy model.** It sits in the M/D/1 range at ρ ≈ 0.5–0.7 for n = 600 (19–34%). So the bootstrap figure is plausible and not an artefact. A batched GPU endpoint with near-constant per-batch service time is closer to the deterministic rows than to the exponential ones.
- **Scaling to 30 min.** Precision scales as √(run length). Going from 120 s to 30 min multiplies n by 15 (to about 5,400–12,600 requests), so the half-width shrinks by about √15 ≈ 3.9×: ±15–30% becomes about ±4–8%. That reaches the Lakens-derived requirement (σ ≤ ~3% on log ratio, half-width ≤ ~5%) only at the low-load end, and only if between-host variance is ignored (Q3).
- **Precision is in requests, not seconds.** The same 30 minutes at 3 req/s gives about 2.2× fewer requests than at 7 req/s. Higher utilization needs disproportionately more requests (inflation grows with ρ), so the high-ρ operating points dominate the budget.
- **Replications versus one long run, for estimation only.** For a fixed total of requests, k independent runs and one long run give similar precision for p95, provided each run is long compared with the correlation time (seconds here) and warm-up is removed from each. Replications pay the warm-up k times but give honest NIID observations (no batch-size tuning), and they let host variance in (Q3).
- **Block bootstrap check.** At 3–7 req/s, 10 s blocks hold only 30–70 requests, which may be short for the indicator autocorrelation at higher ρ. With 120 s runs there are only 12 blocks, below FQUEST's warning threshold of about 10–32 batches. The bootstrap interval itself is therefore imprecise.

### Gaps
- Chen & Kelton's quantile procedures and the Skart procedure (Tafazzoli, Steiger & Wilson; it targets means, not quantiles) were not retrieved, so no claims about them are cited.
- No published table gives p95 precision against n for M/G/1 sojourn times at moderate load. The FQUEST table covers M/M/1 waiting time (before service) at ρ = 0.8 only, which is harsher than your case. The rule-of-thumb numbers above are from my own toy simulation.

## Q3. Independent replications or one long run, given that the host can differ between runs, and how should between-host variability enter the test?

### Takeaway
The simulation-validation sources assume NIID observations from replications or batch means, and do not address a system whose hardware changes between observations. The systems-measurement literature says to expect same-SKU variability of several percent, and up to 20%+ for GPUs. It recommends many repetitions across machines, nonparametric CIs, randomized ordering and checking independence. The strongest lever found is Kleijnen's trace-driven (correlated-inspection) validation: drive the simulator with the measured arrival trace and test the paired difference. Own simulation suggests this cuts the standard deviation of the p95 ratio by about 5×. Host variance then enters as the between-run variance of the paired differences, and the claim becomes "the simulator is within ±X% of the distribution of hosts".

### Cited Findings
- **Trace-driven validation (Kleijnen, Cheng & Bettonvil).** "'Trace-driven' or 'correlated inspection' simulation means that the simulated and the real systems have some common inputs (say, arrival times) so the two systems' outputs are cross-correlated."
  - They validate with differences D_i = X_i − Y_i over n subruns: real response X_i against simulated response Y_i on the same trace.
  - "Bootstrapping of the simplest validation statistic [difference of averages] gives the correct type I error probability, and has relatively high power."
  - They recommend that "a trace-driven simulation model be run more than twice (using different random numbers)."
  - They worked at α = 0.01, 0.05 and 0.10, focusing on 0.10.

  [Kleijnen, Cheng & Bettonvil, WSC 2000](https://www.informs-sim.org/wsc00papers/116.PDF). Journal version: "Validation of trace-driven simulation models: bootstrap tests", *Management Science* 47(11):1533–1538, 2001, doi:10.1287/mnsc.47.11.1533.10255 — [IDEAS/RePEc](https://ideas.repec.org/a/inm/ormnsc/v47y2001i11p1533-1538.html)
- **Same-SKU GPU variability (Sinha et al., arXiv 2022; venue not checked).** Across five HPC clusters and more than 18,800 GPU-hours: "8% (max 22%) average performance variation even though the GPU architecture and vendor SKU are identical within each cluster, with outliers up to 1.5× slower than the median GPU." They attribute this to power management and manufacturing variation; frequency and kernel duration correlate strongly (ρ ≈ −0.97 to −0.99) — [Sinha et al., "Not All GPUs Are Created Equal", arXiv:2208.11035](https://arxiv.org/abs/2208.11035)
- **Repetition and variability (Maricq et al., OSDI 2018).**
  - "Coefficients of Variance of up to 10% may be attributed to hardware variability and considered expected."
  - Normality was rejected for 710 of 713 configurations across servers, so "use nonparametric confidence intervals."
  - Their CONFIRM tool estimates, by resampling pilot data, how many repetitions are needed for a 95% nonparametric CI on the median within ±1%. A single outlier server raised the recommended repetitions 2.1–5.9×.
  - Other recommendations: "Randomize experiment orderings", "Don't assume independence: check", "Be careful on shared infrastructure", "Base experiment design on past measurements".

  [Maricq, Duplyakin, Jimenez, Maltzahn, Stutsman & Ricci, "Taming Performance Variability", OSDI 2018](https://www.usenix.org/conference/osdi18/presentation/maricq)
- **Repetitions in cloud studies.** A survey of cloud experiments reports that most studies "only perform small numbers of experiment repetitions (i.e., 3-10 trials), and do not assess variability or confidence" — [Uta et al., "Is Big Data Performance Reproducible in Modern Cloud Networks?", NSDI 2020](https://www.usenix.org/conference/nsdi20/presentation/uta)
- **Own simulation of trace-driven pairing (`paired.py`).** The "real" system has lognormal service with CV 10%; the model uses deterministic service at the same mean. Over 300 replications, the SD of log(p95_real / p95_model) was:

  | ρ | n | Unpaired (independent arrivals) | Paired (same arrival trace) |
  |---|---|---|---|
  | 0.5 | 600 | 0.141 | 0.029 |
  | 0.5 | 9,000 | 0.037 | 0.008 |
  | 0.7 | 600 | 0.254 | 0.039 |
  | 0.7 | 9,000 | 0.071 | 0.010 |

  The SD of the measured log p95 on its own was 0.093, 0.026, 0.180 and 0.051 respectively.

### Inferences
- **Trace-driven pairing should come first.** Feed the exact measured arrival timestamps (and request sizes, if they vary) to the simulator, and compare run by run. Most of the ±15–30% is arrival-process sampling noise, which the simulator and the system share. In the toy model the paired 120 s comparison (SD ≈ 3–4%) was already about as tight as an unpaired 30-minute comparison. Real GPU service noise is larger and autocorrelated (clock, power, batching), so expect less than the toy's 5× gain. It should still be large.
- **One long run on one host only validates that host.** Longer runs shrink within-run noise but not between-host variance. If the host-to-host spread in service time is several percent (Sinha: 8% average for HPC GPUs; Modal T4/L4 values unknown), it propagates roughly ×(1 + ρ-dependent amplification) into p95. A ±10% margin on a single run could then fail TOST for an exact simulator purely through host draw.
- **Recommended design.**
  - Run k ≥ 5–10 independent short-to-medium replications (for example 5–10 min each), each on a fresh container or host if possible, at randomized operating points.
  - Compute a paired, trace-driven log-ratio r_j = log(p95_meas,j / p95_sim,j) per run, with many simulator RNG replications per trace, so that simulator noise is negligible.
  - Test the mean of r_j with TOST or Sargent's procedure, using the between-run SD, which includes host variance.

  The claim then refers to the distribution over hosts. Sargent's NIID requirement is met naturally, and the per-run r_j are the "observations". This follows the Sargent replications framing and the Kleijnen paired statistic.
- **Making the target explicit.** Report the estimated between-host SD of r_j separately. If it is comparable to the margin, a ±10% claim about any single host is unattainable. The honest claims are "the mean ratio over hosts is within ±10%" (TOST on the mean) and "x% of hosts fall within ±Y%" (a tolerance interval).

### Gaps
- No measurement of Modal T4/L4 host-to-host latency variance was found. It must be measured: a few replications on distinct containers give a first estimate.
- No simulation-validation source was found that formally treats between-system-instance variance, such as validating against a population of hosts. The recommendation above is an inference combining Sargent, Kleijnen and the systems-measurement literature.

## Q4. Is TOST with a fixed ±10% margin used in simulation validation, or do sources prefer Sargent's interval procedure with risk curves? How are the risks set?

### Takeaway
TOST is not found in the simulation-validation literature as such. The validation canon (Sargent, Balci) uses interval hypotheses with explicit builder's and user's risk curves, and Law prefers confidence intervals of the difference judged against practical significance. A ±10% relative range of accuracy does appear, in Sargent's own worked example. Neither source fixes the risks: Sargent says the user's risk must be kept small, chooses β at the boundaries from the curves (0.30–0.40 in his examples), and states that choosing L and U lacks research. TOST at ±10% on the log scale is defensible and stricter for the user. It needs about σ ≤ 3% on the log ratio to have reasonable power.

### Cited Findings
- **Sargent on prior hypothesis tests.** "Current statistical procedures that use hypothesis tests in operational validity only test for a single point (see, e.g., Banks et al. 2009) or consider ranges indirectly (see Balci and Sargent 1981 …). The new statistical procedure uses an interval in its hypothesis test" — [Sargent, Goldsman & Yaacoub, WSC 2015](https://www.informs-sim.org/wsc15papers/005.pdf)
- **Risks chosen in Sargent's examples.**
  - Example One: β_L = β_U = 0.40 at the boundaries (so α = 0.60).
  - Example Three: β = 0.30 (α = 0.70).
  - "Reducing the model user's risk increases the model builder's risk."
  - L and U were "10% of W", and "setting these values is usually difficult and there has been little scholarly research on how to do so."

  [same, §3](https://www.informs-sim.org/wsc15papers/005.pdf)
- **Law prefers CIs of differences** over hypothesis tests, because a null of "same" is "clearly false" — [Law WSC 2019](https://www.informs-sim.org/wsc19papers/146.pdf)
- **Kleijnen's α.** Kleijnen et al. evaluate validation tests at α = 0.01, 0.05 and 0.10, focusing on 0.10 — [Kleijnen, Cheng & Bettonvil WSC 2000](https://www.informs-sim.org/wsc00papers/116.PDF)
- **TOST bounds and the CI equivalence.** Bounds come from the smallest effect size of interest, and the result equals checking a 90% CI against them at α = 0.05 — [Lakens 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906). A 90% CI on a log-scale ratio against fixed relative limits is the regulatory standard in bioequivalence — [FDA 2001 guidance](https://www.hhs.gov/guidance/sites/default/files/hhs-guidance-documents/FDA/Statistical-Approaches-to-Establishing-Bioequivalence.pdf)

### Inferences
- **Sargent's procedure and TOST at the boundary.** Sargent's interval test, at its boundaries, behaves like a TOST-type test whose α and β you choose from curves rather than fixing α = 0.05. In his examples the chosen boundary user's risk (0.30–0.40) is far looser than TOST's 0.05. For a benchmark whose claim is "the simulator is faithful", the user-protective framing (TOST: H0 = not equivalent) is the more defensible headline. Sargent's risk curves are a good supplementary display.
- **Where the ±10% should come from.** Tie it to the benchmark's use rather than to convention. If the grading targets (p95 limits) are set with slack of s%, the simulator must be within less than s% for the oracle's pass/fail decisions to transfer. That is a practical-significance argument of the kind Law recommends.
- **A practical reporting set** (my recommendation, not taken from any one source):
  1. A paired trace-driven log-ratio per replication.
  2. A 90% CI of the mean log ratio over k replications or hosts.
  3. A TOST verdict at ±10%.
  4. A Sargent-style risk or OC curve showing the probability of acceptance against the true discrepancy for the achieved n, so that readers see the power.
  5. The between-host SD.

### Gaps
- No simulation-validation paper using TOST by name was found. Its absence is not proof that none exists; a WSC proceedings search for "equivalence test" could settle it.
- No guidance was found on numerical defaults for user's or builder's risk in simulation validation, beyond Sargent's examples and the statement that the user's risk must be small.

## Q5. Warm-up and minimum run duration for live GPU inference latency measurements, and whether start-up calibration differs from steady in-run service time

### Takeaway
MLPerf Inference fixes a 600 s minimum duration for the Server scenario, with Poisson arrivals. Minimum query counts come from binomial confidence arguments (57,344 queries suggested for a 95th-percentile target), and an early-stopping rule extends runs. MLPerf's rules say nothing about warm-up beyond "SUT starts up and signals readiness". Benchmark tools (vLLM, NVIDIA AIPerf) offer warm-up phases that are discarded: AIPerf's examples use 10–200 requests or 30–60 s, and vLLM defaults to none. Start-up and steady state can differ, through JIT compilation, CUDA kernel compilation, lazy loading, connection set-up, and GPU clock behaviour: floating clocks, power throttling (notably on T4) and thermal throttling as temperature climbs. Calibrating service times at start-up and then validating in steady state therefore risks a systematic bias.

### Cited Findings
- **MLPerf duration.** The Server/Interactive scenario "Duration" is 600 seconds, and "Submitters may opt to run for longer"; Server arrivals are generated "using a Poisson distribution" — [MLPerf Inference rules §3 and §5.1](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
- **MLPerf query counts** (suggested minimums at 99% confidence):

  | Tail percentile | Margin | Queries | Rounded |
  |---|---|---|---|
  | 90% | 0.50% | 23,886 | 24,576 |
  | 95% | 0.25% | 50,425 | 57,344 |
  | 97% | 0.15% | 85,811 | 90,112 |
  | 99% | 0.05% | 262,742 | 270,336 |

  The counts were "selected to be sufficiently large to statistically verify that the system meets the latency requirements." Early stopping (App. A.4): once the minimum duration is met, compare the processed count q with the required n given the over-latency count t, and run n − q more queries if needed (d = 0, c = 0.99) — [MLPerf rules §3 and App. A](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
- **MLPerf warm-up and caching.** The rules contain no warm-up clause; §5.1 lists "SUT starts up and signals readiness", then "LoadGen starts clock". Caching of queries or results across queries is prohibited; caching values derived from input-tensor shapes is allowed — [MLPerf rules §5.1, §8.2 and §9.4](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
- **AIPerf warm-up.** Warm-up exists because "several 'cold-start' effects can pollute your measurements": JIT compilation of Python/PyTorch paths, KV-cache allocation, connection establishment, CUDA kernel compilation and lazy model loading. "Warmup metrics are discarded." The example settings are 10–200 requests (20 for minimal, 50 for general use) or 30–60 s durations — [NVIDIA AIPerf, warmup phase configuration](https://docs.nvidia.com/aiperf/tutorials/load-patterns-scheduling/warmup-phase-configuration)
- **vLLM warm-up.** `vllm bench serve` has `--num-warmups` (number of warm-up requests), with a default of 0 — [vLLM docs, bench serve (v0.17)](https://docs.vllm.ai/en/v0.17.0/cli/bench/serve/)
- **GPU clocks (TensorRT docs).** "By default, the GPU clock frequency is floating, meaning it sits idle when there is no active workload." Locked clocks give "more deterministic tactic selections", but "the average performance will not be as good." Power throttling is a concern "especially for GPUs with lower power limits, such as NVIDIA T4 and NVIDIA A2 GPUs". Thermal throttling shows as temperature "gradually increasing while the inference workload runs" until about 85 °C. NVIDIA recommends recording GPU status (`nvidia-smi dmon`) in parallel with the workload — [NVIDIA TensorRT 10.x docs, Hardware/Software Environment for Performance Measurements](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **T4 field report (anecdotal).** One user saw T4 performance degrade after about two hours under load and suspected thermal mitigation — [NVIDIA developer forum, "Clock/Performance of Tesla T4 on linux"](https://forums.developer.nvidia.com/t/clock-performance-of-tesla-t4-on-linux/208293)
- **Frequency drives kernel time.** Sinha et al. find that GPU frequency drives kernel duration (ρ ≈ −0.97), so clock or power state directly changes service time — [Sinha et al. 2022](https://arxiv.org/abs/2208.11035)

### Inferences
- **The 600 s MLPerf minimum and the ~57 k-query p95 count are a ceiling for your purposes.** They target ±0.25% on the percentile rank, which is far tighter than ±5–10% on the latency value. At 3–7 req/s, 57 k queries would take 2.3–5.3 hours. Five to ten replications of 5–10 min (about 900–4,200 requests each), paired trace-driven, are more cost-effective.
- **Warm-up exclusion.** Exclude at least the first 30–60 s, or the first ~50 requests (AIPerf-style), of each live run, plus anything before the GPU clock and temperature stabilize. The simulator already has a 60 s warm-up convention (`warmup_s`), and the live side should mirror it.
- **Logging and calibration.** Log `nvidia-smi dmon` (clocks, power, temperature) during each run, so that throttling can be detected and either modelled or excluded.
- **Start-up calibration bias.** If the simulator's service-time profile was calibrated from short start-up microbenchmarks, it may be biased against in-run service times in either direction:
  - faster at start-up, if the GPU is cool and boosting;
  - slower at start-up, from JIT, autotuning or cold caches.

  Recalibrate from service times measured inside the steady part of the validation runs, or at least compare the two. This is inference from the cited mechanisms; no source quantifying the start-up versus steady gap for T4/L4 inference was found.

### Gaps
- No primary source was found that quantifies start-up versus steady-state service time for small-batch inference on T4/L4, nor the time to clock and thermal steady state on Modal-hosted GPUs.
- The TensorRT page fetched is the archived 10.x version; the "latest" URL returned 404. The current wording may differ.
- No TensorRT-LLM or vLLM documented guidance was found on minimum run duration for latency percentiles.

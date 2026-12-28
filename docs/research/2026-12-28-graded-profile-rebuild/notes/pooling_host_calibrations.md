# Pooling per-host service-time calibrations into one shipped profile table per GPU

Scope: statistically sound ways to turn k per-host (per-container) measured service-time tables h_j(b), j = 1..k (k = 3–13 per GPU, about 16 batch sizes) into what CapacityBench's deterministic simulator ships and grades with. The five key questions from the brief are below. Sources were read directly where noted; where only an abstract or search excerpt was available, that is said.

Context from the brief (not re-verified here): with each host's own in-run table the simulator matched measured p95 within ±10% on 31 containers. With the shipped table, errors reached about 10% (A10 simulated too slow; T4, L4 and L40S simulated too fast at higher load).

## 1. Random-effects / hierarchical estimation of a per-batch-size curve across a few hosts

### Takeaway
The standard model is a one-way random-effects model: host j's curve = population curve + host effect + measurement noise. With k = 3–13, the population mean is estimable, but the between-host variance τ² is poorly determined, especially at k < 5. Small-k corrections (Hartung–Knapp–Sidik–Jonkman (HKSJ), REML with Kenward–Roger) or a Bayesian model with a weakly informative half-t prior on τ are the documented remedies. None of them makes k = 3 informative about τ.

### Cited Findings
- The simulation input-uncertainty literature uses this exact model. The output under input model F̂_i is Y_j(F̂_i) = µ(F̂_i) + ε_ij. The paper calls this "a random-effects model … because the mean term µ(F̂_i) is random", and characterises input uncertainty as σ_I² = Var[µ(F̂_i)]. It also notes that point estimates and CI endpoints of a variance component can come out negative, "This problem is not unique to our setting; it arises in all random-effects analysis", and truncates them at 0 — [Ankenman & Nelson, "A Quick Assessment of Input Uncertainty", WSC 2012](https://www.informs-sim.org/wsc12papers/includes/files/con475.pdf)
- In the same paper, the CI for the variance ratio relies on normality of both the random effect and the noise. The paper also does not assume E[µ(F̂)] = µ(F_X): "even if F̂ is an unbiased estimator for F_X this does not guarantee E[µ(F̂)] = µ(F_X)" — [Ankenman & Nelson, WSC 2012](https://www.informs-sim.org/wsc12papers/includes/files/con475.pdf)
- In meta-analysis, the conventional random-effects interval, whether fitted by REML or DerSimonian–Laird (DL), "leads to too many significant results or overly precise confidence intervals" — [Partlett & Riley 2017, Stat Med (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5157768)
- At high heterogeneity, the Hartung–Knapp confidence interval for the mean covers well for k ≥ 5 (95.1–95.4%), while the conventional interval reaches only 82.1% at k = 3 — [Partlett & Riley 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5157768)
- HKSJ gives more adequate error rates than DL, especially with few studies, but needs extra caution with ≤ 5 studies of very unequal size. The median meta-analysis in their survey of 22,453 had only 3 studies — [IntHout, Ioannidis & Borm 2014, BMC Med Res Methodol](https://pmc.ncbi.nlm.nih.gov/articles/PMC4015721/)
- Standard HKSJ can be anticonservative in some few-study settings. A modified, more conservative Knapp–Hartung variant was proposed — [Röver, Knapp & Friede 2015 (arXiv)](https://pdf.arxiv.org/pdf/1508.01227)
- For multilevel models with few level-2 units, simulation studies recommend REML with the Kenward–Roger correction (secondary summaries of McNeish & Stapleton's work; original articles not retrieved) — [PMC6425096](https://pmc.ncbi.nlm.nih.gov/articles/PMC6425096); [Cambridge few-clusters paper](https://www.cambridge.org/core/product/B2328D08B0BB80C2A113DDCC52C4DD1D/core-reader)
- For Bayesian hierarchical models, Gelman recommends a half-t (half-Cauchy, ν = 1) prior on the group-level SD over inverse-gamma(ε, ε). The posterior under inverse-gamma is sensitive to ε and becomes improper as ε → 0 — [Gelman 2006, Bayesian Analysis](https://doi.org/10.1214/06-BA117A); support in [Polson & Scott (arXiv 1104.4937)](https://arxiv.org/pdf/1104.4937). Later, Gelman is cited as preferring a half-t with ν = 4 and scale 1, because the half-Cauchy's heavy tails cause MCMC problems — [Brehm et al. 2021 (arXiv 2108.12045)](https://ar5iv.arxiv.org/html/2108.12045)
- Kalibera & Jones model benchmark variation as nested random levels and estimate each level's variance with unbiased estimators. They state that "repetition must be done at the highest level that has random variation to avoid bias", and that repetition at lower levels "is purely for optimisation of the experimental time … never needed for correctness" — [Kalibera & Jones, "Rigorous Benchmarking in Reasonable Time", ISMM 2013 (full text read)](https://kar.kent.ac.uk/id/document/3127886)

### Inferences
- In CapacityBench terms the levels are: GPU type (fixed effect) > host/container (random, the top random level) > batches within a host (noise). Each host's in-run calibration already averages many batches, so within-host noise per h_j(b) is probably small next to host-to-host spread. The pooling problem is therefore mostly about τ², which k = 3–13 pins down poorly.
- A full random-effects model per batch size (16 separate τ²(b)) would waste the few hosts. A more parsimonious structure is a multiplicative host-speed model: log h_j(b) = log h₀(b) + u_j + e_jb, with u_j ~ N(0, τ²). That is one random effect per host, shared across b. It pools all 16 batch sizes to estimate u_j, and needs only one τ per GPU. Its check: residuals e_jb should show no host × b pattern. If they do, a two-parameter host effect is needed, for example on intercept and slope in h = a + c·b, and a 2×2 covariance from k = 3 hosts will not be estimable. This is an inference, not taken from a source.
- Partial pooling across GPU types (a common prior on log τ for all five GPUs) is a defensible way to stabilise the k = 3 GPUs. It assumes host heterogeneity is of similar size across GPU types, and that assumption should be disclosed.

### Gaps
- I found no peer-reviewed source on hierarchical pooling of GPU or batch service-time curves specifically. The methods above are borrowed from meta-analysis, multilevel modelling and simulation input analysis.
- The Kenward–Roger and McNeish–Stapleton results came from secondary summaries; the originals were not read.

## 2. Which summary to ship for a p95-latency SLO grader: mean host, median host, a conservative quantile, or a predictive mixture

### Takeaway
If containers in production land on hosts drawn from the host population, the target is p95 of the pooled request-latency distribution across those hosts. Queueing delay is increasing and convex in service time. So a single "average host" table biases simulated p95 low near saturation (a Jensen effect). A high-quantile host biases it high and makes the oracle too expensive. Only a predictive mixture, where each simulated container draws a host from the fitted or empirical host distribution, targets the right quantity. The price is a host-draw dimension that has to be seeded deterministically.

### Cited Findings
- In a GI/G/1 queue, the stationary waiting-time distribution increases in convex order as the service-time distribution becomes more variable (Stoyan). The multi-server extension fails in general: Ross (1978) and Wolff (1977) gave counterexamples, though it holds for some other congestion measures in GI/G/s (abstract only) — [Whitt, "The effect of variability in the GI/G/s queue", J. Appl. Prob.](https://cambridge.org/core/journals/journal-of-applied-probability/article/abs/effect-of-variability-in-the-gigs-queue/67E2FD8BA0EFEED7B9FDD0A5A152F27A)
- The abstract says keeping the latency tail low gets harder with scale and with utilisation. "Temporary high latency episodes" that are unimportant in moderate systems "may come to dominate overall service performance at large scale" (abstract only) — [Dean & Barroso, "The Tail at Scale", CACM 2013](https://research.google/pubs/pub40801/)
- Simulation output under estimated inputs is biased in general when the output is nonlinear in the input: E[µ(F̂)] ≠ µ(F_X) even for an unbiased F̂ — [Ankenman & Nelson, WSC 2012](https://www.informs-sim.org/wsc12papers/includes/files/con475.pdf)
- Meta-analysis distinguishes the mean effect from the spread of true effects. A summary of the mean alone "is insufficient", estimating τ² is just as important, and a prediction interval for a new study's effect is proposed — [Higgins, Thompson & Spiegelhalter 2009, JRSS A](https://pmc.ncbi.nlm.nih.gov/articles/PMC2667312)
- Uncertainty-analysis practice runs a nested two-loop scheme: epistemic parameters, which are fixed but poorly known, are sampled in the outer loop, and aleatory variables, which are inherent randomness, are simulated in the inner loop. The difficulty arises "when uncertain input variables are arbitrarily characterized as either aleatory or epistemic" — [Helton et al., Sandia SAND reports (OSTI)](https://www.osti.gov/servlets/purl/1122619); [Waterloo NSERC chair, Uncertainty Analysis](https://uwaterloo.ca/nserc-chair-risk-based-life-cycle-management-engineering-systems/research-program/project-highlights/uncertainty-analysis)
- Leitner & Cito's study of four public IaaS clouds found hardware heterogeneity "less prevalent" than earlier work reported, a dramatic multitenancy effect for some providers, and no clear time-of-day or day-of-week effect. They recommend targeted benchmarking for the specific use case — [Leitner & Cito, "Patterns in the Chaos", ACM TOIT 2016 (arXiv 1411.2429)](https://arxiv.org/abs/1411.2429)

### Inferences
- Host-to-host speed difference is **aleatory** from the benchmark's point of view. A Modal container lands on whatever host it gets, and a real deployment with several containers sees a mix of hosts. The faithful simulator therefore draws a host per container, which is the inner loop. Uncertainty about the host distribution itself (τ², or which k hosts were seen) is **epistemic**, the outer loop of question 4.
- Jensen argument: at fixed arrival rate, mean queueing delay grows like ρ/(1−ρ) in utilisation ρ ∝ h, which is increasing and convex. For random host speed s, E[delay(s·h₀)] ≥ delay(E[s]·h₀). A mean-host table therefore underpredicts p95 at higher load, where the convexity is strongest. This matches the observed "sim too fast at higher load" sign for T4, L4 and L40S if their shipped tables sat near the fast or typical host. The A10 "too slow" error fits a shipped table taken from a slower-than-typical host. Both readings are hypotheses to check against the 31-container data, not established facts.
- Pooled p95 is not the mean of per-host p95s. The grader's nearest-rank p95 is taken over all requests, and requests are spread across containers on different hosts. So the mixture has to be simulated request by request. Combining per-host simulated p95s after the fact gives the wrong quantity.
- Median-host shares the mean-host bias. It is only more robust to one outlier host, which matters at k = 3.
- A conservative quantile host (for example the 80th-percentile host) puts every container on a slow host. That overstates p95 for multi-container configs, raises the oracle's cost, and rewards over-provisioning. It is defensible only if the benchmark explicitly defines the SLO as "must hold on a bad host draw", and if so, it should say so.
- For grading determinism (AGENTS.md rule 6), make the host draw for container n a function of the trace seed, for example a sub-stream of `np.random.default_rng(seed)`. The oracle search, the validation seeds and the held-out seeds then each get their own host draws. A config that passes only through lucky draws is filtered by the 4-of-5 rule. This also keeps held-out host draws unseen by the agent.

### Gaps
- I found no source that derives the p95 bias of a mean-parameter queueing simulation against a mixture-of-servers simulation for batched servers. The Jensen argument is my inference from convexity of delay in load. The multi-server convex-order counterexamples mean it is not guaranteed for every config.
- The Dean & Barroso and Leitner & Cito findings are from abstracts or summaries. Leitner & Cito studied CPU or VM performance on IaaS clouds, not GPU hosts on Modal.

## 3. A parametric curve h(b) = a + c·b, piecewise or isotonic fits, or per-b point estimates; monotonicity constraints

### Takeaway
With about 16 batch sizes and a strong physical prior (service time nondecreasing in b), fitting a low-dimensional curve per host, then pooling the curve parameters or a host-speed scale, is more stable than pooling 16 independent per-b means. Isotonic regression via the pool-adjacent-violators algorithm (PAVA) is the standard nonparametric fallback that enforces monotonicity. Centred isotonic regression (CIR) avoids the flat segments that plain PAVA produces.

### Cited Findings
- PAVA computes isotonic regression by pooling adjacent violators into their weighted average. It is the MLE under a monotone dose-response assumption, but produces flat segments, and small-sample interval estimates are weak — [Isotonic regression (overview)](https://en.wikipedia.org/wiki/Isotonic_regression); [Oron & Flournoy, Centered Isotonic Regression (arXiv 1701.05964)](https://arxiv.org/pdf/1701.05964)
- CIR gives estimates that are strictly increasing in the interior and "substantially better-performing estimates for small to moderate samples under most realistic situations" than plain isotonic regression — [Oron & Flournoy (arXiv 1701.05964)](https://ar5iv.labs.arxiv.org/html/1701.05964)
- Kalibera & Jones summarise performance differences as ratios of means, with CIs built at the top random level — [Kalibera & Jones ISMM 2013](https://kar.kent.ac.uk/id/document/3127886); extended in [Kalibera & Jones, "Quantifying Performance Changes with Effect Size Confidence Intervals" (arXiv 2007.10899)](https://ar5iv.labs.arxiv.org/html/2007.10899)

### Inferences
- Recommended order:
  1. Fit each host's table as a monotone curve, with h nondecreasing in b and, physically, per-request time h(b)/b nonincreasing. Use a + c·b if the residuals allow it, otherwise piecewise-linear with one knot (for example at the compute-bound transition), otherwise CIR.
  2. Pool hosts on log scale with the host-speed random effect from question 1.
  3. Ship h₀(b) plus the host-speed distribution, or the k empirical host scales.
- Per-b point estimates without constraints can produce a non-monotone h(b) by noise. That lets the oracle or the agent exploit a spurious "cheap" batch size, a grader-validity risk.
- A linear a + c·b is attractive for the simulator and the prompt, since it gives the agent a clean model. Shipping a fitted curve rather than raw measured points does need a goodness-of-fit check against the per-host p95 validation. A curve that fits mean service time but misses the curvature at large b will move p95 at high load.

### Gaps
- I found no peer-reviewed study of the functional form of batched-inference service time against batch size for rerankers on these GPUs. The form should be decided from the 31-container data itself.

## 4. Propagating host-to-host variance and estimation uncertainty into the simulation (input uncertainty) and reporting it

### Takeaway
The simulation literature handles uncertainty about the inputs themselves by resampling the input data: bootstrap, refit and re-simulate. It then reports a CI or variance decomposition that includes this input uncertainty, because ignoring it understates total error. With k hosts, the natural resampling unit is the host (a cluster bootstrap over hosts). With k = 3 such intervals are rough, and they should be reported as sensitivity bands, not precise CIs.

### Cited Findings
- "Input uncertainty" is the "frequently unrecognized, and rarely quantified, impact of using simulation input distributions that are estimated or 'fit' to a finite sample of real-world data". In Algorithm Quick, the analyst bootstraps the data b times, refits the input model each time, runs r replications per refit, and reports γ = √n·σ_I/σ, input uncertainty relative to simulation standard error. About b = 10 bootstraps is near-optimal for a fixed budget — [Ankenman & Nelson, WSC 2012 (full text read)](https://www.informs-sim.org/wsc12papers/includes/files/con475.pdf)
- "Ignoring either source of uncertainty underestimates the overall statistical error". A variance decomposition shows whether more simulation alone can reduce total uncertainty, or whether more real-world data is needed (abstract) — [Xie, Nelson & Barton, "Statistical Uncertainty Analysis for Stochastic Simulation" (arXiv 2011.04207)](https://arxiv.org/abs/2011.04207)
- Bootstrapping for input uncertainty goes back to Barton & Schruben (1993, 2001). Simulation CIs for queue waiting time that ignore input uncertainty can have poor coverage. Song & Nelson studied the variance bootstrap's consistency in a random-effects model. Lam's "cheap bootstrap" reduces the simulation effort the bootstrap needs. Shrinkage improves direct bootstrap resampling (search-result summaries) — [Xie, Nelson & Barton (arXiv 2011.04207)](https://arxiv.org/pdf/2011.04207); [NSF PAR entries](https://par.nsf.gov/servlets/purl/10470129)
- Song & Nelson's mean–variance effects metamodel decomposes overall input uncertainty into each input model's contribution from one diagnostic experiment. It works even when the response is nonlinear in the inputs (abstract) — [Song & Nelson 2015, IIE Transactions 47(9):893–909](https://ideas.repec.org/a/taf/uiiexx/v47y2015i9p893-909.html)
- For hierarchical data, the resampling scheme "should be dictated by the way the data were generated". Resampling only the top-level clusters is the "cluster bootstrap" (Field & Welsh 2007). There are arguments for sampling with replacement at the top level and without replacement below — [Loy & Korobova, lmeresampler, R Journal 2023](https://journal.r-project.org/articles/RJ-2023-015); [Vanderbilt biostat wiki](https://biostat.app.vumc.org/wiki/Main/HowToBootstrapCorrelatedData)
- Meta-analytic prediction intervals for a new unit's effect (θ̂ ± t_{k−2}·√(τ̂² + SE²)) cover poorly with few units. At k = 3 the conventional 95% PI overcovers (~99.6–100%), meaning it is too wide. At low heterogeneity with k = 7–10 it can drop to 86–90%. Accurate PIs need "at least five studies that are reasonably well balanced" — [Partlett & Riley 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5157768). A parametric bootstrap PI is reported to hold mean coverage even with three studies (search excerpt of a later review; not verified) — [search context, Higgins et al. follow-ups](https://pmc.ncbi.nlm.nih.gov/articles/PMC2667312)
- Kalibera & Jones build the final interval from top-level repetitions only: "The interval estimation … uses only estimates/data from the real experiments, so that the results are sound even if the variances change" — [Kalibera & Jones ISMM 2013](https://kar.kent.ac.uk/id/document/3127886)

### Inferences
- A concrete scheme for CapacityBench, with the outer loop epistemic and offline and the inner loop aleatory and shipped:
  - (a) Inner loop, in the grader: each container draws a host from the shipped host distribution, seeded from the trace seed.
  - (b) Outer loop, for reporting only: cluster-bootstrap the k hosts per GPU B times, about 10 per Ankenman & Nelson. For each resample, rebuild the shipped host distribution, re-solve the oracle and re-grade the stored agent answers. Report the spread of oracle cost, pass/fail flips and the headline score as an input-uncertainty band.
  - (c) Report γ-style input-uncertainty relative to trace-seed uncertainty. That shows whether more hosts or more traces would tighten results.
- Running the outer loop inside grading would make the grade non-deterministic and change the benchmark definition. Keep it as an offline sensitivity analysis disclosed in A9. This is consistent with AGENTS.md rules 6 and 14.
- With k = 3, a cluster bootstrap has only 10 distinct resamples (multisets of size 3 from 3), so its "CI" is coarse. Report the min–max over resamples, or a leave-one-host-out analysis (k refits), as a sensitivity range, and state k.

### Gaps
- I did not read the full Barton–Nelson–Xie, Lam cheap bootstrap or Song–Nelson texts. The claims about them are from abstracts and search summaries.
- I found no source on input-uncertainty analysis where the output is a pass/fail against an optimised oracle, which is a discontinuous functional. Bootstrap CIs for such functionals can behave badly, and this would need its own check.

## 5. How performance-modelling practice recommends summarising across machines

### Takeaway
Rigorous-benchmarking practice treats machines or executions as a random level. It repeats at the highest random level, summarises with the grand mean (or a ratio of means) with a CI built from that level, and reports variability, not only a point. Cloud studies recommend benchmarking the specific use case and reporting variation across instances. Neither tradition gives guidance on feeding the result into a tail-latency simulator. That step follows from the queueing argument in question 2.

### Cited Findings
- Kalibera & Jones: identify the levels with random variation, repeat at the highest such level, estimate per-level variances with unbiased estimators, and form the CI from the highest-level means. They warn that an earlier method's biased variance estimators made intervals too wide. They advise running about 20–30 repetitions per level in an initial experiment where possible — [Kalibera & Jones ISMM 2013](https://kar.kent.ac.uk/id/document/3127886)
- Kalibera & Jones (2020) give effect-size CIs for the ratio of mean execution times under a random-effects hierarchy (abstract) — [arXiv 2007.10899](https://ar5iv.labs.arxiv.org/html/2007.10899)
- Leitner & Cito propose 15 hypotheses on cloud performance variability and validate them on four providers. They find multitenancy, rather than hardware heterogeneity, the main source of variation for some providers, and recommend targeted, use-case-specific benchmarking — [arXiv 1411.2429](https://arxiv.org/abs/1411.2429); [UZH page](https://www.ifi.uzh.ch/en/seal/people/leitner/TOIT16.html)
- Duet benchmarking (running the compared systems simultaneously on the same instance) is a cloud-measurement design that cancels instance-level variation for comparisons (title and listing only) — [Bulej et al., "Duet Benchmarking" (arXiv 2001.05811)](https://arxiv.org/pdf/2001.05811)

### Inferences
- Benchmarking practice targets a mean with a CI, because it compares systems. A capacity simulator needs the distribution across hosts, because p95 depends on the mix. So "report the mean host" is the right benchmarking summary but the wrong simulator input.
- The 31-container validation run is a good fit for Kalibera & Jones's "initial experiment". Its per-level variances (between hosts, within host between batches) tell how many hosts per GPU a rebuild would need for a target precision on h₀ and τ, using their optimal-repetition formula with host spin-up cost as the top-level cost.
- Practical recommendation for what to ship, in order of preference:
  1. The pooled monotone base curve h₀(b) per GPU, plus the empirical set of k host scale factors (or a log-normal fit with partial pooling of τ across GPUs), with the simulator drawing a host per container from the trace seed.
  2. If the simulator must keep a single table per GPU, use the table that reproduces the mixture's p95 on the validation configs: a "p95-equivalent host", calibrated by simulation. Do not use the arithmetic mean host. Disclose that it is load-dependent.
  3. Always report k per GPU, the leave-one-host-out or cluster-bootstrap sensitivity of oracle cost and scores, and the ±10% per-host validation error as the floor of simulator fidelity.

### Gaps
- No source found on summarising GPU-host heterogeneity on Modal or other serverless GPU platforms. Whether host speed is persistent per physical host, per container or drifts over time is not in the literature and must come from the project's own data: for example, whether a container's calibration at its start predicts its speed later in the run.

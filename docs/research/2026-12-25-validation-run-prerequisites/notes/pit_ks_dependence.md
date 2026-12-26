# PIT/KS calibration tests with few, dependent or in-sample-calibrated PIT values: sizing the false-fail rate

Setting under study: about 54 PIT values u = F_sim(measured p95), 27 containers × 2 loads. Each F_sim is the empirical CDF of 200 simulated p95 replications, built from fresh Poisson arrivals and resampled jitter residuals. The pooled values get a one-sample KS test against U(0,1) at α = 0.05. Four threats to the null distribution: (a) in-run calibration; (b) i.i.d. resampling of autocorrelated jitter; (c) shared replication seeds (being changed); (d) the two loads of a container share a host.

Note on sources. Three PDFs were downloaded and their text was extracted and read in this session: Talts et al. 2018, the Rossi & Sekhposyan working paper and the Knüppel 2011 discussion paper. Section and table numbers quoted from them come from that text. A fourth PDF, a Sandia slide deck by Oberkampf & Ferson (SAND2007-7612C), was read the same way. For Ferson et al. 2008 the original CMAME paper was not reached; its definition is quoted through Ling & Mahadevan 2013 (arXiv 1206.5014, read in full). Hamill 2001 (403 from AMS), Gneiting et al. 2007, Dawid 1984, Diebold et al. 1998, Lilliefors 1967, Durbin 1973 and Babu & Rao 2004 were not opened. Statements about them are marked as resting on secondary sources or on well-known content, and are listed under Gaps where they are not verified.

The stylised Monte Carlo numbers in the inferences (marked **[own MC]**) were computed in this session by a throwaway script (`size.py`, numpy and scipy) that is not kept in the repository. They illustrate mechanisms. They are not a sizing of the CapacityBench pipeline itself.

## 1. What the PIT/calibration literature says, especially about dependence

### Takeaway
Uniformity of the PIT is the defining property of *probabilistic calibration*. Every classical test of it (KS, χ², Berkowitz LR) assumes the PIT values are independent. Under serial or cluster dependence these tests are mis-sized, and the forecast-verification and econometrics literatures have dependence-robust replacements:
- HAC moment tests (Knüppel 2015);
- HAC- or bootstrap-calibrated KS and Cramér–von Mises tests (Corradi & Swanson 2006; Rossi & Sekhposyan 2019);
- a χ² test with a long-run covariance matrix (Bröcker 2018).

The common message is that the KS statistic can be kept but its critical value must come from a distribution that reflects the dependence. Positive dependence makes the textbook critical value too small.

### Cited Findings
- **Origin of the PIT idea.** Knüppel's discussion paper says that, under correct density forecasts, the PITs of the realisations "yield the correct percentiles of the realizations, which then are uniformly distributed over the interval (0, 1), as noted by Dawid (1984) and Diebold et al. (1998)". It traces the idea back to Rosenblatt (1952). — [Knüppel 2011, Bundesbank DP 32/2011](https://bundesbank.de/resource/blob/703634/766e285ef812d86d49c02dd8033d7333/472B63F073F071307366337C94F8C870/2011-12-30-dkp-32-data.pdf)
- **When KS is valid.** Knüppel: "If the PITs are independent, they can be used directly for testing the calibration of density forecasts, employing, for example, the Kolmogorov–Smirnov test." For one-step-ahead forecasts the PITs should be both uniform and independent; Mitchell & Wallis (2011) call this "completely calibrated". — [Knüppel 2011](https://bundesbank.de/resource/blob/703634/766e285ef812d86d49c02dd8033d7333/472B63F073F071307366337C94F8C870/2011-12-30-dkp-32-data.pdf)
- **Serial correlation is unavoidable for multi-step forecasts.** Knüppel: "For multi-step-ahead forecasts, even optimal forecasts produce serially correlated forecast errors, and, thus, serially correlated PITs". He distinguishes three earlier approaches:
  - Corradi–Swanson Kolmogorov-type tests, whose critical values "are data dependent and therefore, have to be determined individually for each sample under study employing a block bootstrap method";
  - normality tests on inverse-normal transforms (INTs) that are robust to serial correlation (Bai & Ng 2005; Bontemps & Meddahi);
  - a Berkowitz-type LR test adapted to serial correlation.

  — [Knüppel 2011](https://bundesbank.de/resource/blob/703634/766e285ef812d86d49c02dd8033d7333/472B63F073F071307366337C94F8C870/2011-12-30-dkp-32-data.pdf)
- **Knüppel's raw-moment test** (published as JBES 33(2):270–281, 2015). It is "easy to implement, uses standard critical values, can include all moments regarded as important, and has correct asymptotic size". It has good size and power "if it is based directly on the (standardized) probability integral transforms". — [Knüppel 2011 abstract](https://bundesbank.de/resource/blob/703634/766e285ef812d86d49c02dd8033d7333/472B63F073F071307366337C94F8C870/2011-12-30-dkp-32-data.pdf); [EconPapers record, JBES 2015](https://econpapers.repec.org/RePEc:taf:jnlbes:v:33:y:2015:i:2:p:270-281)
- **Knüppel's Monte Carlo design and results:**
  - T = 50, 100, 200, 500, 1000; AR or MA parameter ρ ∈ {0, 0.5, 0.9}; quadratic-spectral kernel HAC (Andrews 1991); 200,000 null replications.
  - Tests on standardised PITs: "fairly contained" size distortions.
  - With T = 50 and strong persistence the actual sizes are "often being below 1 percent", that is, conservative.
  - Tests on INTs that use fourth moments: size distortions "can become huge". At T = 200, the α̂1234 and α̂01234 tests have actual sizes of 13–35%, depending on ρ.

  — [Knüppel 2011, §4 and Table 2 text](https://bundesbank.de/resource/blob/703634/766e285ef812d86d49c02dd8033d7333/472B63F073F071307366337C94F8C870/2011-12-30-dkp-32-data.pdf)
- **Corradi & Swanson (2006).** Kolmogorov-type conditional distribution tests, with the first-order validity of the block bootstrap shown "under dynamic misspecification and parameter estimation error". The limiting distributions are Gaussian processes whose covariance kernels "reflect dynamic misspecification and parameter estimation error". Published in J. Econometrics 133(2):779–806. — [IDEAS/RePEc working paper record](https://ideas.repec.org/p/rut/rutres/200311.html); [EconPapers J. Econometrics record](https://econpapers.repec.org/RePEc:eee:econom:v:133:y:2006:i:2:p:779-806)
- **Rossi & Sekhposyan (2019, J. Econometrics; working paper 2014).** They test calibration *at the estimated parameters*, not at pseudo-true values. Their stated advantage: "there is no need to correct the test statistics for parameter estimation error". At the one-step horizon the limit "is nuisance parameter free". Their KS-type (κ_P^CS) and Cramér–von Mises-type (C_P^CS) statistics have the following critical values (Table 1, Panel A; 1,000,000 Monte Carlo replications; r discretised on [0.01, 0.99] in steps of 0.05):

  | Statistic | 1% | 5% | 10% |
  |---|---|---|---|
  | κ (KS-type) | 2.25 | 1.51 | 1.19 |
  | C (CvM-type) | 0.74 | 0.46 | 0.35 |

  — [Rossi & Sekhposyan working paper, GWU](https://www2.gwu.edu/~forcpgm/RossiSekhposyan2014.pdf)
- **Rossi & Sekhposyan, size results (Table 2, nominal 5%, 5,000 replications):**
  - iid DGPs S1 and S2: empirical rejection 0.05–0.06 for P = 100–1000 and R = 50–200.
  - Serially correlated DGP S3 (MA(1)-type errors), with critical values simulated from a HAC covariance estimate: the KS-type test rejects 0.07–0.13 and the CvM-type test 0.04–0.07.
  - Their summary: the HAC-approximated tests "tend to over-reject in finite samples, although mildly".
  - The CvM statistic is consistently closer to nominal than KS under dependence.

  — [Rossi & Sekhposyan 2014, Table 2 and §5.1](https://www2.gwu.edu/~forcpgm/RossiSekhposyan2014.pdf)
- **Joint bands.** Rossi & Sekhposyan's KS test has a graphical form: plot the PIT ECDF against the 45° line with critical-value lines r ± √κ/√P. They note that "the confidence bands that we propose are joint, not pointwise". They describe their procedure as a formalisation of Diebold et al. (1998), and say that ignoring parameter-estimation error in Berkowitz-type LR tests "leads to size distortions … not only a small sample phenomenon, but persists asymptotically". — [Rossi & Sekhposyan 2014](https://www2.gwu.edu/~forcpgm/RossiSekhposyan2014.pdf)
- **Bröcker (2018, QJRMS 144(717):2666–2675)** on rank histograms under serial dependence:
  - For a reliable system at lead time L, the ranks are correlated only up to lag L − 1; at lead time 1 they are independent and the classical Pearson χ² test is valid.
  - In an autoregressive example that is reliable by construction, at lead time 10, the classical test gave p = 0.0019.
  - Over 1,000 resamples (400 time points) the classical test's p-values were "evidently concentrated at too low values", that is, it over-rejects.
  - The corrected statistic t = dᵀΥ_N⁻¹d is referred to χ²_κ, where Υ_N sums the autocovariances of the bin-count contrasts up to lag L − 1. Its p-values were uniform (KS p = 0.6876).

  — [Bröcker 2018, arXiv 1804.05770](https://ar5iv.arxiv.org/html/1804.05770); [Reading repository record](https://reading-clone.eprints-hosting.org/78201)
- **Hamill (2001, MWR 129:550–560).** Per secondary records:
  - a flat rank histogram does not imply reliability, because a conditionally miscalibrated system can produce one;
  - a U shape can reflect conditional bias, not only too little spread;
  - a formal uniformity test needs samples far enough apart in time and space to be treated as independent.

  — [scores library rank-histogram tutorial](https://scores.readthedocs.io/en/latest/tutorials/Rank_Histogram.html); [synapsesocial record of Hamill 2001](https://synapsesocial.com/papers/W2069821006); [Marzban et al., rank histogram paper](https://faculty.washington.edu/marzban/rankhist.pdf)
- **Low power of the χ² flatness test.** Jolliffe & Primo (2005) note that it spreads its power thinly and is weak against specific departures such as bias or over- or under-dispersion. They propose decomposing χ² into components for specific departures. — [summary via search; Jolliffe & Primo 2005 record](https://data.zhenzhi.com/details/1/887281762)
- **Discrete PITs.** For discrete or count predictive distributions, Czado, Gneiting & Held (Biometrics 65(4):1254–1261, 2009) introduced a non-randomised PIT histogram as an alternative to the randomised PIT. Under calibration it is uniform; under-dispersed predictions give U shapes and bias gives skew. — [surveillance R package `pit()` docs](https://rdrr.io/pkg/surveillance/man/pit.html)

### Inferences
- **(d), the shared host, is a cluster-dependence problem.** The pooled sample is 27 clusters of 2, not 54 independent values. Every robust method above deals with dependence by changing the reference distribution: HAC, block bootstrap, a long-run covariance or a model-based bootstrap. None pretends the effective n is 54. For clusters, the natural analogues are a **cluster (container-level) bootstrap**, or a **model-based (parametric) bootstrap** that regenerates the pair jointly.
- **(c), shared seeds, is a cross-sectional dependence.** It is analogous to the "common component" that makes all PITs move together. Moving to distinct seeds per run removes it, so the planned change is the right one.
- **(b) and (a) are not dependence among the u values. They are bias in F_sim.** In forecast-verification language, (b) gives an under-dispersed predictive (U-shaped PIT) and (a) gives an over-dispersed or in-sample-fitted predictive (hump at 0.5). These are exactly the shapes Talts et al. and Czado et al. describe as miscalibration. A KS test on a correctly structured simulator can therefore fail because of the *validation pipeline*, not the simulator. The pipeline has to be sized as a whole.
- **Under dependence, use CvM or AD rather than KS.** The Rossi–Sekhposyan results (KS-type 7–13% versus CvM-type 4–7% under the same dependence) suggest that quadratic EDF statistics hold size better than the sup statistic once the critical values are approximated. This favours Cramér–von Mises or Anderson–Darling over KS for a pooled test.

### Gaps
- **Not read in the original:**
  - Hamill 2001: the AMS page returned 403, so the exact wording on χ² and spatial correlation is not verified.
  - Dawid 1984 (JRSS A 147:278–292).
  - Diebold, Gunther & Tay 1998 (Int. Econ. Rev. 39:863–883), including the exact statement about iid U(0,1) for one-step PITs and their graphical-plus-correlogram recommendation. It is cited here only through Knüppel and Rossi–Sekhposyan.
  - Gneiting, Balabdaoui & Raftery 2007 (JRSS B 69:243–268), with its definitions of probabilistic, exceedance and marginal calibration and the "maximise sharpness subject to calibration" paradigm. No page was fetched.
- **Bröcker's other papers.** His papers on reliability diagrams (Bröcker & Smith 2007, Weather and Forecasting) and the 2020 stratified rank histogram paper (with Ben Bouallègue, QJRMS) were not read.
- **No figure for size under clustering.** I found no published simulation of KS size under the *cluster-of-two* structure. All the published results concern serial dependence.

## 2. Estimating parameters on the same data: the Lilliefors/Durbin problem and its remedies

### Takeaway
When the reference distribution's parameters are fitted to the data being tested, the KS statistic is stochastically *smaller* than under the textbook null. The textbook critical values are then conservative (they under-reject) for a correct model, and the test loses power. The null depends on the family and the estimator (Durbin 1973). The standard remedies are:
- tabulated corrected critical values (Lilliefors 1967, Stephens 1974);
- a parametric bootstrap that refits on every bootstrap sample (Babu & Rao 2004);
- a bias-corrected nonparametric bootstrap;
- for dependent data, a block bootstrap (Corradi & Swanson 2006; arXiv 2511.05733).

In-run calibration of a *simulator* is a more extreme version: the effect on PIT values can go either way, and only a full re-run of the pipeline on synthetic data sizes it.

### Cited Findings
- **Lilliefors (1967).** "On the Kolmogorov-Smirnov Test for Normality with Mean and Variance Unknown", JASA 62(318):399–402. Mean and variance are estimated from the sample, and the maximum ECDF-to-fitted-CDF gap is compared against Monte Carlo critical values that are smaller than the KS ones. A corrected table was published in 1986, and Molin & Abdi (1998) report new values with relative error about 10⁻² from the older ones. — [Wikipedia: Lilliefors test](https://en.wikipedia.org/wiki/Lilliefors_test); [Molin & Abdi 1998 technical report](https://luk.tsipil.ugm.ac.id/jurnal/freepdf/MolinAbdi1998-LillieforsTechReport.pdf); [R KScorrect::LcKS docs](https://search.r-project.org/CRAN/refmans/KScorrect/html/LcKS.html)
- **Babu & Rao (2004).** "Goodness-of-fit tests when parameters are estimated", Sankhyā 66:63–74. They show that the bootstrap consistently estimates the null distributions of KS and CvM statistics with estimated parameters, for both the parametric and the nonparametric bootstrap. The nonparametric version needs a bias correction. — [IAS repository record](https://repository.ias.ac.in/71910)
- **The bias term.** With θ replaced by θ̂_n, the empirical process √n(F_n(x) − F(x; θ̂_n)) picks up a bias term relative to the Brownian bridge, and Babu & Rao's correction targets it. A 2025 paper extends this to a nonparametric **block** bootstrap for KS on stationary serially dependent data with unknown parameters. Its abstract says that for dependent data "only a parametric bootstrap with a working serial dependence structure has been developed". — [arXiv 2511.05733](https://arxiv.org/abs/2511.05733)
- **Standard references.** Kojadinovic & Yan (2012) list Romano (1988), Stute et al. (1993) and Babu & Rao (2004) as the standard references for parametric-bootstrap goodness of fit. They propose a faster multiplier ("weighted") bootstrap for large samples. — [arXiv 1202.5682](https://arxiv.org/pdf/1202.5682)
- **Estimated parameters under the null.** Corradi & Swanson's block-bootstrap limits explicitly include parameter-estimation error. — [Corradi & Swanson, IDEAS record](https://ideas.repec.org/p/rut/rutres/200311.html)
- **An alternative: put estimation into the null.** Rossi & Sekhposyan redefine the null as calibration of the model *together with its estimation procedure and window*. Then no correction is needed, and standard (simulated) critical values apply at h = 1. — [Rossi & Sekhposyan 2014](https://www2.gwu.edu/~forcpgm/RossiSekhposyan2014.pdf)

### Inferences
- **Which way (a) pushes the PITs.** If the service-time table, gap and jitter are fitted on the very run whose p95 is scored, F_sim is centred on the run's own realised behaviour. With 200 replications this pulls u toward the centre (a "Lilliefors" effect, over-dispersed relative to the in-sample truth). KS then under-rejects for mild pull and *rejects* for strong pull, because a hump at 0.5 is itself non-uniform. Which happens depends on how much of the p95's run-to-run variability the in-run fit absorbs. No table covers this case. It is a non-standard estimator inside a stochastic simulator.
- **Size the whole pipeline.** The Babu–Rao and Rossi–Sekhposyan logic applies: either (i) bootstrap the whole pipeline, refitting on each synthetic run (parametric bootstrap with re-calibration), or (ii) define the null to include the in-run calibration, and get critical values by simulating that pipeline under a "true" simulator. Both reduce to the synthetic-data study in section 4.
- **Option: cross-fitting.** Calibrate on one load and score the other, or calibrate on the first half of the run and score the p95 of the second half. This removes the in-sample dependence at the source, as hold-out validation does in V&V. It is the cleanest remedy if the run is long enough.

### Gaps
- **Durbin 1973 not read.** "Weak convergence of the sample distribution function when parameters are estimated", Ann. Statist. 1:279–290 was not fetched, so no exact statement of its Gaussian-process limit is given.
- **No corrected critical values quoted.** The widely quoted large-n Lilliefors 5% critical value, D ≈ 0.886/√n against 1.358/√n for the fully specified case, could **not** be confirmed in a fetched source in this session. Stephens' (1974, JASA) modified-statistic tables were not fetched either.
- **No precedent for simulator calibration.** I found no paper that treats in-run calibration of a discrete-event or queueing simulator, followed by PIT scoring on the same run.

## 3. Ferson–Oberkampf–Ginzburg u-pooling and area metric; simulation-based calibration (SBC)

### Takeaway
u-pooling is exactly the CapacityBench construction:
1. compute u_i = F_i(y_i) for each experimental condition;
2. pool;
3. compare the ECDF of the pooled u's with U(0,1).

Ferson et al. score that comparison with an *area* metric (L1, a Wasserstein-1 analogue), deliberately not with a p-value. The method has no built-in significance threshold, and that is a known weakness; it assumes the u_i are independent draws.

SBC (Talts et al. 2018) is the Bayesian-workflow analogue: rank statistics are uniform on {0, …, L} under correctness. Its authors document two problems this setting shares:
- **discreteness:** L + 1 possible values, and boundary ties;
- **autocorrelation:** correlated draws produce spikes at the extreme ranks, which mimic under-dispersion.

Their fixes are binning (N/B ≈ 20), 99% binomial bands, thinning to independent draws, and ECDF-difference plots with simultaneous bands (Säilynoja et al. 2022).

### Cited Findings
- **The area metric.** Ferson, Oberkampf & Ginzburg (2008), "Model validation and predictive capability for the thermal challenge problem", CMAME 197(29–32):2408–2430, doi:10.1016/j.cma.2007.07.030. For each experimental combination, u_i = F^m_{x_i}(y^D_i). If the data come from the model output's distribution, the u_i are a random sample from U(0,1), and the metric is d = ∫₀¹ |F_u − S_u| du, with F_u the ECDF of the pooled u's. — [Ling & Mahadevan 2013, "Quantitative model validation techniques: new insights", arXiv 1206.5014 (RESS)](https://arxiv.org/pdf/1206.5014)
- **Limitations of the area metric.** Ling & Mahadevan:
  - it cannot be used for deterministic model output;
  - it reflects directional bias (all u_i < 0.5 if the observations sit below the predicted means);
  - it "lacks a direct interpretation of model acceptance threshold, i.e., it is not clear how to set up an appropriate threshold to decide when one should reject/accept a model … a disadvantage".

  — [arXiv 1206.5014](https://arxiv.org/pdf/1206.5014)
- **Sandia framing.** Oberkampf & Ferson (SAND2007-7612C) list classical "hypothesis testing" among the existing approaches, in which "mismatch is measured by a probability value". Their approach instead aims at "objectively measuring mismatch between [CDFs]" in "the units of the system response quantity". It supports "comparison between simulation and experiment with as few as one sample each" and "pooling of comparisons from dissimilar system response quantities", back-transforming pooled u values through an appropriate CDF into physical units. — [Oberkampf & Ferson 2007, SAND2007-7612C (OSTI)](https://www.osti.gov/servlets/purl/1146321)
- **Later development.** The journal follow-up is Ferson & Oberkampf (2009), "Validation of imprecise probability models", Int. J. Reliability and Safety 3(1):3–22, which extends the metric to p-boxes. — [Ling & Mahadevan reference list](https://arxiv.org/pdf/1206.5014); [REC 2008 conference version](https://www.rec.ce.gatech.edu/rec2008/documents/REC08_Paper_Ferson_000.pdf)
- **The SBC theorem** (Talts et al. 2018, arXiv 1804.06788). For θ̃ ~ π(θ), ỹ ~ π(y|θ̃) and L posterior draws, the rank statistic "will be uniformly distributed across the integers [0, L]". — [Talts et al. 2018](https://arxiv.org/pdf/1804.06788.pdf)
- **Discreteness.** Talts et al. on the Cook–Gelman–Rubin quantile q = (1/L)Σ I[θ_l < θ̃]: it "is fundamentally discrete, taking one of L + 1 evenly spaced values on [0, 1]. This discretization causes artifacts … and it requires some continuity corrections for the finite instances where the estimated CDF value equals 0 or 1." — [Talts et al. 2018, §3](https://arxiv.org/pdf/1804.06788.pdf)
- **Dependence.** Talts et al.: "autocorrelation in the simulations creates dependence in the estimated CDF values and modifies the distributions of test statistics that were worked out implicitly assuming independence". On smoothing: "we have found no exact proofs of distribution for these continuous estimators". — [Talts et al. 2018, §3](https://arxiv.org/pdf/1804.06788.pdf)
- **Bands and binning.**
  - Histograms span the L + 1 values, with a gray band from the 0.005 to the 0.995 quantile of Binomial(N, 1/(L + 1)): "under uniformity we expect that, on average, the counts in only one bin in a hundred will deviate outside this band".
  - For small N, bin the ranks; "keeping N/B ≈ 20 lead to a good trade-off".
  - Choose L + 1 divisible by a power of 2, for example L = 1023.

  — [Talts et al. 2018, §4.1](https://arxiv.org/pdf/1804.06788.pdf)
- **Effect of correlated draws.** These "cluster relative to the proceeding prior sample, biasing the ranks to extremely small or large values". The 8-schools example without thinning shows "large spikes at L = 100". The remedy is to thin by ⌈N/N_eff⌉ (first by 2 if N_eff > N). This "is sufficient to remove the autocorrelation artifacts", while Geyer-style truncation gave no significant extra benefit. — [Talts et al. 2018, §4.2, §5.1, §6.2](https://arxiv.org/pdf/1804.06788.pdf)
- **Interpretation, and scale.** Following Anderson (1996) and Hamill (2001), the *shape* of the deviation diagnoses bias or mis-dispersion. The experiments used L = 100 and N = 10,000, or N = 1000 in §6.4. They also recommend ECDF and ECDF-minus-uniform plots for small deviations at the extreme ranks. — [Talts et al. 2018, §4.2, §5.2, §6, Fig. 8](https://arxiv.org/pdf/1804.06788.pdf)
- **Säilynoja, Bürkner & Vehtari (2022, Stat. Comput. 32(2)).** Simultaneous confidence bands for the whole ECDF of PIT values under (discrete) uniformity, with binomial pointwise intervals adjusted to joint coverage, and an extension to multi-sample comparison. Intended for SBC, including the case where the reference is only a finite sample. — [arXiv 2103.10522](https://arxiv.org/abs/2103.10522); [Springer](https://link.springer.com/article/10.1007/s11222-022-10090-6)

### Inferences
- **What 200 replications do.** With M = 200 and F_sim the ECDF of the replications, u ∈ {0, 1/200, …, 1}. A run whose measured p95 falls outside all 200 simulated p95s gets u exactly 0 or 1, and KS with scipy's continuous null treats such ties naively. The fix is the SBC or Czado convention: use the rank r ∈ {0, …, M} and the randomised PIT u = (r + V)/(M + 1) with V ~ U(0,1), or test discrete uniformity on {0, …, M} directly. With n = 54, the 1/201 grid is fine compared with the KS resolution (critical D at 5% ≈ 0.18), so discreteness by itself matters little. **[own MC]** below confirms this. Boundary ties are the real issue: they are a symptom of an under-dispersed F_sim, as in (b).
- **Threat (b) is the simulator analogue of autocorrelated MCMC draws.** Resampling autocorrelated jitter i.i.d. understates the run-to-run variance of p95, which pushes u toward 0 and 1. The SBC-style remedy is a *block* bootstrap of the jitter residuals (stationary or moving block), so that the simulated p95 carries the right long-run variance. This is analogous to thinning to effective independence.
- **The area metric needs a threshold.** Its significance can only be assessed by simulating its null distribution: n i.i.d. U(0,1) values, or better, the pipeline's own synthetic null. Otherwise the threshold is arbitrary. For i.i.d. data the area metric is a Wasserstein-1 / L1 EDF statistic and closely related to CvM. The same caveats about dependence apply.

### Gaps
- **Ferson et al. 2008 not read in the original.** I could not confirm whether the CMAME paper discusses independence of the u_i, or a significance test for the pooled values, beyond the secondary summary.
- **SBC numbers not checked in the paper.** The exact Säilynoja et al. band algorithm and its recommended number of evaluation points were not extracted from the paper.

## 4. Sizing the false-fail rate offline with synthetic runs from the simulator

### Takeaway
There is direct precedent for the approach: generate "measured" runs from the simulator itself, apply the identical pipeline, record the rejection rate.
- It is what SBC is: self-consistency, with the generating model equal to the fitted model.
- It is how Rossi & Sekhposyan, Knüppel and Bröcker establish size.
- It is the parametric-bootstrap principle of Babu & Rao.

Typical replication counts:
- Rossi & Sekhposyan: 5,000 for size, 1,000,000 for critical values.
- Knüppel: 200,000 for size, 10,000 for power.
- Bröcker: 1,000 resamples.
- SBC: N = 1,000–10,000.

At a 5% nominal level, N synthetic validation studies give a Monte Carlo standard error of √(0.05 × 0.95 / N):

| N | Standard error |
|---|---|
| 1,000 | 0.69 pp |
| 2,000 | 0.49 pp |
| 10,000 | 0.22 pp |

### Cited Findings
- **Replication counts, by study.**
  - Rossi & Sekhposyan: size tables from 5,000 Monte Carlo replications; critical values from 1,000,000. — [Rossi & Sekhposyan 2014, Tables 1–2 notes](https://www2.gwu.edu/~forcpgm/RossiSekhposyan2014.pdf)
  - Knüppel: N = 200,000 null replications, "a 95% interval … width of about 0.001" at a 5% nominal level, with a maximum width of 0.002. Power uses 10,000 replications, giving a maximum 95% half-width of 0.01. — [Knüppel 2011, §4 and fn. 25–26](https://bundesbank.de/resource/blob/703634/766e285ef812d86d49c02dd8033d7333/472B63F073F071307366337C94F8C870/2011-12-30-dkp-32-data.pdf)
  - Bröcker: 1,000 Monte Carlo resamples of a reliable-by-construction system to show the classical test's p-values concentrate low and the corrected test's are uniform. — [Bröcker 2018](https://ar5iv.arxiv.org/html/1804.05770)
  - Talts et al.: SBC is self-consistency testing by construction. Data are simulated from the model and the identical inference is re-run, with N = 10,000 (or 1,000) replications and L = 100. — [Talts et al. 2018, §6](https://arxiv.org/pdf/1804.06788.pdf)
- **Parametric bootstrap with refitting.** Babu & Rao justify the "simulate from the fitted model, refit, recompute the statistic" bootstrap for KS and CvM with estimated parameters. — [IAS repository record](https://repository.ias.ac.in/71910)

### Inferences
- **Recipe for the offline study.** Each synthetic "validation study" reproduces the real one end to end.
  1. For each of the 27 containers × 2 loads, draw a pseudo-measured run from the simulator under the fitted parameters. Use a block-bootstrapped or AR-fitted jitter process, not i.i.d., so that the synthetic truth has the autocorrelation the real system has.
  2. For the two loads of one container, induce the host-sharing dependence: draw a shared host effect, using the empirical between-load correlation of the residuals.
  3. Re-run the in-run calibration on that synthetic run.
  4. Build F_sim from 200 fresh-seed replications.
  5. Compute u, pool the 54 values, and apply the identical test.

  The fraction of studies rejected is the false-fail rate. Repeat the whole study with at least 1,000 replications (SE 0.69 pp; 95% CI about ±1.35 pp) and preferably 2,000 (SE 0.49 pp). Use 10,000 only if the threshold is read off the synthetic null distribution and its 95th-percentile quantile must be stable.
- **Cost.** One synthetic study costs 54 × (1 calibration + 200 replications) simulator runs, that is 54 × 201 ≈ 10,854 runs. N = 1,000 studies means about 1.1 × 10⁷ simulator runs. If that is too costly, calibrate once per synthetic study and cut replications only for the sizing (for example M = 100), then check that the rate is stable at M = 200 with a few hundred studies.
- **The same study gives an exact threshold.** If the observed rate departs from 5%, store the synthetic null distribution of the pooled statistic and use its 95th percentile as the critical value: a Monte Carlo test (Barnard/Besag style). That gives a test of exact size *under the model's own dependence and calibration effects*.
- **Also run power checks.** Run with deliberately wrong simulators: service table scaled by ±10%, jitter variance ×0.5 and ×2, wrong gap. Otherwise "the test rarely fails" may just mean "the test cannot fail".
- **[own MC] stylised results** for n = 54 = 27 × 2, with 20,000 replications per row and a 5% nominal level. The MC standard error is about 0.15 pp. The latent z is standard normal and u = Φ(s·z). "Pair ρ" is the correlation between the two loads of one container. "Common ρ" is an equicorrelation across all 54 values, a stand-in for shared seeds or a shared bias. "Scale s" is under-dispersion (s > 1, U shape) or over-dispersion (s < 1, hump), the stand-ins for (b) and (a). AD uses a simulated 5% critical value: 2.491 at n = 54 and 2.506 at n = 27, close to the asymptotic 2.492.

  | Scenario | KS, n = 54 pooled | AD, n = 54 pooled | KS, n = 27 (one load per container) |
  |---|---|---|---|
  | iid, continuous u | 0.050 | 0.049 | 0.051 |
  | iid, u = r/200 (non-randomised, 200 reps) | 0.050 | **0.098** | 0.050 |
  | pair ρ = 0.3 | 0.082 | 0.089 | 0.054 |
  | pair ρ = 0.5 | 0.101 | 0.110 | 0.049 |
  | pair ρ = 0.8 | 0.140 | 0.159 | 0.050 |
  | pair ρ = 1.0 (duplicated values) | 0.302 | 0.251 | 0.049 |
  | scale s = 0.80 (pulled to 0.5, like (a)) | 0.082 | 0.083 | 0.054 |
  | scale s = 0.90 | 0.053 | 0.045 | 0.047 |
  | scale s = 1.10 (U shape, like (b)) | 0.069 | 0.099 | 0.063 |
  | scale s = 1.25 | 0.137 | 0.317 | 0.101 |
  | common ρ = 0.05 | 0.263 | 0.298 | 0.168 |
  | common ρ = 0.10 | 0.392 | 0.426 | 0.268 |
  | common ρ = 0.20 | 0.547 | 0.574 | 0.410 |
  | pair ρ = 0.5 + common ρ = 0.1 | 0.412 | 0.446 | 0.263 |

  Readings:
  - **Host sharing (d).** Within-pair correlation inflates the pooled KS false-fail rate roughly in proportion to ρ: about 8% at ρ = 0.3, 10% at 0.5 and 14% at 0.8. Using one load per container (n = 27) restores 5% exactly.
  - **Common correlation is far worse.** Even ρ = 0.05 across all runs gives a 26% false-fail rate, because the variance of the ECDF grows like 1 + (n − 1)ρ = 3.65 at n = 54. Cluster-level pooling does not fix this. Only independent seeds, and no shared bias, do.
  - **How large is the shared-seed correlation?** A rough bound, my own derivation: the Monte Carlo variance of F_sim at the observed value is about E[u(1 − u)]/M = (1/6)/200 = 1/1200. That is about 1% of Var(u) = 1/12. Perfectly shared seeds can therefore add a common correlation of up to about 0.01 through the F_sim error alone, that is a variance factor of about 1.5 at n = 54. Any shared *model* bias, such as a wrong service table common to all containers, acts as a much larger common component.
  - **Discreteness.** It does not matter for KS at n = 54. It doubles AD's size, because u = 0 or 1 sends log terms to ±∞. Any AD test must use a continuity-corrected or randomised PIT.
  - **Mis-dispersion.** A 25% under-dispersed F_sim, which i.i.d. jitter resampling could produce, fails KS 14% and AD 32% of the time. That is real miscalibration of F_sim, but it is a pipeline artefact if the jitter model alone is responsible.

### Gaps
- **No published V&V study of this design.** I found no V&V or Sandia study that sized a pooled u-pooling or KS test by full-pipeline synthetic replication, with in-run recalibration, for a simulator. The precedent is methodological (SBC, parametric bootstrap, econometric size studies), not this exact design.
- **Host-sharing correlation not measured.** No source gives the between-load correlation for two loads on one Modal host. It has to be estimated from the team's own runs, for example from residual correlation between paired loads.

## 5. More robust alternatives and design choices

### Takeaway
In rough order of robustness for this setting:
1. A Monte Carlo test whose null distribution comes from the full synthetic pipeline. Any statistic works; AD or CvM is preferred.
2. Cluster-level pooling (one PIT per container) with standard critical values.
3. Anderson–Darling or CvM rather than KS, for power in the tails where mis-dispersion shows.
4. A χ² test on few bins, which is the least powerful at n = 54.

Correcting α (Bonferroni or Šidák across sub-tests) controls multiplicity but does nothing for dependence or calibration bias.

### Cited Findings
- **CvM holds size better than KS under dependence.** Under serial correlation with HAC-simulated critical values, the CvM-type test stayed at 0.04–0.07 while the KS-type ranged 0.07–0.13. — [Rossi & Sekhposyan 2014, Table 2](https://www2.gwu.edu/~forcpgm/RossiSekhposyan2014.pdf)
- **χ² power is thin.** The χ² flatness test spreads power thinly across alternatives, and decomposed or directed components are more powerful for bias and dispersion. — [Jolliffe & Primo 2005 record](https://data.zhenzhi.com/details/1/887281762); [Heinrich, "On the number of bins in a rank histogram", arXiv 2005.09018](https://arxiv.org/pdf/2005.09018)
- **Moment tests.** Raw-moment tests on standardised PITs (Knüppel) keep near-correct size with HAC; at small T they are conservative rather than liberal. — [Knüppel 2011](https://bundesbank.de/resource/blob/703634/766e285ef812d86d49c02dd8033d7333/472B63F073F071307366337C94F8C870/2011-12-30-dkp-32-data.pdf)
- **ECDF bands.** Simultaneous ECDF bands provide a graphical test with exact joint coverage under discrete uniformity. — [Säilynoja et al. 2022](https://arxiv.org/abs/2103.10522)
- **Removing dependence beats correcting for it.** SBC's approach is to remove it (thinning) rather than correct for it. Talts et al. found ESS-based thinning sufficient. — [Talts et al. 2018 §5.1](https://arxiv.org/pdf/1804.06788.pdf)

### Inferences
- **Cluster-level PIT.** For each container, use only one load in the pooled test (27 values), or combine the pair into one statistic whose null is known. Simply averaging the two u's is *not* uniform: the mean of two uniforms is triangular. Alternatives that keep a uniform per cluster:
  - (i) score one pre-registered load per container;
  - (ii) PIT the pair's joint statistic, for example F_sim of max(p95_low, p95_high) from paired simulations;
  - (iii) keep 54 values and use a cluster bootstrap of containers for the critical value.

  Option (i) halves n and costs power. Option (iii) keeps the power and fixes the size.
- **α correction.** With two tests (one per load, each n = 27), Šidák gives α = 1 − 0.95^½ ≈ 0.0253. This controls the family-wise error only if the two loads are independent, and is conservative otherwise.
- **[own MC] figures** follow, for this n.

### Gaps
- **No published head-to-head comparison.** I found none comparing KS, AD, CvM and χ² size and power under *cluster* dependence at n ≈ 50. The own-MC rows below are the only numbers for this exact n.

## Recommended design for this setting

### Takeaway
Keep the PIT/u-pooling idea, but stop treating 54 values as i.i.d. and stop trusting the textbook KS critical value:
- Pool at the container level, or keep 54 values with a cluster-aware null.
- Use distinct seeds per run.
- Block-resample jitter.
- Cross-fit the calibration where possible.
- Choose the critical value by simulating the *entire* pipeline on synthetic runs drawn from the simulator: at least 1,000 synthetic studies, 2,000 preferred.
- Pre-register all of it.

### Inferences (design, derived from the cited findings and the [own MC] table above)
1. **Test statistic.** Pre-register the Anderson–Darling statistic, or Cramér–von Mises, on the pooled PITs as the primary test, and KS as secondary for continuity with earlier work. AD and CvM weight the tails, where (b)-type under-dispersion shows; Rossi & Sekhposyan found CvM holds size better than KS under dependence. Use the **randomised PIT** u = (r + V)/(M + 1), with r = #{simulated p95 < measured p95}, V ~ U(0,1) from a pre-registered seed, and M = 200. Alternatively use the mid-rank (r + 0.5)/(M + 1). Never use u = r/M, which put AD at 9.8% instead of 5% in the [own MC] table. Report the rank histogram (with the Talts 99% binomial band) and the ECDF-minus-uniform plot with simultaneous bands (Säilynoja et al.) as diagnostics. Their shape (U, hump, skew) tells (a) from (b) from bias.
2. **Unit of pooling.** The container is the independent unit. Choose one of these and pre-register it:
   - **(i) Primary: 54 PITs, cluster-bootstrap or synthetic-null critical value.** This keeps the power and makes the size correct under host sharing.
   - **(ii) Fallback: 27 PITs**, one pre-registered load per container (for example the higher load). Standard critical values are then valid as far as (d) is concerned, at the cost of power. In the [own MC] table, KS at n = 27 stayed at 4.9–5.4% for any pair correlation.

   Do *not* average the two u's of a container. The mean of two uniforms is not uniform.
3. **Seeds.** Give every run its own replication seeds, derived deterministically, for example `derive_seed(run_id, "validation-rep", k)`, so that no two F_sim share Monte Carlo noise. The [own MC] table shows that a common correlation of only 0.05 across 54 values lifts KS size from 5% to 26%. Use distinct seeds for the synthetic sizing study too, and disjoint from the real-run seeds.
4. **Jitter model (b).** Replace i.i.d. residual resampling with a block bootstrap of the residual series, or an AR(p) fit. Choose the block length from the residual autocorrelation (for example the first lag at which the ACF is insignificant, or Politis–White automatic selection). Then check that the replicated p95s reproduce the measured run-to-run variance of p95 across repeated runs, if any repeats exist.
5. **Calibration (a).** Prefer **cross-fitting**: calibrate the service table, gap and jitter on load A and score load B, and vice versa. Or calibrate on the first half of a run and score the second half's p95. If in-run calibration must stay, the null must *include* it, as in Rossi–Sekhposyan's "model plus estimation procedure" null, and the synthetic study must refit on every synthetic run, as in Babu–Rao's parametric bootstrap.
6. **Sizing the false-fail rate offline** (a Monte Carlo test of the full pipeline). For each of N synthetic studies:
   1. For each container, draw a pseudo-measured pair of runs from the simulator under the fitted parameters, with block-bootstrapped or AR jitter and a shared host effect that induces the estimated between-load correlation. Bracket that correlation: ρ ∈ {0, estimate, 0.8} as a sensitivity range.
   2. Re-run the exact calibration code on each synthetic run.
   3. Build F_sim from M = 200 fresh-seed replications.
   4. Compute the randomised PITs, pool them as pre-registered, and compute the statistic.

   Report the false-fail rate p̂ = (number of studies that reject at the textbook critical value)/N, and the synthetic-null 95th percentile of the statistic, which is the corrected critical value.
   - Use N ≥ 1,000: SE 0.69 pp at 5%, 95% CI ≈ ±1.35 pp. Prefer N = 2,000: SE 0.49 pp, CI ≈ ±0.96 pp. This is in line with Bröcker's 1,000 and Rossi–Sekhposyan's 5,000. Use N = 10,000 (SE 0.22 pp) only if the 95th-percentile critical value must be stable to two decimals.
   - Cost is about 54 × 201 ≈ 10,900 simulator runs per study, so N = 1,000 is about 1.1 × 10⁷ runs.
   - Also run 3–4 **power** scenarios (service table ±10%, jitter s.d. ×0.75 and ×1.25, gap ±20%), with at least 500 studies each, so a pass is informative.
7. **α and the decision rule.** Use α = 0.05 on the single pre-registered primary statistic, with the critical value taken from the synthetic null (step 6) and not from the KS table. If several statistics or both loads are tested separately, apply Holm or Šidák (two tests: α ≈ 0.0253 each), and state that this controls multiplicity only, not dependence. The acceptance criterion is: "the validation fails if the primary statistic exceeds the synthetic-null 95th percentile". Also report the textbook-KS p-value and the measured false-fail rate p̂, so a reader can see how far the naive test would have been off.
8. **Pre-register before scoring any real run:**
   - the statistic (AD primary, KS secondary) and the randomised-PIT convention, including V's seed;
   - the pooling unit (54 with cluster null, or 27 with the named load) and the M = 200 replications per run;
   - the seed-derivation rule (distinct per run);
   - the jitter model (block bootstrap with the block-length rule) and the calibration protocol (cross-fit or in-run);
   - the synthetic sizing study: N, the host-correlation values, the power scenarios, and the code commit;
   - the critical value derived from it and the decision rule;
   - the diagnostics to be shown (rank histogram with 99% binomial band, ECDF-difference plot with simultaneous band);
   - what happens if the synthetic false-fail rate at the textbook KS critical value exceeds, say, 7.5%: switch to the synthetic critical value, as pre-declared, rather than adjusting after seeing real results.

# Distributional model validation when exact-fit GoF tests are over-sensitive: equivalence and tolerance alternatives

Scope: how the statistics, simulation-validation and VV&UQ literature handles the mismatch between an exact-fit null ("the model's distribution equals the system's") and a validation goal of "fit within a practical tolerance". The aim is to choose a defensible secondary distributional check for a simulator whose primary criterion is a TOST that simulated p95 is within ±10% of measured p95. The secondary check pools about 64 randomised PIT values, one per (container, load).

Some numbers below come from a small numpy Monte Carlo I ran in this session (a throwaway script, `pitsim.py`, run with the project venv; it is not kept in the repository). They are marked "[computed]". They are my own computations, not literature findings.

## Q1. Equivalence tests for distributions (GoF with a tolerance): what metrics exist, and how are tolerances chosen?

### Takeaway
A mature line of work, from Hodges & Lehmann (1954) through Munk & Czado (1998), Wellek (2010), Álvarez-Esteban et al. (2008/2012) and Dette and co-authors, reverses the GoF null: "the distance between the distributions is at least Δ" is the null, and "fit within Δ" must be shown. The metrics include trimmed Mallows/Wasserstein, Euclidean distance on cell probabilities, total-variation "α-similarity", and L1/sup norms. In every case the tolerance Δ is left to the practitioner. No source gives a universal rule, so it must be justified from the application and preregistered.

### Cited Findings
- **Hodges & Lehmann (1954), JRSS B, "Testing the approximate validity of statistical hypotheses".** This is the founding paper on testing whether a hypothesis holds *approximately* rather than exactly, motivated by the gap between statistical and material significance. Later work treats it as the starting point of a line that runs through Rudas et al. (1994), Liu & Lindsay (2009) and Álvarez-Esteban et al. (2008, 2012, 2014), all "having the common goal of testing the approximate validity of statistical hypothesis" — [scilit record](https://scilit.com/publications/d13ce3270790f83d4294c833be8dbf0a); [lineage summary in search result citing arXiv 1612.01291](https://arxiv.org/pdf/1612.01291v1); [PDF copy](https://Www.Gwern.net/doc/statistics/decision/1954-hodges.pdf)
- **Munk & Czado (1998), JRSS B 60(1):223–241, "Nonparametric validation of similar distributions and assessment of goodness of fit".** It gives an asymptotic test based on an α-trimmed Mallows (L2-Wasserstein) distance Γα(F,G), built to show that two distributions are similar within a chosen neighbourhood at a controlled type I error. It is applied both to GoF validation and to nonparametric bioequivalence — [IDEAS/RePEc](https://ideas.repec.org/a/bla/jorssb/v60y1998i1p223-241.html); [EconPapers](https://econpapers.repec.org/RePEc:bla:jorssb:v:60:y:1998:i:1:p:223-241)
- Two findings about Munk & Czado come from an aggregator summary, not the paper: a small trimmed Mallows distance implies closeness in moments and CDFs, and the test is liberal in finite samples, less so as n and the tolerance grow. A companion finite-sample study appeared in *J. Statist. Comput. Simul.* (1998). Treat these as needing confirmation against the paper — [Bohrium summary](https://www.bohrium.com/paper-details/nonparametric-validation-of-similar-distributions-and-assessment-of-goodness-of-fit/812421056324173826-797); [TUM portal, finite-sample paper](https://portal.fis.tum.de/en/publications/assessing-the-similarity-of-distributions-finite-sample-performan/)
- **Wellek (2010), *Testing Statistical Hypotheses of Equivalence and Noninferiority*, 2nd ed., §9.1.** It gives an asymptotic test "for goodness rather than lack of fit" of an observed multinomial to a fully specified one. The test uses the Euclidean distance between true and hypothesised cell-probability vectors, with a user-set margin `eps`. It is implemented as `gofsimpt` in the R package EQUIVNONINF — [EQUIVNONINF gofsimpt docs](https://search.r-project.org/CRAN/refmans/EQUIVNONINF/html/gofsimpt.html); [rdocumentation](https://www.rdocumentation.org/packages/EQUIVNONINF/versions/1.0.2/topics/gofsimpt)
- **Logic of the reversal.** To establish fit, the statement that model deviations are small "plays the role of the alternative hypothesis" — [Bastian, Dette & Koletzko, arXiv 2305.08609](https://arxiv.org/pdf/2305.08609)
- **Distances in use.** Wellek used Euclidean distance and Ostrovski (2017) a smoothed total-variation distance. Bastian–Dette–Koletzko give a constrained-bootstrap equivalence test for a general class of distances, explicitly including the L1 and maximum (sup) norms, without needing a differentiable norm — [arXiv 2305.08609](https://ar5iv.labs.arxiv.org/html/2305.08609)
- **Álvarez-Esteban, del Barrio, Cuesta-Albertos & Matrán (2012), Bernoulli 18(2):606–634, "Similarity of samples and trimming".**
  - Definition: two distributions are "similar at level α" if both are contaminated versions, up to an α fraction, of a common distribution. This is equivalent to a null of the form dTV(P,Q) ≤ α.
  - Test: the statistic is the L2-Wasserstein distance between optimally α-trimmed empirical measures, with a bootstrap p-value.
  - Size and behaviour: asymptotic level is bounded by β+γ, and the bootstrap is "conservative". Over-trimming produces an over-fitting effect that the authors use as the basis of inference.
  - Motivation: researchers often are "not really interested in checking whether" the distributions are equal. Under non-homogeneity the untrimmed W2 converges to a positive constant, whereas under homogeneity it is O(n^-1/2), so practically irrelevant differences are detected given enough data.
  - The tolerance Δ0 in their related Wasserstein formulation is "to be chosen by the practitioner".
  - Sources: [Project Euclid PDF](https://projecteuclid.org/journals/bernoulli/volume-18/issue-2/Similarity-of-samples-and-trimming/10.3150/11-BEJ351.pdf); [ar5iv 1205.1950](https://ar5iv.arxiv.org/html/1205.1950)
- **Same group, earlier.** "Assessing when a sample is mostly normal" (CSDA 2010, 54(12):2914–2925) uses trimmed L2-Wasserstein to judge when data are "mostly normal" — [EconPapers](https://econpapers.repec.org/RePEc:eee:csdana:v:54:y:2010:i:12:p:2914-2925)
- **Dette & Munk (1998), Ann. Statist. 26(2), "Validation of linear regression models".**
  - The test is built on an empirical L2 distance to the model subspace, with hypotheses reformulated so the model is *verified* at controlled type I error. The authors call this conceptually related to bioequivalence testing — [Project Euclid](https://projecteuclid.org/euclid.aos/1028144860)
  - The companion paper is Dette & Munk (2003), *Statistica Neerlandica* 57(2):207–244, which recommends always pairing a GoF test with a type II error analysis — [EconPapers](https://econpapers.repec.org/RePEc:bla:stanee:v:57:y:2003:i:2:p:207-244)
- **Recent "relevant hypotheses" for distribution functions.** Dette, Möllenhoff & Wied (2025 preprint) test H0: d(F¹,F²) ≤ Δ against H1: > Δ in L2 norm, building on Dette & Schumann (2024) and Kutta & Dette (2024) — [arXiv 2506.06545](https://www.arxiv.org/pdf/2506.06545)

### Inferences
- **Choosing a metric.** The equivalence-GoF literature gives a ready choice of tolerance metrics: sup-norm (KS-type), L1 (= W1, the area metric), L2/trimmed Wasserstein, TV via α-trimming, and Euclidean distance on binned PIT cells (Wellek). For PIT values on [0,1], the sup and W1 distances to the uniform CDF can be computed in a few lines of numpy, as can a parametric or constrained bootstrap.
- **Choosing Δ.** No source in this set gives a principled universal Δ. The defensible route is to derive Δ from the application's own tolerance (see Q3) and preregister it.

### Gaps
- I could not read the full Munk & Czado text, so I could not confirm their specific recommendation for choosing Δ or the trimming level (for example, whether they tie Δ to a bioequivalence-style 20% rule or to scale).
- I found no source on Liu & Lindsay's (2009) "tubular neighbourhood" / credibility-index approach beyond its citation in the lineage list.
- I found no paper that applies an *equivalence* test specifically to PIT histograms or to the u-pooled area metric.

## Q2. Simulation-validation literature (Sargent; Kleijnen; Balci & Sargent; Law): tests vs tolerance intervals vs graphical checks, and large-sample over-rejection

### Takeaway
The simulation-validation canon frames validity as accuracy within an *acceptable range of accuracy* for the intended purpose, not as exact equality. Sargent, Goldsman & Yaacoub (2015) explicitly criticise point-null tests and replace them with an interval hypothesis on the model–system difference. The VV&UQ literature (Ling & Mahadevan) states plainly that with large samples a point-null p-value "becomes meaningless", because H0 is almost never exactly true.

### Cited Findings
- **Sargent, Goldsman & Yaacoub (2015), WSC, "Use of the interval statistical procedure for simulation model validation"** — [WSC 2015 PDF](https://www.informs-sim.org/wsc15papers/005.pdf); journal version [J. Simulation 9(3):232–237](https://ideas.repec.org/a/taf/tjsmxx/v9y2015i3p232-237.html)
  - "Current statistical procedures that use hypothesis tests in operational validity only test for a single point … or consider ranges indirectly (see Balci and Sargent 1981, 1982a, 1982b, and 1983)."
  - "The amount of accuracy required of a model is usually specified by the range within which the difference between a model's output variable and the corresponding system output variable must be contained … the model's acceptable range of accuracy."
  - Hypotheses: H0: L ≤ D ≤ U vs H1: D < L or D > U, with D = μm − μs. The interval "will include the value of zero and often U = L". This closed-interval null is described as "nonstandard in the statistical literature".
  - Note: this puts *validity in the null*. A TOST puts validity in the alternative. Sargent's group manages the asymmetry through operating-characteristic and risk curves and through choosing the sample size.
  - Type I error (rejecting a valid model) is the "model builder's risk"; type II (accepting an invalid model) is the "model user's risk" (Balci & Sargent 1981). "In model validation, the model user's risk is especially important and must be kept small."
  - The procedure has preregistration-like steps. Step 0, specifying the acceptable range L, U, happens "prior to the start of the interval statistical procedure", and the β values at L and U are traded off when choosing sample sizes.
- **Sargent's tutorials** define validity relative to an acceptable range of accuracy set by the intended purpose. They also include subjective and graphical comparison techniques alongside statistical ones — [Sargent tutorial PDF](https://users.cs.northwestern.edu/~paritosh/papers/sketch-to-models/Sargent-tutorial-on-validation-and-verification-of-models.pdf); [WSC 2003 paper](https://www.informs-sim.org/wsc03papers/006.pdf); [Wikipedia summary](https://Www.Wikipedia.org/wiki/Verification_and_validation_of_computer_simulation_models)
- **Kleijnen (1995)**, "Verification and validation of simulation models", EJOR 82:145–162, and "Statistical validation of simulation models", EJOR 87:21–34, are the core reviews. I saw only metadata, not full text — [EconPapers](https://econpapers.repec.org/RePEc:eee:ejores:v:82:y:1995:i:1:p:145-162); [IDEAS](https://ideas.repec.org/a/eee/ejores/v87y1995i1p21-34.html)
- **Kleijnen & Bettonvil (WSC 1996), trace-driven validation.** Per the search snippet (the PDF is a scanned image I could not read), tests of a zero-difference null can miss small real-vs-simulated gaps (a power issue). The paper also notes that some validation researchers consider hypothesis tests inappropriate and prefer confidence intervals — [WSC96 PDF](https://www.informs-sim.org/wsc96papers/047.pdf)
- **Ling & Mahadevan (2012/2013), "Quantitative model validation techniques: new insights"** (arXiv 1206.5014; preprint submitted to *Reliability Engineering & System Safety*), §2 — [arXiv](https://arxiv.org/pdf/1206.5014)
  - "the comparison between p-value and significance level α becomes meaningless when the sample size of experimental data is large. Since almost no null hypothesis H0 is true, the p-value will decrease as the sample size increases, and thus H0 will tend to be rejected at a given significance level α as the sample size grows large." The paper cites Marden (JASA) and warns about over-interpreting p-values, citing Ziliak & McCloskey and Ambaum.

### Inferences
- **No literature support for the current gate.** The simulation-validation canon does not support letting a point-null distributional test veto a model that meets a preregistered accuracy range. The canonical object is the acceptable range of accuracy, and here that is the ±10% on p95.
- **Our case is the mirror image of the large-n problem.** At n ≈ 64 the over-sensitivity does not come from large n, as in Ling & Mahadevan's argument. It comes from PIT scale-freeness (see the Q3 inference): a tight latency distribution turns a 1–2% relative bias into a large PIT distortion. The logic is the same: the point null is (almost surely) false and the test detects an irrelevant deviation.
- **Sargent's framing makes the risk the user cares about explicit.** The user's risk is accepting a model whose error is outside ±10%. A secondary check is justified only if it lowers *that* risk, for example by catching tail-shape errors that the single-quantile TOST cannot see.

### Gaps
- I could not access Law's *Simulation Modeling and Analysis* text or the Balci & Sargent (1981–83) papers directly, so their specific recommendations on graphical vs. formal tests of output distributions are not quoted here.
- The full text of Kleijnen (1995) was not retrieved. His specific remarks on large-sample rejection are therefore unconfirmed.

## Q3. Area validation metric / W1 with u-pooling (Ferson, Oberkampf & Ginzburg): how is a pass/fail threshold set, and can it be tied to a ±10% quantile tolerance?

### Takeaway
The area metric is the L1 distance between the predicted CDF and the empirical CDF, and it is reported in physical units. u-pooling maps each observation through its own predictive CDF to u_i = F_i(X_i) and compares the ECDF of the u_i to U(0,1). The originators provide *no* acceptance threshold, and Ling & Mahadevan flag this as the method's main weakness. Ferson et al. do, however, allow the u_i to be back-transformed onto a chosen physical axis, and that is the hook for tying the threshold to the ±10% tolerance.

### Cited Findings
- **Ferson, Oberkampf & Ginzburg, "Validation of imprecise probability models"**, REC 2008; journal version Ferson & Oberkampf (2009), *Int. J. Reliability and Safety* 3:3–22 — [REC 2008 PDF](https://www.rec.ce.gatech.edu/rec2008/documents/REC08_Paper_Ferson_000.pdf)
  - Definition: d(F, Sn) = ∫|F(x) − Sn(x)| dx, "the Minkowski L1 metric". Because probability is dimensionless, "the units of the area are the same as those of the system response quantity", which makes the measure "intuitively meaningful to engineers".
  - Properties: "The area will tend not to be overly sensitive to minor discrepancies in the distribution tails", and it is a true metric.
  - u-pooling, attributed to "Ferson et al. (2008)": transform "each observation Xi to ui = Fi(Xi) where Fi is the prediction distribution against which Xi is to be compared … the ui will be uniformly distributed over the unit interval [0,1] so long as the original Xi are distributed according to their respective prediction distributions".
  - Back-transformation: "The model's performance can be assessed directly in terms of the ui, or the values may first be back-transformed to a common axis that re-expresses the evidence in physical units. The back-transformation can be chosen so as to maximize the relevance of the assessment for a particular regulatory or performance question."
- **Ling & Mahadevan (arXiv 1206.5014), §4**
  - "Compared to the hypothesis testing methods and the reliability-based method, the area metric-based method lacks a direct interpretation of model acceptance threshold, i.e., it is not clear how to set up an appropriate threshold to decide when one should reject/accept a model."
  - The u-pooled area does pick up *directional bias* well: with a consistently biased model the u_i pile up in [0, 0.5], "causing a large area".
  - The reliability-based metric of Rebba & Mahadevan (RESS 93(8), 2008) is r = Pr(−ε < d < ε), where d is the difference between observation and prediction. Its acceptance rule is a threshold r_th set by "the decision maker's acceptable level of model reliability". With a suitable choice of r_th it reproduces a t- or z-test at level α.
  - Source: [arXiv 1206.5014](https://arxiv.org/pdf/1206.5014)
- **Roy & Oberkampf (2011)**, CMAME 200:2131–2144, is the comprehensive VV&UQ framework that uses the area validation metric as model-form uncertainty. The search results did not show an acceptance threshold there — [accepted manuscript](https://www.aoe.vt.edu/content/dam/aoe_vt_edu/people/faculty/cjroy/Publications-Articles/VVUQ-CMAME.Final-Accepted-FIGURES.pdf); [SCI Utah index](https://www.sci.utah.edu/~kpotter/Library/Papers/roy:2011:CFVV/index.html)
- **Distribution-free bound for any ECDF-vs-CDF distance.** Massart (1990, Ann. Probab. 18(3):1269–1283) gives the tight constant in the DKW inequality, P(sup|Fn − F| > ε) ≤ 2exp(−2nε²) — [Project Euclid](https://www.projecteuclid.org/euclid.aop/1176990746); [Wikipedia DKW](https://en.wikipedia.org/wiki/Dvoretzky%E2%80%93Kiefer%E2%80%93Wolfowitz_inequality)

### Inferences
- **Mechanism behind the false failures [computed].** For a lognormal latency with log-sd σ, a multiplicative model bias b shifts the PIT values by roughly a fraction log(1+b)/σ of a standard deviation. PIT sensitivity therefore scales like b/σ: the tighter the latency distribution, the larger the PIT distortion from a given relative bias. In my numpy Monte Carlo (n = 64, 2000 repetitions, KS critical value 0.166 at α = 0.05 by simulation):

  | σ (log-sd) | bias 1%: sup PIT distortion, KS rejection | bias 2% | bias 3% | bias 10% |
  |---|---|---|---|---|
  | 0.02 | 0.196, 93% | 0.379, 100% | 0.540, 100% | 0.983, 100% |
  | 0.05 | 0.079, 28% | 0.157, 79% | 0.232, 99% | 0.659, 100% |
  | 0.10 | 0.040, 12% | 0.079, 27% | 0.117, 53% | 0.366, 100% |
  | 0.30 | 0.013, 5% | 0.026, 8% | 0.039, 10% | 0.126, 58% |

  This reproduces the reported symptom: with a tight service-time distribution, a 1–3% bias fails KS/AD almost surely, although it is far inside ±10%. Pooling PITs across loads with different σ mixes these regimes.
- **Tying a PIT tolerance to ±10% (a construction implied by Ferson's back-transform idea; not found in the literature).** Define Δ_PIT as the PIT distortion that a ±10% multiplicative error would produce under the simulator's own predictive distribution, for each (container, load) cell:

  Δ_PIT = sup_u |F_sim((1±0.1)·F_sim⁻¹(u)) − u|

  Then test H0: sup|G − U| ≥ Δ_PIT (or the W1 analogue) against H1: < Δ_PIT, where G is the true PIT distribution. Everything is computable in numpy from simulator samples.
- **That equivalence test is redundant or unpassable at n = 64 [computed].**
  - The DKW-Massart half-width at n = 64 is ε = √(ln(2/α)/(2n)) = 0.170 two-sided at α = 0.05 (0.153 one-sided). A sup-distance equivalence test can declare "fit" only if the observed D_n + 0.15–0.17 < Δ_PIT.
  - With tight distributions (σ ≈ 0.02–0.05), a 10% error gives Δ_PIT ≈ 0.66–0.98. Any model that passes the p95 TOST would essentially pass, so the test is redundant.
  - With wide distributions (σ = 0.3), Δ_PIT ≈ 0.13, which is smaller than ε. Even a perfect model could not pass, so the test is unpassable.
  - The same applies to the W1 version, because on [0,1] W1(G, U) ≤ sup|G − U| (a standard inequality, stated here without a source).
  - Conclusion: at this sample size, a preregistered PIT *equivalence* gate adds little decision value. The literature-consistent role for the pooled PIT is a quantified, report-only diagnostic with a preregistered interpretation.
- **Lower the variance from randomisation.** Randomised PITs add noise, but they are exactly U(0,1) under the correct model. A numpy-only report of the u-pooled area, ∫|G_n(u) − u| du (Ferson), and of the KS distance is straightforward. A bias-only summary, mean(u) − 0.5, separates "location drift" from "shape" misfit.

### Gaps
- I found no published method that maps an area-metric or PIT threshold to a quantile tolerance. The Δ_PIT construction above is my own derivation, consistent with Ferson's back-transformation remark, and needs to be presented as such.
- The originating u-pooling paper (Ferson, Oberkampf & Ginzburg 2008, CMAME 197) was cited but not retrieved. The REC 2008 text attributes u-pooling to it.

## Q4. Precedents for demoting a distributional test to a report-only diagnostic while a quantile/accuracy test decides

### Takeaway
I found no preregistered systems-performance validation that does exactly this. Strong analogues exist, though:
- In forecast verification the PIT histogram is primarily a *visual calibration diagnostic*, and its shape is read rather than its p-value.
- In regulatory multiple-endpoint practice (FDA 2022), only the primary endpoint gates. Secondary endpoints are hierarchically gated or descriptive.
- The VV&UQ literature treats the area metric as a quantity to report (model-form uncertainty), not as a pass/fail test.

### Cited Findings
- **Gneiting, Balabdaoui & Raftery (2007), JRSS B, "Probabilistic forecasts, calibration and sharpness".** It introduces the PIT histogram as a calibration tool alongside marginal calibration plots and sharpness diagrams. Later literature describes it as a *visual* diagnostic: ∪-shape means underdispersion, ∩-shape overdispersion, slope means bias — [Gneiting et al. PDF](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jrssb.pdf); [Forecasting: theory and practice, arXiv 2012.03854](https://arxiv.org/pdf/2012.03854); [multivariate calibration review, arXiv 2307.05846](https://ar5iv.labs.arxiv.org/html/2307.05846)
- **Rank histograms** are the discrete equivalent of the PIT histogram, with the same interpretation (Anderson 1996; Hamill & Colucci 1997). Formal uniformity tests are "often" run on top of the visual check — [arXiv 2307.05846](https://ar5iv.labs.arxiv.org/html/2307.05846)
- **Dependence invalidates standard PIT uniformity tests.**
  - For LOO-PIT, dependent PIT values make standard independence-based uniformity tests "no longer strictly valid", and the independence-based envelopes become too wide — [arXiv 2603.02928](https://arxiv.org/html/2603.02928v1)
  - Finite-sample and rolling-window implementations introduce "dependence and variance distortions that invalidate classical one-sample uniformity tests" — [arXiv 2605.16221](https://arxiv.org/pdf/2605.16221)
  - Säilynoja, Bürkner & Vehtari's ECDF simultaneous confidence bands are cited as a graphical test of uniformity that also shows the nature of the discrepancy — [arXiv 2603.02928](https://arxiv.org/html/2603.02928v1)
- **FDA, "Multiple Endpoints in Clinical Trials" (final, Oct 2022).**
  - Endpoints are grouped into a hierarchy, and the primary endpoints are those required for approval.
  - Secondary endpoints can be formally tested only after the primary succeeds, using gatekeeping strategies. The guidance covers gatekeeping and truncated Holm/Hochberg procedures.
  - FDA is wary of efficacy claims based on secondary endpoints.
  - Sources: [FDA guidance page](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/multiple-endpoints-clinical-trials); [RAPS summary](https://www.raps.org/resource/fda-finalizes-multiple-endpoints-guidance.html); [Hogan Lovells commentary](https://www.hoganlovells.com/en/publications/fda-explains-how-to-use-secondary-endpoints-in-clinical-trials-to-show-efficacy)
- **In the Roy & Oberkampf framework**, the area validation metric feeds into an estimate of model-form uncertainty that is *added to* prediction uncertainty. It is not used as an accept/reject gate — [Roy & Oberkampf 2011 manuscript](https://www.aoe.vt.edu/content/dam/aoe_vt_edu/people/faculty/cjroy/Publications-Articles/VVUQ-CMAME.Final-Accepted-FIGURES.pdf). This characterisation comes from my reading of the framework's design and is not quoted from the paper.

### Inferences
- **Precedent for the preregistration.** The combination of (a) forecast-verification practice, where PIT is read as shape, (b) the FDA primary/secondary hierarchy, and (c) VV&UQ use of the area metric as a reported uncertainty gives a defensible precedent. The rule: "the ±10% p95 TOST is the sole decision criterion; the pooled PIT is a preregistered, descriptive diagnostic."
- **The independence assumption is shaky here, which strengthens the case for demotion.** Uniformity tests assume i.i.d. PITs. One PIT per (container, load) with container-level drift breaks exchangeability, the same way the LOO-PIT and rolling-window papers describe.

### Gaps
- I found no published preregistered *systems or performance-modelling* validation that explicitly demotes a GoF test to report-only. This is a genuine gap, not an oversight in the search, as far as this budget allowed.
- I could not retrieve Jolliffe & Primo (2008, *Monthly Weather Review*), which decomposes the rank-histogram χ² into bias and dispersion components. It would be the ideal citation for "test the *components* of PIT misfit rather than omnibus uniformity".

## Q5. How to state the consequence of a failed secondary check without inflating family-wise error

### Takeaway
The family-wise error rate is inflated only when *more than one test can independently produce a claim*. If the primary TOST alone decides validity, and the secondary check can only *narrow or qualify* the claim, never strengthen it, then no α is spent on the secondary and no multiplicity correction is needed. Formal gatekeeping (test the secondary only if the primary passes, at the same α) is the alternative if a positive secondary claim ("distributionally calibrated") is wanted.

### Cited Findings
- **The regulatory model.** A hierarchy in which primary endpoints decide approval, and secondary endpoints are tested only after primary success via gatekeeping (serial or parallel, including truncated Holm/Hochberg), is the established way to control the FWER over primary plus secondary claims — [FDA Multiple Endpoints guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/multiple-endpoints-clinical-trials); [FDA guidance PDF](https://fda.gov/media/162427/download)
- **Sargent's two risks.** Builder's risk is type I, user's risk is type II, and the user's risk "is especially important". Any added check that can only *reject* a model raises the builder's risk; it does not protect the user — [Sargent, Goldsman & Yaacoub 2015](https://www.informs-sim.org/wsc15papers/005.pdf)
- **Pair GoF tests with a type II error analysis.** Dette & Munk (2003) recommend that a goodness-of-fit test always be accompanied by an analysis of its type II error — [Statistica Neerlandica 57(2)](https://econpapers.repec.org/RePEc:bla:stanee:v:57:y:2003:i:2:p:207-244)

### Inferences
- **Suggested preregistration wording** (my synthesis):
  1. "Validity is decided solely by the p95 TOST at α = 0.05 with margin ±10%."
  2. "The pooled randomised-PIT check is a descriptive diagnostic. We report the KS distance and the u-pooled area ∫|G_n − u| du with DKW-Massart 95% bands, mean(u) − 0.5 (location drift), and the PIT histogram or ECDF band."
  3. "If KS/AD rejects at α = 0.05, we do not reject the model. We (a) disclose it; (b) report the estimated relative bias and drift implied by mean(u) and the per-cell PIT shift; and (c) narrow any claim to the measured quantile range: no claim of full-distribution calibration, and no extrapolation of tail quantiles beyond p95."
  4. "No positive claim of distributional calibration is made from a non-rejection, because the test has low power at n = 64."

  This spends no extra α: the secondary can only remove claims, never add them.
- **Option if a positive claim is wanted.** Make it a gated hypothesis: after the TOST passes, test an *equivalence* hypothesis on the PIT, with Δ_PIT derived from ±10% as in Q3, at the same α (serial gatekeeping). The Q3 numbers show this will usually be either trivially passed or unpassable at n = 64, so it is probably not worth it.
- **Separate location drift from shape misfit.** A shape check, such as dispersion (the ∪/∩ PIT component) estimated after removing the location shift, would target what the single-quantile TOST cannot see: tail and dispersion errors. A pure location bias of 1–3% is already covered by the TOST.

### Gaps
- I did not retrieve a methods paper that formally proves "a diagnostic that can only narrow claims requires no α adjustment". This is standard closed-testing and gatekeeping logic, but here it is inferred, not cited.
- I did not verify the exact gatekeeping section text of the FDA guidance (the search showed headings only).

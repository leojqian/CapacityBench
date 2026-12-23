# Statistical inference in LLM/agent benchmark papers (practice as of Dec 2026) vs the CapacityBench v2 design

Design under review: 96 tasks = 24 generator slots x 4 replicates; per-task score = mean of 3 epochs; 7 models; 2 modes; scores in [0,1] with mass at 0 and 1. Primary: slot-cluster Student-t on 24 cluster means (df 23), paired, unclipped. Secondary: slot-cluster percentile bootstrap (B=2000). Confirmatory family V2-V5 under Holm (V2 one-sided interaction + TOST +/-0.10; V3 Opus loadtest minus best budget-matched search baseline at a pre-set delta; V4 Opus oneshot minus analytic queueing planner, margin 1.1; V5 Opus minus Haiku oneshot, two-sided with a sign rule). Max-T simultaneous intervals for all models vs baseline; Holm across 21 pairs per mode (secondary); split-half Kendall tau and bootstrap rank intervals; power/MDE table (MDE about 0.15-0.25 at 80-95% power).

Sourcing note: items marked "(canonical; not re-fetched this session)" are standard references whose bibliographic details I am confident of but did not re-open during this research session. Everything else was opened or its abstract retrieved on 2026-12-23.

## Q1. With 24 clusters, is a cluster t with df = G-1 adequate, or is wild cluster bootstrap / CR2 / randomization inference expected?

### Takeaway
For the estimands actually used (means of paired differences, and interaction contrasts, across 24 equal-size clusters), the t(G-1) interval on cluster-level summaries is a recognised, defensible few-cluster method (it is the Ibragimov-Mueller approach, and with balanced clusters CR1, CR2/Bell-McCaffrey and the "t on cluster means" coincide). It is at the econometric bar and well above LLM-eval practice, but current econometric guidance (MacKinnon-Nielsen-Webb 2023; MacKinnon 2026) says G around 24 is below the "about 50 balanced clusters" comfort zone and asks authors to corroborate with at least one other procedure. The cheapest, strongest corroboration here is an exact sign-flip randomization test (the wild cluster bootstrap with Rademacher weights reduces to this for a mean), not the percentile bootstrap the design currently uses as secondary.

### Cited Findings
- LLM-eval practice baseline: in a systematic review of 445 LLM benchmarks from top NLP/ML venues, "only 16.0% of reviewed benchmarks conducted any statistical testing"; recommendation 6 is "Use statistical methods to compare models ... Report uncertainty estimates for all primary scores" — [Bean et al. 2025, Measuring what Matters, arXiv 2511.04703](https://arxiv.org/html/2511.04703v1)
- Miller (Anthropic) recommends clustered SEs when questions share context; clustered SE was up to about 3x the naive SE on DROP/MGSM; recommends paired SEs "wherever practicable". He uses z (1.96) critical values throughout and does not address few clusters or t vs z — [Miller 2024, Adding Error Bars to Evals, arXiv 2411.00640](https://arxiv.org/html/2411.00640v1); companion blog [Anthropic, A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals) (canonical; not re-fetched this session)
- Bowyer, Aitchison & Ivanova (ICML 2025 position) show CLT/z intervals "dramatically underestimat[e] uncertainty" in small evals (simulations at N = 3, 10, 30, 100; at N=100, nominal 95% CLT intervals covered only 92.5%); for clustered questions they say "neither simple CLT nor clustered CLT intervals produce correct coverage" in small-data regimes and that no ready frequentist method exists, recommending a Bayesian clustered (beta-binomial) model; t intervals had "more favourable coverage" but were judged too wide at tiny N — [Bowyer et al. 2025, arXiv 2503.01747](https://arxiv.org/html/2503.01747v3). Note: their setting is binary per-question outcomes at very small N; it is not the CapacityBench setting (continuous cluster means of 12 scores each, G=24).
- UK AISI's HiBayES argues agentic evals are nested/hierarchical and low-data ("< 20 data points per evaluation") and recommends multilevel Bayesian GLMs — [Luettgau et al. 2025, HiBayES, arXiv 2505.05602](https://arxiv.org/abs/2505.05602)
- ICLR 2026 blog: agent trajectories violate independence so naive SEs are too optimistic; design effect DE = 1+(m-1)rho can inflate SEs 2x or more; recommends cluster-robust SEs; says multiple-comparison corrections are "almost absent" in LLM evaluation. It does not discuss few-cluster corrections — [ICLR Blogposts 2026, Why AI Evaluations Need Statistical Rigor](https://iclr-blogposts.github.io/2026/blog/2026/why-ai-evaluations-need-error-bars/)
- METR's time-horizon paper clusters at the task-family level (hierarchical structure of families > tasks > runs) — [Kwa et al. 2025, arXiv 2503.14499](https://arxiv.org/abs/2503.14499) (the hierarchical bootstrap detail is from memory of the paper body; abstract only re-checked)
- Econometrics, general guidance: asymptotic cluster-robust inference is reliable only with many clusters; with balanced clusters CV1 inference becomes "fairly reliable" at around 50+ clusters; the wild cluster restricted (WCR) bootstrap of Cameron-Gelbach-Miller (2008) is the best-known bootstrap; CV3/cluster-jackknife recommended as a check — [MacKinnon, Nielsen & Webb 2023, J. Econometrics 232(2):272-299](https://econpapers.repec.org/RePEc:eee:econom:v:232:y:2023:i:2:p:272-299); working paper [QED WP 1456](https://www.econ.queensu.ca/sites/econ.queensu.ca/files/wpaper/qed_wp_1456.pdf)
- MacKinnon (2026): "no method yields reliable inferences in every case"; recommends using several procedures to assess reliability for the specific model and dataset — [MacKinnon 2026, When Can We Trust Cluster-Robust Inference?, arXiv 2604.02000](https://arxiv.org/abs/2604.02000)
- Cameron & Miller: with few clusters use t(G-1) critical values with CR1 at minimum; consider WCR bootstrap; problems are worst with unbalanced clusters — [Cameron & Miller 2015, J. Human Resources 50(2)](https://jhr.uwpress.org/content/50/2/317) (canonical; not re-fetched this session); [Cameron, Gelbach & Miller 2008, REStat 90(3)](https://doi.org/10.1162/rest.90.3.414) (canonical; not re-fetched)
- Imbens & Kolesár recommend the Bell-McCaffrey (CR2) variance with a Satterthwaite-type df for small samples/few clusters — [Imbens & Kolesár 2016, REStat 98(4)](https://doi.org/10.1162/REST_a_00552) (canonical; not re-fetched); [Bell & McCaffrey 2002, Survey Methodology 28(2)](https://www150.statcan.gc.ca/n1/pub/12-001-x/2002002/article/9058-eng.pdf) (canonical; not re-fetched); [Pustejovsky & Tipton 2018, JBES, arXiv 1601.01981](https://arxiv.org/abs/1601.01981) (canonical; not re-fetched)
- Ibragimov & Mueller: estimate the parameter separately in each of q clusters and run a t-test on the q estimates; valid (conservative) at the 5% level for small q under heterogeneity — [Ibragimov & Mueller 2010, JBES 28(4)](https://doi.org/10.1198/jbes.2009.08046) (canonical; not re-fetched)
- Randomization tests under approximate symmetry (sign changes across clusters) are valid with few clusters — [Canay, Romano & Shaikh 2017, Econometrica 85(3)](https://doi.org/10.3982/ECTA13081) (canonical; not re-fetched)
- Design-based view: whether to cluster depends on whether sampling or assignment is clustered, not on correlation alone — [Abadie, Athey, Imbens & Wooldridge 2023, QJE 138(1), arXiv 1710.02926](https://arxiv.org/abs/1710.02926) (canonical; not re-fetched)

### Inferences
- With 24 equal-size clusters and a pure mean/contrast estimand, the leverages are all 1/G, so CR2 = (G/(G-1)) x CR0 = CR1 and the Bell-McCaffrey df equal G-1: CR2 adds nothing for V3/V4/V5 or the max-T contrasts. It only matters if any contrast is fit by regression with unbalanced covariates (e.g., if V2's interaction is estimated in a regression with missing cells). If V2 is computed as a per-slot difference-of-differences and then t-tested over 24 values, it is the same Ibragimov-Mueller construction and is fine.
- The main residual risk of t(23) is skewness of the 24 cluster-level differences (scores bounded with point masses; differences near the boundary can be skewed). A sign-flip randomization test over all 2^24 (about 16.8M) sign patterns is exact under symmetry, enumerable, and is the natural "second procedure" in the MacKinnon sense. A WCR bootstrap with Webb 6-point weights is equivalent in spirit. Either is a stronger robustness check than the percentile bootstrap.
- Estimand clarity is a hole a reviewer could press: the 24 slots are a designed 3 x 2 x 4 factorial, not a random sample of slots. Clustering by slot (df 23) targets generalisation to "new slot-like configurations" and is conservative; a stratified analysis (slot fixed effects, replicates as the random unit, df about 72) targets "these 24 configurations". Under Abadie et al. the choice should follow the claimed population. The paper should state which, and can report both (slot-clustered as primary is the conservative choice).
- Relative to the field (16% do any test; Miller uses z), slot-clustered paired t(23) is clearly above the LLM-eval bar.

### Gaps
- I found no 2025-2026 LLM-eval methods paper that specifically compares t(G-1), CR2, WCR and randomization inference at G around 20-30 for continuous agent scores; the guidance comes from econometrics plus Bowyer et al. (binary, tiny N).
- Could not verify whether Inspect AI's built-in clustered stderr uses t or z critical values.

## Q2. For bounded, zero-inflated [0,1] scores, are t intervals okay at n = 24, and what do papers recommend?

### Takeaway
At G=24, the t interval on cluster means (each the mean of 4 tasks x 3 epochs = 12 scores) and on paired differences is reasonable, because averaging and differencing substantially reduce skew and boundary mass. The percentile bootstrap is the weakest choice available at this size (known to be too narrow in small samples); LLM-eval methods papers recommend Bayesian (beta/beta-binomial, hierarchical GLM) or exact/score-type methods for small N, and statisticians recommend bootstrap-t/BCa over percentile. The gap is that the design does not (as described) include a coverage check on its own data-generating structure.

### Cited Findings
- Bowyer et al. find bootstrap intervals "perform poorly" in small-N LLM evals: in the IID setting "both CLT-based and bootstrap CIs show poor calibration"; for F1 the bootstrap "systematically under-cover[s]"; they recommend Wilson or Beta-Bernoulli for single accuracies and Bayesian paired models for comparisons — [Bowyer et al. 2025, arXiv 2503.01747](https://arxiv.org/html/2503.01747v3)
- HiBayES recommends multilevel Bayesian GLMs (with appropriate likelihoods) for low-data agentic evals — [Luettgau et al. 2025, arXiv 2505.05602](https://arxiv.org/abs/2505.05602)
- Percentile bootstrap intervals are too narrow for small samples (they effectively use the plug-in SD, smaller by sqrt((n-1)/n), and normal-like quantiles); bootstrap-t or "expanded percentile" intervals are recommended — [Hesterberg 2015, What Teachers Should Know About the Bootstrap, The American Statistician 69(4), arXiv 1411.5279](https://arxiv.org/abs/1411.5279) (canonical; not re-fetched)
- Agarwal et al. (NeurIPS 2021 outstanding paper) advocate stratified bootstrap interval estimates of aggregate performance plus robust aggregates (IQM) and performance profiles in few-run regimes — [Agarwal et al. 2021, arXiv 2108.13264](https://arxiv.org/abs/2108.13264)
- Zero-one inflated beta regression is the standard parametric model for [0,1] outcomes with point masses at 0 and 1 — [Ospina & Ferrari 2012, Computational Statistics & Data Analysis 56(6)](https://doi.org/10.1016/j.csda.2011.10.005) (canonical; not re-fetched)
- Graded (continuous) credit, rather than pass/fail, restores separability on saturated agent benchmarks; a clipped log-ratio score with cost as a separate axis is proposed — [Dong, Zhan & Hu 2026, Agent Benchmarks Stop Ranking Before They Run Out of Tasks, arXiv 2611.13541](https://arxiv.org/abs/2611.13541). (Relevant because CapacityBench's score = passed x min(1, cost ratio) is already a graded score, but its "passed" factor creates the mass at 0.)

### Inferences
- "Unclipped" t intervals that extend beyond [0,1] are honest and acceptable if disclosed; for paired differences the natural range is [-1,1] and this is rarely an issue.
- The real failure mode is degenerate clusters: if a model scores 0 (or 1) in most slots, cluster-level variance collapses and t intervals become too narrow, exactly the small-N/extreme-p regime where Bowyer et al. show CLT-type intervals fail. The design should pre-specify what happens for floor/ceiling models (e.g., report exact sign-flip p-values and a Bayesian or ZOIB sensitivity analysis for those comparisons).
- A cheap, high-credibility addition: a simulation coverage study that resamples or parametrically simulates (e.g., from a fitted zero-one-inflated beta with slot random effects) data like the observed data, and reports the empirical coverage of the primary t(23), sign-flip and bootstrap procedures. That directly answers the MacKinnon "which procedure to trust here" question and pre-empts the Bowyer critique.
- Recommendation: demote or replace the percentile bootstrap. If a bootstrap is kept, use BCa or bootstrap-t (studentised) at the cluster level; do not present the percentile bootstrap as corroborating the t interval, because at G=24 it is expected to be narrower than the t, not more conservative.

### Gaps
- No source found that quantifies t(23) coverage for zero-inflated bounded cluster means specifically; this has to come from the team's own simulation.

## Q3. Multiple comparisons, epochs/seeds, variance decomposition and ranking uncertainty in recent papers

### Takeaway
Most LLM/agent benchmark papers report per-model point estimates, sometimes with 95% CIs, and do essentially no multiplicity control; Holm over a confirmatory family plus max-T simultaneous intervals is well above the field's bar. Typical repeated-sampling depth is 1-5 attempts per task (3 is common; pass^k work uses up to 8). Variance decomposition (between-slot, within-slot, within-task epoch noise) is recommended by Miller and Madaan et al. but rarely reported. Bootstrap rank intervals are common in leaderboards but are statistically fragile; projection-based rank sets from simultaneous pairwise intervals are the rigorous alternative.

### Cited Findings
- Multiple-comparison corrections (Bonferroni, Holm, FDR) are "almost absent" in LLM evaluation — [ICLR Blogposts 2026](https://iclr-blogposts.github.io/2026/blog/2026/why-ai-evaluations-need-error-bars/)
- Miller's article does not discuss multiple comparisons at all — [Miller 2024, arXiv 2411.00640](https://arxiv.org/html/2411.00640v1)
- Repeated sampling: each question's score as a mean of K samples cuts the conditional variance by K; gains flatten once sigma^2/K is small relative to between-question variance (in his example K=2 removes 1/3 of variance, K=4 1/2, K=6 5/9, limit 2/3). He warns not to lower temperature to reduce variance — [Miller 2024](https://arxiv.org/html/2411.00640v1)
- Madaan et al. measure seed variance and other variance components across many models and recommend practitioners factor variance into comparisons; IRT/item analysis "struggle to meaningfully reduce variance" — [Madaan et al. 2024, Quantifying Variance in Evaluation Benchmarks, arXiv 2406.10229](https://arxiv.org/abs/2406.10229)
- Typical attempt counts: DevStral reports 3 independent attempts per task (as summarised in [ICLR Blogposts 2026](https://iclr-blogposts.github.io/2026/blog/2026/why-ai-evaluations-need-error-bars/)); Terminal-Bench 2.0 shows 95% CIs on per-model resolution rates — [Terminal-Bench paper, arXiv 2601.11868](https://arxiv.org/html/2601.11868v1); tau-bench introduced pass^k reliability with up to k=8 trials — [Yao et al. 2024, arXiv 2406.12045](https://arxiv.org/abs/2406.12045) (canonical; not re-fetched)
- Agentic Benchmark Checklist (NeurIPS 2025 D&B) audited 10 widely used agentic benchmarks, found issues that can misestimate performance by up to 100% relative, and includes reporting guidance (e.g., say whether error bars are SD or SE) — [Zhu et al. 2025, Establishing Best Practices for Building Rigorous Agentic Benchmarks](https://papers.neurips.cc/paper_files/paper/2025/file/f316275b44ee2de533102913828a8107-Paper-Datasets_and_Benchmarks_Track.pdf)
- Top SWE-bench Verified submissions are statistically tied; neighbouring top-ten agents differ by less than the verifier's own error — [Dong et al. 2026, arXiv 2611.13541](https://arxiv.org/abs/2611.13541)
- Selection after search inflates the winner's score ("winner's curse"); the proposed SIREN protocol freezes the shortlist, separates selection from held-out evaluation, and uses a multiplier bootstrap for simultaneous inference on pre-specified comparisons — [Zhang et al. 2026, arXiv 2605.05973](https://arxiv.org/abs/2605.05973)
- Simultaneous inference for many contrasts via max-T (single-step) is standard — [Hothorn, Bretz & Westfall 2008, Biometrical Journal 50(3)](https://doi.org/10.1002/bimj.200810425) (canonical; not re-fetched)
- Rigorous confidence sets for ranks are built from simultaneous pairwise intervals (marginal and simultaneous rank CIs); naive bootstrap of ranks is unreliable near ties — [Mogstad, Romano, Shaikh & Wilhelm 2024, Review of Economic Studies 91(1)](https://doi.org/10.1093/restud/rdad006) (canonical; not re-fetched)
- Older but still the NLP reference: test choice and multiplicity guidance — [Dror et al. 2018, The Hitchhiker's Guide to Testing Statistical Significance in NLP, ACL](https://aclanthology.org/P18-1128/) (canonical; not re-fetched; older result)

### Inferences
- Holm over V2-V5 plus max-T for all-models-vs-baseline is above the bar. Holm over 21 pairs per mode, labelled secondary, is fine; say explicitly that pairwise results are exploratory and that the max-T family and the Holm family are separate error-rate guarantees.
- V3 has a selection hole: "best budget-matched search baseline" must be chosen without held-out data (on dev or validation seeds, or fixed in the pre-registration). If chosen on held-out scores, the comparison inherits a winner's-curse bias (conservative for an "Opus beats baseline" claim, anti-conservative for a "baseline beats Opus" claim). Cite SIREN and state the selection rule.
- 3 epochs is typical. Its value should be justified with a variance decomposition: report the share of variance from slot, replicate-within-slot, and epoch-within-task (Miller's omega^2 vs sigma^2/K). If epoch variance is already small relative to between-task variance, more epochs buy little; if large, the MDE table should show how much K=5 would help.
- Bootstrap rank intervals: replace or supplement with rank sets implied by the max-T simultaneous pairwise intervals (Mogstad et al.). That is nearly free since max-T is already computed, and it fixes a known weakness. Split-half Kendall tau is fine as a descriptive stability statistic; state that with 48 tasks per half it is noisy.

### Gaps
- No systematic count found of how many 2025-2026 agent benchmark papers use multiplicity corrections or report variance decompositions; the "almost absent" claim is a blog's assessment, and the 16% figure covers any statistical test.
- Could not confirm Terminal-Bench 2.0's exact number of trials per task.

## Q4. Pre-registration and confirmatory vs exploratory labelling in ML eval papers

### Takeaway
Pre-registration is rare in ML. The main precedent is the NeurIPS 2020-2021 pre-registration workshops (PMLR vols 148 and 181); I found no continuing pre-registration track at NeurIPS/ICLR in 2025-2026. A pre-registered confirmatory family with Holm and a TOST equivalence leg is therefore unusual and above the bar, provided the registration is time-stamped before the v2 data exist and its link to the v1 results that motivated it is disclosed.

### Cited Findings
- NeurIPS 2020 workshop "The pre-registration experiment: an alternative publication model for machine learning research" (Bertinetto, Henriques, Albanie, Paganini, Varol): papers are reviewed on protocol and design before results — [NeurIPS 2020 workshop page](https://neurips.cc/virtual/2020/workshop/16158); proceedings [PMLR vol. 148](https://proceedings.mlr.press/v148/), e.g. [Bertinetto et al. 2021](https://proceedings.mlr.press/v148/bertinetto21a.html)
- NeurIPS 2021 Workshop on Pre-registration in Machine Learning — [NeurIPS 2021 workshop page](https://neurips.cc/virtual/2021/workshop/21885); proceedings [PMLR vol. 181](https://proceedings.mlr.press/v181)
- The NeurIPS paper checklist requires authors to report error bars or significance and state what variability they capture (item "Experiment statistical significance") — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist) (canonical; not re-fetched this session)
- BetterBench (NeurIPS 2024 D&B) scores benchmarks on 46 best-practice criteria, including statistical significance reporting, and finds wide quality gaps — [Reuel et al. 2024, arXiv 2411.12990](https://arxiv.org/abs/2411.12990) (canonical; not re-fetched)
- 2026 agentic benchmark guidance lists "missing statistical tests" among frequent audit findings — [Vrdoljak et al. 2026, How to Create a Benchmark: Best Practices in the Agentic Era, arXiv 2612.05127](https://arxiv.org/abs/2612.05127)
- TOST equivalence testing (two one-sided tests; equivalently a 90% CI inside the margin) — [Lakens 2017, Social Psychological and Personality Science 8(4)](https://doi.org/10.1177/1948550617697177) (canonical; not re-fetched)

### Inferences
- Pre-registering V2-V5 with Holm and TOST exceeds what nearly every ML benchmark paper does. To be credible to reviewers it needs: (1) a public, time-stamped artefact before v2 data collection (an OSF/AsPredicted entry, or a signed git tag plus hash quoted in the paper); (2) explicit disclosure that the hypotheses were informed by v1 results (the v1 Opus-Haiku gap became "no longer detectable" under a post-hoc latency sensitivity, per the project's own thesis A9), so V5 is a replication attempt rather than a fresh prediction; (3) a statement of whether any v1 tasks, slots or seeds reappear in v2 (overlap weakens the confirmatory claim).
- Keep the confirmatory/exploratory split visible in every table (e.g., a column "family: confirmatory Holm / max-T / exploratory").
- V5 "two-sided with sign rule" is standard practice for directional decisions (the type III error is bounded by alpha/2); fine.

### Gaps
- I found no post-hoc evaluation of the NeurIPS pre-registration workshops' outcomes, and no 2025-2026 NeurIPS/ICLR main-track benchmark paper that I could confirm was formally pre-registered. Absence of evidence from a limited search, not proof of absence.

## Q5. Power analysis: how often reported, and are MDEs of 0.15-0.25 adequate?

### Takeaway
Power analyses are rare in NLP/LLM-eval papers, so reporting an MDE table is above the bar. But an MDE of 0.15-0.25 on a [0,1] score is large (15-25 points), and with the planned TOST margin of +/-0.10 the equivalence leg of V2 is close to unpowered. Reviewers will read null results on V2/V5 and most of the 21 pairwise comparisons as uninformative unless this is stated up front.

### Cited Findings
- Card et al. (EMNLP 2020): power "has largely been ignored by the NLP community"; underpowered experiments are common; e.g., typical 2000-sentence MT test sets have about 75% power to detect 1 BLEU — [Card et al. 2020, With Little Power Comes Great Responsibility, arXiv 2010.06595](https://arxiv.org/abs/2010.06595) (older result, 2020)
- Miller gives the sample-size and MDE formulas: n = (z_{alpha/2}+z_beta)^2 (omega^2 + sigma_A^2/K_A + sigma_B^2/K_B)/delta^2, and suggests new evals have at least about 1,000 questions for good signalling ability (on his worked example) — [Miller 2024, arXiv 2411.00640](https://arxiv.org/html/2411.00640v1)
- ICLR 2026 blog: "plan evaluation sample sizes to achieve meaningful power rather than recycling whatever dataset happens to be available" — [ICLR Blogposts 2026](https://iclr-blogposts.github.io/2026/blog/2026/why-ai-evaluations-need-error-bars/)
- Vrdoljak et al. (Dec 2026) recommend pre-collection power analysis and paired, clustered comparisons — as summarised in search results for [arXiv 2612.05127](https://bytez.com/docs/arxiv/2612.05127/paper) (the abstract itself does not mention power; treat as secondary)
- Small benchmarks can be made efficient with IRT-based item selection — [Polo et al. 2024, tinyBenchmarks, arXiv 2402.14992](https://arxiv.org/abs/2402.14992) (canonical; not re-fetched)

### Inferences
- Worked check of the TOST leg (my calculation, using t(23)): for 80% power at two-sided alpha 0.05, MDE ~ (2.07 + 0.86) x SE ~ 2.93 SE. If MDE = 0.15, SE ~ 0.051 and the 90% CI half-width is 1.714 x 0.051 ~ 0.088, so equivalence within +/-0.10 is declared only if |estimate| < ~0.012: power about 19% even when the true effect is exactly 0. If MDE = 0.25, SE ~ 0.085 and the half-width ~0.146 exceeds the margin, so TOST power is 0. Holm adjustment makes this worse. Unless V2's SE is much smaller than these MDEs imply (the interaction SE is usually larger than a main-effect SE), the TOST leg should be either dropped, given a wider margin justified on substantive grounds, or reported with its (low) power explicitly.
- Adequacy depends on expected effects: if the scientifically relevant gaps (e.g., Opus vs Haiku, LLM vs analytic planner) are on the order of 0.05-0.10, the design detects only large effects. The paper should (a) report the MDE per confirmatory test after Holm, (b) report CI widths so readers can judge informativeness of nulls, (c) frame the 21-pair tables as descriptive.
- Options to cut MDE: more replicates per slot (increases within-slot precision but not G), more slots (raises G, the binding constraint for clustered inference), or a stratified (slot-fixed) estimand if the claim is restricted to the 24 designed configurations.

### Gaps
- No 2025-2026 survey found that counts how many benchmark papers report a power analysis; evidence of rarity is Card et al. (2020) and the 16% any-test figure from Bean et al. (2025).

## Per-element verdict and concrete gaps (synthesis)

### Takeaway
Overall the v2 inference plan is above the bar for ML benchmark papers on almost every element (field baseline: 16% run any statistical test; multiplicity control "almost absent"; power and pre-registration rare). Its weak points are a weak secondary procedure (percentile bootstrap), an essentially unpowered TOST leg, an unstated estimand for slot clustering, a selection rule for V3's "best" baseline, fragile bootstrap rank intervals, and the v1-to-v2 confirmatory lineage.

### Cited Findings
- Field baseline and recommendations: [Bean et al. 2025](https://arxiv.org/html/2511.04703v1); [ICLR Blogposts 2026](https://iclr-blogposts.github.io/2026/blog/2026/why-ai-evaluations-need-error-bars/); [Miller 2024](https://arxiv.org/html/2411.00640v1); [Bowyer et al. 2025](https://arxiv.org/html/2503.01747v3); [Zhu et al. 2025 ABC](https://papers.neurips.cc/paper_files/paper/2025/file/f316275b44ee2de533102913828a8107-Paper-Datasets_and_Benchmarks_Track.pdf); econometric few-cluster guidance [MacKinnon-Nielsen-Webb 2023](https://econpapers.repec.org/RePEc:eee:econom:v:232:y:2023:i:2:p:272-299), [MacKinnon 2026](https://arxiv.org/abs/2604.02000); selection bias [Zhang et al. 2026](https://arxiv.org/abs/2605.05973)

### Inferences
Verdict per element (relative to 2025-2026 top-venue benchmark practice and to the methods literature):

| Element | Verdict | Why / what to change |
|---|---|---|
| 96 tasks = 24 slots x 4 replicates, clustering by slot | At bar (above LLM-eval practice; G=24 is below econometric comfort of ~50) | State the estimand (new configurations vs these 24); report slot-clustered (primary) and slot-stratified (sensitivity). |
| 3 epochs per task | At bar (1-5 typical) | Add a variance decomposition (slot / replicate / epoch) to justify K=3. |
| Paired, slot-cluster t(23), unclipped | Above bar for ML; at bar for econometrics | Equivalent to Ibragimov-Mueller and to CR2/BM for balanced means. Add an exact sign-flip randomization test (2^24 patterns) or WCR bootstrap as the corroborating procedure. |
| Percentile cluster bootstrap B=2000 (secondary) | Below bar as a robustness check | Expected to be narrower than t at G=24 (Hesterberg; Bowyer). Replace with sign-flip/WCR, or use BCa/bootstrap-t; B=2000 is fine for SEs but use >=10,000 for tail p-values/CI endpoints. |
| Bounded, zero-inflated scores | At bar, with a hole | Pre-specify floor/ceiling handling; run a coverage simulation on the observed structure (e.g., ZOIB with slot effects); optional Bayesian (HiBayES-style) sensitivity. |
| Confirmatory family V2-V5 with Holm | Above bar | Keep; publish the registration with a timestamp/hash; disclose v1 lineage and any task/seed overlap. |
| V2 one-sided interaction + TOST +/-0.10 | Interaction: above bar. TOST leg: below bar (near-zero power) | Report TOST power; widen the margin with a substantive justification, or drop the equivalence claim. |
| V3 Opus loadtest minus best budget-matched search baseline at pre-set delta | At bar, with a selection hole | Fix which baseline is "best" on dev/validation seeds or in the registration, never on held-out; cite winner's-curse literature. |
| V4 vs analytic queueing planner, margin 1.1 | Above bar (an analytic non-LLM reference is a strong control) | State whether the 1.1 margin is a ratio on cost or on score, and why. |
| V5 Opus minus Haiku, two-sided + sign rule | At bar | Label as a replication of a v1 finding that weakened post hoc. |
| Max-T simultaneous intervals vs baseline | Above bar | Keep; also derive rank confidence sets from them. |
| Holm across 21 pairs per mode (secondary) | Above bar | Label exploratory; say which family each guarantee covers. |
| Split-half Kendall tau | At bar (descriptive) | Report with its own uncertainty (it is noisy with 48 tasks per half). |
| Bootstrap rank intervals | Below bar | Naive rank bootstrap is unreliable near ties; use Mogstad et al. projection rank sets from max-T. |
| Power/MDE table (0.15-0.25) | Above bar to report; MDE itself coarse | Report post-Holm MDEs; show CI widths; frame pairwise nulls as uninformative; consider more slots to raise G. |

### Gaps
- Several canonical references (Cameron-Miller, Imbens-Kolesár, Bell-McCaffrey, Ibragimov-Mueller, Canay-Romano-Shaikh, Hesterberg, Mogstad et al., Hothorn et al., Lakens, Ospina-Ferrari, Abadie et al., NeurIPS checklist) were cited from established knowledge and not re-opened this session; their bibliographic data should be spot-checked before they go into a paper.
- The TOST power figures are my own back-of-envelope calculation from the stated MDE range, assuming the V2 SE matches that MDE; they should be recomputed from the project's actual pilot variance.

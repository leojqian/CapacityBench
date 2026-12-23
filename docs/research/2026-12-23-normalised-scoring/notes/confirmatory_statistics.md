# Confirmatory statistics for normalised (gap-closed) and win-rate metrics in small, clustered benchmarks (CapacityBench v2)

Setting assumed throughout (taken from the assignment, not re-checked in the repo): 96 tasks in C = 48 cells (shape × model profile × tightness), 2 tasks per cell; each LLM runs 3 epochs per task in 2 modes; per-task score s ∈ [0,1]; the template is a non-LLM, deterministic baseline, so s_template is a fixed number per task. The registered V3–V5 tests use an exact cluster sign-flip permutation over the 48 cells, max-T simultaneous intervals and Holm across V3–V5. Proposed additions: G = Σ(s_agent − s_template) / Σ(1 − s_template) and W = the share of tasks where s_agent > s_template.

Items marked **[memory, not re-verified]** come from background knowledge and were not checked against a source in this session.

## Q1. Inference for ratio-of-sums metrics like G under clustering (bootstrap, linearisation, Fieller, small denominators, and whether a permutation test on the numerator tests G > 0)

### Takeaway
Because the template is deterministic, the denominator D = Σ(1 − s_template) is a fixed constant for a given task set. G is then just the paired mean difference rescaled by n/D, and the exact cell sign-flip test of the numerator is exactly the test of G > 0. Its interval is the V3-style interval multiplied by n/D. The ratio machinery (linearisation, cluster bootstrap, Fieller) is needed only if the target is a super-population of tasks, and with 48 cells and a denominator far from 0 the three methods should agree closely. One caveat: if the template is the same baseline V3 already tests against, then "G > 0" is the same hypothesis as V3, with the same p-value.

### Cited Findings
- Survey statistics treats a ratio of totals R̂ = ŷ/x̂ by Taylor linearisation. The variance of the ratio is approximated with a Taylor expansion, and "the linearization method is used in most survey analysis software products for variance estimation of ratio estimators and for more complicated nonlinear estimators." — [University of Helsinki lecture notes on survey analysis](https://wiki.helsinki.fi/xwiki/bin/download/mathstatKurssit/Home/Kev%C3%A4t%202010/Otanta-aineistojen%20analyysi%2C%20kev%C3%A4t%202010/WebHome/Diat_2b.pdf?rev=1.1)
- For a ratio of two sums Y/Z, the linearised residual is built from y_i − Q·z_i, where Q is the estimated ratio (Särndal-style linearisation). — [balance package paper, arXiv 2307.06024, appendix](https://arxiv.org/pdf/2307.06024)
- For stratified multistage cluster samples, the linearised variance is computed from cluster-level totals of the Taylor deviates, so the cluster is the resampling and variance unit. — [arXiv 2203.05409](https://arxiv.org/pdf/2203.05409)
- Statistics Canada has published small-sample corrections to the usual linearised variance of the ratio estimator. That variance is known to be biased in small samples. — [Survey Methodology 2019, "On a new estimator for the variance of the ratio estimator with small sample corrections"](https://www150.statcan.gc.ca/pub/12-001-x/2019003/article/00003/01-eng.htm)
- One guide to confidence limits for ratios reports, by simulation, that alternatives to Fieller's method can cover much less than their nominal level. — [arXiv 0710.2024, "Ratios: A short guide to confidence limits and proper use"](https://arxiv.org/pdf/0710.2024)
- Fieller's theorem has a geometric treatment with bootstrap generalisations. — [arXiv 0711.0198](https://arxiv.org/pdf/0711.0198)
- In cluster randomised trials, bootstrap intervals can have poor coverage when there are few clusters. — [PMC535558, bootstrap for cost data in cluster randomised trials](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC535558/)
- For rate-ratio estimators in cluster randomised trials, the asymptotic versions worked well only with roughly 32 or more clusters per arm. — [PMC9292872](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9292872/)
- Cameron & Miller (2015) say "few" clusters ranges, depending on the setting, from fewer than 20 to fewer than 50 in the balanced case. With few clusters, tests based on cluster-robust standard errors over-reject and intervals are too narrow unless adjusted; Section VI.C.2 covers the wild cluster bootstrap. — [Cameron & Miller, J. Human Resources 50(2):317–372](https://jhr.uwpress.org/content/50/2/317); [eScholarship PDF](https://escholarship.org/content/qt1jq5d0pq/qt1jq5d0pq.pdf)
- MacKinnon, Nielsen & Webb develop fast jackknife (CV3) and bootstrap methods for cluster-robust inference because the standard CV1 cluster-robust standard error can be unreliable. — [arXiv 2301.04527](https://arxiv.org/pdf/2301.04527)
- A sign-flip test is exact when the distribution is symmetric about zero. Otherwise it is "at least asymptotically pointwise level α" when the variance is finite. — [Ritzwoller, Romano & Shaikh, "Randomization Inference: Theory and Applications," arXiv 2406.09521 §3.2](https://arxiv.org/html/2406.09521v2)
- Chung & Romano (2013): permuting a studentised statistic gives a test that is exact under the sharp null and asymptotically valid under the weak null. — search summary pointing to [Ritzwoller, Romano & Shaikh](https://arxiv.org/html/2406.09521v2) and [NSF PAR 10167780](https://par.nsf.gov/servlets/purl/10167780); the original theorem was not read here.
- For a one-sample sign flip, studentising cannot change the p-value, because Σd_c² does not change under sign flips. — reported in a search summary of an arXiv paper ([arXiv 2102.04423](https://arxiv.org/pdf/2102.04423.pdf)); not checked in a peer-reviewed source. The algebra is standard (see Inferences).
- **[memory, not re-verified]** The textbook linearised variance of a ratio of cluster totals is V̂(R̂) = [C/(C−1)] Σ_c (y_c − R̂x_c)² / X̂², where X̂ = Σ_c x_c (Cochran, *Sampling Techniques*, ch. 6; Lohr, *Sampling*, ch. 4/9). R̂ is biased of order 1/C.
- **[memory, not re-verified]** Fieller interval: the set of θ with (N̂ − θD̂)² ≤ t² V̂(N̂ − θD̂). It is a bounded interval only if D̂²/V̂(D̂) > t², that is, if the denominator differs significantly from 0. When g = t²V̂(D̂)/D̂² is small (often quoted as below about 0.05), it agrees with the delta method.
- **[memory, not re-verified]** Davison & Hinkley (1997) prefer studentised (bootstrap-t) and BCa intervals to percentile intervals for smooth statistics such as ratios, because they are second-order accurate. A cluster bootstrap must resample whole clusters. Agarwal et al. instead found percentile intervals best for few-run deep RL (see Q3), which is a different regime.
- **[memory, not re-verified]** Hake's (1998) "normalised gain" in physics education, ⟨g⟩ = (post − pre)/(100 − pre) computed from class averages rather than by averaging per-student gains, is a long-standing example of a set-level gap-closed ratio. It is preferred partly because per-unit gains explode when pre is near the maximum.

### Inferences
- **Exact equivalence of the test (fixed-task frame).** Let n_c = Σ_{i∈c}(s_agent,i − s_template,i) and D = Σ_i(1 − s_template,i) > 0, with D the same on every sign flip. Then Ĝ = Σ_c n_c / D. The sign-flip statistic Σ_c ε_c n_c / D is a strictly increasing function of Σ_c ε_c n_c, so the p-value is identical. The equivalence needs the permutation statistic to be numerator/D with D held fixed. Recomputing the denominator on each flip as if the flip swapped "agent" and "template" breaks it, because swapping labels would put the agent's scores into the denominator. The null under test is the cell-symmetry null for the paired differences, which is the same null V3 uses.
- **Super-population frame.** If inference is meant to cover new tasks drawn from the generator, D is random but E[D] > 0. Then sign(G_pop) = sign(E[n_c]), so "G > 0" is still equivalent to a mean numerator above 0, and the same sign-flip test applies (asymptotically valid under the weak null, by the Ritzwoller–Romano–Shaikh result). Only the interval changes.
- **Studentising adds nothing for the test.** For a sign flip, t = S / sqrt((CΣn_c² − S²)/(C−1)), where S = Σε_c n_c, is monotone in S because Σn_c² does not change under flips. The studentised and raw sign-flip p-values are therefore identical. Under heterogeneous effects, the sign-flip variance Σn_c² is at least as large as the true variance Σ Var(n_c), so the test is conservative rather than anti-conservative under the weak null. That is a desirable direction.
- **Interval for G, recommended order:**
  1. Fixed-task (conditional) frame: CI(G) = (n/D) × CI(mean paired difference), using the interval V3 already produces (sign-flip inversion under a constant-shift model, or max-T). This is exact up to the shift model and costs nothing.
  2. Super-population check (sensitivity): linearised SE using cell residuals e_c = n_c − Ĝ·d_c, with d_c = Σ_{i∈c}(1 − s_template,i), V̂ = [C/(C−1)] Σe_c²/D², and t on C − 1 = 47 df. Report it alongside a cell-level cluster bootstrap (resample the 48 cells; BCa with jackknife-over-cells acceleration, or bootstrap-t). With C = 48, balanced cells of 2 tasks and a denominator far from 0, delta, BCa and Fieller should differ only in the second decimal place. Fieller becomes necessary only if g = t²V̂(D̂)/D̂² is not small.
- **When the denominator is small.** Here D is small only if the template matches the oracle on most tasks. Pre-register a guard: if D/n < some floor (for example 0.1), or if Fieller's g is above 0.1, report G as unstable and fall back to the raw mean difference. Tasks with s_template = 1 add 0 to D and (s_agent − 1) ≤ 0 to the numerator, so G ≤ 1 always, while G can go below 0 (down to −Σs_template/D). A per-task normalised mean (average of (s_a − s_t)/(1 − s_t)) is undefined at s_t = 1 and explodes near it. That is the standard argument for the set-level ratio (the "gain of averages", as in Hake).
- **Redundancy check.** If "the template" is the same non-LLM baseline that V3 tests against, the G test is V3's test, with the same p-value. Adding it to the Holm family would spend alpha on a duplicate. G should then be the effect-size scale on which V3 is reported, not a new hypothesis. If the template is a different baseline, G tests a new hypothesis (agent beats template), and Q5 applies.

### Gaps
- I found no source that directly evaluates cluster-bootstrap, linearised or Fieller intervals for a ratio of sums with about 50 clusters. The evidence is assembled from adjacent literatures (cluster trials, survey ratio estimators, Fieller simulations).
- I found no ML-evaluation paper that uses a "gap closed" ratio of sums with a stated inferential method. The equivalence argument above is derived, not cited.
- The Cochran/Lohr formula and the Fieller conditions were not re-verified against the books in this session.

## Q2. Win-rate / probability-of-improvement inference (rliable PoI, clustered sign tests, ties, exact tests over clusters)

### Takeaway
A strict "beats-template rate" W has no natural null value: ties at (1,1) and (0,0) push it down, and its interpretation depends on the tie rate. The testable, tie-robust form is the net win rate Δ = P(agent > template) − P(agent < template), equivalently PoI − 0.5 with ties counted as one half (the rliable convention). It is tested exactly by the same 48-cell sign-flip machinery applied to the cell sums of (1[>] − 1[<]), which is a clustered sign test. Report W, the loss rate and the tie rate descriptively alongside it.

### Cited Findings
- rliable's `probability_of_improvement(scores_x, scores_y)` returns "P(X_m > Y_m) averaged across tasks". For each task it sets 0.5 if the two score vectors are identical (`np.array_equal`). Otherwise it uses `scipy.stats.mannwhitneyu(..., alternative='greater')` divided by `num_runs_x * num_runs_y`, then takes `np.mean` over tasks. — [rliable metrics.py](https://raw.githubusercontent.com/google-research/rliable/master/rliable/metrics.py)
- **[memory, not re-verified]** SciPy's Mann–Whitney U statistic counts a tied pair as 1/2. Per task, PoI therefore equals P(X > Y) + ½P(X = Y).
- Agarwal et al. define PoI as "how likely it is for X to outperform Y on a randomly selected task". They warn that it "does not account for the size of improvement" and "does not distinguish between two algorithms which uniformly improve on all tasks by 1% and 100%" (§4.3, §5). — [Agarwal et al., "Deep RL at the Edge of the Statistical Precipice," arXiv 2108.13264](https://ar5iv.labs.arxiv.org/html/2108.13264)
- In rliable, PoI intervals are computed with `StratifiedIndependentBootstrap`, described as useful for metrics such as "average probability of improvement". Examples in the README use reps = 2000 for PoI. — [rliable library.py](https://raw.githubusercontent.com/google-research/rliable/master/rliable/library.py); [rliable README](https://github.com/google-research/rliable)
- Agarwal et al. advise avoiding dichotomous significance tests in favour of interval estimates (Section 2 remark). — [arXiv 2108.13264](https://ar5iv.labs.arxiv.org/html/2108.13264)
- Clustered paired rank tests exist. Rosner, Glynn & Lee (Biometrics 2006) adjust the variance of the signed-rank statistic for within-cluster correlation, assuming a common intracluster correlation. They are implemented in R `clusrank` (`clusWilcox.test(..., paired=TRUE, method="rgl")`) and in Stata `cluswilcox`. — [clusrank paper, arXiv 1706.03409](https://arxiv.org/pdf/1706.03409)
- Textbook sign tests usually exclude ties (zero differences). I found nothing specific to ties in the clustered setting. — search summary ([clusrank, arXiv 1706.03409](https://ar5iv.labs.arxiv.org/html/1706.03409)); not otherwise verified.
- Sign-flip tests are exact under symmetry about 0 and asymptotically valid otherwise when the variance is finite. — [Ritzwoller, Romano & Shaikh, arXiv 2406.09521](https://arxiv.org/html/2406.09521v2)

### Inferences
- **Algebra of ties.** With p₊ = P(>), p₋ = P(<) and p₀ = P(=): PoI = p₊ + ½p₀, so PoI − ½ = ½(p₊ − p₋) = ½Δ. Testing PoI > ½ (rliable-style) is therefore the same as testing net wins > 0, and ties drop out of the numerator. W = p₊ alone conflates "agent better" with "few ties". For CapacityBench, ties at (0,0) (both fail) and (1,1) (both hit the oracle) are likely to be common, so W would move with task difficulty and template quality as much as with agent skill.
- **Exact clustered sign test.** Define w_c = Σ_{i∈c}(1[s_a,i > s_t,i] − 1[s_a,i < s_t,i]) ∈ {−2,…,2} and run the existing exact 48-cell sign flip on Σ_c w_c. Ties contribute 0, which conditions on non-ties automatically. Cells with w_c = 0 add nothing to the permutation distribution (they shrink the effective number of clusters but keep the test exact). The test is exact under the null that each cell's win/loss pattern is symmetric. This beats the RGL asymptotic correction at 48 clusters, because it is exact and needs no ICC assumption.
- **Epochs (pre-register one choice).**
  - (a) Compare the epoch-mean score with the template score. The estimand is "does the agent's average config beat the template".
  - (b) Per-task win share = mean over the 3 epochs of (1[>] + ½·1[=]). This is exactly rliable's per-task Mann–Whitney PoI with 3 runs against 1 deterministic template run.

  (b) is smoother (values in steps of 1/6 per task), and it matches Miller's advice to average resamples within a question before forming the cluster-level quantity. (a) has fewer ties than per-epoch comparison but discards epoch information.
- **Interval for Δ.**
  - Fixed-task frame: invert the sign-flip test (exact, but the score scale is discrete, so the interval is conservative).
  - Super-population frame: cell-level cluster bootstrap or a cluster-robust SE of mean(w_c)/2 with t₄₇.

  Bowyer et al. (Q4) caution that bootstrap intervals under-cover at small N, so prefer the test-inversion interval for the confirmatory statement.
- **Power.** A sign-type statistic discards magnitude. When the agent's gains are graded (partial cost wins), it is less powerful than the mean-difference / G test. Its value is robustness: it answers "on how many tasks is the agent better", which G cannot, because G can be driven by a few large wins.

### Gaps
- I did not verify SciPy's tie convention in the current SciPy docs, and I did not read the rliable paper's Appendix A.7 equation for PoI ties (the fetch was truncated).
- I found no published exact clustered sign test with explicit treatment of ties at score bounds. The sign-flip construction above is derived.

## Q3. rliable recommendations (IQM, stratified bootstrap, performance profiles): applicability to bounded, clustered, tie-heavy scores, and critiques

### Takeaway
rliable's default intervals treat the tasks as fixed and resample runs within tasks. With 3 epochs per task, that captures epoch noise only, not variation from the choice of tasks, and it ignores the cell clustering. IQM discards the 0/1 mass that is the substance of CapacityBench's score. So adopt only the parts of rliable that transfer: performance profiles (the empirical CDF of s, which handles atoms at 0 and 1 well) and PoI with ties counted as one half. Don't use IQM or the default stratified bootstrap for confirmatory claims.

### Cited Findings
- rliable `StratifiedBootstrap`: by default it resamples runs within each task. Tasks are resampled only with `task_bootstrap=True` ("Defaults to False which corresponds to (a)" = over runs only). `get_interval_estimates` defaults to `method='percentile'` and `reps=50000`; options include `basic`, `percentile`, `bc` and `bca`. — [rliable library.py](https://raw.githubusercontent.com/google-research/rliable/master/rliable/library.py)
- Agarwal et al.: "we re-sample runs with replacement independently for each task" (§4.1). Appendix A.5 notes that bootstrapping over tasks "results in much larger uncertainty due to high variations in performance across different tasks". So the main intervals do not include task-sampling variance. They found percentile intervals adequate "for as few as N=10 runs", and BCa "not as effective as percentile methods in the few-run deep RL regime". — [arXiv 2108.13264](https://ar5iv.labs.arxiv.org/html/2108.13264)
- IQM = `scipy.stats.trim_mean(scores, proportiontocut=0.25, axis=None)`, pooled over all runs and tasks. Optimality gap = `gamma - np.mean(np.minimum(scores, gamma))`. — [rliable metrics.py](https://raw.githubusercontent.com/google-research/rliable/master/rliable/metrics.py)
- Agarwal et al. note that "zero scores on nearly half of the tasks does not affect the median while IQM exhibits a severe degradation" (§4.3). I found no explicit warning about IQM with bounded scores or heavy ties. — [arXiv 2108.13264](https://ar5iv.labs.arxiv.org/html/2108.13264)
- Lafargue et al. (2024) challenge the practice of resampling tasks with replacement for few-shot learning intervals. They argue that intervals built that way answer a different question (which tasks happened to be sampled versus a fixed set), and that paired tests partly address this. — [arXiv 2409.02850](https://arxiv.org/abs/2409.02850v2)
- A 2025 paper on uncertainty for aggregate benchmark metrics resamples instances within each task and then applies the benchmark's own aggregation rule. It warns that overlapping 95% intervals do not show the absence of a significant difference. — [arXiv 2501.04234](https://arxiv.org/pdf/2501.04234)
- Bowyer et al. (ICML 2025) find bootstrap intervals poorly calibrated in small-N LLM evals ("both CLT-based and bootstrap CIs show poor calibration"; bootstrap intervals for F1 "systematically under-cover"). — [arXiv 2503.01747](https://arxiv.org/html/2503.01747)

### Inferences
- **The 0/1 masses defeat IQM.** If more than 25% of agent-task scores are 0 (fails), the 25% trim removes only part of that mass. IQM then responds to the pass/fail boundary in a non-linear way, and it never sees the top 25%, which includes exact oracle hits (s = 1). The fail rate and the exact-match rate are the most informative parts of CapacityBench's score, so IQM is the wrong summary. The arithmetic mean (equivalently 1 − optimality gap with γ = 1) is the natural aggregate and is what G and V3 already use.
- **The default bootstrap answers the wrong question.** With the template deterministic and the tasks fixed, a run-only bootstrap gives an interval for "this task set, epoch noise only". That is narrower than, and different from, both the permutation (conditional on cells) inference and the super-population inference. If an rliable-style interval is wanted, use cell-level resampling, which rliable does not do natively; `task_bootstrap=True` resamples tasks, not cells.
- **Performance profiles transfer well.** The empirical CDF of s per model, with step jumps at 0 and 1, displays the fail rate, the partial-credit distribution and the exact-hit rate at once. Recommend it as the main descriptive figure, with cell-bootstrap bands labelled as descriptive.

### Gaps
- I found no 2023–2025 paper that specifically critiques rliable for bounded scores or many ties. The critiques found are adjacent: task resampling (Lafargue 2024), small-N bootstrap calibration (Bowyer 2025). The final 14k characters of the Agarwal paper (Appendix A.7 onward) were not read.

## Q4. Evaluation-statistics guidance for LLM evals with few tasks and clustered questions (Miller 2024, Bowyer 2025, Madaan 2024; averaging epochs before clustering)

### Takeaway
The guidance agrees on three points: (1) average resamples (epochs) within a question before computing cluster-level quantities; (2) analyse paired per-question differences; (3) treat the cluster as the unit. At about 50 clusters, CLT-based cluster standard errors are borderline (Bowyer; Cameron & Miller). That supports the registered exact cell sign-flip for testing, with CLT or bootstrap intervals as secondary.

### Cited Findings
- Miller (2024, arXiv 2411.00640 v1, 1 Nov 2024) makes five recommendations:
  1. Standard errors via the CLT.
  2. Clustered standard errors "when questions are drawn in related groups".
  3. Reduce variance by resampling answers and by using next-token probabilities.
  4. Inference "on the question-level paired differences".
  5. Power analysis.

  Clustered SE (Eq. 4): SE_clustered = (SE²_CLT + (1/n²) Σ_c Σ_i Σ_{j≠i} (s_{i,c} − s̄)(s_{j,c} − s̄))^{1/2}. Paired SE (Eq. 7), and the paired clustered version (Eq. 8): "We therefore recommend using the paired version of the standard error estimate wherever practicable." — [Miller, arXiv 2411.00640 (HTML)](https://arxiv.org/html/2411.00640)
- Miller on epochs (§3.1, §3.3): "Suppose each question is sampled (answered) K times, and the score s_i is the mean of these K answer scores". Choose K so that E[σ_i²]/K ≪ Var(x), and compute the SE "across question-level mean scores". He warns that "computing a pooled standard error across all K N answers will be inconsistent". He also advises against lowering the temperature to reduce variance. For subsampling, sample "at the cluster level (i.e. drawing clusters in their entirety)" (App. C). He uses z = 1.96 throughout and does not discuss small cluster counts or degrees of freedom. — [Miller, arXiv 2411.00640](https://arxiv.org/html/2411.00640)
- Bowyer, Aitchison & Ivanova (ICML 2025): CLT intervals "dramatically underestimate uncertainty" on small evals. A nominal 95% CLT interval at N = 100 achieved 92.5% coverage (§3.1). They avoid naming a hard N. For clustered questions, "only the Bayesian method based on a clustered model (Eq. 8) achieves the right coverage across different sample sizes", and clustered standard errors fail at small N (§3.2). For paired comparisons they recommend "the paired Bayes method" (§3.4). Sub-tasks should be treated separately rather than pooled as i.i.d. Code: `bayes_evals`. — [arXiv 2503.01747 (HTML)](https://arxiv.org/html/2503.01747); [PMLR v267](https://proceedings.mlr.press/v267/bowyer25a.html)
- Madaan et al. (2024, NeurIPS 2024 workshop) define benchmark "seed variance" as the standard deviation of a metric across models that differ only in initialisation seed (10 seeds, 210 checkpoints). They report that it is generally smaller than bootstrapped 95% intervals, the latter claim via a third-party summary. — [arXiv 2406.10229](https://arxiv.org/abs/2406.10229); third-party summary: [themoonlight.io review](https://www.themoonlight.io/review/quantifying-variance-in-evaluation-benchmarks)
- Cameron & Miller: "few" clusters means fewer than 20 to fewer than 50 in balanced designs, and cluster-robust tests over-reject there. — [JHR 50(2)](https://jhr.uwpress.org/content/50/2/317)

### Inferences
- **Average epochs first.** Average the 3 epochs to a per-task score, then sum within cells. Cells are balanced (2 tasks), so cell sums and cell means give identical inference. This is Miller's recommended order. Pooling the 3 × 96 epoch-level scores as independent would understate the SE, which Miller calls inconsistent. The registered 48-cell sign flip already does this, provided the epoch mean feeds n_c.
- **Why the exact test is right here.** At C = 48, Bowyer's and Cameron & Miller's evidence both say CLT cluster standard errors are at the edge of reliability. The exact sign flip needs no CLT for the test, and the studentised form is identical to the raw one (Q1), so no degrees-of-freedom choice is needed. For intervals, a cluster-robust t interval with 47 df (CR2/CV3-type small-sample correction, MacKinnon–Nielsen–Webb) or a Bayesian clustered model in the style of Bowyer is a reasonable sensitivity check.
- **Variance sources.** Epochs give within-task (sampling) variance. Cells give task-composition variance. The two modes are separate analyses or a stratum, not extra replicates. Reporting the share of variance from epochs versus cells (as Miller does for K) tells readers whether more epochs or more tasks would buy precision. That matters for the v2 budget.

### Gaps
- Miller's paper does not address small numbers of clusters. Bowyer's clustered Bayesian model was not checked for a paired, bounded-continuous score (their models are for binary outcomes). It may not transfer directly to s ∈ [0,1].
- The Madaan "smaller than bootstrap CI" claim was not verified in the paper text.

## Q5. Multiplicity: adding co-primary metrics to an existing Holm family vs secondary/descriptive; gatekeeping; amending a registered analysis before data collection

### Takeaway
Do not add G or W to the V3–V5 Holm family. G's test duplicates V3 if the template is the V3 baseline. W is a robustness estimand with lower power. Adding either one enlarges the Holm family and lowers power for V3–V5. Instead:
- report G as the effect-size scale for the agent-versus-template comparison, with its interval;
- make the net-win test a secondary hypothesis behind a serial or fixed-sequence gate after V3–V5 (or use a Bretz graphical procedure), so that the familywise error rate stays controlled across both families;
- record the change as a dated pre-data amendment with its rationale.

### Cited Findings
- FDA, *Multiple Endpoints in Clinical Trials* (final, October 2022):
  - Co-primary endpoints apply "when demonstrating an effect on each of the endpoints is critical". In that case "there is no multiplicity problem", but "co-primary endpoint testing increases the Type II error rate" (§III.C.1).
  - When any one of several primary endpoints can establish efficacy, Type I error control "for the primary endpoint family is critical", and "The Holm and Hochberg methods ... are more powerful than the Bonferroni method" (§III.C.2, Appendix §1).
  - "When an effect on the primary endpoint is shown, the secondary endpoints can be formally tested" (§III.A.2). "The overall Type I error rate should control for the primary and secondary endpoint families all together" (§III.A.3).
  - Fixed-sequence: "tests endpoints in a predefined order, all at the same significance level alpha"; "further testing stops as soon as there is a failure" (Appendix §5).
  - Prespecification: "Changes in the analytic plan to perform additional analyses can reintroduce a multiplicity problem", and "The statistical analysis plan should not be changed after unmasking of treatment assignments" (§II.C).
  - "Exploratory endpoints do not need multiplicity adjustment because they are generally not used to support conclusions" (§III.A.2). Descriptive analyses should not be presented "in ways that imply a statistically rigorous conclusion" (§II.C).

  — [FDA guidance page](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/multiple-endpoints-clinical-trials); [full text, NLM](https://collections.nlm.nih.gov/txt/nlm:nlmuid-9918504488206676-pdf); [Federal Register notice, 21 Oct 2022](https://regulations.justia.com/regulations/fedreg/2022/10/21/2022-22882.html)
- Gatekeeping:
  - Serial: family F_{i+1} is tested if and only if every hypothesis in F_i is rejected.
  - Parallel: F_{i+1} is tested if at least one hypothesis in F_i is rejected.
  - Tree gatekeeping (Dmitrienko, Wiens, Tamhane & Wang) unifies both through closed testing. Bretz et al.'s graphical approach and Burman et al.'s recycling approach build Bonferroni-based gatekeeping with general logical relations.
  - Dmitrienko & Tamhane (2011, *Stat. Med.*) give mixture procedures.

  — [Covering Principle, arXiv 1707.06706](https://arxiv.org/pdf/1707.06706); [Tamhane gatekeeping review (2007)](https://users.iems.northwestern.edu/~ajit/papers/40%29%20Gatekeeping%20review07.pdf); [Dmitrienko & Tamhane, mixtures paper](https://users.iems.northwestern.edu/~ajit/papers/47%29%20Mixtures%20of%20multiple%20testing%20procedures%20for%20gatekeeping%20applications%20in%20clinical%20trials.pdf); [Dmitrienko, Tamhane & Bretz book, ch. 5](https://web.njit.edu/~wguo/Math654_2012/DTB_Chapter5.pdf); [EMA presentation, Dmitrienko & Marchenko](https://www.ema.europa.eu/en/documents/presentation/presentation-gatekeeping-strategies-phase-iii-clinical-trials-multiple-endpoints-and-doses-alex-dmitrienko-olga-marchenko_en.pdf)
- ML pre-registration: the NeurIPS 2020 and 2021 pre-registration workshops reviewed experimental designs before results existed (proceedings in PMLR v181). The workshop pages do not describe an amendment policy. — [NeurIPS 2020 workshop](https://neurips.cc/virtual/2020/workshop/16158); [NeurIPS 2021 workshop](https://neurips.cc/virtual/2021/workshop/21885); [PMLR v181](https://proceedings.mlr.press/v181)
- Recent practice, from 2026 arXiv papers that I saw only as search snippets and did not read in full:
  - One pre-registered LLM study keeps a dated table of amendments, with the evidence available when each change was recorded. — [arXiv 2611.01313](https://arxiv.org/pdf/2611.01313)
  - A taxonomy of pre-registration repairs separates pre-data patches from post-data repairs, and minor deviations from major amendments, following OSF deviation documentation and Registered Reports Stage-2 rules. — [arXiv 2611.04338](https://arxiv.org/pdf/2611.04338)
- **[memory, not re-verified]** Bretz, Maurer, Brannath & Posch (2009, *Stat. Med.*), "A graphical approach to sequentially rejective multiple test procedures", generalises Holm, fixed-sequence and gatekeeping procedures as alpha-propagation graphs. The R package `gMCP` implements it.

### Inferences
- **"Co-primary" is ambiguous; don't use it loosely.** In FDA terms, co-primary means every endpoint must win (no alpha adjustment, lower power). Adding G and W to Holm as additional ways to win is the "multiple primary, any can win" design, and it costs power for V3–V5. Neither fits:
  - G duplicates V3, which makes it redundant as a hypothesis.
  - W is a different estimand. Requiring it to win too (true co-primary) would raise the Type II error for the headline claim.
- **Recommended structure (fixed-sequence / serial gatekeeping, FWER controlled across both families):**
  - Family 1: V3–V5 with Holm, unchanged. G is reported as the effect-size scale of the agent-versus-template hypothesis, with its rescaled exact interval. No new test.
  - Family 2: tested only if Family 1 passes its gate. Choose serial (all of V3–V5 rejected) or parallel (any one rejected, for example the matching V-hypothesis), and pre-register which. Family 2 holds the net-win (clustered sign) tests at full α if there is one hypothesis, or with Holm inside the family if there are several (models × modes).

  With a graph (Bretz et al.), the alpha left over from rejected V-hypotheses can be passed on explicitly.
- **Descriptive-only alternative.** If the team prefers simplicity, label G's super-population intervals, W, the tie rates and performance profiles as descriptive or exploratory. FDA practice then requires no adjustment, but also no language that implies a confirmatory conclusion.
- **Amendment hygiene.** This is a pre-data amendment only if no v2 LLM results on these 96 tasks have been seen. Record it as a dated entry in thesis A8 or A9 with its rationale. Disclose that the choice of metrics may have been informed by v1 (hackathon) results, which were seen. Freeze the epoch rule (Q2 option a or b), the tie rule, the denominator guard and the gate type before running.

### Gaps
- I did not read the FDA guidance's full gatekeeping and graphical section (only the excerpts above). I did not verify the Bretz 2009 details in the paper.
- I found no ML-specific standard for amending a registered analysis. The OSF and Registered Reports conventions come only from the 2026 arXiv snippets above, which were not read in full.
- Whether "the template" equals the V3 baseline determines whether G duplicates V3. I did not check this in the thesis.

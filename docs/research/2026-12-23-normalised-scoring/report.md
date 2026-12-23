# Add three metrics without spending new alpha

The pre-registration can add a template-normalised score, a beats-template metric and a no-LLM baseline-family gate without enlarging the V3–V5 Holm family. Each needs its own handling.

**The template-normalised score** should be the set-level ratio of sums, G_R = Σ_i(s̄_A,i − s_R,i) / Σ_i(1 − s_R,i). It should never be the mean of per-task ratios, and values below the reference should be kept. Every no-LLM reference in CapacityBench is deterministic, so the denominator is a constant. G is therefore V3's (or V4's) paired mean difference multiplied by n/D. It has the same exact p-value and an interval rescaled from the registered one. It is an effect-size axis, not a new hypothesis.

**The beats-template metric** should be a net win rate, NW = P(agent > reference) − P(agent < reference). It is counted per epoch, with exact ties, and equals rliable's probability of improvement with ties scored ½. It should always be printed with its win/tie/loss split, stratified by whether the reference fails, is partial or hits the cap. The existing exact 48-cell sign-flip test, fed per-task win shares, is an exact clustered sign test. It belongs in a second family (W3, W4, Holm within) that opens only if V3, V4 and V5 all reject. That serial gate keeps the family-wise error at 0.05.

**The gate** should be computed on the maximum, over a pre-committed shortcut family, of each member's set-level mean score. It is evaluated on the final development draw, then recomputed and reported on the scored set with a selection-aware interval. A failure is disclosed under pre-registered rules, never tuned away and never handled by dropping tasks.

No published benchmark uses a whole-set gate of this kind. The nearest precedents (GPQA, Humanity's Last Exam, AFLite) filter item by item, and the first two papers concede that this biases scores. The current development evidence also points to failure: `template_probe` scores 0.735 after five tuning rounds against the 0.60 limit. The disclosure path is therefore the likely one, and it should be written down before the next draw.

## The normalised score is V3 on a rescaled axis

**What the sources state.** Every scheme surveyed uses the same affine form, (x − baseline)/(reference − baseline). They differ on three choices.

**First, normalise per instance or per set?**
- D4RL computes 100 × (score − random)/(expert − random) per task ([Fu et al.](https://arxiv.org/html/2004.07219v4)).
- RE-Bench normalises each environment so that the starting solution is 0 and the reference is 1, then averages ([Wijk et al.](https://arxiv.org/html/2411.15114v1)).
- CO-Bench averages per-instance min/max ratios against the best-known value ([Sun et al.](https://arxiv.org/html/2504.04310v3)).
- Algorithm selection does the opposite. ASlib's competition score sums a selector's cost over all instances of a scenario and normalises once: m̂ = (m_s − m_VBS)/(m_SBS − m_VBS) ([Lindauer, van Rijn & Kotthoff](https://arxiv.org/abs/1805.01214)).
- M4's OWA is likewise coded as a ratio of aggregate means relative to Naive2, not a per-series average ([M4-methods](https://github.com/Mcompetitions/M4-methods)).

**Second, are values below the baseline kept?**
- D4RL keeps them; its own table contains −16.0 and 196.4.
- ASlib keeps gaps above 1, which mean "simply always selecting the SBS is a better strategy".
- RE-Bench floors them: "we assign solutions that score worse than the starting solution a score of 0" ([RE-Bench](https://arxiv.org/html/2411.15114v1)).

**Third, how is the aggregate protected against outliers?** Agarwal et al. warn that a mean of normalised scores "can be easily dominated by performance on a few outlier tasks" and recommend IQM, optimality gap and probability of improvement ([Agarwal et al.](https://arxiv.org/html/2108.13264)). Cutting-plane papers report integrality gap closed with a shifted geometric mean, shift 0.5 ([Learn2Aggregate](https://arxiv.org/pdf/2409.06559)).

**What the notes infer, and why it settles the CapacityBench choice.**

*CapacityBench's score already belongs to the oracle-normalised family.* s = pass × min(1, oracle/agent) is the same construction as CO-Bench's ratio, which equals 1 minus Berthold's primal gap for positive objectives (as restated in [Routing Arena](https://arxiv.org/pdf/2310.04140)). A second per-task normalisation is therefore not needed for comparability. It changes only interpretation and weighting.

*The per-task form g_i = (s_A − s_R)/(1 − s_R) has the Atari pathology in its worst form.* It is undefined wherever the reference hits the oracle. At s_R = 0.99, an agent that fails scores −99. Excluding s_R = 1 tasks removes exactly the tasks where an agent can only regress, which biases the mean upward.

*The set-level form avoids all of this.* It equals a weighted mean of per-task gains with weights proportional to the task's headroom (1 − s_R,i). It still charges an agent's regressions on tasks where the reference is optimal. It is bounded above by 1 and below by −S̄_R/(1 − S̄_R).

| Reference | S̄_R | Lower bound of G |
|---|---|---|
| Fixed template | 0.324 (round 5) | ≈ −0.48 |
| At the gate limit | 0.60 | −1.5 |
| `template_probe` | 0.735 (round 5) | ≈ −2.77 |

The S̄_R values are round-5 development figures from the tuning log (generator-lane scratch result, not on this branch). Any table of G should print the lower bound beside it.

*Flooring at 0 RE-Bench style would be wrong here.* RE-Bench hands the agent its starting solution, so the agent can always resubmit it. CapacityBench never shows the agent the template, so a sub-template answer is a real error and must count.

**Inference follows from one fact: the reference is deterministic.** Each candidate reference is a fixed function of the task and its dev trace: the fixed template, `template_probe`, `plan_probe`, `queueing_v2` or the V3 comparator B*. So s_R,i is a constant per task, and D = Σ_i(1 − s_R,i) is the same number under every sign flip and every epoch resample. The confirmatory-statistics note derives what follows. Ĝ = Σ_c n_c / D, where n_c is the cell sum of paired differences, and the sign-flip statistic Σ_c ε_c n_c / D is a strictly increasing function of Σ_c ε_c n_c. The **exact p-value for "G > 0" is therefore identical to V3's**, and the fixed-task interval is V3's registered interval multiplied by n/D. Adding G against the V3 comparator as a fourth Holm hypothesis would spend alpha on a duplicate.

The ratio-estimator machinery is needed only to generalise to new task draws:
- Taylor linearisation, which survey software uses for ratios of totals ([Helsinki survey notes](https://wiki.helsinki.fi/xwiki/bin/download/mathstatKurssit/Home/Kev%C3%A4t%202010/Otanta-aineistojen%20analyysi%2C%20kev%C3%A4t%202010/WebHome/Diat_2b.pdf?rev=1.1));
- cluster bootstrap;
- Fieller intervals, whose simulated competitors can under-cover ([ratio guide](https://arxiv.org/pdf/0710.2024)).

With 48 balanced cells and a denominator far from 0, these should agree with the rescaled interval to about the second decimal. The notes' one guard is for small D: below D/n = 0.10, G magnifies tiny differences and should not be quoted as the headline. The 0.10 floor is a judgement, not a sourced constant.

The analysis code is already consistent with this choice. V6's "headroom-normalised gain", (loadtest − oneshot)/(1 − oneshot), is computed on means, not per task ([v2_report.py](../../../analysis/v2_report.py)). G uses the same convention against a baseline.

## Net wins, not raw win share, survive the ties

**What the sources state.**
- rliable's `probability_of_improvement` gives a task 0.5 when the two run vectors are identical. Otherwise it takes the Mann–Whitney U statistic divided by n_x·n_y, then averages over tasks ([rliable metrics.py](https://raw.githubusercontent.com/google-research/rliable/master/rliable/metrics.py)).
- Agarwal et al. warn that it "does not account for the size of improvement" ([Agarwal et al.](https://arxiv.org/html/2108.13264)).
- CO-Bench's "Above Classical" is "the portion of problems where the model outperforms the classical solver baseline", with ties unspecified ([CO-Bench](https://arxiv.org/html/2504.04310v3)).
- Learn2Aggregate prints absolute win/loss counts beside mean gap closed ([Learn2Aggregate](https://arxiv.org/pdf/2409.06559)).
- MLE-bench reports an "Above Median" column ([MLE-bench](https://arxiv.org/html/2410.07095)).
- For clustered paired data, the published rank test is the Rosner–Glynn–Lee signed-rank test with an intracluster-correlation adjustment, implemented in `clusrank` ([clusrank](https://arxiv.org/pdf/1706.03409)).
- Sign-flip tests are exact under symmetry about zero, and asymptotically valid otherwise when the variance is finite ([Ritzwoller, Romano & Shaikh](https://arxiv.org/html/2406.09521v2)).

**What the notes infer.**

*Ties will dominate, and their pattern is fixed by the reference's status on each task.* When the reference fails (s_R = 0), the agent can only tie or win. When it is optimal (s_R = 1), the agent can only tie or lose. Only in between are all three outcomes possible. A strict win share W therefore has no natural null value. It moves with the tie rate, that is, with task difficulty and template quality, as much as with agent skill.

*Net wins fix this.* The algebra is PoI = p₊ + ½p₀, so PoI − ½ = ½(p₊ − p₋). The rliable convention and the net win rate test the same hypothesis, and ties drop out of the numerator.

*The epoch rule should be per-epoch comparison averaged within the task.* The per-task win share is ω_i = mean over the 3 epochs of (1[>] − 1[<]). Against a deterministic reference, this is rliable's per-task Mann–Whitney PoI with three runs against one, shifted and scaled. That derivation relies on SciPy counting a tied pair as ½, which the notes did not re-verify. Averaging within the task before clustering also follows Miller's recommendation. He computes standard errors "across question-level mean scores" and calls a pooled standard error across all K·N answers "inconsistent" ([Miller 2024](https://arxiv.org/html/2411.00640)).

*The test is the existing sign flip with a different input.* Cell sums w_c = Σ_{i∈c} ω_i lie in [−2, 2] in steps of 1/3, so the exact distribution under all 2⁴⁸ sign vectors is easy to compute. The registered `sign_flip_p` already enumerates 48 clusters exactly by meet-in-the-middle (2 × 2²⁴ half-sums, about 1 GB), so the only new code is the per-task ω ([v2_report.py](../../../analysis/v2_report.py)).

*Cells with w_c = 0 contribute nothing but keep the test exact.* This beats the Rosner–Glynn–Lee correction at 48 clusters, which is asymptotic and assumes a common ICC.

*The price is power.* A sign-type statistic discards magnitude, so it is less powerful than V3's mean difference when gains are graded. Its value is answering a different question: on how many tasks the agent is better. G cannot answer that, because a few large wins can drive it.

*A minimum-support rule mirrors the registered V2 rule.* A two-sided exact p cannot fall below 2^(1−k) when k cells are non-zero. Holm's first threshold for two hypotheses is 0.025, so fewer than 7 non-zero cells cannot reach it. Such a test should enter with p = 1. This is this report's arithmetic.

**Interval methods from the RL literature do not transfer.**
- rliable's default bootstrap resamples runs within tasks and leaves tasks out unless `task_bootstrap=True` is set ([rliable library.py](https://raw.githubusercontent.com/google-research/rliable/master/rliable/library.py)). It therefore captures epoch noise only and ignores the cell clustering.
- Bowyer et al. find bootstrap and CLT intervals poorly calibrated on small LLM evaluations ([Bowyer et al.](https://arxiv.org/html/2503.01747)).
- Cameron & Miller place "few" clusters at under 20 to under 50 in balanced designs ([Cameron & Miller](https://jhr.uwpress.org/content/50/2/317)).

**Recommendation for intervals.** The net-win verdict should rest on the exact p. The cell-cluster t interval with 47 degrees of freedom should be reported beside it, labelled as not the basis of the verdict. IQM should be dropped for this score: the notes point out that its 25% trim cuts part of the fail mass and all of the exact-oracle mass, which are the two most informative atoms of s.

## A shortcut family gates the set; the comparator ladder stays separate

**What the sources state about reference roles.**

*Algorithm selection keeps two references apart.*
- The single best solver (SBS) is one fixed algorithm with the best aggregate performance.
- The virtual best solver (VBS) picks the best algorithm per instance and is a lower bound no real selector reaches ([Kerschke et al.](https://arxiv.org/abs/1811.11597)).
- ASlib chooses the SBS in-sample, on all instances ([Bischl et al.](https://arxiv.org/abs/1506.02465)). The 2015/2017 competitions choose it on training instances only ([Lindauer et al.](https://arxiv.org/abs/1805.01214)).
- Neither paper quantifies the optimism of the in-sample choice. The general result is Cawley & Talbot's: reporting the selection estimate as the selected model's performance is "a form of selection bias" ([Cawley & Talbot](https://www.jmlr.org/papers/v11/cawley10a.html)).
- Dodge et al. add that best-of-search performance must be reported as a function of the search budget ([Dodge et al.](https://arxiv.org/abs/1909.03004)).

*Forecasting keeps a fixed normaliser and a stronger fixed bar, both declared before results.*
- M4 publishes 8 statistical benchmarks, including Naive2, the normaliser in OWA, and Comb = (SES + Holt + Damped)/3, the bar ([M4-methods](https://github.com/Mcompetitions/M4-methods)).
- Monash evaluates a fixed battery chosen a priori by data frequency ([Godahewa et al.](https://arxiv.org/abs/2105.06643)).

*Agent benchmarks are now expected to report trivial agents.* The Agentic Benchmark Checklist lists not reporting non-AI baselines (R.12) and trivial agents (R.13) as flaws. Its τ-bench audit found that an agent returning empty responses scores 38% on the airline subset and "outperforms a GPT-4o-based agent" ([Zhu et al.](https://arxiv.org/html/2507.02825)).

**What the sources state about numeric gates.** Every precedent the notes found is a per-item filter against a judge.
- **GPQA** keeps questions that experts agree on and that at most two of three non-experts get right (Main), or at most one of three (Diamond). It states that the resulting accuracies are "biased downwards because non-expert accuracy is used to select questions" ([Rein et al.](https://arxiv.org/html/2311.12022v1)).
- **Humanity's Last Exam** requires exact-match questions to "stump all models". Its authors concede that "these low scores are partially by design" ([Phan et al.](https://arxiv.org/html/2501.14249)).
- **AFLite** removes instances whose predictability by linear probes is at or above τ = 0.75. It warns that this "could inadvertently lead to removal of genuinely easy examples" ([Le Bras et al.](https://arxiv.org/html/2002.04108v3)).
- **Phang et al.** found model rankings on adversarially filtered sets "unstable and very sensitive" to the adversary chosen ([Phang et al.](https://arxiv.org/abs/2111.08181)).
- **Feng, Wallace & Boyd-Graber** state the limit of all such checks: "the failure of a partial-input baseline does not mean a dataset is free of artifacts" ([Feng et al.](https://arxiv.org/abs/1905.05778)).

Neither the notes nor the earlier trace-length research found any source that gives a numeric ceiling on a heuristic's whole-set score. **The 0.60 threshold is therefore a pre-registered design constant with no external anchor**, and must be justified on its own terms, for example as the headroom left for agents above the strongest shortcut.

**What the notes infer for CapacityBench.**

*The gate and the confirmatory comparator need different families.* The gate asks whether the set can be solved without modelling the service. It should run over shortcut rules: template variants, trivial rules and a label-copying constant. The confirmatory comparators (`plan_probe`, `queueing_v2`) are competent model-based planners. A high score for them shows the task is well posed, not that it is gameable. Putting them in the gate would penalise the benchmark for being solvable by the reasoning it claims to measure.

This split is this report's reading of the M4 Naive2/Comb separation. It is a judgement call. The alternative, gating on every no-LLM rule, is stricter and should be named as the rejected option.

*Leakage controls for the label-using member.* The repository's `constant_guess` already takes the per-knob mode of oracle configs outside the task's cluster. `sibling_guess` copies the oracle of the nearest task inside the same cluster ([analytic.py](../../../capacitybench/analytic.py)). Under 48 × 2, the same-cluster sibling is the task's own replicate, which shares shape, profile and tightness. It is the near-duplicate label leak that the baseline-families note warns about, so it should be a diagnostic only.

*The constant rule with cells as clusters belongs in the gate.* It is the most direct test of "the oracles cluster", and frontier models already submit the template unprompted ([redesign spec](../../../docs/v2/redesign-spec.md)). Because it sees oracle labels the agent never sees, it should be labelled an upper bound on shortcut exploitability, not a fair competitor.

*Two new members target the regularities the round-6 arms could create.*
- **The long-window variant.** The earlier trace-length research warned that a warm 180 s reference could make "always 180 s" the next template. `template_probe` at `scaledown_window_s` = 180 tests that.
- **The calibration-reference rule.** `generate.reference_config` (mid GPU, batch 16, wait 20, min 1, buffer 1, max 8, scaledown 60) is the shape the generator uses to set targets. Submitting it tests whether target calibration leaks a passing answer.

**Which way does selection bias run?** In the fixed-task frame, the in-sample maximum over the family is an exact description of this set. Every member is deterministic, so nothing is inflated. Generalising to the generator's distribution is different.

*The maximum.* The notes' 100,000-draw simulation gives the expected maximum of k independent equal members as about 0.57σ above their common score at k = 2, 1.03σ at k = 4 and 1.42σ at k = 8. Correlated members such as the template variants inflate less. This makes an in-sample gate stricter, which is conservative for the claim "no shortcut exceeds 0.60".

*The tuning loop is the optimistic step.* Stopping development tuning on the first draw that passes selects a lucky draw. That is why the same statistic must be recomputed on the fresh scored draw, and why a scored-set excess is reported GPQA-style ("the true value lies between"), not used to re-gate.

*The V3 comparator.* R4 chooses B* in-sample as the stronger of `template_probe` and `plan_probe`. The same logic makes that conservative for V3's "agent beats the comparator" claim, so R4 can stand.

*One correction to the baseline-families note.* It suggests Holm across members for a "beats every rule" claim. A claim that must hold against every member is an intersection-union claim. It is established by requiring each member's paired test to reject at the unadjusted α, and Holm would only make it more conservative. This is this report's derivation, not a cited source. Because the family is descriptive here, it only affects how a "beats every member" flag is printed.

## Serial gatekeeping keeps family-wise error at 0.05

**What the sources state.** The FDA's *Multiple Endpoints in Clinical Trials* guidance makes four points ([FDA guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/multiple-endpoints-clinical-trials)):
- "Co-primary" endpoints mean every endpoint must win, and this "increases the Type II error rate".
- "When an effect on the primary endpoint is shown, the secondary endpoints can be formally tested", but "the overall Type I error rate should control for the primary and secondary endpoint families all together".
- "Exploratory endpoints do not need multiplicity adjustment", but must not be presented as if they supported rigorous conclusions.
- Changes to the analysis plan after unmasking reintroduce a multiplicity problem.

The gatekeeping literature defines serial gating (family F₂ is tested only if every hypothesis in F₁ is rejected) and parallel gating (F₂ is tested if at least one is rejected). Tree, mixture and graphical procedures generalise both ([Tamhane review](https://users.iems.northwestern.edu/~ajit/papers/40%29%20Gatekeeping%20review07.pdf); [Dmitrienko & Tamhane](https://users.iems.northwestern.edu/~ajit/papers/47%29%20Mixtures%20of%20multiple%20testing%20procedures%20for%20gatekeeping%20applications%20in%20clinical%20trials.pdf)).

**What the notes and this report infer.** G against the V3/V4 comparators duplicates V3/V4, so it enters no family. The net-win tests are a different estimand with lower power. Adding them to Holm would cut V3–V5's power, and making them co-primary would raise the Type II error of the headline claim. A serial gate avoids both: W3 and W4 are tested, with Holm between them at α = 0.05, only if V3, V4 and V5 all reject.

The validity argument is short (this report's):
- If any V-null is true, the gate can open only by rejecting it, so any error in F₂ coincides with an error already counted in F₁, and F₁ is controlled at 0.05 by Holm.
- If every V-null is false, F₁ makes no error, and F₂'s Holm controls its own.

The registered power table already puts V3–V5 power near 1, so the serial gate costs little ([preregistration](../../../docs/v2/preregistration.md)). A parallel gate or a Bretz-style graph could pass leftover alpha more finely. The notes did not verify which Family-1 procedures those variants require, so serial is the safe registered choice.

**This is a pre-data amendment only if no v2 model output on the scored tasks has been seen.** The disclosure must say the metric choices may have been informed by the v1 results, which were seen.

## Published options compared, one pick per design choice

The Basis column separates what a source states (S) from the notes' or this report's inference (I) and from a repository fact (F).

| Design choice | Published options | Pick for CapacityBench | Basis |
|---|---|---|---|
| Normalisation unit | Per task, then mean: D4RL, RE-Bench, CO-Bench. Per set, ratio of sums: ASlib closed gap, M4 OWA. Shifted geometric mean: MIP gap closed | Ratio of sums over all 96 tasks | S for options; I for pick (zero denominators, 1/(1 − s_R) reweighting) |
| Below-reference values | Kept: D4RL, ASlib. Floored at 0: RE-Bench | Kept; print the lower bound | S; I (the agent never sees the template) |
| Reference equals optimum | Excluded from a statistic: ASlib's VBS/SBS factor. Kept: ratio-of-sums forms | Kept in the headline; a headroom-only G is secondary, with its exclusion count and loss rate | S; I |
| Aggregate | Mean; median; IQM; optimality gap (rliable) | Mean, i.e. 1 − optimality gap at γ = 1; IQM rejected | S; I (0/1 atoms) |
| Win metric | Strict share (CO-Bench); PoI with ties ½ (rliable); win/loss counts (Learn2Aggregate); above median (MLE-bench) | Net win NW = 2·PoI − 1, printed with W/T/L by reference stratum | S; I (tie algebra) |
| Epochs | Average within the question first (Miller); runs as bootstrap units (rliable) | Epoch mean for G; per-epoch comparison averaged within the task for NW | S; I |
| Win inference | Stratified run bootstrap (rliable); RGL clustered signed rank (`clusrank`); exact cluster sign flip | Exact 48-cell sign flip on per-task win shares | S; I (exactness at 48 clusters) |
| Interval for G | Linearisation; cluster bootstrap BCa; Fieller; clustered Bayes (Bowyer) | The registered V3/V4 interval × n/D; linearised SE as a descriptive sensitivity | S; I (D is constant) |
| Multiplicity | Add to Holm; co-primary; serial or parallel gatekeeping; graphical; descriptive | G: no new test. NW: serial gate behind V3–V5, Holm within | S (FDA, gatekeeping); I |
| Baseline-bar selection | In-sample SBS (ASlib 2016); training-fold SBS (OASC); pre-declared normaliser and bar (M4); per-instance VBS | Keep R4's B*; budget-matched template as the normaliser; the portfolio VBS only as a diagnostic, never as a bar | S; F (R4); I |
| Gate form | Per-item filters (GPQA, HLE, AFLite τ = 0.75); construction (VQA v2 pairs); report only (ABC, CO-Bench) | Set-level maximum over a pre-committed shortcut family, on the final development draw; no per-task filtering | S; I (avoids item-selection bias) |
| Failed gate | Re-filter (AFLite); publish the unfiltered set and disclose (GPQA Extended); keep and explain (HLE) | Disclose, publish every round's family table, change the headline presentation, no re-tuning | S; I |

## The amendment text, ready to paste

The clauses below are written to be pasted as a dated amendment. Tags: [S] rests on a cited source, [I] is the notes' or this report's inference, [F] is a repository fact or existing rule.

**Notation.**

| Symbol | Meaning |
|---|---|
| i | Task, 1–96 |
| c(i) | The task's cell, 1–48 (2 tasks per cell) |
| e | Epoch, 1–3 |
| m, k | Model and mode |
| s_{m,k,i,e} ∈ [0, 1] | The registered score. Errored and off-grid answers score 0 [F] |
| s̄_{m,k,i} | Mean over the 3 epochs |
| s_{R,i} | Score of no-LLM reference R on task i. Deterministic; a seeded stochastic member uses the mean over its registered reps |

**N0. References.**
- **T_k, the budget-matched template:** T_oneshot is the fixed template config (A100-40GB, 32, 0, 1, 0, 4, 10); T_loadtest is `template_probe` (8 dev-trace probes) [F; I for budget matching, following Dodge et al.].
- **B\*:** the V3 comparator under R4 [F].
- **Q:** `queueing_v2` at margin 1.1, the V4 comparator [F].
- **F\*:** the arg-max member of the shortcut family S (F1) on the scored set. It is in-sample and descriptive only [I].

**N1. Normalised score.** For any reference R:

G_R(m, k) = Σ_i (s̄_{m,k,i} − s_{R,i}) / Σ_i (1 − s_{R,i}), over all 96 tasks.

- The template-normalised score is TNS(m, k) = G_{T_k}(m, k).
- No task is excluded and negative values are not floored [S, I].
- Every table prints G with its lower bound, −S̄_R/(1 − S̄_R) [I].
- If 1 − S̄_R < 0.10, G_R is flagged "unstable denominator" and the raw mean difference leads the text [I].
- The mean of per-task ratios is not reported. A bounded per-task index, (s_A − s_R)/(1 − s_R) when s_A ≥ s_R and (s_A − s_R)/s_R otherwise (0 at equality), may appear only in per-cell figures, labelled as a visual aid. It is the notes' own construction, with no published precedent.
- A headroom-only G over tasks with s_R < 1 is secondary. It is always printed with the number of excluded tasks and the agent's loss rate on them [I].

**N2. Status and statistics of G.**
- **G_{B\*}(Opus, loadtest) and G_Q(Opus, oneshot)** are printed on the V3 and V4 lines as those hypotheses' effect sizes, not as new hypotheses:
  - point estimate = (registered mean difference) × 96/D;
  - interval = the registered V3/V4 interval × 96/D;
  - p-value = the registered V3/V4 p (t or exact sign flip under the floor/ceiling rule) [I, derived from D being constant].
- **Every other G** (all models, both modes, references T_k, B\*, Q, F\* and each family member) is descriptive. It gets the cell-cluster t interval (df 47) × 96/D. It also gets a super-population sensitivity row using the linearised SE with cell residuals e_c = n_c − Ĝ·d_c, where d_c = Σ_{i∈c}(1 − s_{R,i}), V̂ = (48/47)·Σ_c e_c²/D² and t on 47 df [I; linearisation per survey practice, S].

**W1. Win metrics.**
- **Per epoch:** compare s_{m,k,i,e} with s_{R,i}. It is a tie if |difference| ≤ 1e-9, otherwise a win or a loss [I].
- **Per-task win share:** ω_i = (1/3)·Σ_e (1[win] − 1[loss]).
- **Net win rate:** NW = mean_i ω_i ∈ [−1, 1].
- **Probability of improvement:** PoI = (1 + NW)/2, the rliable convention [S].
- **Always printed with NW:**
  - W, T and L (shares over all task × epoch comparisons);
  - the same three split by reference stratum: s_R = 0, 0 < s_R < 1, s_R = 1, each with its task count [I].
- A strict win share is never reported without T and L [I].

**W2. Confirmatory Family 2 (net wins).**
- **Hypotheses:** H_W3 is NW(Opus 5.5 loadtest vs B\*) = 0. H_W4 is NW(Opus 5.5 oneshot vs Q) = 0. Both two-sided.
- **Statistic:** Σ_c Σ_{i∈c} ω_i.
- **p-value:** the exact 48-cell sign flip, `sign_flip_p` with ω_i as the per-task input [F, I].
- **Adjustment:** Holm across H_W3 and H_W4 at α = 0.05.
- **Serial gate:** Family 2 is tested only if V3, V4 and V5 are all rejected by the registered Holm procedure. Otherwise both are printed "not tested (gate closed)" [S for the gatekeeping definition; I for the validity argument].
- **Minimum support:** a hypothesis with fewer than 7 cells whose sum is non-zero enters Holm with p = 1 [I].
- **Interval:** the cell-cluster t interval (df 47) for NW, mapped to PoI. It is labelled "not the basis of the verdict" [I].
- **Everything else is descriptive:** NW for every other model, mode and reference, including T_k and each family member. So is the "beats every member" flag, which requires every unadjusted paired sign-flip p < 0.05 with a positive sign [I].

**F1. Shortcut family S.** It is committed with its code SHA before the final development round and never shrunk afterwards; members may be added later only as extra disclosed rows [I, S for M4/ABC practice]. Members:
- **Zero-call:** `naive`, `over_provision`, `heuristic`, `random` (seeded, registered reps), the fixed template, and `reference_rule` = `generate.reference_config`.
- **8-probe:** `template_probe`, and `template_probe_long` = the same 8 probes at `scaledown_window_s` = 180.
- **Label-using:** `constant_loco` = `constant_guess` with cells as clusters, labelled label-using.

**Outside S and outside the gate** [I], but reported:
- the comparator ladder: `plan_probe`, `queueing_v2` and the 8-probe search baselines;
- `dev_exhaustive`, a reference only;
- `sibling_guess`, a same-cell diagnostic, excluded because it copies the replicate's label;
- the per-task maximum over S (the portfolio VBS), a diagnostic only and never a bar [S for the SBS/VBS roles].

**F2. Gate statistic.** Γ = max_{f∈S} (1/96)·Σ_i s_{f,i}, computed by registered non-LLM code with the standard grading pipeline.
- **Rule:** the set passes if Γ ≤ 0.60 on the final development draw. This line replaces R5's "`template_probe` mean ≤ 0.60". R5's other lines, including the fixed template ≤ 0.30, are unchanged [F].
- **Rationale for 0.60:** at least 0.40 of raw headroom above the strongest shortcut. It is a design constant with no published precedent [S for absence; I].
- **Tuning budget:** it closes after the round-6 arms (A, B, C). The frozen arm is the one passing the most R5 lines; ties go to the lower Γ, then to the simpler arm. There is no round 7 for the sake of the gate [I].

**F3. Scored-set report.** Γ is recomputed on the scored draw before any model log is analysed. It is reported with:
- every member's mean;
- the arg-max member F\*;
- the portfolio VBS;
- a selection-aware 95% interval: resample the 48 cells (B = 2000, seed 0), recompute every member's mean and take the maximum inside each replicate, using the percentile interval. It is labelled descriptive [I, following Cawley & Talbot's selection logic, S].

**F4. Failure and disclosure.** If Γ > 0.60 at the frozen arm, or on the scored set:
- the generator is not re-tuned and the set is not re-drawn;
- no task is dropped and no member is removed or redefined. This amends R5's "record and re-tune on dev seeds only" for this line; hard checks such as oracle acceptance keep their existing remedy [F, I];
- a Deviations row and a thesis A8 entry record the failing member, its development and scored values, and Γ's interval;
- every development round's family table is published, following GPQA's practice of publishing its Extended set [S];
- the headline table prints TNS and the W/T/L split against F\* beside every raw mean;
- the text states "a no-LLM shortcut reaches Γ of the oracle score on this set" [I];
- no claim states or implies that the set requires reasoning beyond that shortcut;
- a pass is reported only as "no member of this pre-registered family exceeds 0.60", never as "the set has no shortcuts" [S, Feng et al.].

**F5. Unchanged.**
- V3–V5, their Holm family, R4 and the floor/ceiling rule are unchanged [F].
- The descriptive figure of record is the per-model empirical CDF of s, the rliable performance profile, with cell-bootstrap bands labelled descriptive [S, I].
- This amendment's date, and the statement that no v2 scored-task model output was seen before it, go in the Deviations table [S, FDA prespecification].

**Two repository facts bear on pasting this.**
- **The preregistration text is behind the redesign spec.** The preregistration read at `cb-v2-lane-analysis` 15ab43b still describes Holm across V2–V5, 24 slot clusters with t on 23 df, and V3 against `plan_probe`. The redesign spec's R2 and R4 move V2 out, set the cell as the cluster (G = 48) and make B\* the stronger of the two probes ([preregistration](../../../docs/v2/preregistration.md); [redesign spec](../../../docs/v2/redesign-spec.md)). This amendment assumes those changes land in the same edit.
- **The re-tune clause conflicts with "disclose rather than tune away".** R5's tuning protocol says a failed scored-set check is recorded and followed by re-tuning on development seeds. F4 overrides that for the gate line only.

## Conclusion

The three additions look like new evidence but are mostly new presentation, and the amendment should say so. Because every no-LLM reference is deterministic, the template-normalised score cannot disagree with V3 or V4 on significance. Its value is making a 0.05 raw gain read as a large share of a 0.13 headroom when the template is strong. The net-win test is the one genuinely new confirmatory estimand. It is robust to a few large wins in a way the mean is not, which is why it earns a gated second family rather than a descriptive row. The gate is not a statistical test at all. It is a design check whose integrity depends on what happens when it fails.

That last point is the live one. `template_probe` sat at 0.735 after five rounds, and the round-6 arms are untested. A pre-registered failure path is therefore not an edge case but the expected branch. Writing it now turns a likely embarrassment into a disclosed measurement of how much of the benchmark a shortcut can earn. It also closes the one door the literature most clearly warns against: filtering the set until the adversary loses.

Three things remain unverified:
- the 2026 "normalized signed primal integral with explicit reference policies" paper ([arXiv 2608.18288](https://arxiv.org/pdf/2608.18288)), which is directly on-topic and should be read before freezing N1;
- SciPy's tie convention behind the PoI equivalence;
- whether a parallel or graphical gate would be valid with Holm in Family 1.

# Score normalisation between a baseline and an optimum: definitions in practice, and the best one for CapacityBench

Notation used below for CapacityBench (CB): per task i (96 tasks = 48 cells × 2 replicates), agent score s_A,i = pass × min(1, oracle_cost / agent_cost) ∈ [0, 1]; template score s_T,i ∈ [0, 1] (deterministic rule, deterministic simulator, so s_T,i is a fixed constant per task); oracle = 1. Proposed per-task template-normalised score g_i = (s_A,i − s_T,i) / (1 − s_T,i).

Provenance tags: **[verified]** = read in the primary source in this session; **[memory, not re-verified]** = from my training knowledge, not checked this session; **[inference]** = my reasoning, not a claim any source makes.

## 1. Exact formulas and handling choices, by community

### Takeaway
Every source uses the same affine form (x − baseline)/(reference − baseline), but they differ on three choices that matter for CB: (a) whether the normalisation is applied per instance and then averaged (Atari, D4RL, RE-Bench, CO-Bench) or applied once to the aggregated metric (ASlib "closed gap"); (b) whether values below the baseline are kept (Atari, D4RL, ASlib) or floored (RE-Bench floors at 0); (c) whether values above the reference are capped (rliable optimality gap caps at γ; CB's own min(1, ·) caps at the oracle). No source I read normalises per instance against a baseline that is frequently equal to the optimum, which is the CB situation.

### Cited Findings

**Atari human-normalised score (HNS)**
- Formula: HNS = 100 × (score_agent − score_random) / (score_human − score_random). **[memory, not re-verified]** — Mnih et al. 2015, Nature 518:529 (Methods, "normalized performance"). Agarwal et al. confirm the convention: Atari performance "is typically normalized with respect to a random agent and an average human, who are assigned a normalized score of 0 and 1 respectively" **[verified]** — [Agarwal et al. 2021](https://arxiv.org/html/2108.13264).
- Negative values (agent worse than random) are kept, not clipped; aggregate is usually the median HNS across 57 games (Rainbow, Hessel et al. 2018), mean HNS also reported **[memory, not re-verified]**.
- Known pathology: games where the human score is close to the random score give a tiny denominator and huge HNS, so the mean is dominated by a few games; this motivated median HNS, capped HNS (Agent57, Badia et al. 2020, caps at human = 100%), and human-world-record normalisation (Toromanoff et al. 2019, "Is Deep RL Really Superhuman on Atari?") **[memory, not re-verified]**. Agarwal et al. state the general form: "mean can be easily dominated by performance on a few outlier tasks" **[verified]** — [Agarwal et al. 2021](https://arxiv.org/html/2108.13264).

**D4RL normalised return**
- "normalized score = 100 × (score − random score) / (expert score − random score)"; 0 = mean return over 100 episodes of a uniform-random policy, 100 = a domain-specific expert (hand-designed controller for Maze2D/Flow; estimated max for CARLA/AntMaze/Kitchen; BC+RL for Adroit; SAC for Gym-MuJoCo). The paper says scores fall "roughly" in [0, 100] and does not clip: its own Table 2 contains −16.0 and 196.4. Average over 3 seeds per task; cross-task averaging is plotted but not formally defined **[verified]** — [Fu et al. 2020, D4RL](https://arxiv.org/html/2004.07219v4).

**RE-Bench (METR 2024)**
- y_n = (y − y_s) / (y_r − y_s), with y_s = score of the provided starting solution (→ 0) and y_r = score of the reference solution (→ 1) **[verified]** — [Wijk et al. 2024, RE-Bench §3.2.2](https://arxiv.org/html/2411.15114v1).
- Floor: "we assign solutions that score worse than the starting solution a score of 0." No cap: "It is possible to achieve scores significantly exceeding the reference solution" (no score above 2 observed). Run score = best score in the run's log; best-of-k = max over k runs; cross-environment = average of normalised scores **[verified]** — [same](https://arxiv.org/html/2411.15114v1).
- Some raw scores are already logs (e.g. Fix Embedding uses log(loss − 1.5)) before the linear normalisation **[verified]** — [same](https://arxiv.org/html/2411.15114v1).

**MIP cutting planes: integrality gap closed (IGC)**
- With z^t = LP bound after t cut rounds and g^t := z_IP − z^t ≥ 0: IGC^t = 100 · (g^0 − g^t)/g^0 = 100 · (z^t − z^0)/(z_IP − z^0) ∈ [0, 100] (attributed to Tang, Agrawal & Faenza 2020). Mean IGC across instances is reported as a **shifted geometric mean with shift 0.5** ("as is standard in MILP benchmarking (Achterberg 2007)"), alongside a **ratio of the means** of two separators and **absolute win/loss counts** **[verified]** — [Learn2Aggregate, arXiv 2409.06559](https://arxiv.org/pdf/2409.06559).
- Percent gap closed = 100 × (z − z_LP)/(z_I − z_LP) is the same form in other cut papers (e.g. GMI cuts on MIPLIB: 19.49% gap closed) **[verified via search snippet only]** — [search results incl. arXiv 1803.00667, 2303.12365](https://arxiv.org/pdf/1803.00667).
- IGC is bounded in [0, 100] by construction because cuts are valid (z^t can never pass z_IP and never falls below z^0); there is no negative case, unlike CB **[inference from the definition above]**.

**Algorithm selection: ASlib / AS competitions "closed gap"**
- m_s = Σ_{i∈I} m(s(i), i) is the selector's performance **summed over the scenario's instances** (PAR10, misclassification penalty, or #solved); normalised once per scenario: **m̂_s = (m_s − m_VBS) / (m_SBS − m_VBS)**, "where 0 corresponds to perfect performance, equivalent to the VBS, and 1 corresponds to the performance of the SBS"; "if it is larger than 1 it means that simply always selecting the SBS is a better strategy" (kept, not clipped). In 2017 the orientation was flipped (1 = VBS, 0 = SBS). SBS = the single algorithm best on all training instances; VBS = per-instance oracle **[verified]** — [Lindauer, van Rijn & Kotthoff 2019, "The Algorithm Selection Competitions 2015 and 2017"](https://arxiv.org/abs/1805.01214) (§2, Eq. 2, footnote 3).
- Cross-scenario aggregation: 2015 final score = "average remaining gap m̂ (Equation 2) across these three metrics, the 10 train-test splits, and the scenarios"; significance via Friedman test with post-hoc Nemenyi on average ranks ("no statistically significant difference between any of the submissions") **[verified]** — [same](https://arxiv.org/abs/1805.01214) (§3.2, §4.1, Fig. 3).
- The VBS/SBS improvement factor in their scenario tables is computed "without considering instances on which all algorithms timed out" (degenerate instances where every method ties are dropped from that descriptive statistic) **[verified]** — [same](https://arxiv.org/abs/1805.01214) (Tables 1–2 captions).
- Seed sensitivity is large: the winner's closed gap on one scenario (0.025) had probability 0.466% across 1500 random seeds **[verified]** — [same](https://arxiv.org/abs/1805.01214) (Fig. 6).

**Primal gap / primal integral (Berthold 2013)**
- γ(x̃) = 0 if |cᵀx*| = |cᵀx̃| = 0; = 1 if cᵀx* · cᵀx̃ < 0; else |cᵀx* − cᵀx̃| / max{|cᵀx*|, |cᵀx̃|}. Primal gap function p(t) = 1 until an incumbent exists, else γ(x(t)); primal integral P(T) = ∫₀ᵀ p(t) dt (lower is better) **[verified via search snippets of papers restating it, not Berthold's original]** — [Routing Arena, arXiv 2310.04140](https://arxiv.org/pdf/2310.04140); [arXiv 2104.10025](https://arxiv.org/pdf/2104.10025); original: Berthold 2013, Oper. Res. Lett. 41(6) **[memory]**.
- The max-denominator makes γ ∈ [0, 1] and well defined at a zero optimum, and "no solution" is mapped to the worst value 1 **[inference from the definition]**.

**CO-Bench (2025)**
- s(x, p) = min{|h(x,p)|, |h*_p|} / max{|h(x,p)|, |h*_p|}, h* = optimal or best-known value; "Program errors or infeasible solutions lead to a score of 0.00" (timeouts too). Problem score = mean over its test instances; benchmark score = mean over 36 problems (mean of ratios) **[verified]** — [Sun et al. 2025, CO-Bench Eq. 6](https://arxiv.org/html/2504.04310v3).
- Note: for positive objectives this is exactly 1 − Berthold's primal gap, and it is the same construction as CB's s (min(1, oracle/agent) with infeasible → 0) **[inference]**.

**ALE-Bench (2025)**
- No baseline-to-optimum normalisation: per-problem "performance" is AtCoder's Elo-like score from rank among human contestants (typically 0–3500); headline = "simple arithmetic mean of the performances"; also rating and rank percentile **[verified]** — [Imajuku et al. 2025, ALE-Bench](https://arxiv.org/html/2506.09050v2).

**MLE-bench (2024)**
- Headline = % of attempts earning any medal; thresholds scale with leaderboard size (bronze: top 40% for 0–249 teams, top 100 for 250–999, top 10% for 1000+). Raw scores not aggregated because it is "hard to aggregate scores across competitions since each competition uses different metrics". A normalised score "between the sample submission score and the gold medal score" is used only in the contamination analysis (Fig. 5). "Made submission" and "valid submission" rates reported separately; "Above Median (%)" column reported **[verified]** — [Chan et al. 2024, MLE-bench](https://arxiv.org/html/2410.07095).

**Normalised regret in HPO benchmarks (HPOBench, YAHPO Gym, HPO-B)**
- Typical: regret_norm = (f(x_best) − f_min) / (f_max − f_min) per task with f_min/f_max the best/worst on the table or surrogate, then averaged, or ranks averaged across tasks **[memory, not re-verified]**. I did not re-read HPOBench (Eggensperger et al. 2021) or YAHPO (Pfisterer et al. 2022) this session.

### Inferences
- All per-instance schemes with a fixed, distinct reference (Atari, D4RL, RE-Bench) need per-instance normalisation because raw scales differ by orders of magnitude between tasks. CB's s is **already** scale-free (an oracle cost ratio in [0, 1], like CO-Bench and 1 − primal gap), so a second per-task normalisation against the template is not needed for comparability; it only changes interpretation (0 = template, 1 = oracle) and weighting.
- CB's per-task g_i has exactly the Atari pathology in extreme form: when s_T,i = 1 the denominator is 0 (undefined); when s_T,i = 0.99 an agent scoring 0 gets g_i = −99, so a handful of near-optimal-template tasks dominate any mean.

### Gaps
- I did not read Mnih et al. 2015, Hessel 2018, Badia 2020 or Toromanoff 2019 this session; their HNS/capping details are from memory.
- Did not read HPOBench / YAHPO normalised-regret definitions.
- Did not verify Berthold's original 2013 paper directly (only restatements).
- A 2026 arXiv paper surfaced in search, "Anytime Solver Evaluation with a Normalized Signed Primal Integral and Explicit Reference Policies" ([arXiv 2608.18288](https://arxiv.org/pdf/2608.18288)), whose title suggests a signed (negative-allowed) primal-gap normalisation against an explicit reference policy — directly on-topic, but I did not read it. Worth reading before finalising.

## 2. Mean of per-task ratios vs ratio of means (set-level gap closed)

### Takeaway
Per-task-then-average is the norm in RL and LLM-agent benchmarks (Atari, D4RL, RE-Bench, CO-Bench); aggregate-then-normalise is the norm in algorithm selection (ASlib sums per-instance cost over a scenario before computing the closed gap). For CB the set-level form G = Σ(s_A − s_T)/Σ(1 − s_T) is well defined, has no zero-denominator problem, and — because the template is deterministic so the denominator is a known constant — is an unbiased affine rescaling of mean s with a trivially derived CI.

### Cited Findings
- ASlib's closed gap is computed on the summed (equivalently, mean) performance over all test instances of a scenario, m_s = Σ_i m(s(i), i), then normalised by SBS and VBS sums; per-instance ratios are never formed. Only at the scenario level are normalised values averaged **[verified]** — [Lindauer et al. 2019](https://arxiv.org/abs/1805.01214).
- MIP cut literature reports per-instance IGC aggregated with a shifted geometric mean (shift 0.5) to damp instances near 0, plus a ratio of means between methods **[verified]** — [Learn2Aggregate](https://arxiv.org/pdf/2409.06559).
- RE-Bench, CO-Bench and D4RL average per-task normalised scores **[verified]** — [RE-Bench](https://arxiv.org/html/2411.15114v1); [CO-Bench](https://arxiv.org/html/2504.04310v3); [D4RL](https://arxiv.org/html/2004.07219v4).
- Agarwal et al.: the mean of normalised scores is dominated by outlier tasks; the median ignores failure on almost half the tasks ("zero scores on nearly half of the tasks does not affect the median while IQM exhibits a severe degradation"); they recommend IQM (25% trimmed mean), optimality gap, probability of improvement and performance profiles, all with stratified bootstrap CIs **[verified]** — [Agarwal et al. 2021](https://arxiv.org/html/2108.13264).
- rliable's optimality gap: `gamma - np.mean(np.minimum(scores, gamma))` (scores capped at γ, default 1) **[verified]** — [rliable metrics.py](https://raw.githubusercontent.com/google-research/rliable/master/rliable/metrics.py).

### Inferences
- Algebra **[inference]**: with S̄_A = mean_i s_A,i and S̄_T = mean_i s_T,i, the set-level score is G = (S̄_A − S̄_T)/(1 − S̄_T). With S̄_T ≈ 0.32 (template), G = (S̄_A − 0.32)/0.68; with template_probe (≈0.73), G = (S̄_A − 0.73)/0.27. It equals a weighted mean of per-task g_i with weights w_i ∝ (1 − s_T,i), i.e. tasks with more headroom count more, and tasks where the template is optimal get weight 0 in the denominator but their losses still enter the numerator (an agent that regresses on a template-optimal task is penalised). That is the desired behaviour.
- Bias **[inference]**: the usual worry about ratio-of-means estimators (ratio-estimator bias, instability when the denominator is random) does not apply, because s_T,i is deterministic and the task set is fixed: 1 − S̄_T is a constant, so G is linear in S̄_A. Its sampling distribution (over agent epochs and over a resample of cells) is that of S̄_A scaled by 1/(1 − S̄_T). Ranking of agents by G equals ranking by mean s — G adds interpretability, not information.
- Mean of per-task g_i is bad for CB on every axis **[inference]**: undefined where s_T = 1 (forces exclusion, which silently drops tasks where only regression is possible and so biases the mean upward); unbounded below near s_T = 1; reweights tasks by 1/(1 − s_T), so the most informative tasks for "can it beat the template" (template fails, s_T = 0) get the least weight relative to near-ties.
- Lower bound of G **[inference]**: G ≥ −S̄_T/(1 − S̄_T): ≈ −0.47 vs template, ≈ −2.7 vs template_probe. The asymmetric range against a strong baseline is worth stating in any table.
- Medians/IQM are poor fits for CB **[inference]**: per-task s has point masses at 0 (fail) and 1 (oracle) on many tasks, so medians and trimmed means jump between atoms; the bounded mean is stable here, which is the case Agarwal et al. flag as acceptable when scores are bounded and outliers impossible.

### Gaps
- I found no source that explicitly analyses mean-of-ratios vs ratio-of-means bias for normalised benchmark scores; the bias argument above is my own.
- I did not find an ASlib statement justifying the aggregate-first choice; it is what they do, not a stated argument.

## 3. Tasks where baseline = optimum, and negative normalised scores

### Takeaway
Sources either keep sub-baseline values (Atari, D4RL, ASlib >1 "worse than SBS") or floor them (RE-Bench → 0). Degenerate instances where the reference and baseline coincide are, where handled at all, excluded from the specific statistic (ASlib drops all-timeout instances from the VBS/SBS factor). For CB, flooring would hide the main failure mode (an LLM that does worse than a fixed rule), and per-task exclusion of s_T = 1 tasks drops exactly the tasks where only regression is possible, so both should be avoided in the headline metric.

### Cited Findings
- RE-Bench floors: "we assign solutions that score worse than the starting solution a score of 0" **[verified]** — [RE-Bench](https://arxiv.org/html/2411.15114v1).
- D4RL keeps negatives (−16.0) and >100 values (196.4) without comment **[verified]** — [D4RL Table 2](https://arxiv.org/html/2004.07219v4).
- ASlib keeps m̂ > 1 (worse than SBS) and averages it **[verified]** — [Lindauer et al. 2019](https://arxiv.org/abs/1805.01214).
- ASlib drops instances "on which all algorithms timed out" when reporting the VBS/SBS factor **[verified]** — [same](https://arxiv.org/abs/1805.01214).
- CO-Bench and Berthold's primal gap avoid the problem by normalising against the optimum only (no baseline), and map infeasible/no-solution to the worst value **[verified]** — [CO-Bench](https://arxiv.org/html/2504.04310v3); [Routing Arena restating Berthold](https://arxiv.org/pdf/2310.04140).
- IGC cannot be negative or have a positive gap after closure exceed the initial one, because cuts are valid **[verified definitionally]** — [Learn2Aggregate Eq. 4](https://arxiv.org/pdf/2409.06559).

### Inferences
- **[inference]** Flooring g at 0 (RE-Bench style) in CB converts "agent breaks a task the template solves" into "agent ties the template", which inflates the template-relative score of exactly the worst agents. RE-Bench can floor because the starting solution is handed to the agent (it can always resubmit it); in CB the agent is not given the template answer, so sub-template outcomes are real errors and must be kept.
- **[inference]** Per-task exclusion of s_T = 1 tasks (a natural reading of "instances with zero gap are excluded" in MIP papers) changes the estimand to "gap closed on tasks with headroom" and drops the penalty for regressions. If reported, it must be a labelled secondary number with the excluded count and the agent's mean s on those tasks reported next to it.
- **[inference]** A bounded per-task alternative, if a per-task normalised value is ever needed (e.g. for per-cell heatmaps): g̃_i = (s_A − s_T)/(1 − s_T) if s_A ≥ s_T, and (s_A − s_T)/s_T if s_A < s_T, with g̃ = 0 when s_A = s_T (covers s_T ∈ {0, 1}). It lies in [−1, 1]: +1 = reached oracle, −1 = dropped to 0 (fail). I found no published precedent for this exact form; treat as own construction. It is still not recommended for the headline because it is nonlinear and reweights tasks.

### Gaps
- I could not find a primary MIP paper that states an explicit rule "instances with z_LP = z_IP are excluded from gap-closed averages"; the convention is widely assumed but I did not verify a source this session.

## 4. Precedent for a beats-baseline / win-rate metric and tie handling

### Takeaway
There is solid precedent: rliable's probability of improvement (ties count 1/2), CO-Bench's "above classical" (share of problems beating a classical solver, ties not specified), MIP papers' win/loss counts, and MLE-bench's "above median". For CB ties will be common (both fail, or both hit the oracle), so a win/tie/loss triple, stratified by template status, is more informative than a single rate.

### Cited Findings
- rliable: P(X > Y) = (1/M) Σ_m P(X_m > Y_m), averaged over tasks; "does not account for the size of improvement" **[verified]** — [Agarwal et al. 2021](https://arxiv.org/html/2108.13264). Implementation: if the two run vectors on a task are identical (`np.array_equal`), the task gets 0.5; otherwise `scipy.stats.mannwhitneyu(x, y, alternative='greater')` statistic divided by n_x·n_y (the Mann–Whitney U counts tied pairs as 1/2 **[memory of SciPy semantics, not re-verified]**); then the mean over tasks **[verified]** — [rliable metrics.py](https://raw.githubusercontent.com/google-research/rliable/master/rliable/metrics.py).
- CO-Bench "Above Classical": "the portion of problems where the model outperforms the classical solver baseline"; ties not specified; the Figure 3 caption says "percentage of test instances", inconsistent with the body. Also "Survival Rate": % of test instances with score above 99% of the reference **[verified]** — [CO-Bench](https://arxiv.org/html/2504.04310v3).
- Learn2Aggregate reports "absolute win/loss counts" between separators next to mean IGC **[verified]** — [arXiv 2409.06559](https://arxiv.org/pdf/2409.06559).
- MLE-bench reports "Above Median (%)" (vs the human leaderboard) alongside medals **[verified that the column exists; definition not stated in the text read]** — [MLE-bench](https://arxiv.org/html/2410.07095).
- AlpacaEval-style win rates count ties as half a win in length-controlled/standard win rates **[memory, not re-verified]**.

### Inferences
- **[inference]** CB-specific tie structure, given deterministic grading: when s_T = 0 (template fails) an agent can only tie (also fail) or win (any pass); when s_T = 1 (template is the oracle) it can only tie or lose; when 0 < s_T < 1 all three are possible. A single beats-template rate pooled over these strata mixes three different questions. Report per stratum: n tasks, win %, tie %, loss %.
- **[inference]** Ties: use exact equality on the per-task (epoch-averaged) s, or a tolerance such as |Δs| < 1e-9 to absorb float noise. Do not use a "practical equivalence" band without pre-registering it. If a single number is wanted for compatibility with rliable, use P = (W + 0.5·T)/N, and always print W/T/L alongside.
- **[inference]** With 3 agent epochs per task and a deterministic template, the rliable per-task Mann–Whitney probability reduces to the fraction of epochs with s_A > s_T plus half the fraction with s_A = s_T. That is a natural per-task win probability to average.

### Gaps
- Did not verify AlpacaEval's tie rule or SciPy's U tie convention from source this session.

---

## Recommendation for CapacityBench [inference, built on the findings above]

1. **Keep mean s as the primary score.** It is already an oracle-normalised, scale-free ratio of the same family as CO-Bench's score and 1 − Berthold primal gap, with infeasible → 0.
2. **Template-normalised score: use the set-level (ASlib-style) form, not a mean of per-task ratios.**
   G_T = (S̄_A − S̄_T) / (1 − S̄_T) = Σ_i (s_A,i − s_T,i) / Σ_i (1 − s_T,i), over all 96 tasks, agent scores averaged over epochs first.
   - Well defined (denominator 0 only if the template is the oracle on every task); no exclusion; negative values kept and not clipped; regressions on template-optimal tasks are penalised.
   - Because s_T is deterministic, the denominator is a constant: G_T is an affine transform of mean s, unbiased, and its CI is the CI of S̄_A (cluster bootstrap over the 48 cells, keeping both replicates of a cell together) divided by (1 − S̄_T). State plainly that it does not change agent rankings.
   - State the range: [−S̄_T/(1 − S̄_T), 1], i.e. about [−0.47, 1] for template and about [−2.7, 1] for template_probe. Compute the same G against template_probe as a second, harder reference.
3. **Beats-template rate: report win/tie/loss per task, stratified by template status** (template fails / passes but sub-optimal / is the oracle), with ties by exact equality of epoch-averaged s. If one number is needed, use rliable's convention P = (W + 0.5·T)/N, and print W/T/L next to it.
4. **Do not report the mean of per-task g_i.** If a per-task normalised value is needed for plots, use the bounded [−1, 1] piecewise form in §3 and label it as a visual aid, not a score.
5. **Optional secondary:** "gap closed on headroom tasks" (G restricted to s_T < 1), always with the count of excluded tasks and the agent's loss rate on them.

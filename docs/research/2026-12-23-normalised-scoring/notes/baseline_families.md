# Baseline families, single-best vs virtual-best references, and gating a benchmark on baseline performance

Scope: precedents and pitfalls for (1) gating the CapacityBench task set on the best member of a pre-registered family of no-LLM rules (gate: best member ≤ 0.60, set before drawing the scored set, tuned on dev seeds), and (2) comparing LLM agents with the best family member in confirmatory tests. Primary sources were read in this session unless marked "(from memory, not re-verified)". Expected-maximum numbers marked "(computed here)" come from a 100,000-draw simulation run in this session, not from a paper.

## Q1. Algorithm selection practice: SBS, VBS, how the SBS is chosen, cross-validation, and whether "best of family chosen on the test set" is optimistic

### Takeaway
Algorithm selection defines two references. The single best solver (SBS) is the one fixed algorithm with the best aggregate performance; it is the "beat this" bar. The virtual best solver (VBS, "oracle") picks the best algorithm for each instance; it is a lower bound on cost that no real selector reaches. The literature uses two conventions for choosing the SBS. ASlib (2016) picks it on all instances, which is in-sample. The 2015/2017 competition report picks it on training instances only. Neither paper discusses the optimism of the in-sample choice. For a fixed family member the choice inflates the reference; a per-instance best member is a VBS, and it must never be used as a baseline bar.

### Cited Findings
- ASlib defines the VBS as "a solver that perfectly selects the best solver from A on a per-instance basis" and the SBS as the solver with "the best performance averaged across all instances" (footnotes 5–6, Section 4) — [Bischl et al., ASlib, AIJ 2016, arXiv:1506.02465](https://arxiv.org/abs/1506.02465)
- ASlib's own study (Section 6.3) chooses the SBS in-sample: "the actual solver that has the overall best performance on the data set (arg max_a Σ_{i∈I} m(i,a)). Specifically, we consider the solver with the best PAR10 score over all problem instances in a scenario." The VBS selects arg max_a m(i,a) for each instance i, so its "misclassification penalty … is zero by definition" — [ASlib, arXiv:1506.02465](https://arxiv.org/abs/1506.02465)
- ASlib fixes the evaluation splits. "Each scenario specifies a partition into 10 folds for cross-validation to ensure consistent evaluation across different methods." The CV file exists "to obtain an unbiased estimate of the performance of an algorithm selector." PAR10 counts a timeout as 10× the cutoff — [ASlib, arXiv:1506.02465](https://arxiv.org/abs/1506.02465)
- ASlib names overfitting to published splits as a weakness of its ongoing evaluation: "since the test and training data are published, the system will tend to overfit the scenarios if we will not regularly provide new scenarios to reveal such overfitting." The ICON challenge "did not reveal the training-test splits to avoid overly strong overfitting" — [ASlib, arXiv:1506.02465](https://arxiv.org/abs/1506.02465)
- The competition report defines the SBS out-of-sample: "the individual algorithm performing best on all training instances" (Section 2.4). It also defines the normalised score m̂_s = (m_s − m_VBS)/(m_SBS − m_VBS), where 0 means VBS-equal and 1 means SBS-equal. The 2017 convention was reversed (1 = VBS, 0 = SBS) — [Lindauer, van Rijn, Kotthoff, "The Algorithm Selection Competitions 2015 and 2017", AIJ 2019, arXiv:1805.01214](https://ar5iv.arxiv.org/html/1805.01214)
- Hidden-test practice in the same report. In 2015 "There was no secret test data," but "the splits into training and testing data were not known to participants." In 2017 participants submitted "only the predictions made by their system for new test instances," having received "only the feature values for the test instances" — [arXiv:1805.01214](https://ar5iv.arxiv.org/html/1805.01214)
- Submissions can lose to the fixed rule. "if it is larger than 1 it means that simply always selecting the SBS is a better strategy." In 2017, AS-RF (gap 2.10) and AS-ASL (2.51) were worse than the SBS, and on OPENML-WEKA-2017 "six out of eight submissions performed almost equal to or worse than the single best solver" — [arXiv:1805.01214](https://ar5iv.arxiv.org/html/1805.01214)
- The report flags noise optimism in two places. A winning score "suggest[s] that it did choose a lucky random seed," and the authors cite prior work that "the performance of the virtual best solver is often overestimated" in noisy scenarios — [arXiv:1805.01214](https://ar5iv.arxiv.org/html/1805.01214)
- The survey's framing: the VBS/oracle "provides a lower bound on the performance of any realistically achievable algorithm selector" (for a minimised measure). The SBS's "performance provides a natural upper bound on the performance of any reasonable per-instance algorithm selector." The SBS–VBS gap shows the best-case gain from per-instance selection — [Kerschke, Hoos, Neumann, Trautmann, "Automated Algorithm Selection: Survey and Perspectives", ECJ 2019, arXiv:1811.11597](https://arxiv.org/abs/1811.11597)
- The general statistical result: when the performance estimate used to choose a model is then reported as that model's performance, the estimate suffers "a form of selection bias as a result of this form of over-fitting" — [Cawley & Talbot, JMLR 11:2079–2107, 2010](https://www.jmlr.org/papers/v11/cawley10a.html). (Nested cross-validation as the standard remedy is from memory, not re-verified on this page.)

### Inferences
- In CapacityBench terms, the oracle is the VBS over grid configs. Each no-LLM rule is a "solver". The best rule applied to every task is the SBS. The per-task best rule is a VBS over rules, a "portfolio oracle". Reporting `score(SBS rule)` alongside a closed-gap figure (agent − SBS)/(1 − SBS) maps directly onto ASlib/OASC practice. The closed gap becomes unstable as the SBS approaches 1: OASC saw gaps above 1, and the denominator shrinks.
- The direction of the in-sample bias matters. An SBS chosen on the scored set inflates the baseline. That is conservative for a claim like "LLM beats the best rule", and anti-conservative for "no LLM beats the best rule" or "the best rule beats LLM X". The gate and the confirmatory tests need opposite protections; see Q2 and Q5.
- template_probe and plan_probe already select per task, but only on the dev trace with an 8-call budget, which matches what the agent has in `loadtest` mode. They are legitimate "selectors", not VBS, as long as their selection never touches oracle, validation or held-out traces.

### Gaps
- I did not find a primary ASlib or OASC passage quantifying how much an in-sample SBS differs from a training-fold SBS. Neither paper discusses it.
- I did not read AutoML portfolio papers (e.g., Auto-sklearn 2.0) for their "oracle vs best fixed" conventions in this session.

## Q2. Optimism of a best member chosen per task or after seeing test results: corrections and disclosures

### Takeaway
The maximum of k noisy scores is biased upward. For k independent members with equal true scores, the expected inflation is about 0.57σ at k = 2, 1.03σ at k = 4, 1.42σ at k = 8 and 1.77σ at k = 16 (computed here), where σ is the SE of one member's set-level score. Correlated members inflate less. The field handles this in three ways: choose on separate data (ASlib/OASC folds, Cawley & Talbot), report every member (M4 publishes all 10 benchmarks; ABC asks for trivial and non-AI baselines), and report the search budget (Dodge et al.). I found no benchmark paper that applies a formal multiplicity correction to "best baseline" comparisons. That would be a CapacityBench addition, not something established in prior work.

### Cited Findings
- Selection-then-report bias is real, and model-selection overfitting can exceed differences between methods — [Cawley & Talbot 2010](https://www.jmlr.org/papers/v11/cawley10a.html)
- Reported best-of-search performance depends on the search budget. Dodge et al. propose reporting "expected validation performance of the best-found model as a function of computation budget (i.e., the number of hyperparameter search trials or the overall training time)" — [Dodge et al., "Show Your Work", EMNLP 2019, arXiv:1909.03004](https://arxiv.org/abs/1909.03004)
- ASlib's response to optimism is fixed, published CV folds plus fresh scenarios. ICON's is hidden splits. OASC 2017's is hidden test performance — [ASlib](https://arxiv.org/abs/1506.02465); [arXiv:1805.01214](https://ar5iv.arxiv.org/html/1805.01214)
- Expected max of k iid N(0,1): k = 2 → 0.566, 4 → 1.034, 8 → 1.420, 12 → 1.630, 16 → 1.770 (computed here, 100,000 draws each, Python `random`, seed 0). This is the worst case for equal-true-score, uncorrelated members.

### Inferences
- A family of about 8–12 rules (naive, over-provision, heuristic, random, template, template_probe, plan_probe, and constant/sibling variants) puts the in-sample max at most about 1.4–1.6 SE above the true best when members are independent. Because template, template_probe and the sibling rules are highly correlated, the real inflation is likely well under 1 SE. A paired bootstrap over tasks can measure it directly. Resample tasks, and redo the arg-max selection inside each resample. That gives a "selection-aware" CI for max-over-family, the same logic as nested CV.
- Recommended discipline, drawn from the precedents above:
  1. Choose the reference member (the SBS) on data disjoint from the scored set: dev seeds, or a separately generated dev task pool. Freeze its identity before scoring.
  2. Report every family member's held-out score, not just the max (M4/ABC practice).
  3. If a "best on held-out" number is also shown, label it in-sample and give it a selection-aware CI.
  4. Never use a per-task best rule (portfolio VBS) as the bar. Report it only as a diagnostic: "how much of the oracle gap a perfect rule-selector could close".
- A confirmatory test of "LLM vs the best rule" should name a single member chosen on dev data in the pre-registration, so there is one comparison per model. If the claim must hold against the whole family, test against each member with Holm adjustment, or use a max-statistic permutation or bootstrap that includes the selection step. Holm is the common multiple-comparison default (from memory, not re-verified here).

### Gaps
- I found no benchmark paper (agent or ML) that applies a multiple-comparison correction specifically to the choice of "strongest baseline". This appears to be an open design choice, not established practice.

## Q3. Batteries of trivial baselines and how the reference member is picked (M4/M5, Monash, VQA, agent benchmarks)

### Takeaway
Mature benchmarks keep two roles apart. One is a fixed, simple normaliser: M4's Naive2, or the in-sample seasonal naive inside MASE. The other is a stronger pre-declared "beat this" bar: M4's Comb (the mean of SES, Holt and Damped). Both are fixed and coded before results are seen, and the whole battery is published. Neither reference is "whichever baseline did best". Agent-benchmark checklists now require reporting trivial agents (ABC R.13) and non-AI baselines (R.12), because a do-nothing agent beat GPT-4o on τ-bench airline.

### Cited Findings
- M4's official benchmark code computes 8 statistical benchmarks per series: Naive, sNaive, Naive2, SES, Holt, Damped, Theta and Comb, where `Comb = (SES + Holt + Damped)/3` — [Mcompetitions/M4-methods, "Benchmarks and Evaluation.R"](https://github.com/Mcompetitions/M4-methods)
- Naive2 is naive applied to a seasonally adjusted series. Seasonality is tested by whether the ACF at lag = periods-per-year exceeds `1.645/sqrt(n) * sqrt(cumsum(1 + 2·acf²))`, i.e. a 90% test. The test is skipped (non-seasonal) when n < 3 × ppy. A seasonal series uses classical multiplicative decomposition — [M4-methods, "Benchmarks and Evaluation.R"](https://github.com/Mcompetitions/M4-methods)
- M4's OWA, as coded: `OWA = ((mean MASE / mean MASE_Naive2) + (mean sMAPE / mean sMAPE_Naive2)) / 2`. It is a ratio of aggregate means relative to Naive2, not a per-series average of ratios. MASE scales by the in-sample seasonal-naive MAE (lag = frequency) — [M4-methods, "Benchmarks and Evaluation.R"](https://github.com/Mcompetitions/M4-methods)
- M4 outcomes against the bars: none of the six pure ML submissions beat Comb, and only one beat Naive2. The best hybrid (Smyl) was about 10% more accurate than Comb by sMAPE. Primary papers are Makridakis, Spiliotis & Assimakopoulos, IJF 34(4) 2018 and IJF 36(1) 2020 — [Wikipedia, Makridakis Competitions (secondary)](https://en.wikipedia.org/wiki/Makridakis_Competitions). I could not open the IJF primaries (403). The M4 total of 61 methods (49 submissions + 12 benchmarks/standards) is from memory, not re-verified. The repo describes "ten benchmarks and two standards of comparison" — [M4-methods README](https://github.com/Mcompetitions/M4-methods)
- M5 reference conventions are not verified in this session. From memory, not re-verified: WRMSSE scales each series by the in-sample naive one-step MSE, and the M5 accuracy paper reports many statistical benchmarks, including sNaive, ES_bu and ARIMA_bu.
- Monash evaluates a fixed battery of 7 baselines: ETS, ARIMA, SES, Theta, TBATS, DHR-ARIMA and a global pooled regression (PR). Model choice is by data frequency, decided a priori: ETS/ARIMA for yearly/quarterly/monthly/daily, TBATS/DHR-ARIMA for sub-daily and weekly. The aim is that "researchers … can directly benchmark their forecasting algorithms against these baselines." MASE uses the seasonal-naive in-sample scaling where possible, otherwise naive — [Godahewa et al., Monash archive, NeurIPS 2021 D&B, arXiv:2105.06643](https://arxiv.org/abs/2105.06643)
- VQA's trivial battery: random (from the top 1K train/val answers), prior "yes" (always the most popular answer), per-Q-type prior (most popular answer per question type), and k-nearest-neighbour (most frequent ground-truth answer among K nearest training questions). Open-ended accuracies are 29.66% for prior "yes", 37.54% for per-Q-type prior and 42.70% for nearest neighbour. The priors are computed on training data and evaluated on test — [Antol et al., VQA, ICCV 2015, arXiv:1505.00468](https://arxiv.org/abs/1505.00468)
- ABC checklist items R.12 ("does not report results of non-AI baselines") and R.13 ("does not report results of trivial agents") sit under Result Interpretation. On τ-bench airline, an agent that "returns empty responses" scores 38% and "outperforms a GPT-4o-based agent". Unsolvable tasks are "38% of the airline subset and 6% of the retail subset". Task or reward flaws can misestimate performance "by up to 100% in relative terms". ABC gives no numeric threshold above which a trivial-agent score marks a benchmark as flawed — [Zhu et al., ABC, arXiv:2507.02825](https://arxiv.org/html/2507.02825)

### Inferences
- For CapacityBench, the analogue is three fixed roles. The normaliser is the oracle, which `score` already uses (the VBS-over-configs). The simple reference is one or two declared trivial rules, e.g. naive or over-provision, reported as a "Naive2". The bar is the single strongest rule declared on dev, e.g. template_probe, playing the role of "Comb". All family members are published with code. This mirrors M4's separation and avoids choosing the reference after results.
- M4 computes OWA as a ratio of aggregate means. CapacityBench's per-task `min(1, oracle/agent)` is averaged per task. If a closed-gap or relative-to-rule figure is added, decide in advance whether it is a ratio of means or a mean of ratios, because they rank methods differently. That M4 uses a ratio of means comes from the code above; that the two can rank differently is a general fact, not taken from a source.
- "Budget-matched" baselines matter. template_probe uses the same 8 dev-trace load tests as `loadtest` mode, which makes it the fair bar for loadtest agents. The zero-call rules are the fair bar for oneshot agents. Dodge et al.'s point that best-of-search depends on budget supports reporting the bar separately for each mode.

### Gaps
- I could not access the primary M4/M5 IJF papers (sciencedirect 403). The M5 benchmark list, the WRMSSE definition and the exact M4 counts of submissions beating Comb or Naive2 are unverified, apart from the Wikipedia summary.
- I did not verify persistence or climatology reference conventions in weather skill scores (e.g., WeatherBench) in this session.

## Q4. Leave-one-out "most common answer" baselines: precedents and leakage pitfalls

### Takeaway
"Prior-only" or "copy the most common answer" baselines are standard. Examples are VQA's per-Q-type prior and k-NN answers, and hypothesis-only NLI, which hit about 67% on SNLI. They are read as measures of how much a dataset can be solved without the input that should matter. Every precedent fits the prior on training items disjoint from the evaluated items. Fitting it inside the evaluated set (leave-one-out) is weaker, because it still leaks set-level structure. The key caveat: a partial-input baseline failing does not certify a dataset free of shortcuts.

### Cited Findings
- VQA's per-Q-type prior and nearest-neighbour baselines answer from training-set answer statistics (most frequent answer per question type, or among the K nearest training questions). The language-only methods beat some vision baselines; see Section 5 of the paper — [Antol et al., arXiv:1505.00468](https://arxiv.org/abs/1505.00468)
- A hypothesis-only text classifier "can correctly classify the hypothesis alone in about 67% of SNLI … and 53% of MultiNLI," which "suggest[s] that the success of natural language inference models to date has been overestimated" — [Gururangan et al., NAACL 2018, arXiv:1803.02324](https://arxiv.org/abs/1803.02324)
- Hypothesis-only models "significantly outperform a majority class baseline across a number of NLI datasets" (ten datasets) — [Poliak et al., *SEM 2018, arXiv:1805.01042](https://arxiv.org/abs/1805.01042)
- "When a partial-input baseline gets high accuracy, a dataset is cheatable. However, the converse is not necessarily true: the failure of a partial-input baseline does not mean a dataset is free of artifacts." A hypothesis-only model augmented with trivial premise patterns "can solve 15% of the examples that are previously considered 'hard'" — [Feng, Wallace, Boyd-Graber, ACL 2019, arXiv:1905.05778](https://arxiv.org/abs/1905.05778)

### Inferences
- The proposed "constant/sibling" rule copies the most common oracle config of other cells. It is a supervised, label-using baseline, the analogue of VQA's per-Q-type prior. It measures how much score the task distribution gives away without reading the task. That makes it the most direct test of the red-team finding: the template rule works because oracles cluster.
- Leakage pitfalls specific to CapacityBench:
  1. **Labels.** The sibling rule must use only oracle configs, which are chosen on oracle seeds, never held-out scores. Leaving out only the target task while keeping its slot siblings, which share scenario, profile and tightness, can leak near-duplicate labels. "Leave one cell out", which excludes the whole cell, is the safer unit. This is the grouped-CV logic.
  2. **Fit set vs scored set.** For the gate, fit the sibling rule on a disjoint dev task pool (a different generation seed), then evaluate it on the candidate set. LOO inside the scored set is fine as a diagnostic, but it lets the rule adapt to that set's oracle distribution, so it is optimistic.
  3. **Information asymmetry.** The sibling rule sees oracle labels the agent never sees (rule 2 in AGENTS.md). Call it an upper bound on "shortcut exploitability", not a fair competitor. A fair-competitor variant is a rule that could be written from the public task description and generator documentation alone; template is that variant.
- Per Feng et al., passing the gate (all rules ≤ 0.60) does not prove the set is free of shortcuts. Disclose it as "no member of this pre-registered family exceeds 0.60", not "the benchmark has no shortcuts".

### Gaps
- I did not verify kNN/retrieval baselines in program synthesis (e.g., copying the nearest training program) in this session.
- I found no source that uses an explicitly leave-one-group-out "most common label" baseline as a dataset-acceptance gate.

## Q5. Pre-registered numeric gates on baseline performance as dataset acceptance rules: precedents, criticisms, reporting a failed gate

### Takeaway
Several benchmarks have numeric filtering rules. Each is a per-item filter against a judge: humans (GPQA), frontier models (HLE), or an ensemble of linear probes with threshold τ = 0.75 (AFLite). Each makes the set hard for that judge by construction and biases the judge's measured score downward, which GPQA states explicitly. I found no precedent for the CapacityBench design: a whole-set gate on the best of a pre-registered non-learned family, with the threshold set before the scored set is drawn. That design avoids the item-selection bias of GPQA/HLE/AFLite if it is used as accept/regenerate at the set level, not as per-task filtering.

### Cited Findings
- **GPQA's** subset rules: Main is "≥1/2 experts agree & ≤2/3 non-experts correct" (448 of 546); Diamond is "2/2 experts agree & ≤1/3 non-experts correct" (198). The accuracies are flagged as "biased downwards because non-expert accuracy is used to select questions for the subsets." True accuracy is expected to lie between the Extended-set value and the subset value. Non-expert accuracy is 34.1% on Extended, 30.4% on Main and 22.1% on Diamond. No filtering used model performance. Model accuracy showed no consistent difference across subsets — [Rein et al., GPQA, arXiv:2311.12022](https://arxiv.org/html/2311.12022v1)
- **HLE** filters against frontier LLMs before expert review. The models are GPT-4o, Gemini 1.5 Pro, Claude 3.5 Sonnet and o1, plus o1-mini and o1-preview for text-only questions. "exact-match questions must stump all models, while multiple-choice questions must stump all but one model to account for potential lucky guesses." The process logged "over 70,000 attempts, resulting in approximately 13,000 questions which stumped LLMs." The authors concede "These low scores are partially by design" and "small inflections close to zero accuracy are not strongly indicative of progress." They chose "to leave these questions in the dataset as a natural component instead of strongly adversarially filtering." Filter-model accuracies are 2.7–8.0%, e.g. GPT-4o 2.7% and o1 8.0% — [Phan et al., Humanity's Last Exam, arXiv:2501.14249](https://arxiv.org/html/2501.14249)
- **AFLite**'s stopping rule: each phase removes the top-k instances whose predictability is ≥ τ. It stops when fewer than k pass τ or when n items remain. Parameters are τ = 0.75 (synthetic, SNLI, MultiNLI, QNLI) and m = 64 partitions for NLP (SNLI: t = 50K, k = 10K, n = 182K). Caveats: filtering "could inadvertently lead to removal of genuinely easy examples", predictability is relative to the filter's (linear) model family and features, and n and τ are interdependent. Filtering drops SNLI accuracy "from 92% to 62%" while human performance stays high — [Le Bras et al., "Adversarial Filters of Dataset Biases", ICML 2020, arXiv:2002.04108](https://arxiv.org/html/2002.04108v3)
- **Partial-input** baselines used for dataset creation and verification need a caveat. Defeating them does not remove all artifacts — [Feng et al., arXiv:1905.05778](https://arxiv.org/abs/1905.05778)
- **ABC** gives no numeric trivial-agent threshold. It asks benchmarks to report trivial and non-AI baselines and to "clearly communicate the impact of these limitations" — [Zhu et al., arXiv:2507.02825](https://arxiv.org/html/2507.02825)

### Inferences
- **Why the CapacityBench gate differs from GPQA/HLE/AFLite, and how to keep it that way.**
  - GPQA, HLE and AFLite select items on the judge's own outcome. The judge's score on the kept set is then biased low (regression to the mean on noise), and the set is adversarial to that judge specifically.
  - A set-level gate avoids this. Generate the task set under a frozen generator, evaluate the frozen family on dev or validation seeds, and accept or reject the whole set, or the generator setting. It does not avoid it if tasks are dropped one by one because the best rule did well on them. That is AFLite-style adversarial filtering against the family, and it would bias the family's reported score downward.
  - Per-task dropping can also make LLMs look better relative to the rules for reasons unrelated to LLM skill. Tasks would be removed where rules happen to do well, whether by noise or by structure.
- **Choose the evaluation data for the gate as follows.**
  - Evaluate the gate on dev seeds, or on a dev task pool, using only the rules' dev-trace behaviour and the validation seeds that already exist for oracle acceptance.
  - Then re-score every family member on held-out seeds of the accepted set, and report those numbers as the official baseline scores.
  - If held-out best-member scores exceed 0.60 although the dev gate passed, report it as is; do not re-gate. This is the GPQA-style "true value lies between" disclosure.
- **The threshold.** 0.60 has no literature precedent. Per Q2, treat it as a pre-registered design constant.
  - Write down why it was chosen, e.g. "headroom for LLMs above the strongest no-LLM rule".
  - Also write down the gate statistic exactly: the mean over tasks of the held-out-style score of the SBS chosen on dev, or the max over the family. The max over the family is stricter by about +1σ.
- **Reporting a failed gate**, drawing on GPQA (which publishes the unfiltered Extended set) and HLE (which explains residual accuracy):
  1. Record the gate outcome, the rule that exceeded 0.60 and its score in thesis A8.
  2. State the pre-registered fallback: regenerate with tighter tightness or new scenarios, or raise the threshold with disclosure.
  3. Keep and publish the pre-gate set and its family scores.
  4. Never silently tune the family after seeing which member broke the gate. Adding a member after the fact is fine as an extra disclosed row. Removing one is not.
  5. Per AGENTS.md rule 11, reserve swaps must not be chosen by LLM scores. The analogous rule here is that the gate must never look at LLM scores.

### Recommendations for CapacityBench
1. **Pre-register the family and its code.** Commit the rules (naive, over-provision, heuristic, random, template, template_probe, plan_probe, sibling/constant) before drawing the scored set, with exact definitions and budgets: 0 calls for oneshot-comparable rules, 8 dev-trace load tests for probe rules. Publish every member's held-out score, following ABC R.12/R.13 and M4 practice.
2. **Separate three references.** These follow the ASlib/M4 roles.
   - Oracle: the normaliser, as now.
   - Simple reference: naive (or over-provision), the "Naive2".
   - SBS bar: one named member, chosen on dev seeds or a dev task pool, used in the confirmatory test.
   - Also report the per-task-best rule (portfolio VBS) as a diagnostic only. Optionally report the closed gap (agent − SBS)/(1 − SBS), with an instability caveat when SBS is near 1.
3. **Gate at the set level on dev data, never per task on held-out data.** Statistic: the dev-seed mean score of each frozen member on the candidate set; pass if max ≤ 0.60. Fit the sibling rule on a disjoint dev task pool and exclude whole cells, not just the target task. Do not drop individual tasks for being easy for rules. Doing so is AFLite or HLE filtering against the family, and it biases the reported baseline scores downward.
4. **Confirmatory test: one pre-named comparator per mode.** Use template_probe for loadtest and the best zero-call rule for oneshot, each chosen on dev. Use a paired test over tasks. For any "beats every rule" claim, use Holm across members or a selection-aware max-statistic bootstrap that redoes the arg-max inside each resample. Label any "best member on held-out" figure in-sample. Expect inflation of up to about 1.4 SE for 8 independent members, less for correlated ones.
5. **Disclose limits.** Passing the gate shows only that no member of this family exceeds 0.60 (Feng et al.); it does not show that the set has no shortcuts. If held-out family scores exceed what the dev gate showed, report it in A9 without re-gating. Record the gate outcome, the threshold rationale and any fallback in A8.

### Gaps
- No primary-source precedent found for a whole-benchmark acceptance gate on a non-learned baseline's aggregate score with a pre-set threshold. The closest are the per-item filters above.
- I did not read LiveBench's construction section in this session. From memory, not re-verified: LiveBench controls contamination through monthly fresh questions and objective scoring, not baseline-based filtering, so it is probably not a precedent for gating.
- I did not read WinoGrande's own AFLite parameters (arXiv:1907.10641). The AFLite paper's table does not list them.

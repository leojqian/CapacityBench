# Detecting and defeating trivial no-model baselines in (procedurally generated) benchmarks

Context for the reader: CapacityBench's fixed "template" rule (cheap GPU, wait 0, buffer 0, max 4, scaledown 10, min_containers sized from peak) scores 0.87 on v1-style tasks and 0.735 after 5 rounds of generator tuning on dev seeds, against a target of at most 0.60. Score = pass x min(1, oracle cost / agent cost). Sources marked "(prior knowledge, not re-fetched this session)" are standard citations I did not re-open during this research; their numbers should be checked before they go into a paper.

## 1. Precedents for trivial-baseline audits (null, constant, partial-input, do-nothing baselines)

### Takeaway
Every major benchmark family has had a "partial-input" or "do-nothing" audit that exposed scores well above chance with no real capability (NLI 67%, tau-bench airline 38%, bAbI over 50% on 14 of 20 tasks). The field treats such a finding as evidence of an artifact in the data or grader, and the 2025 NeurIPS agent-benchmark checklist makes reporting trivial-agent baselines an explicit best practice. CapacityBench's 0.735 template score is the same kind of finding.

### Cited Findings
- **NLI hypothesis-only.** A plain text classifier that sees only the hypothesis gets about 67% of SNLI and about 53% of MultiNLI right. Negation and vagueness words correlate strongly with particular labels. The authors conclude that NLI progress "has been overestimated" — [Gururangan et al., NAACL 2018](https://aclanthology.org/N18-2017/) ([arXiv](https://arxiv.org/abs/1803.02324v1))
- Hypothesis-only artifacts also appear in LLM-elicited NLI data — [Hypothesis-only Biases in LLM-Elicited NLI, 2024](https://arxiv.org/pdf/2410.08996)
- Poliak et al. ran hypothesis-only baselines across 10 NLI datasets — [Poliak et al., *SEM 2018](https://arxiv.org/abs/1805.01042) (prior knowledge, not re-fetched this session)
- **Reading comprehension, question-only and passage-only.** On bAbI, passage-only models score above 50% on 14 of 20 tasks, sometimes matching the full model. On CBT only the last sentence of a 20-sentence passage is needed. The authors judge SQuAD and CNN to be better built — [Kaushik & Lipton, EMNLP 2018](https://aclanthology.org/D18-1546/) ([arXiv](https://arxiv.org/pdf/1808.04926))
- **VQA blind (language-only) baselines.** VQA v2 was built from complementary pairs. For each question, annotators found a similar image with a different correct answer, so a language-only model "must get one of them wrong" by construction. All models score significantly worse on the balanced set: 6–7% lower overall and 11–12% lower on yes/no questions. The poster lists a language-only model at 48.21 / 41.40 / 41.47. The search snippet did not label those columns; reading them as v1 vs v2 splits is my inference — [Goyal et al., CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Goyal_Making_the_v_CVPR_2017_paper.pdf); [poster](https://openaccess.thecvf.com/content_cvpr_2017/poster/3177_POSTER.pdf)
- **Agent benchmarks, do-nothing agent.** tau-bench grades on the final database state, plus required text when a task has any. On tasks where the correct outcome is "no change" (for example, refusing a refund on a non-refundable ticket), a do-nothing agent passes. An agent that returns immediately scores **38% (Airline)** and **6.0% (Retail)** pass^k / pass@k for any k. The same paper reports that SWE-bench Verified has insufficient tests. Such flaws can mis-estimate agent performance "by up to 100% in relative terms". Applying their Agentic Benchmark Checklist (ABC) to CVE-Bench cut overestimation by 33%. ABC has two criteria: *outcome validity* (does the result mean the task succeeded?) and *task validity* (is the task solvable only with the target capability?) — [Zhu et al., NeurIPS 2025 D&B](https://arxiv.org/abs/2507.02825); [proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f316275b44ee2de533102913828a8107-Abstract-Datasets_and_Benchmarks_Track.html)
- **RE-Bench (METR) builds the trivial baseline into the scale.** Each environment ships a starting solution, and scores are normalized so that the starting solution = 0 and a reference solution = 1, with scores above 1 possible. Example: the kernel task's starting code runs in 4.74 ms, the reference in 1.60 ms, and the best human expert in 0.67 ms — [METR blog 2024-11-22](https://metr.org/blog/2024-11-22-evaluating-r-d-capabilities-of-llms); [arXiv 2411.15114](https://arxiv.org/html/2411.15114v1). METR's DeepSeek-R1 report uses the same 0 = start, 1 = gold convention — [METR DeepSeek-R1 report](https://evaluations.metr.org/deepseek-r1-report)
- **Shortcut learning** (the general framing): models exploit decision rules that work on the benchmark's i.i.d. test set but not beyond it — [Geirhos et al., Nature MI 2020](https://arxiv.org/abs/2004.07780) (prior knowledge, not re-fetched this session)

### Inferences
- The template is a "partial-input" baseline in the Gururangan/Kaushik sense. It reads only the peak rate and the price ranking, and ignores the latency profile, burstiness and tightness. A score of 0.735 means roughly three-quarters of the score scale can be earned without the information the benchmark claims to test. This is task validity in ABC's terms.
- The audits differ in what counts as the "trivial" model. Gururangan's hypothesis-only baseline is a *trained* classifier, not a constant. The CapacityBench analogue that matches it is a *fitted rule family*, for example the best fixed config, or a peak-scaled rule fitted on dev tasks and scored on the scored set. Testing only one hand-written template may miss a stronger trivial rule.

### Gaps
- I found no paper that reports a do-nothing or template baseline for a cloud-ops or serverless-config agent benchmark, such as AIOpsLab or ITBench. I did not search these specifically, because of the tool-call budget.
- I did not confirm SWE-bench or MLE-bench "empty submission" baseline numbers.

## 2. Instance-space analysis and instance generation for algorithm benchmarks

### Takeaway
The optimisation and OR community's main tool is Instance Space Analysis (ISA). Instances are mapped to a 2-D feature projection, each algorithm's "footprint" (where it performs well) is measured, and new instances are generated to fill regions the existing set leaves empty. The goal is *coverage* of the instance space and *discrimination* between algorithms, not driving any single heuristic's average down. There is also an explicit warning that choosing instances to maximise differences between algorithms biases comparisons.

### Cited Findings
- ISA (Smith-Miles & Muñoz) extends Rice's 1976 algorithm-selection framework. Each instance becomes a feature vector, the space is projected, and performance is mapped across it instead of averaged over a fixed set — [Smith-Miles & Muñoz, ACM Computing Surveys 2023](https://findanexpert.unimelb.edu.au/scholarlywork/1736478-instance-space-analysis-for-algorithm-testing-methodology-and-software-tools)
- An algorithm's footprint is the region where good performance is expected, under a stated definition of "good". It is quantified by area, density, and purity (the share of enclosed instances where the algorithm does well) — [ISA methodology, arXiv 2312.02392](https://web3.arxiv.org/pdf/2312.02392); tooling: [`instancespace` Python package](https://arxiv.org/html/2501.16646v1), [MATLAB toolkit](https://www.mathworks.com/matlabcentral/fileexchange/75170-instancespace)
- Smith-Miles & Bowly evolve new instances toward empty target regions of the instance space, with graph colouring as the case study — [Comput. Oper. Res. 63:102–113, 2015, doi 10.1016/j.cor.2015.04.022](https://research.monash.edu/en/publications/generating-new-test-instances-by-evolving-in-instance-space/). Muñoz & Smith-Miles do the same for continuous black-box test functions using genetic programming — [Evol. Comput. 2020](https://gpbib.cs.ucl.ac.uk/gp-html/Munoz_2020_EC.html). A related line evolves instances to *discriminate* between solvers. A later paper notes that gap-filling generation "do[es] not account for discriminatory behaviour" — [Napier repository](https://napier-repository.worktribe.com/OutputFile/3594406)
- Muñoz & Smith-Miles use footprints to find "phase transitions", where small changes in structure make an algorithm fail — [unimelb record](https://findanexpert.unimelb.edu.au/scholarlywork/1230989-performance%20analysis%20of%20continuous%20black-box%20optimization%20algorithms%20via%20footprints%20in%20instance%20space)
- The benchmarking best-practice survey (Bartz-Beielstein + 16 coauthors) recommends ISA visualisations for checking whether "a benchmark suite covers a diverse range of instances for the algorithms under study", and lists instance generation for gap filling — [arXiv 2007.03488](https://arxiv.org/pdf/2007.03488)
- **Caution about selection.** "Selecting problem instances in favor of the winning algorithm can lead to biased performance analysis." SELECTOR instead selects instances that cover the *landscape-feature* space uniformly, independent of algorithm performance, and finds statistical outcomes "robust and consistent" — [SELECTOR, arXiv 2204.11527](https://arxiv.org/pdf/2204.11527). Anastacio et al. select instances that discriminate between configurations — [PMLR v191](https://proceedings.mlr.press/v191/anastacio22a/anastacio22a.pdf)
- **Distributional MIPLIB** has 13 MILP domains (10 synthetic, 3 real-world). Its distributions are graded Easy / Medium / Hard / Very Hard / Extremely Hard, each with 100 pre-generated test instances and 900 training/validation instances. A secondary source says the hardness grades come from Gurobi solve statistics; I could not confirm that in the primary text — [arXiv 2406.06954](https://www.arxiv.org/pdf/2406.06954); [site](https://sites.google.com/usc.edu/distributional-miplib)
- Hard-instance precedent: random 3-SAT is hardest near the satisfiability phase transition (clause/variable ratio about 4.2–4.3), and generators target that region — [Mitchell, Selman & Levesque, AAAI 1992](https://cdn.aaai.org/AAAI/1992/AAAI92-071.pdf) (prior knowledge, not re-fetched this session)

### Inferences
- In ISA terms, "the oracles are nearly constant across tasks" means the template's footprint covers most of the current instance space. The ISA remedy is to describe each task by features (load relative to per-GPU capacity, burstiness, latency-target slack against the profiles' service times, price ratios, idle-budget slack), plot where the template's score is low, and generate tasks in those regions on purpose. The current approach instead tunes generator parameters and checks a set-level average.
- CapacityBench's 48 cells (shape x profile x tightness) are a coarse, hand-chosen instance space. ISA would tell you whether the axes you vary actually move the oracle; the red-team result suggests mostly not.
- SELECTOR's warning applies directly. Picking tasks *because* the template fails on them is selection in favour of "non-template" solvers. Uniform coverage of a feature space that is fixed before looking at any solver is the defensible alternative.

### Gaps
- MIPLIB 2017 (Gleixner et al., Math. Prog. Comp. 2021) chose its benchmark set from instance-feature clusters, to keep the set diverse and stop any one model family dominating. I did not re-verify this or the exact procedure this session.
- I found no ISA paper that uses "diversity of optimal solutions" (as opposed to diversity of instance features or of algorithm performance) as an acceptance metric.

## 3. Set-level acceptance criteria and the risks of filtering

### Takeaway
Filtering until a baseline fails has a clear precedent (AFLite in WinoGrande and HellaSwag). So does strong criticism of it: it oversamples contentious or odd items, makes rankings depend on which adversary was chosen, and "obscures the abilities we want benchmarks to measure". I found no standard numeric threshold such as "a fixed heuristic must score at most X" as a published set-level acceptance rule. The safer precedents change how instances are *constructed* (VQA v2 complementary pairs) rather than filtering against a model.

### Cited Findings
- **AFLite** (adversarial filtering with lightweight models) drops SNLI accuracy from about 92% to about 62% after filtering, while human accuracy stays high. It is applied to synthetic and real datasets, including ImageNet — [Le Bras et al., ICML 2020](https://proceedings.mlr.press/v119/bras20a.html) ([arXiv](https://arxiv.org/abs/2002.04108))
- **WinoGrande.** AFLite shrinks the training pool (40,938 unfiltered examples) to a 12,282-instance "debiased" set (9,248 train / 1,267 dev / 1,767 test). Humans score 94.0%. RoBERTa scores 59%–79% as training data grows from 800 to 41K examples, 15–35 points below humans — [Sakaguchi et al., arXiv 1907.10641](https://arxiv.org/pdf/1907.10641); split sizes from [review, arXiv 2004.13831](https://arxiv.org/pdf/2004.13831)
- HellaSwag used adversarial filtering with BERT-era models: humans above 95%, models below 48% at release — [Zellers et al., ACL 2019](https://arxiv.org/abs/1905.07830) (prior knowledge, not re-fetched this session)
- **Risks, measured.** Phang, Chen, Huang & Bowman tested AFLite, TextFooler and model-in-the-loop collection (ANLI, AdversarialQA) with 18 adversary models. Adversarial sets are harder, but model rankings are "unstable and very sensitive" to the choice of adversary. A set built against one model can be unduly hard for some model classes and not others. Models fine-tuned from the adversary's base model do much worse. AFLite oversamples examples with low annotator agreement — [DADC 2022](https://aclanthology.org/2022.dadc-1.8) ([arXiv 2111.08181](https://arxiv.org/abs/2111.08181))
- **Bowman & Dahl.** Adversarial data collection "does not meaningfully address the causes" of benchmark failure. Moving to adversarially built, out-of-distribution test sets "ensures that current models will perform poorly, but ultimately only obscures the abilities that we want our benchmarks to measure" — [NAACL 2021, arXiv 2104.02145](https://arxiv.org/abs/2104.02145)
- **Construction rather than filtering.** VQA v2's complementary-pair design guarantees that an input-blind model gets one answer of each pair wrong. Bias is defeated by how pairs are built, not by deleting items a model got right — [Goyal et al., CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Goyal_Making_the_v_CVPR_2017_paper.pdf)
- ABC's remedy for tau-bench-style flaws is to fix the grading or the task, so that success needs the target capability, and to report the trivial-agent result — [Zhu et al., arXiv 2507.02825](https://arxiv.org/abs/2507.02825)

### Inferences
- **What CapacityBench does differently, and why that helps.** Phang et al.'s main harm comes from filtering against a model from the same class as those evaluated: the adversary's family is penalised. Filtering against a *non-LLM, fixed* rule avoids that particular harm. It is also better practice than AFLite in two further respects: generator knobs are tuned on dev seeds, and the scored set is drawn once under acceptance thresholds fixed in advance. This is worth stating explicitly in the disclosure.
- **Risks that remain:**
  - (a) *Goodhart on one template.* Tuning until template v1 fails may leave template v2 (for example "second-cheapest GPU, max 8") scoring high. Mitigation: set the acceptance rule on the *maximum* over a small family of fixed rules fixed in advance, or on a rule fitted on dev tasks. This is the hypothesis-only *trained*-baseline standard.
  - (b) *Distribution distortion.* Like AFLite oversampling odd items, the generator may drift toward unrealistic traffic or targets. Report how the generator parameters moved from the v1 defaults, and check realism separately.
  - (c) *Disguised selection on an "anti-template" feature.* If the template mainly fails when the oracle needs a non-cheapest GPU or buffer > 0, the set rewards any agent that is biased away from those defaults, not necessarily one that reasons well. Check that a *contrarian* fixed rule (always mid-price GPU, buffer 1) does not also beat the template.
- **The ≤ 0.60 target has no external anchor.** No source gives a canonical ceiling for a heuristic's score. The defensible framing is relative. Either show a meaningful gap between the template and the oracle and between the template and the models, with CIs, or move to a normalised scale (section 4).
- **A VQA-v2-style construction for CapacityBench.** Generate tasks in *matched pairs or tuples* that share most rendered parameters (such as peak rate) but differ in one causally relevant feature (burstiness, p95 slack against the profile, idle budget), so that their oracles differ. Any rule blind to that feature must lose on one member of each pair. This defeats input-insensitive rules by construction rather than by rejection sampling.

### Gaps
- I did not find a published benchmark that uses "minimum number of distinct oracle configs" or "minimum entropy of optimal solutions" as a set-level acceptance rule. That may be novel; if so, say so in the disclosure.
- I found no study that measures selection bias from filtering against a *non-learned* heuristic, as opposed to a learned model.

## 4. Baseline-normalised scoring instead of forcing the template's score down

### Takeaway
Normalising against a trivial reference policy and a strong reference is the dominant convention in RL (Atari human-normalised, D4RL), in AI R&D agent evals (RE-Bench: start = 0, reference = 1) and in CO benchmarks (gap to best-known, "above classical" rates). The template is a natural "0" anchor for CapacityBench and the oracle a natural "1". Reporting both raw and normalised scores, with robust aggregates, is the well-precedented alternative or complement to more filtering.

### Cited Findings
- **Atari human-normalised score:** 100 x (agent − random) / (human − random) — [Mnih et al., Nature 2015](https://www.nature.com/articles/nature14236) (prior knowledge, not re-fetched this session)
- **D4RL normalised score:** 100 x (J_π − J_random) / (J_expert − J_random). 0 = random policy, 100 = expert; scores below 0 or above 100 are allowed. Reference values are fixed per environment by D4RL, for example halfcheetah random −280.18 and expert 12135.0 — as used in, e.g., [arXiv 2210.04251](https://arxiv.org/pdf/2210.04251); original [Fu et al., arXiv 2004.07219](https://arxiv.org/abs/2004.07219)
- **RE-Bench:** starting solution = 0, reference solution = 1, and above 1 is possible — [METR, arXiv 2411.15114](https://arxiv.org/html/2411.15114v1)
- **Robust aggregation.** Agarwal et al. recommend interval estimates over point estimates, stratified bootstrap CIs, performance profiles (score distributions across runs and tasks), the IQM (mean of the middle 50% of scores, with tighter CIs than the median), optimality gap, and probability of improvement. These work with 3–10 runs per task, via the `rliable` library — [Agarwal et al., NeurIPS 2021 Outstanding Paper](https://arxiv.org/pdf/2108.13264); [Google blog](https://research.google/blog/rliable-towards-reliable-evaluation-reporting-in-reinforcement-learning/?m=1)
- **CO-Bench** has 36 CO problem types, 15 LLMs and 9 agent frameworks. It compares against both classical human-designed algorithms and best-known solutions, and reports Avg Score, Valid Solution, "Above Classical" (% of problems where a method beats classical solvers) and Survival Rate — [CO-Bench, AAAI 2026, arXiv 2504.04310](https://arxiv.org/pdf/2504.04310); [project page](https://sunnweiwei.github.io/co-bench)
- **ALE-Bench** has 40 AtCoder Heuristic Contest problems scored with each contest's own scoring, so results compare directly with humans. True optima are unknown, so scores can keep rising — [ALE-Bench, NeurIPS 2025 D&B, arXiv 2506.09050](https://arxiv.org/abs/2506.09050)
- Performance profiles for solver benchmarking: the fraction of instances on which a solver is within a factor τ of the best — [Dolan & Moré, Math. Program. 2002](https://doi.org/10.1007/s101070100263) (prior knowledge, not re-fetched this session)

### Inferences
- A direct CapacityBench analogue: **template-normalised score = (agent − template) / (oracle − template)**, computed per task with oracle = 1 under the current score. Report it beside the raw score, together with a CO-Bench-style **"beats-template rate"** (% of tasks where the agent's score is strictly above the template's) and the **pass rate**.
- Normalisation fixes *interpretation*, not *validity*. If the template already sits near 1 on most tasks, normalised scores on those tasks have a tiny denominator and are noisy or undefined. Per-task normalisation needs a rule for tasks where template ≈ oracle: exclude them and report how many, or aggregate the normalisation at set level, (mean agent − mean template) / (1 − mean template). Set-level is more stable, as in D4RL and Atari, which normalise per environment and then aggregate with a median or IQM.
- **Recommended combination, consistent with the literature:**
  - (1) Keep the generator changes already pre-registered on dev seeds; they are legitimate.
  - (2) Do not keep filtering toward an arbitrary ≤ 0.60. Instead, report the template, and the max over a family of fixed rules fitted on dev, as published baselines, as ABC recommends.
  - (3) Add the template-normalised score and the beats-template rate as primary or co-primary metrics.
  - (4) Use IQM with stratified bootstrap CIs over tasks and epochs.
  - (5) Optionally add matched-pair tasks (section 3) in the next version.
- With min(1, ratio) capping, a template at 0.735 leaves at most 0.265 of raw headroom. Model differences of a few hundredths are a large share of that headroom, which makes the normalised view more informative for H-style model comparisons.

### Gaps
- I did not retrieve CO-Bench's exact formula for normalising against best-known solutions.
- I did not find a benchmark that uses a *hand-written heuristic* (rather than random or a starting solution) as the 0 anchor. RE-Bench's starting solution is the closest analogue.

## 5. 2024–2026 procedurally generated or optimisation agent benchmarks and their trivial baselines

### Takeaway
Recent optimisation agent benchmarks (CO-Bench, ALE-Bench, Distributional MIPLIB) anchor on classical algorithms or best-known solutions, and report relative-to-baseline metrics rather than filtering instances against a heuristic. The 2025 agent-benchmark checklist is the closest thing to an accepted standard for auditing trivial agents.

### Cited Findings
- CO-Bench reports the share of problems where an agent beats classical algorithms ("Above Classical") as a headline metric. All agents use o3-mini as the base model, with 64 iterations and a 10 s timeout per solution — [project page](https://sunnweiwei.github.io/co-bench); [AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/40596)
- ALE-Bench reports that frontier LLMs score highly on some problems but fall short of humans in consistency across problems and in long-horizon problem solving. Scoring follows each contest's original protocol, so comparisons with humans are direct — [arXiv 2506.09050](https://arxiv.org/abs/2506.09050)
- Distributional MIPLIB stratifies by hardness level and keeps standard test sets per distribution, rather than filtering against any one heuristic — [arXiv 2406.06954](https://www.arxiv.org/pdf/2406.06954)
- ABC (NeurIPS 2025 D&B) is a checklist built from the authors' own benchmark-building experience, a survey of best practices and previously reported issues. Its tau-bench do-nothing finding is the clearest 2025 precedent for auditing trivial agents — [arXiv 2507.02825](https://arxiv.org/abs/2507.02825)

### Inferences
- None of these recent benchmarks appears to enforce a numeric ceiling on a heuristic's score. They expose the heuristic as a baseline and measure models relative to it. CapacityBench reporting "template = 0.735, models = X, oracle = 1, normalised = Y" with CIs would match current practice.
- CapacityBench is unusual in having an *exact* oracle, which most CO benchmarks lack. Its natural CO-style metric is therefore "gap to optimum" plus "gap closed relative to the template". That is a stronger position than ALE-Bench or CO-Bench, which can only compare with best-known solutions.

### Gaps
- I did not research NL4Opt, OptiBench, OR-Bench, AIOpsLab, ITBench or other cloud-ops agent benchmarks for trivial-baseline handling, because of the tool-call budget (19 searches used). This is the largest remaining gap for this question.
- I did not check MLE-bench's medal thresholds or a SWE-bench empty-patch baseline.

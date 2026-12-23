# CapacityBench on secondary axes: budgeted experimentation, decisions under hidden test conditions, agent self-assessment, and benchmark rigor

Scope: the novelty of CapacityBench's secondary features: loadtest mode (8 budgeted simulator queries on one dev trace, then graded on 5 unseen traces), the predicted_pass and overclaim metric, search-pattern analysis, single-knob loss attribution, and pre-registration with a frozen, hashed task set. These are compared with published work up to Dec 2026. Every arXiv ID below was checked against the arXiv API or a search result in this session, unless it is marked **[unverified: from memory]**.

## Q1. Do other LLM-agent evals test budgeted experimentation followed by generalization to held-out conditions? How does "weak models gain most from load tests" compare with published findings?

### Takeaway
Budgeted, interactive experimentation is well studied: BoxingGym, DiscoveryWorld, bandit-exploration evals, LLM-for-HPO/BO, and MLE-bench-style agents. I found no LLM-agent benchmark with CapacityBench's exact protocol: a fixed small query budget on one visible noisy instance, then grading on unseen stochastic instances of the same system against an exact, cheapest-passing oracle. The closest analogues are the validation/test split in MLE-bench research agents and the train/held-out split in HPO. The finding that weaker models gain much more from feedback agrees broadly with prior work, but it is confounded by ceiling effects. Opus has little room to improve.

### Cited Findings
**Experimental design and scientific discovery benchmarks**
- BoxingGym (Gandhi et al., Jan 2025, arXiv 2501.01540). 10 environments built as generative probabilistic models. Experimental design is scored by expected information gain (EIG), and model discovery by whether an explanation lets another agent predict. "Current LLMs, such as GPT-4o, struggle with both experimental design and model discovery". Adding an explicit statistical model "does not reliably improve these results." — [arXiv 2501.01540](https://arxiv.org/abs/2501.01540)
- DiscoveryWorld (Jansen et al., Jun 2024, arXiv 2406.06769; NeurIPS 2024 D&B per the authors' listing, venue not verified here). 120 tasks: 8 topics × 3 difficulty levels plus parametric variations. Agents must "form hypotheses, design and run experiments, analyze results, and act on conclusions". Strong baseline agents "struggle on most" tasks. — [arXiv 2406.06769](https://arxiv.org/abs/2406.06769)
- ScienceWorld (Wang et al., 2022, arXiv 2203.07540) is the precursor text environment for science experiments. **[unverified: from memory]**
- BED-LLM (Choudhury, …, Rainforth, Aug 2025). Uses sequential Bayesian experimental design to improve how LLMs adaptively gather information. — [arXiv 2508.21184](https://arxiv.org/abs/2508.21184)
- Three 2026 papers amortize sequential BED into LLMs. Their motivation is that LLMs "struggle to adaptively gather information in experimental design tasks": Hartmann et al., Jul 2026 ([arXiv 2607.03426](https://arxiv.org/abs/2607.03426)); Kriz, Berthon, Astorga, van der Schaar, Oct 2026 ([arXiv 2610.20832](https://arxiv.org/abs/2610.20832)).

**Exploration and information-seeking under a budget**
- "Can large language models explore in-context?" (Krishnamurthy et al., Mar 2024). On multi-armed bandits, GPT-3.5, GPT-4 and Llama2 "do not robustly engage in exploration without substantial interventions". Only GPT-4 with chain-of-thought and an externally summarized history (sufficient statistics) explored satisfactorily. — [arXiv 2403.15371](https://arxiv.org/abs/2403.15371)
- EVOLvE (Nie et al., Oct 2024). A bandit and contextual-bandit suite measured by regret. Algorithm-guided support and distillation let "smaller models" surpass larger ones at exploration. — [arXiv 2410.06238](https://arxiv.org/abs/2410.06238)
- QuestBench (Li, Kim, Wang, Mar 2025). Information acquisition framed as a CSP with one missing variable. Models reach only 40–50% on Logic-Q and Planning-Q. Being able to solve the fully specified problem "is not sufficient". — [arXiv 2503.22674](https://arxiv.org/abs/2503.22674)
- BALROG (Paglieri et al., Nov 2024). Agentic reasoning on games, NetHack included. Models "struggle significantly with more challenging tasks". — [arXiv 2411.13543](https://arxiv.org/abs/2411.13543)
- Multi-agent LLMs for BO acquisition (Almasi et al., Mar 2026). When a single LLM does both strategy selection and candidate generation, it suffers "cognitive overload, leading to unstable search dynamics and premature convergence." — [arXiv 2603.28959](https://arxiv.org/abs/2603.28959)

**Generalization from a search signal to held-out evaluation**
- AIRA / "AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench" (Toledo et al., Meta, Jul 2025). Agents are formalized as search policies (Greedy, MCTS, Evolutionary) over operators. The best pairing raised the MLE-bench lite medal rate from 39.6% to 47.7%. — [arXiv 2507.02554](https://arxiv.org/abs/2507.02554). The abstract does not quantify the validation-to-test generalization gap. My memory that the paper reports overfitting to validation and a validation-vs-test gap is **[unverified]**.
- "AI Agents That Matter" (Kapoor et al., Jul 2024). "Many agent benchmarks have inadequate holdout sets, and sometimes none at all", which produces agents that "take shortcuts and overfit". — [arXiv 2407.01502](https://arxiv.org/abs/2407.01502)
- MLAgentBench (2310.03302), MLE-bench (2410.07095) and RE-Bench (2411.15114) evaluate agents that iterate experiments under time or compute budgets and are graded on held-out test sets or leaderboards. **[unverified: IDs from memory]**

**Do weaker models gain more from interaction or feedback?**
- MINT (Wang et al., Sep 2023; ICLR 2024). Across 20 LLMs, tools gave +1–8% per turn and natural-language feedback gave +2–17%. "Better single-turn performance does not guarantee better multi-turn performance." — [arXiv 2309.10691](https://arxiv.org/abs/2309.10691)
- ConvCodeWorld (Feb 2025). "Weaker LLMs, with sufficient feedback, can outperform single-turn results of state-of-the-art LLMs without feedback". Some weaker models (Qwen1.5-32B-Chat) did *worse* with richer execution feedback. — [arXiv 2502.19852](https://arxiv.org/abs/2502.19852) (from search snippets; full text not read)
- A Sep 2026 user-feedback study, as summarized by search: without feedback, large models resolved about 70% of cases and small models about 26%, and small models "benefit far more substantially" from feedback. — [arXiv 2609.02859](https://arxiv.org/abs/2609.02859) (snippet only; numbers not checked against the full text)
- Zheng et al. (Meta, Oct 2024) found that detailed execution-feedback prompts "do not always translate to improved performance" for Llama 3 8B–405B and GPT-4o. — [arXiv 2410.08105](https://arxiv.org/abs/2410.08105) (snippet only)

### Inferences
- **Novelty of the protocol.** Separating a dev trace for budgeted tests from held-out stochastic traces, and grading cost against an exact oracle, is a real point of difference. BoxingGym scores information gain and prediction, not decisions graded on unseen draws. DiscoveryWorld scores task completion and knowledge. MLE-bench-like setups have validation/test splits but no exact optimum. Still, "budgeted experimentation" alone will not read as novel. The pitch has to be the combination: an exact oracle, a decision under a hard SLO constraint with a dollar objective, and a measurable overfitting gap from dev to held-out.
- **The weak-models-gain-more result.** It agrees with MINT, ConvCodeWorld and 2609.02859, so it will read as *confirmatory* rather than surprising. The obvious reviewer objection is a ceiling effect. If Opus is already near the oracle score in oneshot, a −0.02 change is uninformative. Report gain as a share of the remaining headroom, (loadtest − oneshot) / (1 − oneshot), with CIs. A per-task analysis that conditions on oneshot failure would also make the claim robust.
- **Overfitting to the dev trace.** Comparing the best config on the dev trace with its held-out pass rate is a concrete contribution not seen elsewhere. An "oracle-on-dev" baseline (exhaustive search on the dev trace, graded on held-out) would put a number on the generalization gap that an agent cannot avoid with one trace.

### Gaps
- I could not confirm whether any 2025–2026 paper runs the exact dev-trace-budget, held-out-trace-grading protocol for systems configuration. The adjacent systems-agent work is surfaced in Q2.
- I did not read the full texts of ConvCodeWorld or 2609.02859, so I cannot confirm their numbers beyond the search snippets.

## Q2. Does comparable work compare LLMs with classical sample-efficient optimizers (BO, random search) under the same budget? What did it find?

### Takeaway
Yes, extensively, and the results are mixed and contested. Early and positive results say LLMs match BO at very small budgets (Zhang et al. 2023; LLAMBO 2024; chemistry LLM-GO 2025). A rigorous budget-matched 2026 study found the LLM's "warm start" advantage came from a default seed configuration, not from the model, and that classical search catches up within 5–12 evaluations. Reviewers at a top venue will almost certainly ask CapacityBench for budget-matched classical baselines. Without them, the loadtest results are hard to interpret.

### Cited Findings
- Zhang, Desai, Bae, Lorraine, Ba (Dec 2023). "Within constrained search budgets, LLMs can match or outperform traditional HPO methods like Bayesian optimization." — [arXiv 2312.04528](https://arxiv.org/abs/2312.04528)
- LLAMBO (Liu, Astorga, Seedat, van der Schaar, Feb 2024; ICLR 2024). The LLM is effective at "zero-shot warmstarting" and improves surrogate modeling and candidate sampling "especially in the early stages of search when observations are sparse". — [arXiv 2402.03921](https://arxiv.org/abs/2402.03921)
- **"When Is an LLM Worth It for Hyperparameter Optimization?" (Rodrigues et al., Jun 2026).** Budget-matched, multi-seed, with 40 (task, seed) units, paired tests and bootstrap CIs.
  - Baselines: random search, Optuna-TPE, GP-BO and successive halving.
  - The advisor's strong first point "is not an LLM output at all": it comes from a fixed default seed configuration, which alone reaches 88.7% mean best-CV.
  - The LLM's own proposals add +0.40 pp in CV and nothing on held-out test (−0.01 pp, p = 0.92).
  - When seeded random search gets the same default, it ties the LLM advisor by 5 evaluations and leads by 12.
  - Without the seed, classical search ties the advisor by 12 evaluations and beats it by 40.
  - The authors' conclusion is deflationary. — [arXiv 2606.21641](https://arxiv.org/abs/2606.21641)
- MacKnight et al. (Aug 2025), on fully enumerated categorical chemistry datasets of 768–5,684 experiments. Frontier LLMs "consistently match or exceed BO performance" on 5 single-objective datasets, with larger advantages when good conditions are scarce (<5% of the space). BO stays better on multi-objective trade-offs. LLMs keep higher exploration entropy. — [arXiv 2509.00103](https://arxiv.org/abs/2509.00103)
- SemanticOpt (Meindl et al., Oct 2025). "Even state-of-the-art LLMs struggle to reliably solve black-box optimization problems". It fine-tunes on BO trajectories to beat classical and LLM baselines. — [arXiv 2510.25404](https://arxiv.org/abs/2510.25404)
- LILO (Kobalczyk, …, Bakshy, Meta, Oct 2025). Keeps BO's GP and acquisition and puts the LLM "in a supporting role rather than as the optimizer itself". It outperforms "LLM-only optimizers". — [arXiv 2510.17671](https://arxiv.org/abs/2510.17671)
- Evidence-gated LLM priors for MOBO (Jun 2026). "Raw LLM confidence is not reliably beneficial". On ESOL, confidence correlated *positively* with error. — [arXiv 2606.01730](https://arxiv.org/abs/2606.01730)
- BoLT (Chew et al., May 2026). A BBO benchmark for LLM training and inference configurations (hyperparameters, data mixtures, prompts), with surrogates fitted to thousands of real runs. "Selected BO methods consistently outperform others." — [arXiv 2605.17000](https://arxiv.org/abs/2605.17000)
- Systems knob tuning:
  - GPTuner (PVLDB 2024) has an LLM read manuals to shape a coarse-to-fine BO. The authors report finding better configs in "16x less time" than SOTA. — [arXiv 2311.03157](https://arxiv.org/abs/2311.03157)
  - LLMTune uses an LLM to generate a starting configuration. — [arXiv 2404.11581](https://arxiv.org/abs/2404.11581)
  - λ-Tune (Nov 2024) is another LLM database tuner. — [arXiv 2411.03500](https://arxiv.org/abs/2411.03500)
- LLM-agent optimization against a simulator:
  - Battery-Sim-Agent (May 2026) "significantly outperforms strong BBO baselines like Bayesian optimization". — [arXiv 2605.29560](https://arxiv.org/abs/2605.29560)
  - LLM-Falsifier (Sep 2026) beats BO and surrogate falsifiers on 14 of 21 ARCH-COMP specifications, measured by simulations needed. — [arXiv 2609.20752](https://arxiv.org/abs/2609.20752)
- Directly adjacent systems work:
  - A2Optimizer (Nov 2026) pairs coding agents with a serving-performance simulator (A2Sim), so most LLM-serving config candidates are tested on CPUs and GPUs are used only to validate. — [arXiv 2611.36831](https://arxiv.org/abs/2611.36831)
  - BatchBench (May 2026) is a position paper that proposes a benchmark for rule-based, learned and LLM-agent autoscalers. Its axes are cost, SLA attainment, responsiveness, thrash and interpretability, and it counts LLM inference cost. It has no empirical results yet. — [arXiv 2605.12272](https://arxiv.org/abs/2605.12272)
- CherryPick (NSDI 2017) used BO to choose cloud VM configurations with few test runs. It is the classical baseline in this domain. **[unverified: from memory, no arXiv ID]**

### Inferences
- **Missing baselines are the biggest threat to the loadtest claims.** The literature is split on LLM vs BO, and the most careful recent study (2606.21641) found the LLM advantage was an artifact. CapacityBench needs these baselines, each with the same 8 `load_test` calls on the dev trace, choosing its best dev-passing config and then graded on held-out traces:
  - (a) random search ×8;
  - (b) TPE or GP-BO ×8 over the same grid;
  - (c) a heuristic seeded with the best non-LLM baseline config plus 7 one-knob local moves;
  - (d) exhaustive search on the dev trace (the overfitting ceiling).
- **What those baselines would make possible.** Strong models beating budget-matched BO would be a publishable positive. Weak models gaining mostly because 8 tests let them "debug" infeasible configs, while BO does better still, would be a useful negative ("load tests help weak LLMs only up to what random search already gets").
- **Positioning against A2Optimizer and BatchBench.** These show that LLM agents for serving and autoscaling configuration are an active late-2026 area. CapacityBench should present itself as the *evaluation* counterpart with exact oracles, which neither of them provides.

### Gaps
- I found no published study that compares LLM agents with BO or random search on *serverless inference capacity* configs specifically.
- I did not verify λ-Tune's numbers or GPTuner's head-to-head with pure BO.

## Q3. Which rigor criteria (ABC, BetterBench, etc.) would a reviewer check, and which would a 24-task, simulator-graded benchmark likely fail?

### Takeaway
CapacityBench is strong on the items reviewers increasingly check:
- an automatic oracle solver;
- deterministic, hashed environments;
- isolation of the ground truth from the agent;
- open harness, trivial baselines and disclosed limitations.

It is weak on:
- statistical power: 24 tasks, and the post-hoc sensitivity analysis showed H5 is not robust;
- construct and external validity: the simulator is synthetic, and real Modal calibration is limited;
- baselines: no budget-matched classical optimizer, no human or expert baseline;
- calibration metrics: predicted_pass is binary only.

### Cited Findings
- **ABC: "Establishing Best Practices for Building Rigorous Agentic Benchmarks"** (Zhu, …, Kapoor, …, Liang, Kang; Jul 2025). Issues in task setup or reward design "can lead to under- or overestimation of agents' performance by up to 100% in relative terms" (for example, SWE-bench Verified has too few tests and TAU-bench counts empty responses as successes). — [arXiv 2507.02825](https://arxiv.org/abs/2507.02825). Checklist items, paraphrased from the HTML version ([arxiv.org/html/2507.02825](https://arxiv.org/html/2507.02825)):
  - O.b.3 / O.h.2: prevent success by guessing.
  - O.f.2: eliminate non-determinism.
  - O.g.3: the state space must be complex enough that trivial changes don't succeed.
  - T.5: isolate agents from ground truth.
  - T.6: make the environment reproducible and frozen at release.
  - T.7 / T.8: verify ground truth and task setup.
  - **T.9: provide an automatic oracle solver.** The paper says this "can help demonstrate the correctness of the task configuration".
  - T.10: inspect outliers in pilot runs.
  - R.1 / R.2: open data and harness.
  - R.3 / R.4: contamination prevention and plans to update tasks.
  - R.5: construct validity.
  - R.6: say whether the model or the scaffold is evaluated.
  - R.7–R.9: mitigation and qualitative or quantitative evidence on limitations.
  - **R.10: statistical significance.**
  - R.11: guidelines for interpreting results.
  - **R.12: non-AI or human baselines.**
  - R.13: trivial-agent baselines.
  - ABC has no dedicated item on simulators or on the minimum number of tasks.
- **BetterBench** (Reuel et al., Nov 2024; NeurIPS 2024 D&B per the authors, venue not verified here). 46 best practices across the benchmark lifecycle, applied to 24 benchmarks. "Most benchmarks do not report statistical significance of their results nor allow for their results to be easily replicated." — [arXiv 2411.12990](https://arxiv.org/abs/2411.12990)
- **"Measuring what Matters: Construct Validity in LLM Benchmarks"** (Bean et al., Nov 2025). 29 expert reviewers examined 445 LLM benchmarks from leading NLP and ML venues and found patterns in phenomena, tasks and scoring that "undermine the validity of the resulting claims". It gives 8 recommendations. — [arXiv 2511.04703](https://arxiv.org/abs/2511.04703)
- **Evan Miller, "Adding Error Bars to Evals"** (Nov 2024). Treats eval questions as drawn from a super-population and gives formulas for analysis, paired model differences and power planning. — [arXiv 2411.00640](https://arxiv.org/abs/2411.00640)
- **"AI Agents That Matter"** (Kapoor et al., Jul 2024). Accuracy-only focus, the need to optimize cost jointly, inadequate holdouts and poor reproducibility. — [arXiv 2407.01502](https://arxiv.org/abs/2407.01502)
- **HAL** (Kapoor et al., Oct 2025). 21,730 rollouts across 9 models and 9 benchmarks for about $40k. Found higher reasoning effort *reduced* accuracy in most runs. Log inspection found agents searching HuggingFace for the benchmark and misusing credit cards. — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977)
- **Cost-aware evaluation:**
  - Cost-of-Pass (Erol et al., Apr 2025) defines "the expected monetary cost of generating a correct solution" and a frontier cost-of-pass. — [arXiv 2504.13359](https://arxiv.org/abs/2504.13359)
  - BatchBench proposes counting LLM inference cost as a first-class axis for agentic autoscalers. — [arXiv 2605.12272](https://arxiv.org/abs/2605.12272)
- **Economic and decision benchmarks where agents trade off cost:**
  - Vending-Bench (Backlund & Petersson, Feb 2025): a long-horizon business simulation with high variance across runs and "meltdown" loops. — [arXiv 2502.15840](https://arxiv.org/abs/2502.15840)
  - MarketBench (Fradkin & Krishnan, Apr 2026): agents must self-report success probability and cost to take part in auctions. — [arXiv 2604.23897](https://arxiv.org/abs/2604.23897)
  - JockeyBench (Oct 2026): sequential forecasting where accurate forecasts "may still fail to deliver economic value after costs". — [arXiv 2610.19589](https://arxiv.org/abs/2610.19589)
  - WC2026-Agents (Jul 2026): agents bet virtual money, and none beats the market's Brier score. — [arXiv 2607.17765](https://arxiv.org/abs/2607.17765)

### Inferences
**Likely passes, as strengths to foreground:**
- T.9: the exact oracle, with a validated lower bound and a pruned-equals-exhaustive test. This is rarer than it should be, and ABC names it explicitly.
- O.f.2 / T.6: determinism and trace SHA-256 hashes.
- T.5: no seeds or traces shown to the agent.
- R.1 / R.2: the repository is public.
- R.13: the naive, over-provision, heuristic and random baselines.
- O.b.3: you cannot score by guessing, because an off-grid answer scores 0 and cost is normalized by the oracle.
- R.3: contamination is a low risk because tasks are procedurally generated with fresh seeds.
- R.7–R.9: the A9 disclosures and the post-hoc latency sensitivity analysis.

**Likely fails or concerns:**
- **R.10, statistical power.** 24 tasks × 3 epochs is small. Following Miller, report clustered standard errors by task and paired model differences. A single headline H5 comparison that loses significance under a +45/90 ms latency shift (as the thesis A9 says) will be read as fragile. Expanding to roughly 100–200 generated tasks is cheap, since generation is procedural, and would answer this.
- **R.5, construct and external validity.** The grader is a synthetic simulator with a synthetic latency scale, and the thesis itself narrows the realism claim. Reviewers will ask whether the simulator's rankings agree with real Modal deployments. A small real-deployment validation, for example 10–20 configs where the simulator's pass/fail and cost order are compared against live Modal runs, would be the single most valuable addition for a top venue.
- **R.12, baselines.** There is no human or expert SRE baseline and no budget-matched BO or random-search baseline (see Q2).
- **R.6, model vs scaffold.** One prompt and scaffold per mode. Reviewers may want at least one variant, such as a scaffold with a tool for local grid search.
- **O.g.3.** Check whether "copy the heuristic baseline" is already competitive. If the heuristic scores close to the frontier LLMs, the benchmark's headroom is doubtful.
- **Task diversity.** 3 scenarios × 2 profiles × 4 tightness levels is a narrow construct, compared with DiscoveryWorld's 120 tasks across 8 topics or BoxingGym's 10 domain environments.

### Gaps
- I did not read all 46 BetterBench criteria, so they are not mapped item by item.
- I found no published minimum task count for a D&B-track acceptance. That threshold is reviewer judgment.

## Q4. Is pre-registering hypotheses unusual or valued in an ML benchmark paper? And how novel is the overclaim / self-assessment metric?

### Takeaway
Pre-registration is still uncommon in ML benchmark papers, and some reviewers value it. NeurIPS ran pre-registration workshops in 2020 and 2021, and a few 2026 arXiv benchmarks advertise it. It is a real but modest credibility plus, and it is not a contribution in itself. Agent overconfidence and false self-reported success are now a well-populated topic, so "overclaim" is not novel as a concept. It would need probabilistic calibration metrics (Brier, AUROC, ECE) to be competitive.

### Cited Findings
**Pre-registration**
- NeurIPS 2020 workshop "The pre-registration experiment: an alternative publication model for machine learning research", followed by a 2021 edition that ran a full pre-registration review cycle. Papers are reviewed on protocol before results. — [NeurIPS 2020](https://neurips.cc/virtual/2020/workshop/16158); [NeurIPS 2021](https://neurips.cc/virtual/2021/workshop/21885)
- "Pre-registration for Predictive Modeling" (Nov 2023) proposes a lightweight pre-registration template for ML to "reduce biased estimates and unintended reuse of test data". — [arXiv 2311.18807](https://arxiv.org/abs/2311.18807)
- IatroBench (Apr 2026), "A Pre-Registered Benchmark of Clinical Omission in Language Models". Its pre-registration was deposited on OSF before data collection, with a table of registered vs actual tests that records deviations. — [arXiv 2604.07709](https://arxiv.org/abs/2604.07709) (search snippet)
- Other 2026 pre-registered studies: a pre-registered study of LLM-generated hypotheses on NAS-Bench-201 and HPOBench ([arXiv 2611.00643](https://arxiv.org/abs/2611.00643)), and a "Registered Audit of Evaluation Contracts" ([arXiv 2611.04099](https://arxiv.org/abs/2611.04099)). Both are titles and snippets only, not verified in depth.

**Agent self-assessment and overconfidence**
- Barkan, Black, Sourbut, "Do Large Language Models Know What They Are Capable Of?" (Dec 2025).
  - "All LLMs we tested are overconfident", though most discriminate better than chance.
  - On multi-step agentic tasks, several frontier LLMs become *more* overconfident as they progress.
  - Decisions are "approximately rational given their estimated probabilities", but optimistic estimates produce poor decisions.
  - Claude models show a trend of better discrimination with scale. — [arXiv 2512.24661](https://arxiv.org/abs/2512.24661)
- MarketBench (Fradkin & Krishnan, Apr 2026). On 93 SWE-bench Lite tasks, 6 LLMs are "miscalibrated on both success probability and token usage". Adding prior-capability information "only modestly" narrows the gap. — [arXiv 2604.23897](https://arxiv.org/abs/2604.23897)
- "From Confident Closing to Silent Failure: Characterizing False Success in LLM Agents" (Jun 2026). False success makes up 45–48% of failures in single-control tau2-bench domains and 75.8% among AppWorld trajectories with explicit status claims. LLM judges stay at or below AUROC 0.65. — [arXiv 2606.09863](https://arxiv.org/abs/2606.09863)
- EmbodiedMonitor (Nov 2026). Progress overestimation, overconfidence and false progress reports "remain widespread" in 8 multimodal models. — [arXiv 2611.37053](https://arxiv.org/abs/2611.37053)
- WC2026-Agents (Jul 2026). Self-reported error rates on wrong picks range from 36% to 86% across 4 frontier models. — [arXiv 2607.17765](https://arxiv.org/abs/2607.17765)
- HAL (Oct 2025) used LLM-aided log inspection to surface unreported agent behaviors. That is a precedent for CapacityBench's search-pattern analysis. — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977)

### Inferences
- **Pre-registration.** It is uncommon enough to differentiate the paper and fits ABC/BetterBench reproducibility norms. But a pre-registration plus a post-hoc analysis showing the main hypothesis (H5) is not robust cuts both ways. It is honest, which reviewers like, but it also shows a fragile headline. A full paper should pre-register the *expanded* study, ideally on OSF with a timestamp and a deviations table like IatroBench's, rather than rely on the hackathon freeze.
- **Overclaim results.** CapacityBench's numbers (Opus 6%, Haiku 35% oneshot, open-weight 58–94%) agree with Barkan et al.'s "all overconfident, Claude better" and with MarketBench. They confirm rather than surprise. To matter:
  - ask for a probability, not a binary predicted_pass, and report Brier, AUROC and ECE;
  - test whether load tests improve calibration, since in-context experience reduced overconfidence for some models in Barkan et al.;
  - link calibration to a decision, for example an abstain or "request more budget" option with a cost, which is the decision-relevance framing MarketBench and Barkan use.
- **Single-knob counterfactual loss attribution.** I found no direct precedent for this in agent benchmarks. It is a nice diagnostic, but it is not a headline contribution.
- **Overall on these secondary axes.** Each element (budgeted experimentation, overconfidence, cost-aware scoring, pre-registration, an oracle solver) has close precedent. The plausible contribution is a *rigorous, exact-oracle, cost-graded configuration benchmark that measures dev-to-held-out generalization*. That is a credible workshop paper today, for example at a NeurIPS or ICLR workshop on agents, evaluation or ML for systems. A main-track or D&B paper would need:
  - (i) budget-matched BO and random-search baselines;
  - (ii) at least 100 tasks with clustered CIs;
  - (iii) validation of the simulator against real deployments;
  - (iv) probabilistic calibration metrics.

### Gaps
- I found no data on how reviewers at NeurIPS D&B or ICLR actually score pre-registration. Its value here is inferred from workshop existence and checklist norms, not from review data.
- I did not verify the accepted venues for BetterBench, DiscoveryWorld or MINT beyond the authors' listings and my memory.
- I did not verify the arXiv IDs of MLAgentBench, MLE-bench, RE-Bench, ScienceWorld, AgentHPO (2402.01881) or OPRO (2309.03409) in this session.

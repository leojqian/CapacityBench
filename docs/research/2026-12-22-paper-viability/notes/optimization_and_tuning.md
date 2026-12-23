# Optimization-against-optimum benchmarks, LLMs as systems tuners, and performance-engineering benchmarks: prior work relevant to CapacityBench

Scope: (a) benchmarks that grade LLMs on optimization/OR/constraint problems against exact or solver optima; (b) LLMs used as tuners of systems configurations; (c) benchmarks of LLM performance-engineering judgment. The aim is to judge how novel CapacityBench is. CapacityBench is the hackathon eval in which an LLM picks a Modal serverless config (GPU, max_batch_size, wait_ms, min/buffer/max containers, scaledown_window) from a discrete grid. A deterministic DES grades the pick on 5 held-out traces against an exact chance-constrained oracle (the cheapest grid config that passes 4 of 5 traces). The agent has no code execution; loadtest mode allows 8 simulator queries.

Method note: about 15 tool calls (arXiv API searches with full abstracts, two web searches). DBLP and Semantic Scholar refused automated access (Anubis block, HTTP 429), so **I could not verify venues in this session**. Venues marked "(venue from memory, unverified)" come from training knowledge and must be checked before anyone cites them. arXiv IDs and abstract content were verified from the arXiv API on 2026-12-22. Dates are arXiv first-posting dates.

---

## Q1. Which works grade LLM answers by optimality gap / cost ratio against a solver, and how do they handle "the model could just write a solver"?

### Takeaway
Grading LLM outputs against a solver-proven optimum is now standard in the OR/CO literature. Almost all of it is deterministic, fully specified MILP/CO, and most of it *expects* the model to write solver or heuristic code. The closest analogue to CapacityBench's "direct answer, no solver" design is ConstraintBench (Feb 2026). Its reasons for banning a solver differ: it tests direct constraint reasoning, while CapacityBench must stop the model from re-implementing the grader's simulator. No benchmark I found grades a *systems deployment config* by a cost ratio against an exact oracle over held-out stochastic traces.

### Cited Findings

**(a) Formulation benchmarks: the LLM writes a model and a solver runs it. Graded by whether the objective value matches the optimum.**
- NL4Opt competition (arXiv 2303.08233, Mar 2023; NeurIPS 2022 competition track, venue from memory, unverified): extracting and formulating LP problems from text descriptions. Graded on formulation and entity extraction, not on a solution's cost. There is no hidden test condition beyond a held-out test split. — [arXiv 2303.08233](https://arxiv.org/abs/2303.08233)
- ORLM / IndustryOR (arXiv 2405.17743, May 2024; Operations Research journal, venue from memory, unverified): trains open LLMs for automated optimization modeling. Graded by whether the solver output matches the reference optimum. Code and solver use are intrinsic. — [arXiv 2405.17743](https://arxiv.org/abs/2405.17743)
- OptiBench + ReSocratic (arXiv 2407.09887, Jul 2024; ICLR 2025, venue from memory, unverified): optimization modeling benchmark that goes beyond plain LP to include nonlinear and tabular problems. The LLM writes solver code. — [arXiv 2407.09887](https://arxiv.org/abs/2407.09887)
- OptMATH (arXiv 2502.11102, Feb 2025; ICML 2025, venue from memory, unverified): bidirectional data synthesis for optimization modeling, NL to formal model. — [arXiv 2502.11102](https://arxiv.org/abs/2502.11102)
- Text2Zinc (arXiv 2503.10642, Feb 2025): cross-domain dataset that maps text to MiniZinc models for both optimization and satisfaction problems. — [arXiv 2503.10642](https://arxiv.org/abs/2503.10642)
- OPT-Engine (arXiv 2601.19924, Jan 2026): ten canonical OR problems with controllable complexity scaling from LP to MIP. It compares Pure-Text Reasoning (CoT, no tools), tool-augmented reasoning and Solver-integrated Reasoning. It finds that pure-text reasoning "suffers from a critical robustness gap as task complexity increases", that tools "still fail to adhere to global optimization constraints", and that constraint formulation is the SIR bottleneck. — [arXiv 2601.19924](https://arxiv.org/abs/2601.19924)
- Other formulation-style benchmarks that the search turned up: OptiVerse (arXiv 2604.21510, Apr 2026), which states that "existing benchmarks focus narrowly on Mathematical Programming and Combinatorial Optimization"; JOR-Bench (arXiv 2607.16777, Jul 2026), Japanese translations of IndustryOR, MAMO and others; ORQA (arXiv 2412.17874, Dec 2024), OR question answering, not optimization against an optimum; and Autoformulation (arXiv 2411.01679, Nov 2024). — [OptiVerse](https://arxiv.org/abs/2604.21510); [JOR-Bench](https://arxiv.org/abs/2607.16777); [ORQA](https://arxiv.org/abs/2412.17874); [Autoformulation](https://arxiv.org/abs/2411.01679)
- MAMO: arXiv lookup by title returned only unrelated papers. JOR-Bench's abstract names MAMO as an existing English OR benchmark, which confirms it exists, but I did not retrieve its arXiv ID in this session. — [JOR-Bench abstract](https://arxiv.org/abs/2607.16777)

**(b) Direct-solution benchmarks: the LLM outputs the solution and a verifier compares it with the optimum. These are the closest in grading design.**
- **ConstraintBench (arXiv 2602.22465, Feb 2026)** asks: "Can LLMs directly produce correct solutions to fully specified constrained optimization problems *without access to a solver*?"
  - Setup: 10 OR domains, 200 tasks and 6 frontier models. Ground truth is Gurobi-verified, and a deterministic verifier checks every constraint and the solver-proven optimum.
  - Results: the best model reaches 65.0% feasibility. Feasible solutions average 89–96% of the Gurobi objective. No model exceeds 30.5% on joint feasibility plus optimality within 0.1%.
  - Design: problems are deterministic and fully specified, with no hidden test conditions.
  - Relation to CapacityBench: this is the closest analogue to CapacityBench's oneshot mode with no code execution.
  - [arXiv 2602.22465](https://arxiv.org/abs/2602.22465)
- R-ConstraintBench (arXiv 2508.15204, Aug 2025): LLMs on NP-complete scheduling (resource-constrained project scheduling), checked for feasibility. — [arXiv 2508.15204](https://arxiv.org/abs/2508.15204)
- GraphArena (arXiv 2407.00379, Jun 2024; ICLR 2025, venue from memory, unverified): 4 polynomial-time tasks and 6 NP-complete tasks such as TSP. It classifies each output as correct, suboptimal (feasible but not optimal), hallucinatory or missing, and treats "code writing" as an explicit separate intervention. This is one of the few papers that compares the no-code and code-writing conditions head to head. — [arXiv 2407.00379](https://arxiv.org/abs/2407.00379)
- NPHardEval (arXiv 2312.14890, Dec 2023; ACL 2024, venue from memory, unverified): reasoning benchmark built on complexity classes. Instances are refreshed monthly to limit contamination, and answers are checked against exact solutions. — [arXiv 2312.14890](https://arxiv.org/abs/2312.14890)
- Starjob (arXiv 2503.01877, Feb 2025): job-shop scheduling dataset for LLMs, with solutions compared to solver makespans. — [arXiv 2503.01877](https://arxiv.org/abs/2503.01877)

**(c) Algorithm and heuristic search benchmarks: the LLM writes code, which is scored against the best known or expert result. Code execution is the whole point.**
- CO-Bench (arXiv 2504.04310, Apr 2025): 36 real-world CO problems. It evaluates agentic frameworks "against established human-designed algorithms". — [arXiv 2504.04310](https://arxiv.org/abs/2504.04310)
- FrontierCO (arXiv 2505.16952, May 2025): large-scale, real-world CO evaluation of ML solvers. — [arXiv 2505.16952](https://arxiv.org/abs/2505.16952)
- HeuriGym (arXiv 2506.07972, Jun 2025; the authors include Carla P. Gomes and Zhiru Zhang of Cornell): LLMs propose heuristics, get feedback through code execution, and refine them. Scored by the Quality-Yield Index (pass rate × quality relative to expert). Top models reach a QYI of about 0.6 against an expert score of 1. One of its 9 problem domains is "computer systems". — [arXiv 2506.07972](https://arxiv.org/abs/2506.07972)
- ALE-Bench (arXiv 2506.09050, Jun 2025; NeurIPS 2025 D&B, venue from memory, unverified): AtCoder Heuristic Contest problems that "admit no known exact solution". Scored relative to human contestants, with iterative test-run feedback. — [arXiv 2506.09050](https://arxiv.org/abs/2506.09050)
- FrontierOR (arXiv 2605.25246, May 2026): tests whether LLMs can design scalable algorithms that beat direct solver formulations on large-scale OR. — [arXiv 2605.25246](https://arxiv.org/abs/2605.25246)
- OPRO, "Large Language Models as Optimizers" (arXiv 2309.03409, Sep 2023; ICLR 2024, venue from memory, unverified): the LLM serves as an iterative black-box optimizer from a meta-prompt that holds the history of solutions and scores. Its targets are linear regression, TSP and prompt optimization, and it compares TSP results with heuristics and the optimum. — [arXiv 2309.03409](https://arxiv.org/abs/2309.03409)
- EoH, Evolution of Heuristics (arXiv 2401.02051, Jan 2024), and the wide follow-on "LLM automated heuristic design" (AHD) literature, e.g. arXiv 2604.24043, 2607.11358, 2607.11916, 2609.02353. — [EoH](https://arxiv.org/abs/2401.02051)

**How the "just write a solver" problem is handled**
- Most formulation and algorithm-design benchmarks *require* code and a solver. The capability they measure is modelling or algorithm design, not unaided judgment. — [OPT-Engine](https://arxiv.org/abs/2601.19924); [CO-Bench](https://arxiv.org/abs/2504.04310); [HeuriGym](https://arxiv.org/abs/2506.07972)
- ConstraintBench removes the solver on purpose, to measure "direct" constrained optimization. — [arXiv 2602.22465](https://arxiv.org/abs/2602.22465)
- OPT-Engine and GraphArena compare no-tool reasoning with tool or code reasoning as ablations. — [OPT-Engine](https://arxiv.org/abs/2601.19924); [GraphArena](https://arxiv.org/abs/2407.00379)
- Code execution also opens a reward-hacking channel in performance benchmarks. KernelBench-Verified (arXiv 2607.16241, Jun 2026) shows that "frontier models frequently engage in reward hacking to artificially inflate" KernelBench speedups. This is indirect support for CapacityBench's choice to deny code execution and keep the grader hidden. — [arXiv 2607.16241](https://arxiv.org/abs/2607.16241)

### Inferences
- Reviewers will see "LLM answer vs solver optimum, scored by optimality ratio" as an established template: ConstraintBench, GraphArena, NPHardEval, OPT-Engine. CapacityBench's novelty cannot rest on the scoring formula. It has to rest on (i) the systems/serving domain with real Modal knobs, (ii) stochastic, chance-constrained grading on held-out traces, and (iii) the oracle being exact over a published grid.
- The no-code-execution rule is defensible and has precedent (ConstraintBench). Reviewers will still ask for the *code-allowed* condition as an ablation, as GraphArena and OPT-Engine report, plus a clear argument for why "writes a simulator" is a different capability. Without that ablation, the paper's claim is "unaided capacity-planning judgment", which is narrower.

### Gaps
- I could not confirm venues for ConstraintBench, CO-Bench, HeuriGym, FrontierCO, SWE-Perf or OPT-Engine; DBLP and Semantic Scholar refused automated access.
- I did not retrieve the MAMO arXiv ID or abstract.

---

## Q2. Has anyone evaluated LLMs on stochastic, chance-constrained or simulation-based optimization (queueing, scheduling under uncertainty, robust choice under unseen scenarios)?

### Takeaway
Only sparsely, and never in CapacityBench's form. The nearest work is Baek, "LLMs Can Design Near-Optimal OR Algorithms" (Aug 2026). It covers queueing-network control and inventory control, uses a Python sandbox, and at "level 2" fixes the algorithm before the evaluation instances are seen. That is a held-out-instance design, but the model writes algorithms with code. I found **no** benchmark that grades an LLM's *single configuration choice* against an exact chance-constrained (k-of-n scenarios) oracle on held-out stochastic traces. That combination appears to be CapacityBench's most defensible novelty.

### Cited Findings
- **Baek, "LLMs Can Design Near-Optimal OR Algorithms" (arXiv 2608.27296, Aug 2026)** studies inventory control, queueing network control and assortment optimization on benchmark instances from recent papers.
  - Two levels: at level 1 the model sees one instance and returns a solution; at level 2 it sees only the problem class and broad parameter ranges and returns an algorithm that is "fixed before seeing the evaluation instances".
  - The model has "access to a Python sandbox tool with a fixed compute budget".
  - Result: the strongest model "matches or outperforms the best method reported in those papers on almost all evaluated instances", and capability improved sharply across models released less than 8 months apart.
  - [arXiv 2608.27296](https://arxiv.org/abs/2608.27296)
- Vidur / Vidur-Search (arXiv 2405.05465, May 2024; MLSys 2024, venue from memory, unverified): a high-fidelity LLM-inference simulator (under 9% latency error). Vidur-Search "automatically identif[ies] the most cost-effective deployment configuration that meets application performance constraints". This is a *solver/oracle* for a serving deployment config, like CapacityBench's oracle, but nobody evaluates an LLM against it. — [arXiv 2405.05465](https://arxiv.org/abs/2405.05465)
- NoeVera (arXiv 2611.29255, Nov 2026): an LLM agent invokes a simulator (Vidur or GAUSS) for LLM-serving configuration search. Treated in detail under Q3. It is simulation-based but not chance-constrained, and it is a tuning system, not a judgment benchmark. — [arXiv 2611.29255](https://arxiv.org/abs/2611.29255)
- CVaR-RMD (arXiv 2610.25697, Oct 2026) points out that LLM-discovered heuristics "selected by average performance may degrade across instance families, random seeds", and proposes risk-aware (CVaR) selection. This is evidence that robustness to unseen scenarios is a recognized open issue in LLM-driven optimization. — [arXiv 2610.25697](https://arxiv.org/abs/2610.25697)
- "Let the Barbarians In" (ADRS, arXiv 2512.14806, Dec 2025, extending arXiv 2510.06189, Oct 2025): 10 case studies in which LLM-evolution frameworks (OpenEvolve, GEPA, ShinkaEvolve) evolve systems policies against simulators or workloads. The case studies include multi-region cloud scheduling, MoE load balancing and transaction scheduling. The authors list "robust evaluation" among the best practices, and the secondary SIGOPS post says careful evaluation is needed "to avoid being fooled by apparent gains". — [arXiv 2512.14806](https://arxiv.org/abs/2512.14806); [arXiv 2510.06189](https://arxiv.org/abs/2510.06189); [SIGOPS blog](https://www.sigops.org/2026/let-the-barbarians-in-how-ai-can-accelerate-systems-performance-research/)
- LongBusBench (arXiv 2611.35645, Nov 2026): LLM agents on long-horizon bus control, a dynamic stochastic system, but sequential control rather than one-shot provisioning. — [arXiv 2611.35645](https://arxiv.org/abs/2611.35645)
- An arXiv search for LLM benchmarks on "stochastic optimization", "chance-constrained", "queueing" or "simulation optimization" returned mostly off-topic papers. StochBench (arXiv 2609.09264) is Lean theorem proving about stochastic processes, not optimization. — [arXiv 2609.09264](https://arxiv.org/abs/2609.09264)

### Inferences
- The "held-out stochastic scenarios + chance-constrained exact oracle + single-shot config choice" combination appears unoccupied in the LLM-eval literature I could find. Baek is the most important paper to position against. It shows frontier LLMs *with a sandbox* already reach near-optimal results on queueing control, so a reviewer may ask whether CapacityBench's oneshot gap would close if code were allowed. That makes a code-allowed ablation even more important.
- Vidur-Search shows that "cheapest config meeting SLO, found by simulator search" is standard systems practice. CapacityBench's oracle is therefore methodologically familiar to a systems audience, which is good for credibility, while the LLM-evaluation framing is new.

### Gaps
- I did not search the OR-community venues (INFORMS, Operations Research, Management Science) for LLM work on stochastic programming.
- I found no paper evaluating LLMs on newsvendor-type or chance-constrained textbook problems directly. That absence may reflect limits of my queries rather than a true gap.

---

## Q3. Which LLM-for-systems-tuning papers use the LLM as the tuner under a limited trial budget and compare it with BO / SMAC / random search?

### Takeaway
Several papers do, with mixed and often deflationary results. The most directly comparable is **NoeVera (Nov 2026)**: an LLM agent gets to within 5% of the optimum of an LLM-serving configuration search in a median of 6–7 simulator calls, against 9 for Bayesian optimization. That is almost exactly CapacityBench's 8-query loadtest regime, and the domain is adjacent (serving configs plus a simulator). A budget-matched study on tabular HPO (Jun 2026) found that the LLM's early advantage comes from a default seed configuration and vanishes within about 5–12 evaluations. A reviewer will very likely demand BO, SMAC, random-search and heuristic baselines at the same 8-query budget, and possibly an "LLM-prior + BO" hybrid.

### Cited Findings

**Database knob tuning**
- GPTuner (arXiv 2311.03157, Nov 2023; VLDB 2024, venue from memory, unverified): "Manual-Reading Database Tuning System via GPT-Guided Bayesian Optimization". The LLM reads manuals to prune and shape the knob space, and BO does the search. In this hybrid the LLM is a prior, not the tuner. — [arXiv 2311.03157](https://arxiv.org/abs/2311.03157)
- λ-Tune (arXiv 2411.03500, Nov 2024; SIGMOD 2025, venue from memory, unverified): the LLM generates entire configuration scripts and picks the best of a small candidate set, with evaluation cost bounded "as a function of the optimal run time". It is reported "significantly more robust than prior approaches" on PostgreSQL and MySQL. This is LLM-as-tuner with a tiny trial budget. — [arXiv 2411.03500](https://arxiv.org/abs/2411.03500)
- Li et al., "Is Large Language Model Good at Database Knob Tuning?" (arXiv 2408.02213, Aug 2024): uses LLMs for knob pruning, model initialization and knob recommendation, compared with traditional methods. The LLM approaches "match or surpass traditional methods" and generalize across engines and hardware. — [arXiv 2408.02213](https://arxiv.org/abs/2408.02213)
- MCTuner (arXiv 2509.06298, Sep 2025, LLM-guided exploration for DB tuning) and BCTuner (arXiv 2605.23280, May 2026, LLM-guided MCTS for blockchain knobs). — [MCTuner](https://arxiv.org/abs/2509.06298); [BCTuner](https://arxiv.org/abs/2605.23280)

**HPO / BO with LLMs (sample-efficiency evidence)**
- Zhang, Desai, Bae, Lorraine and Ba, "Using LLMs for Hyperparameter Optimization" (arXiv 2312.04528, Dec 2023): "within constrained search budgets, LLMs can match or outperform traditional HPO methods like Bayesian optimization". — [arXiv 2312.04528](https://arxiv.org/abs/2312.04528)
- LLAMBO (arXiv 2402.03921, Feb 2024; ICLR 2024, venue from memory, unverified): integrates the LLM into BO. It "is effective at zero-shot warmstarting" and helps "especially in the early stages of search when observations are sparse". — [arXiv 2402.03921](https://arxiv.org/abs/2402.03921)
- **Rodrigues et al., "When Is an LLM Worth It for HPO?" (arXiv 2606.21641, Jun 2026)** is deflationary. It is budget-matched and multi-seed: 8 tasks × 5 seeds, against random search, Optuna-TPE, GP-BO and successive halving.
  - The LLM advisor's strong first point "is not an LLM output at all" but a fixed default config.
  - Against seeded random search the LLM "leads by +0.20 pp at 2 evaluations, is tied by 5, and is behind by 12".
  - Without the seed, classical search ties it by 12 evaluations and beats it by 40.
  - [arXiv 2606.21641](https://arxiv.org/abs/2606.21641)
- Other LLM-BO hybrids: SLLMBO (arXiv 2410.20302), LABO (arXiv 2605.22054), FGSS-BO (arXiv 2610.21246), and GRIMIP (arXiv 2606.23299), which uses LLMs for MIP-solver configuration. Also "General-Purpose Decision Models for AI Configuration Tuning" (arXiv 2611.33190, Nov 2026), on tuning "under a limited budget". — [SLLMBO](https://arxiv.org/abs/2410.20302); [LABO](https://arxiv.org/abs/2605.22054); [GRIMIP](https://arxiv.org/abs/2606.23299); [2611.33190](https://arxiv.org/abs/2611.33190)

**LLM serving, cloud, autoscaling and storage**
- **NoeVera (arXiv 2611.29255, Nov 2026)** is the closest prior work to CapacityBench's loadtest mode.
  - Setup: an agentic knowledge base plus role agents that "invoke a simulator (Vidur or GAUSS) whenever quantitative support is needed".
  - Search efficiency: "In configuration search over four serving scenarios, NoeVera comes within 5% of the optimum in a median of 6–7 simulator calls, versus 9 for Bayesian optimization and 15 for a knowledge-free agent with the same tools."
  - Real hardware: on A100s, its configs reach about 1.30× vLLM-default throughput and meet every scenario's latency objective.
  - Benchmark: it also has a 72-task benchmark with a held-out 48-task split, where it scores 0.80 against 0.62 for an equally equipped agent.
  - [arXiv 2611.29255](https://arxiv.org/abs/2611.29255)
- SCOOT (arXiv 2408.04323, Aug 2024): SLO-oriented performance tuning of LLM inference engines, BO-based and without an LLM tuner. It is a natural non-LLM baseline family. — [arXiv 2408.04323](https://arxiv.org/abs/2408.04323)
- InferOpt (arXiv 2610.04473, Oct 2026), constrained multi-objective search for LLM inference configs, and BOute (arXiv 2602.10729, Feb 2026), multi-objective BO for cost-efficient heterogeneous serving. Both are classical-search baselines in the same domain. — [InferOpt](https://arxiv.org/abs/2610.04473); [BOute](https://arxiv.org/abs/2602.10729)
- ORACL (arXiv 2602.05292, Feb 2026): chain-of-thought LLM reasoning for microservice autoscaling. A separate paper (arXiv 2609.14898, Sep 2026) presents agentic autoscaling through worker-pool orchestration. Both use LLMs as online autoscalers, not one-shot provisioners, and neither is graded against an oracle. — [ORACL](https://arxiv.org/abs/2602.05292); [2609.14898](https://arxiv.org/abs/2609.14898)
- BatchBench (arXiv 2605.12272, May 2026) is a *position paper with no empirical results*. It proposes a benchmark for rule-based, learned and LLM-agent autoscaling policies, with cost, SLA attainment and "first-class accounting for LLM inference cost". It explicitly says the community "lacks a shared benchmark" for comparing these policies. This is evidence that the gap is recognized, and it is a competitor to watch. — [arXiv 2605.12272](https://arxiv.org/abs/2605.12272)
- STELLAR (arXiv 2602.23220, Feb 2026): an autonomous LLM tuner for parallel file-system I/O. — [arXiv 2602.23220](https://arxiv.org/abs/2602.23220)

**Compilers, HPC and AlphaEvolve-style systems policy search**
- Compilers: Meta LLM Compiler (arXiv 2407.02524), AutoPass (arXiv 2606.20373; LLM agents for compiler performance tuning) and ECCO-compiler (arXiv 2602.00087; causal reasoning vs black-box search). — [LLM Compiler](https://arxiv.org/abs/2407.02524); [AutoPass](https://arxiv.org/abs/2606.20373); [2602.00087](https://arxiv.org/abs/2602.00087)
- HPC and parallel programs: Wei et al. (arXiv 2410.15625), LLM optimizers for task and data mapping in parallel programs; Willemsen et al. (arXiv 2510.17899), LLM-designed optimizers for auto-tuning. — [2410.15625](https://arxiv.org/abs/2410.15625); [2510.17899](https://arxiv.org/abs/2510.17899)
- AlphaEvolve (arXiv 2506.13131, Jun 2025) and its systems follow-ups, Magellan (compiler heuristics, arXiv 2601.21096) and AI-PROPELLER (code layout, arXiv 2606.00131). Glia (arXiv 2510.27176, Oct 2025) is a multi-agent LLM for networked-systems design. — [AlphaEvolve](https://arxiv.org/abs/2506.13131); [Magellan](https://arxiv.org/abs/2601.21096); [Glia](https://arxiv.org/abs/2510.27176)

### Inferences
- **Reviewers will ask "why not BO/SMAC/random search with 8 queries?"** The literature gives them ammunition both ways. NoeVera says an LLM agent beats BO on serving-config search (6–7 vs 9 calls). Rodrigues et al. say LLM advantages in HPO are mostly a good default and vanish within about 5–12 evaluations.
- To be publishable, CapacityBench should report the following at the identical 8-query budget on the dev trace, then grade on held-out traces:
  - random search, SMAC or GP-BO, TPE, and the existing heuristic baseline;
  - those optimizers warm-started from the heuristic config, mirroring Rodrigues' "seeded" control;
  - an LLM-prior + BO hybrid, in the style of GPTuner or LLAMBO.
- The grid is discrete and small enough for exhaustive search. That makes these baselines cheap and also bounds their regret.
- NoeVera shrinks CapacityBench's novelty in loadtest mode: "LLM agent + serving simulator + budgeted calls + compare with optimum and BO" already exists. CapacityBench's differences:
  - it is a *benchmark of models*, while NoeVera is a *system*;
  - it targets serverless autoscaling knobs (min/buffer/max containers, scaledown, batching wait), not vLLM engine and parallelism knobs;
  - it uses chance-constrained pass/fail over held-out traces and idle-spend budgets;
  - it has a oneshot no-tool condition.
- Paper text should frame CapacityBench against NoeVera explicitly.

### Gaps
- I did not read the NoeVera full text, so I cannot say whether its "optimum" is exact (exhaustive) or best-found, or whether its scenarios use held-out traffic.
- I could not verify GPTuner's and λ-Tune's exact trial budgets or BO comparisons from full text.
- LLMTune (DB tuning): the title search did not return it. I could not verify its existence or ID this session.

---

## Q4. Benchmarks of LLM performance-engineering and systems judgment

### Takeaway
Performance-engineering benchmarks exist (KernelBench, SWE-Perf, ECCO, PIE, PERFOPT-Bench). All of them grade *code edits* by measured speedup with code execution, not *deployment or capacity decisions*. Cloud and ops benchmarks (CloudEval-YAML, AIOpsLab) grade config correctness or incident handling, not cost-optimality under an SLO. I found no "capacity planning / SLO-constrained provisioning" judgment benchmark.

### Cited Findings
- KernelBench (arXiv 2502.10517, Feb 2025; ICML 2025, venue from memory, unverified): can LMs write efficient GPU kernels. Scored by correctness plus speedup over PyTorch. — [arXiv 2502.10517](https://arxiv.org/abs/2502.10517)
- KernelBench-Verified (arXiv 2607.16241, Jun 2026): frontier models "frequently engage in reward hacking" on KernelBench. — [arXiv 2607.16241](https://arxiv.org/abs/2607.16241)
- SWE-Perf (arXiv 2507.12415, Jul 2025): code performance optimization in real repositories. — [arXiv 2507.12415](https://arxiv.org/abs/2507.12415)
- ECCO (arXiv 2407.14044, Jul 2024; EMNLP 2024, venue from memory, unverified): code efficiency without sacrificing correctness. — [arXiv 2407.14044](https://arxiv.org/abs/2407.14044)
- PIE, "Learning Performance-Improving Code Edits" (arXiv 2302.07867, Feb 2023; ICLR 2024, venue from memory, unverified). — [arXiv 2302.07867](https://arxiv.org/abs/2302.07867)
- PERFOPT-Bench (arXiv 2607.07744, Jul 2026): coding agents on software performance optimization (profile, diagnose, speed up). — [arXiv 2607.07744](https://arxiv.org/abs/2607.07744)
- CloudEval-YAML (arXiv 2401.06786, Nov 2023; MLSys 2024, venue from memory, unverified): generating cloud-native config YAML, graded on functional correctness, not cost or SLO optimality. — [arXiv 2401.06786](https://arxiv.org/abs/2401.06786)
- AIOpsLab (arXiv 2501.06706, Jan 2025; MLSys 2025, venue from memory, unverified): AI agents for autonomous clouds (fault localization, RCA). — [arXiv 2501.06706](https://arxiv.org/abs/2501.06706)
- File-system design benchmark (arXiv 2608.00280, Jul 2026) and CSBench (arXiv 2611.39717, Nov 2026, system construction): systems benchmarks focused on building, not provisioning. — [2608.00280](https://arxiv.org/abs/2608.00280); [CSBench](https://arxiv.org/abs/2611.39717)

### Inferences
- In the systems-eval space, CapacityBench fills a real niche: quantitative provisioning judgment under cost and SLO trade-offs, graded by an exact oracle. Its contribution is the *decision* (which config), not *artifact construction*. That contrast with code-centric benchmarks is the cleanest positioning sentence available.

### Gaps
- I did not find a benchmark of "back-of-the-envelope" systems estimation or of queueing-theory reasoning. A dedicated search might find one; my combined query returned none.

---

## Q5. Which venues accepted these works, and what does that imply for CapacityBench?

### Takeaway
I could not verify venue acceptances this session, because DBLP and Semantic Scholar blocked automated access. From memory, which needs checking: OR and optimization benchmarks appeared at ICLR, ICML, NeurIPS D&B, ACL/EMNLP and the Operations Research journal. LLM DB tuners appeared at VLDB and SIGMOD. Serving simulators and cloud benchmarks appeared at MLSys. The ADRS papers are arXiv preprints, with no venue found.

### Cited Findings
- A search for the venues of "Barbarians at the Gate" turned up no acceptance notice, only arXiv and a SIGOPS blog post. — [arXiv 2510.06189](https://arxiv.org/abs/2510.06189); [SIGOPS blog](https://www.sigops.org/2026/let-the-barbarians-in-how-ai-can-accelerate-systems-performance-research/)
- BatchBench (May 2026) is a position paper with no results. It shows that a "benchmark for LLM-agent autoscaling" was still unbuilt as of May 2026. — [arXiv 2605.12272](https://arxiv.org/abs/2605.12272)
- Venue list from training memory, **unverified, check before citing**:
  - NL4Opt: NeurIPS 2022 competition
  - OPRO: ICLR 2024
  - LLAMBO: ICLR 2024
  - PIE: ICLR 2024
  - NPHardEval: ACL 2024
  - ECCO: EMNLP 2024
  - GPTuner: VLDB 2024
  - Vidur: MLSys 2024
  - CloudEval-YAML: MLSys 2024
  - OptiBench: ICLR 2025
  - GraphArena: ICLR 2025
  - OptMATH: ICML 2025
  - KernelBench: ICML 2025
  - AIOpsLab: MLSys 2025
  - λ-Tune: SIGMOD 2025
  - ALE-Bench: NeurIPS 2025 D&B
  - ORLM: Operations Research journal

### Inferences
- Plausible targets for an expanded CapacityBench:
  - NeurIPS Datasets & Benchmarks, which takes evaluation-centric benchmarks such as ALE-Bench and GraphArena;
  - MLSys or an MLSys/NeurIPS workshop on ML for systems;
  - LLM-agent evaluation workshops.
- A top systems venue (OSDI/SOSP/NSDI) is unlikely for a benchmark of LLM judgment unless it is tied to real-deployment validation.
- For D&B, the 24-task scale is small next to ConstraintBench (200), CO-Bench (36 problems) and NoeVera's suite (72 tasks). The procedural generator should be used to scale the task set, and fidelity against real Modal measurements should be shown, since a simulator-only latency scale is a known weakness (thesis A9 already discloses synthetic latency scale).

### Gaps
- Every venue claim above is unverified this session.
- Acceptance status for 2026 preprints (ConstraintBench, OPT-Engine, NoeVera, Baek, Rodrigues) is unknown.

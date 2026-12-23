# Baselines audit for CapacityBench v2: what competitors and the configuration-tuning literature use, and whether our baseline set is strong and fair

Scope and method. I read the v2 workshop plan (Tasks 1–2) and the baseline code (`capacitybench/search.py`, `analytic.py`, `generate.py`) in `the repository`. I built on the 2026-12-22 notes `optimization_and_tuning.md` and `closest_competitors_closeread.md`. New sources this session:
- CherryPick (NSDI'17), full text;
- InferenceBench (arXiv 2607.20468), HTML §3.4 / Table 2;
- Rodrigues et al. (arXiv 2606.21641), abstract page;
- AIOpsLab (arXiv 2501.06706), HTML;
- RE-Bench (arXiv 2411.15114), abstract;
- DeepBAT (IPDPS'25) and MBS (PVLDB 15, 2022), full text: these show what a competent analytic serverless-batching planner looks like;
- Optuna TPESampler source, through Context7;
- search summaries for Mahmoudi & Khazaei (IEEE TCC 2020), Serverless in the Wild (ATC'20), OtterTune (SIGMOD'17) and Allen–Cunneen.

Today is 2026-12-22. Unless marked otherwise, the facts about our own code come from reading the repo:
- the grid has **5,184 valid configs per task**: 3 GPUs × 4 × 4 × 4 × 3 × 3 × 3, and every GPU allows batch 32;
- each trace is 300 s, plus 60 s of warm-up;
- the v1 oracle's near-optimal set (within 1% of the oracle's cost, passing ≥4/5) has a median of **27 configs**, about 0.5% of the grid (`results/v2/oracle_structure_v1/oracle_structure.md`).

## Q1. Which baselines do the closest competitors and the cloud-config tuners use, and is our set what reviewers expect?

### Takeaway
The family set is close to what reviewers expect: random, TPE, local or coordinate search, an exhaustive reference, analytic and heuristic planners, and trivial baselines. Three gaps stand out. (1) The **BO variant every serving and cloud paper reports is missing**: GP-BO in CherryPick, NoeVera and MBS, and SMAC3 in InferenceBench, where SMAC was the strongest searcher. (2) There is **no "informed + probes" baseline**: an analytic or heuristic prior followed by verification probes, which is the cell that matches what an LLM in loadtest mode actually has. (3) There is **no prior-seeded variant of the stochastic searchers** (Rodrigues' control). Successive halving, Hyperband and CMA-ES are poor fits for this problem and can be dismissed in one sentence each.

### Cited Findings
**LLM-agent serving and infra benchmarks**
- **InferenceBench (arXiv 2607.20468; ICML 2026 listing, venue not confirmed from the paper).**
  - Baselines: naive PyTorch, vLLM/SGLang/TGI defaults, and three searchers: **uniform random search, SMAC3 and TPE**. Each searcher has "its own engine-specific search space… derived directly from documented CLI flags".
  - Results (aggregate speedup): **SMAC 11.53×, TPE 11.25×, best random 10.20×**, against **8.08× for the best agent**. Search is "stronger than the best agent on the aggregate and on every individual scenario".
  - The paper has no human baseline. It compares against matched-budget search "rather than a ground truth patch or expert-tuned model".
  - [arXiv HTML §3.4, Table 2](https://arxiv.org/html/2607.20468); [abs](https://arxiv.org/abs/2607.20468); [ICML listing](https://icml.cc/virtual/2026/67887)
- **NoeVera (arXiv 2611.29255).** Compares its LLM-agent search with BO, a Vidur-Search-style searcher, random search, a knowledge-free ReAct agent and coarse grid search, all against an exhaustive-Vidur optimum.
  - Median calls-to-5% regret: NoeVera+V 6, BO 9, Vidur-Search-style 11, random 12, ReAct+V 15, grid 20.
  - Search was capped at k=30 calls; 5 seeds × 4 scenarios.
  - [HTML Table 1(a)](https://arxiv.org/html/2611.29255), via the earlier close-read.
- **ServerBench (arXiv 2611.06841).** Baselines are SGLang v0.5.19 and vLLM v0.28.0 at their calibrated concurrency. There is **no BO, random or grid search** over the concurrency knob, and no optimum. — [HTML §4.1](https://arxiv.org/html/2611.06841), via the close-read.
- **AIOpsLab (arXiv 2501.06706).** LLM agents (ReAct 55.93%, Flash 59.32%, GPT-4-w-Shell 49.15%) are compared with **traditional non-LLM AIOps baselines** on detection (MKSMC 15.38%) and localization (PDiagnose 15.38%, RMLAD 7.69%). There are no non-LLM baselines for RCA or mitigation, and no human baseline. — [arXiv HTML](https://arxiv.org/html/2501.06706)
- **BatchBench (arXiv 2605.12272).** A position paper with no results. It proposes comparing rule-based, learned and LLM-agent autoscaling policies. — [arXiv](https://arxiv.org/abs/2605.12272), via the earlier notes.
- **ConstraintBench (arXiv 2602.22465).** The reference is a Gurobi-verified optimum. LLMs solve without a solver. The closest analogue is our oneshot mode. — [arXiv](https://arxiv.org/abs/2602.22465), via the earlier notes.

**Classical cloud and system configuration tuners**
- **CherryPick (NSDI'17).**
  - Method: GP-BO with a constrained EI. It stops "when the expected improvement… is less than a threshold (e.g. 10%) and at least N (e.g. N = 6) cloud configurations have been observed", after 3 quasi-random starting points.
  - Space: **66 configurations**.
  - Baselines: (1) exhaustive search; (2) **coordinate descent**, one dimension at a time from a random start, run "from all the 66 possible starting configurations"; (3) **"random search with a budget"**; (4) **Ernest**, a parametric performance model.
  - Runs: CherryPick and random search each run 20 times with different seeds.
  - Results: CherryPick finds the exact optimum with 45–90% probability and is within 5% of it at the median. Exhaustive search needs "6-9 times more search cost". Random search matches CherryPick's stability only "with 4x budget".
  - [NSDI'17 PDF](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-alipourfard.pdf)
- **MBS (Ali, Pinciroli, Yan, Smirni, PVLDB 15(10), 2022).** For serverless inference with batching, "The core of MBS is a performance and cost estimator driven by analytical models supercharged by a Bayesian optimizer" (a GP prior with UCB). Its baselines are static policies and BATCH (SC'20). — [PVLDB PDF](https://www.vldb.org/pvldb/vol15/p2071-ali.pdf)
- **DeepBAT (Sun, Casale, Pinciroli, Smirni, IPDPS'25).** The baseline is the BATCH analytical model, re-implemented "following closely" the original. Configurations are evaluated in simulation against ground truth. — [IPDPS'25 PDF](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/ipdps25deepbat.pdf)
- **OtterTune (SIGMOD'17).** Baselines: DBMS defaults, open-source tuning-advisor scripts, and **an experienced human DBA**. Secondary summaries put OtterTune within 94% of the expert's configuration, or "as good as or better". I did not open the PDF. — [CMU PDF](https://db.cs.cmu.edu/papers/2017/tuning-sigmod2017.pdf); [summary](https://blog.acolyer.org/2017/08/11/automatic-database-management-system-tuning-through-large-scale-machine-learning/)

**HPO with LLMs**
- **Rodrigues et al. (arXiv 2606.21641).** Baselines: random search, Optuna-TPE, GP-BO and successive halving, under a budget-matched, multi-seed protocol (8 tasks × 5 seeds).
  - The **seeded control** gives classical search the same default configuration the LLM loop starts from.
  - Against seeded random search, the LLM advisor leads by +0.20 pp at 2 evaluations, is tied at 5, and is behind at 12 (−0.37 pp).
  - [arXiv abs](https://arxiv.org/abs/2606.21641)

**Library facts relevant to our TPE**
- Optuna `TPESampler(n_startup_trials=10, multivariate=None→False, ...)`. Random sampling is used until `n_startup_trials` trials finish, and multivariate TPE is opt-in. — [Optuna source via Context7](https://github.com/optuna/optuna/blob/master/optuna/samplers/_tpe/sampler.py)
- Our `tpe_search` uses `n_startup_trials=3` and univariate TPE, so with budget 8 it gets 3 random probes and then 5 TPE probes that model each knob independently. — `capacitybench/search.py`

### Inferences
- **Blunt read of v1 numbers.** Random 0.156, TPE 0.147 and local 0.136 are statistically indistinguishable and all near zero. TPE ≈ random is expected: 5 model-guided trials, univariate, in a 5,184-point space. A reviewer can say "your TPE is crippled". The answer is not to tune TPE until it wins, but to add the two variants the literature uses:
  - SMAC3, which InferenceBench used and where it was the best searcher;
  - GP-BO (CherryPick, NoeVera, MBS).
  Report them at the same 8 probes. I expect them to stay near random at k=8 from a cold start, because the 27-config near-optimal set is about 0.5% of the grid. That itself is a finding.
- **Arithmetic that explains the cold-start searchers.** The chance that 8 uniform draws without replacement hit at least one of 27 near-optimal configs among 5,184 is **4.1%** (my calculation). CherryPick's BO took about 7–11 runs, roughly 11–17% of a 66-config space. Our 8 probes are **0.15%** of the space. No cold-start black-box optimizer is expected to do well at that ratio. The comparison that tests the LLM is against *informed* baselines, not cold-start ones.
- **Missing baselines, ranked by how likely a reviewer is to demand them:**
  1. **Prior + 8 probes ("plan-then-verify").** Rank the grid with an analytic planner; probe its top candidates, or a cost ladder around its pick, on the dev trace; choose the cheapest dev-passing config. This is the information-matched comparator to LLM loadtest: same text, same probes. The literature pattern is MBS (analytic model + BO), GPTuner and LLAMBO (prior + BO), and Rodrigues' seeded control. The existing `local` is a weak version: one start (the Erlang-C heuristic), one rep, first-improvement single-knob moves.
  2. **Seeded random, TPE and SMAC**, with the heuristic config, and separately the planner config, as the first probe. This is Rodrigues' control, and it isolates "good first guess" from "good search".
  3. **SMAC3 and GP-BO** at k=8, as above.
  4. **Multi-start coordinate descent.** CherryPick ran coordinate descent from every starting point. With one deterministic start, our `local` row cannot show variance. Use random restarts or random knob orders × 10 reps.
- **Baselines that can be dismissed in one sentence each:**
  - *Successive halving / Hyperband.* They need a cheap low-fidelity evaluation. Our probe has one fixed fidelity, and agents get no trace-prefix probes. Adding them would give the baseline a capability agents lack. Rodrigues used SH only because HPO has natural fidelities.
  - *CMA-ES.* It targets continuous spaces. Its default population, λ = 4 + ⌊3 ln n⌋, is 9 for n = 7 knobs, so one generation already exceeds the 8-probe budget. (Formula from [Hansen's CMA-ES tutorial, arXiv 1604.00772](https://arxiv.org/abs/1604.00772); the arithmetic is mine.)
  - *Grid search.* `dev_exhaustive` is the full grid. A coarse grid within 8 probes is just a structured random design.
- **Infra benchmarks set a low bar.** AIOpsLab, ServerBench and ITBench report only defaults or traditional-method baselines. The bar CapacityBench must clear comes from the serving and config-tuning papers: NoeVera and InferenceBench, both of which ran matched-budget BO, SMAC, TPE or random. The plan already meets most of it; SMAC or GP-BO and the informed hybrid are the holes.

### Gaps
- I did not verify the baseline sets of Ernest (NSDI'16), PARIS (SoCC'17), Scout (2018), Accordia (SoCC'20) or Cello this session. CherryPick's text confirms only that Ernest is "a performance model with common communication patterns" run once per instance type.
- I did not read InferenceBench App. B.4 or G.3, so I do not know its search-space size or trial counts.
- I found no source for "SREBench". ConstraintBench's non-LLM heuristic baselines, if any, were not checked.
- Whether Optuna's `GPSampler` handles categorical parameters well was not established; the Context7 snippet says it is "suitable for continuous parameter spaces". For a categorical GP-BO, use SMAC3, or BoTorch with a mixed kernel.

## Q2. How do competitors budget-match, and is "8 probes on one dev trace" a fair comparison?

### Takeaway
Equal **probe counts** is the right unit for a deterministic simulator: CherryPick counts runs and NoeVera counts calls. InferenceBench used equal wall-clock only because its probes run on real H100s. The single dev trace is identical for agents and baselines, so it is fair. The real fairness hole is **information asymmetry, not budget**:
- the LLM gets the full rendered task (traffic parameters, latency table, prices, cold starts, targets) **plus** 8 probes;
- random and TPE get only the grid plus 8 probes;
- the heuristic and queueing planners get only the text, with 0 probes.

Only `local` touches both, and weakly. A second, quieter issue is the **selection rule**: "cheapest config that passes on dev, with no margin" is a known overfitting rule, and it decides much of each baseline's held-out score.

### Cited Findings
- CherryPick normalises search cost by exhaustive search. It runs randomized methods with 20 seeds and coordinate descent from all 66 starts. — [NSDI'17 PDF](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-alipourfard.pdf)
- NoeVera counts simulator calls (up to k=30, 20 minutes), uses 5 seeds × 4 scenarios, and reports calls-to-5% and regret at k=10.
  - The authors concede an information asymmetry: "Only the NoeVera variants can consult the offline Vidur grid… a matched-prior experiment is future work".
  - [HTML §4.1, §6](https://arxiv.org/html/2611.29255), via the close-read.
- InferenceBench gives each searcher "a separate 2-hour budget", matching "the agent's effective single-engine budget". — [arXiv HTML §3.4](https://arxiv.org/html/2607.20468)
- Rodrigues et al. match budgets by evaluation count, report at 2, 5, 12 and 40 evaluations, and add the **seeded** control. Their point is that the LLM's apparent edge was the starting point. — [arXiv abs](https://arxiv.org/abs/2606.21641)
- ServerBench: an agent tuned on a development draw "near the fourth percentile" of difficulty fell from 76.0% to 16.8% qualified share on the final draw. That is direct evidence that single-draw selection overfits. — [HTML §4.4, App. §10.5](https://arxiv.org/html/2611.06841), via the close-read.
- Our code:
  - `choose()` picks min(n_unmet, cost, grid rank) on the dev trace, with no margin;
  - `tpe_search` and `local_search` do not charge repeated configs, whereas the agents' `load_test` tool charges every valid call (`inspect_task.py` lines 104–125), so the baselines get a small advantage;
  - invalid configs are free on both sides;
  - random and TPE get 10 reps; local and dev_exhaustive get 1.

  — `capacitybench/search.py`, `capacitybench/inspect_task.py`
- How agents used probes in v1: mean 6.1 valid calls pooled (Opus 4.8, Qwen 7.4). 94% of submitted configs had been tested. — `results/search_pattern.md`

### Inferences
- **Keep equal probe counts as the primary budget.** Add one sentence on why wall-clock and dollar matching do not apply: every probe is an identical 360-simulated-second run, so probes, time and cost are proportional. Note that in reality a probe is a deployment, a point that matters for Q4.
- **Fill the information-matched cell** (text + 8 probes) with a non-LLM baseline: the plan-then-verify hybrid from Q1. Without it, a reviewer can say the LLM-vs-search gap only measures "reads the spec vs doesn't", which is uninteresting.
- **Do not give baselines more traces than agents.** That would break parity. Do report two *non-parity reference* rows, labelled as such:
  - **dev_exhaustive with a margin**;
  - **spec-sampled exhaustive**: an SAA-style search over K traces the baseline draws itself from the rendered parameters, with seeds disjoint from every task seed.

  Both bound what "more evaluation" buys. The second is essentially our oracle procedure on fresh seeds (see Q4).
- **Selection rule.** Pre-register a small family of choose rules: δ ∈ {0, 5%, 10%, 20%} p95 headroom, plus a served-fraction and idle-budget margin. Apply them to every probing baseline, report all of them, and name one primary (for example δ = 10%) before running v2. Otherwise a reviewer can say the baselines lost because of a naive argmin, not weak search. The v1 rehearsal hints that LLMs pick with margin: Opus slack correlates with efficiency at Spearman 0.41–0.45 (`results/v2/slack_v1_rehearsal/slack.md`, marked "rehearsal, not a result").
- **Small parity fixes:**
  - charge repeats in TPE and local exactly as the tool does, or disclose that the baselines get free repeats;
  - give `local` multiple starts or knob orders and 10 reps, so every searcher has a variance estimate;
  - report **score-vs-budget curves** at k ∈ {1, 2, 4, 8, 16, 32, 64, 128, all} for every searcher. Add LLM loadtest at k ∈ {0 (oneshot), 8}, and ideally 2, 4 and 16, since `inspect_task` already takes a `budget` parameter.

  Curves are what NoeVera (calls-to-ε) and Rodrigues (evaluation checkpoints) report. They answer "how many probes does search need to match Opus oneshot?"

### Gaps
- I do not know how often v1 `dev_exhaustive` failed held-out versus passing but overpaying. That split, computable from the search CSV, tells whether margin or cost drives its 0.749.
- No source fixes a "standard" margin for chance-constrained selection. The δ grid is my suggestion.

## Q3. Is the M/M/c queueing planner a straw man, and what would a competent analytic planner look like?

### Takeaway
**As it stands, yes.** It scores 0.042, below the Erlang-C heuristic (~0.15) and below random search (0.156). A planner that loses to random sampling will be read as a straw man, whatever the pre-registration. Its formula has specific, nameable optimistic biases, and it picks the predicted-cheapest feasible config with no margin, so every bias becomes a failure. The literature has competent analytic planners for exactly this problem (batch size + timeout + memory/GPU on serverless): BATCH and MBS use MAP arrivals with an explicit batch-with-timeout model, and serverless cold-start models tie cold starts to the keep-alive window. **Keep the v1 planner, and pre-register an improved planner v2 plus a planner+probes hybrid as additional, disclosed baselines**, frozen before any v2 run, with any calibration done only on v1 tasks.

### Cited Findings
- **BATCH and MBS (the analytic state of the art for serverless batched inference):**
  - BATCH "offers an analytical methodology to find the optimal memory, batch size, and batch timeout on AWS Lambda". — [DeepBAT, IPDPS'25](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/ipdps25deepbat.pdf)
  - MBS "leverages Markovian Arrival Processes (MAPs) that capture the performance implications of workload burstiness" to compute the request latency distribution F_R(t) and the cost per request. Each buffer's arrivals are a MAP(2), and the model handles requests collected within the timeout T_k up to batch size B_k. BO is used because "analytical solutions cannot be used to evaluate all possible system configurations". — [PVLDB 15 PDF](https://www.vldb.org/pvldb/vol15/p2071-ali.pdf)
  - **Failure mode, independently reported.** "BATCH's analytical model relies heavily on historical data". Under bursty Alibaba traffic, "the configurations provided by BATCH frequently violate the SLO", and "SLO violations occur even though the cost returned by the analytical model seems to be lower… due to the underestimation of the configurations". — [DeepBAT §IV](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/ipdps25deepbat.pdf)
  - That is the same pattern as our planner: optimistic, so cheap configs fail. It is a documented property of analytic planners, not something we invented, and worth citing.
- **Cold-start and keep-alive models:**
  - Mahmoudi & Khazaei, "Performance Modeling of Serverless Computing Platforms" (IEEE TCC 2020, doi 10.1109/TCC.2020.3033373). Steady-state cold-start probability, mean response time and mean instance count as functions of arrival rate and **expiration threshold** (our `scaledown_window_s`), with cold starts modelled as an Erlang loss system (M/G/m/m). — [YorkU PDF](https://pacs.eecs.yorku.ca/pubs/pdf/mahmoudi2020tccserverless.pdf), from a search summary; equations not verified
  - Shahrad et al., "Serverless in the Wild" (ATC'20). Longer fixed keep-alive windows cut cold starts at a rapidly growing memory (idle) cost; their hybrid histogram policy beats fixed keep-alive. — [arXiv 2003.03423](https://arxiv.org/abs/2003.03423), from a search summary; figures unverified
- **Fleet planner close to our oracle.** inference-fleet-sim (arXiv 2603.16054) combines M/G/c queueing with DES to find the minimum-cost fleet meeting a P99 TTFT SLO. — [arXiv](https://arxiv.org/abs/2603.16054), via the earlier notes
- **Two-moment G/G/c correction.** Allen–Cunneen: E[Wq] ≈ E[Wq, M/M/c] × (c_a² + c_s²)/2. Exact for exponential service and accurate in heavy traffic (Whitt 1993, as cited).
  - Batch service time at a fixed batch size is near-deterministic (c_s² ≈ 0), so M/M/c overstates queueing roughly 2× for Poisson arrivals.
  - Burst traffic has c_a² > 1, which M/M/c *understates*.
  - — [Technion lecture](https://serveng.technion.ac.il/files/Lectures/Lecture_GGQ's_FULL_Marked.pdf); [John D. Cook](https://www.johndcook.com/blog/2022/01/15/ggs/); [Kingman's formula](https://en.wikipedia.org/wiki/Kingman%27s_formula)
- **Our planner's biases, from reading `analytic.predict`:**
  - (a) Service rate assumes **full batches** (μ = 1000·b/s(b)) at any load and any `wait_ms`. Yet the oracle uses `wait_ms = 0` in 71% of v1 tasks, where batches hold only what is queued.
  - (b) It assumes **all `max_containers` are warm at peak**. Scale-up beyond `min + buffer` is charged a cold start only for `burst` traffic, and then as an all-or-nothing `+cold_start_ms` if the share exceeds 5%. Scale-from-zero and scale-down churn are ignored for steady and diurnal traffic. Cold starts are 13–18 s on the v1 profiles (L4 13,069 ms; A100 15,168 ms; T4 18,157 ms), so a 5% tail can be all cold starts.
  - (c) **Buffer containers are not billed** in `billed`, even though the simulator bills them while requests are outstanding (AGENTS.md rule 4). Idle spend is therefore underestimated, and the idle-budget check is optimistic.
  - (d) Queueing is exponential-service M/M/c at the **peak** rate: pessimistic on service variability, optimistic on burstiness.
  - (e) It takes the **argmin cost over predicted-feasible configs** with no margin, so it sits exactly on the model's predicted boundary.

  `capacitybench/analytic.py`; GPU values from `data/tasks.jsonl`

### Inferences
- **Why it fails.** Biases (b), (c) and (e) all push toward configs that are too cheap. This is the optimizer's curse: selecting the argmin of a noisy or biased estimate systematically picks configs whose true performance is worse than predicted (Smith & Winkler, *Management Science* 2006; known concept, not fetched this session). DeepBAT reports the same pattern for BATCH. The 0.042 is therefore real but uninformative: it shows that *this* calculator is optimistic, not that analytic reasoning cannot solve the task.
- **A competent planner v2.** Pre-register it as a new baseline; do not replace v1. Everything below uses only rendered task parameters:
  1. *Batching with timeout.* Per container, with rate λ_c, the effective batch is b_eff ≈ min(b, 1 + λ_c·wait_ms/1000) under light load, and b under saturation. Service time is s(b_eff); fill delay is ≤ wait_ms. This is the BATCH/MBS structure in a simplified form.
  2. *Queueing.* M/D/c via Allen–Cunneen (c_s² ≈ 0, c_a² = 1 for Poisson). For bursts, evaluate each traffic segment separately at its own rate (piecewise-stationary), rather than once at the global peak.
  3. *Autoscaling and cold starts for every traffic kind.* Model the containers needed per segment. Any increase above the warm pool (`min + buffer`, or still-warm containers within `scaledown_window_s` of their last use) pays `cold_start_ms` for the requests queued meanwhile. Estimate the share of requests delayed by cold starts, and count it against the 5% tail. This is the Mahmoudi & Khazaei / Shahrad keep-alive logic.
  4. *Billing.* Bill min, buffer (while traffic is outstanding) and scale-down tails, matching the documented simulator semantics in thesis A5. That is allowed, because the agents' prompt describes the same semantics.
  5. *Robust choice.* Require predicted p95 ≤ (1 − δ)·target and idle ≤ (1 − δ)·budget. Set δ once, on v1 tasks and oracle seeds only (never held-out or v2 seeds), then freeze it.
  6. *Hybrid.* Planner v2's top-k candidates (for example k = 8, spread over the predicted cost ladder) are probed on the dev trace, and the δ-margin choose rule is applied. This is the information-matched non-LLM comparator.
- **Process, to avoid a "tuned baseline" or "tuned straw man" accusation:**
  - commit planner v2 and its δ with a timestamped tag before any v2 baseline or model run;
  - report v1 and v2 planners side by side;
  - state in the paper that v2 was added after seeing v1's 0.042, which is honest;
  - calibrate only on v1 data.

  If planner v2 lands at 0.3–0.6, the LLM result becomes much more interesting ("frontier LLMs beat a competent queueing analyst"). If planner v2 beats Opus, that is a major finding the paper must report, and it is much better to learn it before reviewers do.

### Gaps
- I did not verify Mahmoudi & Khazaei's closed-form equations or Shahrad's exact numbers from the primary PDFs; both come from search summaries.
- BATCH's SC'20 full text was not retrieved. Its model is described here via MBS (same authors) and DeepBAT.
- How much planner v2 would score is unknown until it is built and run on v1 tasks.

## Q4. Will reviewers say "dev_exhaustive gets 0.75, so brute force solves it; why use an LLM?", and how did competitors frame LLM vs search?

### Takeaway
That criticism will come in two forms, and the second is the dangerous one.
- **Form 1:** "unbudgeted search gets 0.75". It is easy to answer, because Opus oneshot (0.909, zero probes) beats dev_exhaustive, which needs 5,184 probes. Single-trace selection overfits, as ServerBench saw.
- **Form 2:** "a program that samples its own traces from the stated parameters and runs the simulator exhaustively gets ~1.0". That is true by construction: it is our oracle procedure.

Competitors handle this by scoping the claim, not by denying it:
- ConstraintBench: a solver exists, and the benchmark measures direct solving;
- InferenceBench: search beats agents, and the authors report that as the finding;
- NoeVera: sample efficiency, calls-to-ε against BO.

CapacityBench should report search as a **budget ladder** and frame the LLM result as **sample efficiency and unaided judgment**. It should also note that real probes are deployments costing money and time.

### Cited Findings
- InferenceBench's introduction asks "What an autonomous agent provides that a cheaper random search or Bayesian optimization over the same space does not". Its answer is negative: agents "only test few distinct configurations", and "the bottleneck is not domain knowledge, but the ability to propose diverse configurations". It attributes the gap to "reliability and discipline failures, not a capability ceiling"; 169/180 runs ship vLLM, and the median run launches one non-default argument set. — [arXiv HTML](https://arxiv.org/html/2607.20468)
- NoeVera frames search as calls-to-5% regret against an exhaustive optimum. An unaugmented agent (ReAct+V, 15 calls) is worse than random search (12) and BO (9). — [HTML Table 1(a)](https://arxiv.org/html/2611.29255), via the close-read
- Rodrigues et al. frame it as budget checkpoints. The LLM's edge disappears by about 5–12 evaluations when classical search is seeded. — [arXiv abs](https://arxiv.org/abs/2606.21641)
- ConstraintBench asks whether LLMs can "directly produce correct solutions… without access to a solver". It accepts that Gurobi solves the problems and measures direct solving. — [arXiv 2602.22465](https://arxiv.org/abs/2602.22465), via the earlier notes
- CherryPick's whole premise is that **search cost is real**. Exhaustive search needs "6-9 times more search cost". On AWS, after running TeraSort 100 times, "exhaustive search costs $581… While CherryPick uses $73 for searching". — [NSDI'17 PDF](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-alipourfard.pdf)
- RE-Bench shows the budget-dependence framing for agents vs humans. At 2 hours agents score 4× higher than human experts. At 8 hours humans narrowly exceed the top agent, and with 32 total hours humans reach 2×. — [arXiv 2411.15114](https://arxiv.org/abs/2411.15114)
- Our numbers (v1, as given):
  - Opus 5.5 oneshot 0.909 against dev_exhaustive 0.749, random 0.156, TPE 0.147, local 0.136, queueing 0.042, constant 0.0;
  - dev_exhaustive = 5,184 probes × 360 simulated seconds ≈ **518 h ≈ 21.6 days** of serial real-load-testing per task, if each probe were a real Modal deployment (my arithmetic from `traffic.horizon_s = 300` plus the 60 s warm-up).

### Inferences
- **Answer to Form 1.** Lead with a figure: held-out score against probe budget (log x-axis) for every searcher, with LLM points at k = 0 and k = 8 (more if affordable). Opus oneshot above the whole dev-search curve up to k = 5,184 is a striking, defensible result. The likely reason is that dev-trace argmin selection overfits a single trace. Back that with a "dev-trace percentile" diagnostic (ServerBench-style), and show that dev_exhaustive with a δ margin closes part of the gap.
- **Answer to Form 2:**
  - (i) Concede it explicitly. The oracle *is* a simulator-plus-sampling program, and CapacityBench, like ConstraintBench, measures whether a model can make the decision *without* building and running that solver.
  - (ii) Report the "spec-sampled exhaustive" reference row as the ceiling for a code-writing agent.
  - (iii) Add or keep the code-execution agent condition, so that "can the LLM build the solver?" is measured, not assumed.
  - (iv) Motivate the unaided condition by deployment reality: a real platform's simulator does not exist, real load tests cost dollars and hours (about 21.6 serial days for the full grid), and agents are already being asked to write deployment configs.
- **Main risk to the headline.** If an informed non-LLM baseline (planner v2 + 8 probes, or seeded SMAC) matches the LLM at k = 8, then, as in Rodrigues and InferenceBench, the honest headline becomes "LLMs are as good as a competent planner, not better". That is still publishable, but it is a different paper. Run these baselines first, before writing the framing.
- Do not present dev_exhaustive as an "upper bound" anywhere. It is an unbudgeted, single-trace reference, and Opus already exceeds it.

### Gaps
- No competitor reports an LLM *beating* unbudgeted single-draw search, so I found no precedent for how reviewers receive that framing.
- The spec-sampled exhaustive score has not been computed. It should be close to the oracle's held-out score, but that needs a run.

## Q5. Do comparable benchmarks include a human expert baseline, and at what size?

### Takeaway
Rarely, among the direct competitors. NoeVera, ServerBench, InferenceBench and AIOpsLab have **no human baseline**. InferenceBench says it compares against matched-budget search "rather than a ground truth patch or expert-tuned model". The well-known exceptions are expensive: RE-Bench used 61 experts over 71 eight-hour attempts, and OtterTune compared with one experienced DBA. Agentic-benchmark checklists ask for "non-AI or human baselines" (ABC R.12), and our non-LLM baselines partly satisfy that. For a workshop paper a human baseline is a nice-to-have. A small, clearly labelled expert sample would remove a standard reviewer question cheaply.

### Cited Findings
- RE-Bench: "71 8-hour attempts by 61 distinct human experts" across 7 environments. — [arXiv 2411.15114](https://arxiv.org/abs/2411.15114)
- OtterTune compared its configurations with defaults, tuning-advisor scripts and **an experienced DBA**, and reports results as good as or better (summaries: within 94% of the expert's). — [CMU PDF](https://db.cs.cmu.edu/papers/2017/tuning-sigmod2017.pdf); [summary](https://blog.acolyer.org/2017/08/11/automatic-database-management-system-tuning-through-large-scale-machine-learning/)
- InferenceBench: no expert-tuned baseline, by explicit choice. — [arXiv HTML](https://arxiv.org/html/2607.20468)
- AIOpsLab: no human baseline in the paper; the baselines are LLM agents and traditional AIOps methods. — [arXiv HTML](https://arxiv.org/html/2501.06706)
- ServerBench and NoeVera: no human baseline. NoeVera's "outside researchers" wrote held-out *tasks* and were not a performance baseline. — [ServerBench](https://arxiv.org/html/2611.06841); [NoeVera](https://arxiv.org/html/2611.29255), via the close-read
- ISO-Bench compares agents with expert-written optimisation PRs (human solutions as references, not a timed human study). — [arXiv 2602.19594](https://arxiv.org/abs/2602.19594), via the earlier notes
- The ABC checklist (Zhu et al., arXiv 2507.02825) includes "R.12: non-AI or human baselines" and "R.13: trivial-agent baselines". — [arXiv HTML](https://arxiv.org/html/2507.02825), via the earlier notes

### Inferences
- **Recommended minimum.** 3–5 practitioners (ML-infra or SRE engineers who have deployed autoscaled GPU services), each doing about 8–12 tasks: half oneshot, half with the same 8-probe tool, time-capped at about 15–20 minutes per task, with the same rendered prompt and no code execution. Report per-person scores, and label the result "indicative, n = k" rather than a population estimate.
  - Cost: roughly 3–5 people × 3–4 hours.
  - Value: it answers "is 0.909 superhuman, or is the task easy for a competent engineer?", which no automated baseline can.
- If a human study is out of scope, say so explicitly. Point to the non-LLM baseline ladder (trivial, heuristic, analytic v1 and v2, search at k = 8, search ladder, spec-sampled exhaustive) as the R.12/R.13 answer.
- Human baselines need ethics or IRB handling at some institutions even for expert timing studies. Check this before recruiting (an inference; not sourced).

### Gaps
- I found no infra or SRE agent benchmark with a timed human-expert study at small n, so the 3–5-person recommendation is judgment, not precedent.
- I did not verify OtterTune's exact DBA comparison numbers from the primary PDF.

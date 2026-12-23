# Close reading of the four preprints that most threaten CapacityBench's novelty

Scope and reading status (2026-12-22). All four arXiv IDs resolve to the papers described in the assignment. Each was fetched as full text from the arXiv HTML endpoint, through the arxiv MCP `download_paper` tool.
- **NoeVera (2611.29255).** Read: the whole main text (§1–§7), Appendix A.3 (scenarios), Appendix B (GAUSS study), Appendices E.5–E.6 (ablations, cost). Skimmed: Appendices C–E elsewhere. The references were not read.
- **ServerBench (2611.06841).** Read: the whole main text, Limitations, Ethics, and Appendix §6–§11. The references were not read.
- **A2Optimizer (2611.36831).** Read: the whole main text (§1–§7). The rest of the HTML text is references; there is no appendix.
- **2610.16067 (v3).** Read: §1–§4, §5 Discussion, §6.1, the start of §6.2, §7 Conclusion and the Declarations. Not read: the rest of §6 (Threats to Validity) and the references.

Every number below is quoted from the text as fetched. Section and table references are the papers' own.

CapacityBench reference points (from the assignment brief, not from these papers):
- **The decision.** It is config-only: one answer, chosen from a published discrete grid. The knobs are GPU, `max_batch_size`, `wait_ms`, `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window`. They describe a Modal serverless deployment of a non-LLM batched endpoint.
- **The grade.** Cost is minimised under three targets: p95 latency, served fraction and an idle-spend budget. Grading uses 5 held-out traffic traces, against an exact chance-constrained oracle (≥4 of 5 traces).
- **The modes.** `oneshot` (no tools) and `loadtest` (8 simulator queries on one visible dev trace).
- **The rest.** A predicted_pass overclaim metric, pre-registration, 6 models, and a post-hoc finding that the Opus–Haiku ranking becomes undetectable under +45 ms per-batch latency.

---

## 1. NoeVera (arXiv 2611.29255): what it does, and how much it overlaps

### Takeaway
NoeVera is closest on one axis. Its configuration-search experiment scores LLM-agent search against an **exhaustive simulator optimum** and against **Bayesian optimization, random and grid search at a matched call budget**. Everything else differs:
- it is a knowledge-base and agent *system* paper, not a multi-model benchmark;
- it maximises LLM-serving throughput, not cost;
- it has only 4 scenarios, with no held-out traffic, no serverless or autoscaling knobs and no one-shot condition.

Overlap: **medium-low**. Its most useful contribution to CapacityBench is a ready-made baseline protocol (calls-to-5% regret against an exhaustive optimum, compared with BO). It also reports that a knowledge-free ReAct agent with the simulator is *worse than random search* (15 vs 12 median calls).

### Cited Findings
- **Identity.** Title: "NoeVera: Can Knowledge Guide Experiments and Experiments Refine Knowledge?" Authors: Guha Neogi, Mastorakis, Mallick, Rajmohan and Rühle. Affiliations: Microsoft M365 Copilot Research and The Ohio State University (work done during an internship at Microsoft). v1 only, 22 Nov 2026. The comments field reads "20 pages, 2 figures"; no venue or journal-ref is listed. — [arXiv abs](https://arxiv.org/abs/2611.29255); [HTML](https://arxiv.org/html/2611.29255)
- **Problem, Eq. 1.** For workload w and hardware h, maximise Capacity(c; w, h) subject to TTFT_p95 ≤ τ and Mem ≤ M_h. Capacity is "the maximum sustainable generated-token rate", found "by an arrival-rate sweep". The objective is throughput under an SLO, **not dollar cost**. — [HTML §1](https://arxiv.org/html/2611.29255)
- **Knobs and hardware.**
  - The worked example's configurations are (chunk size, prefix caching, maximum sequences), for example (512, on, 128) (§2.4).
  - All four scenarios fix the model, TP degree and GPU: Llama-3-70B at TP=4 on 4× A100-80GB, or Llama-3-8B at TP=1 on 1× A100-80GB (Table 8, App. A.3).
  - GPU type, replica count, autoscaling and cold start are **not** among the agent's choices.
  - Workloads are Poisson at 8, 16 or 4 rps, plus one "burst arrivals" scenario, with TTFT p95 limits of 300, 500, 800 and 1200 ms. — [HTML §2.4, App. A.3 Table 8](https://arxiv.org/html/2611.29255)
- **Interaction mode.**
  - NoeVera runs an iterative search, with simulator calls (Vidur by default, GAUSS as an alternative), retrieval over a 2,627-file corpus and an offline Vidur grid.
  - C1 search runs "allow up to k=30 simulator calls and 20 minutes".
  - Every system uses GPT-5.5 (temperature 0.2). — [HTML §3 "Shared configuration"](https://arxiv.org/html/2611.29255)
- **Exact reference.**
  - Regret is r(k) = 1 − f(ĉ_k)/f*, measured "against the exhaustive-Vidur optimum".
  - calls-to-5% is "the smallest k with r(k) ≤ 0.05".
  - There are 5 seeds per scenario, so 20 runs per method. — [HTML §4.1](https://arxiv.org/html/2611.29255)
- **Headline C1 numbers against classical search (Table 1a, median calls-to-5% [IQR]):**

  | Method | Median calls-to-5% [IQR] | Feasible |
  |---|---|---|
  | NoeVera+V | 6 [4, 9] | 95% |
  | NoeVera+G | 7 [5, 11] | 95% |
  | Bayesian optimization | 9 [6, 14] | 90% |
  | Vidur-Search-style | 11 [7, 16] | 85% |
  | Random search | 12 [8, 18] | 80% |
  | ReAct+V (no KB) | 15 [10, 22] | 80% |
  | Grid search (coarse) | 20 [15, 28] | 85% |

  Mean regret at k=10 among feasible runs: NoeVera+V 0.019, BO 0.028, random 0.038, ReAct+V 0.041. — [HTML Table 1(a)](https://arxiv.org/html/2611.29255)
- **Caveat the authors give.** "Only the NoeVera variants can consult the offline Vidur grid… a full-system comparison in which accumulated evidence (including grid estimates that may already cover these scenarios) and the search policy contribute jointly". Removing the grid "raises NoeVera+V's calls per benchmark query from 1.6 to 3.4"; "a matched-prior experiment is future work". — [HTML §4.1 "Prior knowledge differs"; §6](https://arxiv.org/html/2611.29255)
- **No significance test for C1.** "with four scenarios, the smallest attainable two-sided Wilcoxon p-value is 0.125, so we report per-scenario consistency". — [HTML §3 "Statistics"](https://arxiv.org/html/2611.29255)
- **Sim-to-real fidelity, relevant to CapacityBench's sensitivity finding.**
  - Vidur's predictions rank-correlate with measured vLLM throughput on A100 "at a median Spearman ρ of 0.83 (range 0.77–0.94)".
  - "Vidur understates absolute gaps, and unevenly: it places the default 8.7% below the optimum versus 25% measured".
  - "the baselines' measured gaps (9–16%) are three to four times their simulated regrets at k=10 (2.8–4.2%)".
  - Hence: "We therefore use the simulator only to rank configurations and base all hardware claims on vLLM measurements". — [HTML §4.1](https://arxiv.org/html/2611.29255)
- **On hardware.** NoeVera+V's configurations deliver 1.29–1.34× the vLLM-default throughput (mean 1.31×), against 1.34× for the exhaustive optimum. Feasibility is "judged on simulator predictions… and does not by itself certify hardware compliance". — [HTML §4.1, Table 1(b)](https://arxiv.org/html/2611.29255)
- **NoeVeraBench.**
  - 72 tasks in three tracks: N (25), E (22) and D (25). 24 are for development; 48 are held out, of which "33 tasks sealed before system freezing and 15 written by three outside researchers after freezing".
  - Scoring is by "Two blinded LLM judges from different model families". The D track "is diagnostic only, because its quantitative references come from Vidur".
  - Overall (held-out, Table 4): NoeVera+V 0.80, ReAct+V 0.62, Hybrid RAG+V 0.59.
  - The held-out split is a split of *research questions*, not of held-out traffic traces. — [HTML §3, Table 4](https://arxiv.org/html/2611.29255)
- **Backbone sensitivity.** The gap over ReAct+V "narrows with weaker backbones… (+0.11 with GPT-4o, +0.09 with Llama-3.3-70B)". — [HTML §4.7](https://arxiv.org/html/2611.29255)

### Inferences
- **Precedent for CapacityBench's oracle.** "Exhaustive simulator optimum as reference" already appears in NoeVera, and in the Vidur-Search lineage that NoeVera cites. CapacityBench cannot claim to be the first to grade serving-config choices against an exhaustive simulator optimum. It can claim the following, which NoeVera lacks:
  - its oracle is **chance-constrained over held-out stochastic traces** (≥4 of 5), with acceptance on validation seeds;
  - its objective is **dollar cost** with an idle-spend budget;
  - its knobs are **serverless autoscaling knobs** (min/buffer/max containers, scaledown window, batching wait), whose cost and cold-start trade-offs NoeVera's throughput objective does not model.
- **Supporting evidence for CapacityBench's framing.** ReAct+V (15 calls) does worse than random search (12) and BO (9). An *unaugmented* LLM agent given a simulator is not, by this evidence, a better configuration searcher than classical methods. CapacityBench's `loadtest` mode should report the same comparison: random search, BO and a heuristic, each with the same 8 queries.
- **Support for the +45 ms finding.** Vidur's 3–4× understatement of baseline gaps is independent evidence that simulator modelling choices change measured gaps between configurations. CapacityBench's +45 ms ranking fragility is the agent-ranking analogue of that, so NoeVera should be cited as supporting it.
- **What to cite and adopt.**
  - Cite NoeVera for exhaustive-optimum regret and for the BO, random and grid baselines.
  - Adopt the calls-to-ε metric for loadtest mode.
  - Adopt rank correlation between simulator and real hardware as a fidelity check. For CapacityBench this means a small real-Modal validation of simulator rankings.

### Gaps
- I did not read Appendices C–E in full, apart from E.5 and E.6. In particular I did not check whether the D track's tasks include any cost or autoscaling questions.
- The paper names no venue. The template residue "marginparwidth has been altered" hints at an ML-conference style, but I cannot confirm a submission venue.
- I did not see the exact size of the configuration space C searched in C1.

---

## 2. ServerBench (arXiv 2611.06841): what it does, and how much it overlaps

### Takeaway
ServerBench is the closest in *spirit* as an **economic, multi-model agent benchmark** for serving. It scores "dollars per dollar": latency-qualified token value per GPU dollar. It also uses **held-out replay seeds** and runs on **Modal-capable Harbor sandboxes**. But the task differs in kind:
- agents spend **8 hours writing code** to build an LLM serving engine, on a fixed GPU allocation;
- the only operating knob is session concurrency;
- there is no optimal reference, only SGLang and vLLM baselines;
- there is no GPU-type, replica or autoscaling choice.

Overlap: **medium** on framing (cost-under-SLO, held-out seeds, multi-model), **low** on task and grading. Its §4.4 / §10.5 result is direct, citable evidence for CapacityBench's held-out-trace design. An agent tuned on a development draw "near the fourth percentile" of workload difficulty saw its qualified share fall from 76.0% to 16.8% on the final draw.

### Cited Findings
- **Identity.** Authors: Zhong, Wang, Liu, Wang, Yang, Li, Chen and Chen. Contact domains are andrew.cmu.edu and usc.edu; the code is at github.com/Infini-AI-Lab/Server-Bench. v1, 4 Nov 2026. No comments or journal-ref are listed. — [arXiv abs](https://arxiv.org/abs/2611.06841); [HTML](https://arxiv.org/html/2611.06841)
- **Task.** "Each task fixes a model checkpoint, GPU allocation, coding-session workload, and service requirements. Starting from a minimal Transformers server S_0, an agent has a time budget B to develop a serving system. Its submission comprises an implementation S_B and session concurrency c_B." Agents may redesign "execution, batching, memory management, scheduling, and state reuse". — [HTML §3.1](https://arxiv.org/html/2611.06841)
- **Objective, Eq. 1.** D = Σ q_i v_i / (d · r · W/3600). Here v_i is the request's token value at fixed API prices, and q_i = 1 only if both TTFT and TPOT meet their targets. GPU cost is **USD 0.82 / GPU-hour** for all three deployments, on 1× or 2× L40 (App. §6, Table 2). — [HTML §3.1, App. §6](https://arxiv.org/html/2611.06841)
- **Targets.** "Latency targets are the p90 TTFT and TPOT of an SGLang reference with its model-specific configuration, frozen before development". Each target is the maximum, over seeds, of the per-seed p90. — [HTML §3.1](https://arxiv.org/html/2611.06841)
- **Held-out evaluation.** "The submitted system is rebuilt in a fresh deployment and replayed on held-out seeds." "Development and final evaluation use disjoint seed sets drawn from the same source corpus." The Limitations add: "Development and final draws share a corpus". — [HTML §3, App. §7, Limitations](https://arxiv.org/html/2611.06841)
- **Environment.** "Agents work in an Internet-disabled Harbor sandbox with container or Modal backends". — [HTML §3.3](https://arxiv.org/html/2611.06841)
- **Scale.** 11 coding-agent models × 3 deployments (Qwen3.5 9B, Gemma-4-E4B-it, Qwen3.8 27B INT4). "Each agent–deployment pair allows one 8 hours development run and a 1,800-second final replay, with at most one rerun for a clearly anomalous failed outcome." 33 Table 1 entries. — [HTML §4.1](https://arxiv.org/html/2611.06841)
- **Headline results.** "Claude Sonnet 5.5 achieves 2.97 dollars per dollar on Gemma E4B, 4.87× the vLLM reference; 22 of 33 runs yield verified systems, and 13 exceed the strongest baseline." Claude Opus 5.5 leads on Qwen3.5 9B (4.40) and on Qwen3.8 27B INT4 (2.64). — [HTML abstract, §4.2, Table 1](https://arxiv.org/html/2611.06841)
- **Dev-to-final generalisation failure.**
  - In an Opus 5.5 run on Qwen3.8 27B INT4, the score rose from 2.20 to 2.99 in development. "In the final replay, the same implementation's qualified share falls from 76.0% to 16.8% and its score to 0.48."
  - "the development draw lies near the fourth percentile of initial stream availability, while the final draw is near the median". The CPU scan over 128 seeds "takes only 7.71 seconds". — [HTML §4.4; App. §10.5](https://arxiv.org/html/2611.06841)
- **Measurement-window sensitivity.** "300-second windows average 1.42–1.70× the 1,800-second scores, versus 1.04–1.21× at 900 seconds". Extending 300 s → 1,800 s lowers the across-seed CV from 0.37 to 0.19, for one system. — [HTML §4.6](https://arxiv.org/html/2611.06841)
- **Cost per run.** Agent API costs per run reach USD 126.98 (Kimi K3 on Qwen 9B) and USD 119.79 (GPT 6 Astra on Gemma), at OpenRouter rates. — [HTML App. §10.1 Table 3](https://arxiv.org/html/2611.06841)
- **No classical-search baselines.** I found no comparison to BO, random or grid search of the concurrency knob in the text I read. Baselines are SGLang v0.5.19 and vLLM v0.28.0 at their calibrated concurrency. — [HTML §4.1, App. §6](https://arxiv.org/html/2611.06841)
- **Limitations.** "Repeated agent runs and replays are needed to separate agent variability from workload variability." "Closed-loop replay differs from open-loop production demand". — [HTML Limitations](https://arxiv.org/html/2611.06841)

### Inferences
- **What ServerBench pre-empts.** CapacityBench can no longer claim to be the first agent benchmark scored on cost efficiency under latency SLOs with held-out workload seeds. ServerBench has that framing, from a well-known systems lab (Beidi Chen's group at CMU), with 11 models.
- **What CapacityBench can still claim** that ServerBench lacks:
  - an **exact optimal reference**, which makes "fraction of optimal cost" an absolute score rather than a ratio to baselines;
  - **chance-constrained pass/fail** over multiple held-out traces;
  - a **capacity-planning / autoscaling decision space** (GPU type, warm pool, buffer, max containers, scaledown window, batching wait), with cold-start and idle-spend trade-offs that ServerBench's fixed-allocation, closed-loop design does not have;
  - **cheap, deterministic, reproducible grading** (seconds of CPU, against 8 GPU-hours per run);
  - a **one-shot reasoning condition** and an **overclaim (calibration) metric**;
  - many runs and epochs per model, against one run per pair.
- **Complement or competitor?** ServerBench measures "can agents build the engine"; CapacityBench measures "can agents choose the deployment". A paper could pitch CapacityBench as the operations-side complement.
- **Evidence for CapacityBench's design choices.**
  - The 4th-percentile anecdote is strong, citable evidence for held-out traces and chance constraints.
  - The window-sensitivity result supports CapacityBench's 60 s warm-up and fixed-window disclosures.
- **What to adopt.**
  - A "dev-trace percentile" diagnostic: where the visible dev trace falls in the distribution of trace difficulty.
  - Report window and seed sensitivity.
  - Consider ServerBench's verification framing, for disclosure.

### Gaps
- The exact time and date of the 8-hour budget accounting is not needed. More importantly, I could not determine whether any ServerBench run used the Modal backend for the scored replays, or only for development. The text says only that Harbor "supports container or Modal backends".
- No venue is stated.

---

## 3. A2Optimizer (arXiv 2611.36831): what it does, and how much it overlaps

### Takeaway
A2Optimizer is a **systems paper, not a benchmark**. It cuts the *wall-clock time* a single Claude Opus 5.5 coding-agent loop needs to optimise vLLM serving, by using a calibrated simulator (A2Sim) as a surrogate for GPU benchmarking. Its features:
- it co-optimises configuration *and code* (kernels, scheduler) for 4 large MoE/LLM models on one 8× H100 node;
- its objective is per-GPU throughput across concurrency levels, with p50 TTFT ≤ 10 s;
- there is no cost or autoscaling dimension, no held-out workload, no optimal reference and no multi-model agent comparison.

Overlap with CapacityBench: **low**. It is relevant mainly as related work on agents-plus-simulator loops and as a model for reporting simulator error against hardware (MAPE).

### Cited Findings
- **Identity.** 15 authors: T. Lee, K. Jeun, H. Kim, J. Kim, G. Park, B. Shin, S. Lee, W. Ryu, S. Lee, D. Woo, W. Park, M. Kim, B. Park, D. Lee and M. Rhu. Affiliations are **not shown** on the abs page or in the HTML text I retrieved. v1, 27 Nov 2026, submitted by Gunho Park; no comments or venue. The authors describe themselves as operating "production serverless LLM endpoints" ("which we use in production to optimize our serverless LLM endpoints"). — [arXiv abs](https://arxiv.org/abs/2611.36831); [HTML §1, §3.6](https://arxiv.org/html/2611.36831)
- **Problem.** Time-to-efficiency is "the optimization time needed to bring a new deployment to such a competitive, hardware-validated operating point". — [HTML §1](https://arxiv.org/html/2611.36831)
- **Motivating measurement.** "In a 24-hour agent-driven optimization run on an 8× H100 server, benchmarking alone occupied the server for 18.8 hours, nearly 80% of the run". In the baseline synchronous loop a candidate slot "remains idle for the remaining 449 minutes, i.e., 89% of the time". — [HTML §2.3–2.4](https://arxiv.org/html/2611.36831)
- **Knobs.**
  - Configuration candidates: parallelism (TP, PP, DP, EP, decode context parallelism), batching limits, KV-cache capacity and offloading, chunked prefill, prefix caching, speculative decoding, and kernel backends.
  - Kernel and engine candidates are code changes.
  - Host-side overhead is the one aspect A2Sim does *not* model (Table 1).
  - GPU type, replicas, autoscaling and cold starts are not in scope. — [HTML §3.2 Table 1](https://arxiv.org/html/2611.36831)
- **Agents.** "the orchestrator and the coders are Claude Code agents backed by Claude Opus 5.5 with high reasoning effort". There is a single agent model and no model comparison. — [HTML §4](https://arxiv.org/html/2611.36831)
- **Configuration search.** It is **not** an agent choice. It is a fixed two-stage procedure: one-factor-at-a-time screening, then an exhaustive cross-knob search over the surviving values in A2Sim. The authors note that "Ten knobs with four values each… already yield over a million configurations, which at four minutes per simulated sweep amounts to several years of CPU time". — [HTML §3.3](https://arxiv.org/html/2611.36831)
- **Workloads and objective.**
  - AgentX traces for GLM-5.3-Flash, DeepSeek-V4.1-Flash and Qwen3.8-Flash-Next; ShareGPT for GPT-OSS-120B.
  - The same workload is used to optimise and to report. I found no held-out split.
  - Objective: "per-GPU output-token throughput against interactivity across these concurrency levels… every operating point must keep the p50 TTFT within 10 s"; α = 0.5%. — [HTML §4](https://arxiv.org/html/2611.36831)
- **Headline results.**
  - Time-to-efficiency shortened "by 1.1–15.1× (a geometric mean of 3.9×)".
  - After 24 h, per-GPU throughput is 1.06–1.11× and interactivity 1.04–1.38× higher than the baseline loop.
  - GSM8K and MMLU scores are within 0.23 points. — [HTML §5.1](https://arxiv.org/html/2611.36831)
- **Simulator error.** The "MAPE of the per-GPU throughput that A2Sim predicts before each calibration rises only slightly, from 6.0% at K=4 to 7.3% at K=16". At K=8, escalated candidates that A2Sim could not model "together account for 42% of the per-GPU throughput gain of the run". — [HTML §5.2](https://arxiv.org/html/2611.36831)
- **No classical baselines.** The text contains no comparison with Bayesian optimization, random search or Vidur-Search. The only comparison is with the "baseline loop", the same agents benchmarking every candidate on GPUs. — [HTML §4 "Compared systems"](https://arxiv.org/html/2611.36831)
- **ServerBench as related work.** A2Optimizer cites ServerBench as "have agents construct serving systems… judged by the serving performance that the agents finally reach rather than by the time needed to reach it". — [HTML §6](https://arxiv.org/html/2611.36831)

### Inferences
- **It does not pre-empt CapacityBench.** It neither evaluates models nor grades configuration choices against an optimum. Its strongest relevance is a cautionary data point. A calibrated, profile-driven simulator still misses aspects that matter: unmodelled host-side overhead drove 42% of the gain in one run. This parallels CapacityBench's synthetic-latency-scale limitation and supports reporting simulator assumptions as a validity threat.
- **What to cite.** Cite it in related work as "agent plus serving-simulator loops for optimisation". Adopt its reporting style for simulator fidelity (MAPE against hardware) if CapacityBench calibrates its simulator against real Modal runs.
- **Who wrote it.** The Rhu reference (vTrain, MICRO 2024, by Bang, …, Rhu) and the self-description as a NeoCloud-style provider suggest a Korean academic-industry collaboration. **This is an inference; the affiliations are not stated in the retrieved text.**

### Gaps
- Affiliations are unknown from the retrieved text. The PDF title page was not checked.
- No venue is stated.

---

## 4. arXiv 2610.16067, "When Agent Evaluation Becomes Unreliable: An Empirical Study of Oracle Failures and Configuration-Dependent Measurement in an LLM Agent Benchmark"

### Takeaway
This paper is **not about serving or capacity planning at all**. It is a single-author software-engineering audit of the **τ-bench** agent harness.
- **"Oracle failures"** means defects in the benchmark's *reward function* (the test oracle). It reset the environment database to compute the reference hash and never restored it, so a post-session scorer read the reference state. Success was inflated from 65.5% to 94.3%, and the top of the agent ranking was reordered.
- **"Configuration-dependent measurement"** means that harness settings, such as the language of the user simulator and of the agent's policy, tool descriptions and error strings, change trajectory-collapse rates. In one case the direction reversed across task domains.

Overlap: **low**. It is a methodological **ally**, not a competitor. It neither pre-empts nor contradicts CapacityBench's latency-sensitivity finding. It supports the general claim that evaluation apparatus parameters can move agent rankings. CapacityBench's "oracle" is a different concept: an optimal-config reference, not a reward function.

### Cited Findings
- **Identity.** Sole author Junjie Chen; categories cs.SE (primary) and cs.AI. v1 12 Oct 2026, v2 21 Oct 2026, v3 26 Nov 2026. The v3 comments say it cites prior upstream reports (τ-bench PR #89, issue #92), narrows the contribution claims, and adds a pre-registered follow-up ablation. The Declarations say "No funding was received". No venue is listed. — [arXiv abs](https://arxiv.org/abs/2610.16067); [HTML Declarations](https://arxiv.org/html/2610.16067)
- **Oracle-integrity method.** It uses "five state-integrity invariants and three controls" and a fault-injection battery of "seven defect classes" realised as 21 variants on 3 targets. It "detects 54/57 separable target–variant combinations and 56/63 overall; the sole cross-target miss is G5b_exception_swallow". — [HTML abstract, §4.1, Table 3](https://arxiv.org/html/2610.16067)
- **The defect.** "the benchmark's Env.calculate_reward() resets the environment database to build a ground-truth hash and never restores it". On 4,320 episodes, "database passes fall from 4,194 to 2,883… and success from 94.3% to 65.5%". — [HTML §1 Contributions, §4.1](https://arxiv.org/html/2610.16067)
- **Ranking reorder (Table 4).**
  - DeepSeek-V4.1-Flash goes from 98.0% to 64.4% (rank 1 → 3), and Qwen3.7-Plus from 97.7% to 73.1% (rank 2 → 1).
  - Per-agent Δ ranges from −23.98 to −33.61 pp.
  - "the archived comparison never resolved a leader", and under the corrected labels "the state-corrected top two are not separated either". — [HTML §4.1 Table 4](https://arxiv.org/html/2610.16067)
- **Configuration dependence.**
  - A per-component localisation ablation over 3,240 episodes. Localising the tool descriptions alone moves collapse by −9.17 pp [−11.61, −6.73] against the English baseline of 9.81%.
  - "the effects do not combine additively".
  - "The sign of the effect does not survive a change of task domain". — [HTML §4.2 Table 6; abstract](https://arxiv.org/html/2610.16067)
- **Statistical candour.** "our own power analysis puts a contrast of 1.11 pp at 17% power in this design"; "a low-power design that reaches significance tends to overstate the effect it has found". — [HTML §4.2](https://arxiv.org/html/2610.16067)
- **Framing quote.** "the language of the apparatus is a configuration parameter of the measurement rather than a property of the model… A score table that reports neither the trajectory-collapse rate nor the configuration it was taken under is reporting less than it appears to." — [HTML §7](https://arxiv.org/html/2610.16067)
- **Portability boundary.** "the method did not transfer to an independent benchmark". The other framework (AppWorld probes are mentioned) "materialises a reference episode only inside its own run loop". — [HTML §4.3, abstract](https://arxiv.org/html/2610.16067)
- **Practices.** Pre-registration (protocol SHA-256 8dfb69cf…), a deviation log, and an offline replication package that "recomputes every reported statistic offline… with no model calls". It uses task-clustered intervals, t(G−1) with G = 30 tasks. — [HTML §3.3, §3.6, §3.7](https://arxiv.org/html/2610.16067)

### Inferences
- **Does it pre-empt CapacityBench's sensitivity finding?** No. Its configuration effects concern harness language and a grading bug in τ-bench, not simulator physics.
- **It supports the finding's framing.** CapacityBench's +45 ms result can be written up the same way: "simulator latency scale is a configuration parameter of the measurement; the Opus–Haiku ordering is configuration-dependent". This paper is a citable precedent showing that apparatus parameters reorder agent rankings, and that such findings should be reported as boundaries, not reversals. That matches CapacityBench's existing wording ("no longer detectable; inconclusive, not a reversal").
- **What to adopt.**
  1. Oracle-integrity tests for CapacityBench's own grader and oracle: fault-inject known defects into `sim` and `grade` and confirm the test suite catches them, plus known-answer controls. CapacityBench's `test_pruned_equals_exhaustive` and `test_lower_bound_valid` are already in this spirit.
  2. Task-clustered confidence intervals and a power analysis for the model-ranking claims.
  3. A frozen replication package that recomputes every statistic offline. CapacityBench's hashed traces and `report.py` reproduction already match this.
- **A naming risk.** CapacityBench's use of "oracle" for the optimal config could be confused with this paper's "test oracle". A paper should say explicitly "oracle = optimal reference configuration".

### Gaps
- I did not read §6.2 onward (most of Threats to Validity) or the references.
- No venue is stated. A cs.SE-style paper might target, for example, an SE journal; that is not stated, so I make no claim.

---

## 5. Cross-paper verdict: what CapacityBench can still claim, and what it should cite or adopt

### Takeaway
None of the four papers evaluates LLM agents choosing a **serverless autoscaling and batching deployment config** for a **non-LLM batched endpoint**, graded against an **exact, chance-constrained, cost-minimising oracle on held-out traffic traces**, with a **no-tools one-shot condition** and an **overclaim metric**. That combination remains unclaimed by these papers.

The surrounding ground is now occupied:
- economic SLO-qualified objectives with held-out seeds and many models (ServerBench);
- agent-plus-simulator config search scored against an exhaustive simulator optimum and BO (NoeVera);
- agent-plus-simulator optimisation loops (A2Optimizer);
- apparatus-dependent rankings (2610.16067).

So CapacityBench's novelty has to rest on the specific decision space, the exact chance-constrained oracle and the generalisation and calibration measurements, not on "agents plus serving plus cost" in general.

### Cited Findings
- **Per-paper overlap summary.**
  - NoeVera: medium-low. Shared elements are exhaustive-simulator optimum and comparison with BO, random and grid search. Its objective is throughput, it has 4 scenarios and no held-out traffic, and it is a system rather than a benchmark. — [2611.29255 §4.1](https://arxiv.org/html/2611.29255)
  - ServerBench: medium. Shared elements are cost-per-GPU-dollar under SLOs, held-out seeds, Modal-capable sandbox and 11 models. Its agents write code, its GPU is fixed, it has no optimal reference and no autoscaling. — [2611.06841 §3–§4](https://arxiv.org/html/2611.06841)
  - A2Optimizer: low. It is a time-to-efficiency systems paper with one agent model and no benchmark. — [2611.36831 §4–§5](https://arxiv.org/html/2611.36831)
  - 2610.16067: low (methodological ally). It audits τ-bench's reward oracle and harness configuration. — [2610.16067 §4](https://arxiv.org/html/2610.16067)
- **Empirical hooks CapacityBench can cite.**
  - Generic agent with simulator is worse than random search: ReAct+V 15 vs random 12 median calls-to-5%. — [2611.29255 Table 1a](https://arxiv.org/html/2611.29255)
  - Dev-draw overfitting: qualified share 76.0% → 16.8%. — [2611.06841 §4.4](https://arxiv.org/html/2611.06841)
  - Simulator understates gaps 3–4×. — [2611.29255 §4.1](https://arxiv.org/html/2611.29255)
  - Unmodelled host overhead drove 42% of the gain. — [2611.36831 §5.2](https://arxiv.org/html/2611.36831)
  - An apparatus bug reorders rankings. — [2610.16067 Table 4](https://arxiv.org/html/2610.16067)

### Inferences
- **What CapacityBench must add to survive review against these papers:**
  1. Classical-search baselines at a matched 8-query budget in `loadtest` mode (random, BO, a tuned heuristic), reported as regret or calls-to-ε. NoeVera has set this expectation.
  2. A small real-Modal validation of simulator rankings (Spearman ρ, MAPE), in the style of NoeVera's and A2Optimizer's fidelity reporting. Without it, the +45 ms fragility result invites "the simulator is not realistic".
  3. A clear positioning as the *deployment and capacity-planning* complement to ServerBench (building the engine) and NoeVera and A2Optimizer (engine-config tuning).
  4. A grader-integrity section (fault injection, known-answer controls) that borrows 2610.16067's vocabulary.
- **Venue fit.**
  - For a workshop (for example, a NeurIPS or ICLR workshop on agent evaluation or ML systems), the existing design plus these comparisons is plausibly enough.
  - For a main-track Datasets & Benchmarks paper, the 24-task, 6-model scale is small next to ServerBench (11 models) and NoeVeraBench (72 tasks). The ranking-fragility result would need either more tasks and models or real-hardware grounding.
  - This is my judgement, not a sourced fact.

### Gaps
- These four were the only papers in scope. I did not search for other preprints, such as Vidur-Search follow-ups, "Optimizing deployment configurations for LLM inference" (MLSys 2026, which A2Optimizer cites), or serverless autoscaling benchmarks. The overlap verdicts hold only relative to these four.
- No venue or acceptance status could be found for any of the four. All are arXiv-only as of the fetched pages.

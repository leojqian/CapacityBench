# Agent benchmarks for cloud, DevOps, SRE, AIOps and systems configuration: prior and concurrent work relevant to CapacityBench

Scope: agent/LLM benchmarks and LLM-based systems for infra/ops, with focus on any work that grades **cost-efficiency, SLO-constrained provisioning, autoscaling, or serving/performance configuration** rather than functional correctness. Search date 2026-12-22. Sources: arXiv API search (many queries), web search, arXiv HTML of ServerBench. Dates are arXiv first-submission dates unless stated. "Unverified" means I could not confirm from a primary source in this session.

## Q1. What agent benchmarks exist for cloud/DevOps/SRE/AIOps/IaC/terminal, and what do they grade?

### Takeaway
The infra-agent benchmark space is crowded (15+ benchmarks, several at ICML/NeurIPS/ICLR), but almost all of them grade **functional correctness** (a fault is fixed, the root cause is named, the YAML or Terraform passes tests, a deployment becomes ready). None of the ops/SRE/IaC benchmarks I found grades cost against an optimal reference under an SLO. The ones that do grade performance or cost are the 2026 wave of **LLM-serving optimization** benchmarks (ServerBench, InferenceBench, AutoTuneBench, Φ-Bench, ISO-Bench), covered in Q2.

### Cited Findings
**SRE / AIOps / incident benchmarks (functional correctness):**
- **AIOpsLab** (Microsoft; arXiv 2501.06706, Jan 2025). A framework that deploys microservices, injects faults, generates workloads and exports telemetry to evaluate agents on detection, localization, RCA and mitigation. It grades task success, not cost. An earlier vision paper appeared at SoCC '24. — [arXiv](https://arxiv.org/abs/2501.06706); [MSR blog](https://www.microsoft.com/en-us/research/blog/aiopslab-building-ai-agents-for-autonomous-clouds/). Venue: MLSys 2025 from memory only; I could not confirm it in proceedings (**unverified**).
- **ITBench** (IBM et al.; arXiv 2502.05352, Feb 2025; **ICML 2025**, PMLR v267, oral). 94 scenarios across SRE, CISO and FinOps. The preprint reports 13.8% resolved for SRE, 25.2% for CISO and 0% for FinOps. The ICML version reports FinOps anomaly-detection F1 of 0.35 and 25.8% resolution on non-AD FinOps tasks. Its FinOps tasks are "identify and resolve cost overruns and anomalies": cost diagnosis, not SLO-constrained provisioning against an optimum. — [arXiv](https://arxiv.org/abs/2502.05352); [PMLR](https://proceedings.mlr.press/v267/jha25a.html); [ICML oral](https://icml.cc/virtual/2025/oral/47199); [GitHub](https://github.com/itbench-hub/ITBench)
- **STRATUS** (arXiv 2506.02009, May 2025). A multi-agent SRE system evaluated on AIOpsLab/ITBench. It is a system, not a benchmark. — [arXiv](https://arxiv.org/abs/2506.02009)
- **SREGym** (arXiv 2605.07161, May 2026). A live benchmark of 90 SRE problems with fault and noise injectors (metastable and correlated failures). It grades diagnosis and mitigation. — [arXiv](https://arxiv.org/abs/2605.07161)
- **Cloud-OpsBench** (arXiv 2603.00468, Feb 2026). 754 runtime-verified RCA cases over 57 fault types, replayed from state snapshots. It grades RCA accuracy plus evidence closure (11 LLMs; best JRA 0.78). — [arXiv](https://arxiv.org/abs/2603.00468)
- **MicroRemed** (arXiv 2511.01166, Nov 2025). Benchmarks LLMs on microservice remediation. — [arXiv](https://arxiv.org/abs/2511.01166)
- **Multi-dataset benchmark for microservice failure diagnosis** (arXiv 2606.29193, Jun 2026). A process-oriented RCA benchmark. — [arXiv](https://arxiv.org/abs/2606.29193)
- **"Why Do AI Agents Systematically Fail at Cloud RCA?"** (arXiv 2602.09937, Feb 2026). A failure analysis. — [arXiv](https://arxiv.org/abs/2602.09937)
- **OpsEval** (arXiv 2310.07637, Oct 2023). 7,184 multiple-choice and 1,736 QA items on IT operations. It tests knowledge, not agents. — [arXiv](https://arxiv.org/abs/2310.07637)
- **Context-aware cloud anomaly detection benchmark** (arXiv 2508.01844, Aug 2025). — [arXiv](https://arxiv.org/abs/2508.01844)

**Infrastructure / DevOps / deployment agents (functional correctness):**
- **InfraBench** (arXiv 2608.11234, Jul 2026). Infrastructure agents across container, VM and bare-metal. 12 seed tasks, 18 agent-model configurations, 3 attempts each; verifiers separate functional repair from durability and cleanup. Pass rates are 91.5% for repair, 80.9% for durability and 38.9% for cleanup. It plans 40–60 tasks. — [arXiv](https://arxiv.org/abs/2608.11234)
- **DevOps-Gym** (arXiv 2601.20882, Jan 2026; listed as an **ICLR 2026** poster). 700+ tasks from 30+ Java/Go projects covering build/config, monitoring, issue resolving and test generation. — [arXiv](https://arxiv.org/abs/2601.20882); [ICLR](https://iclr.cc/virtual/2026/poster/10008611)
- I found no benchmark named "devops-bench". The closest by name is DevOps-Gym. The authors' citation should be checked. — [search result](https://arxiv.org/abs/2601.20882)
- **FDE-Bench (deployment environment configuration)** (arXiv 2609.27571, Sep 2026). 136 Docker, Compose and Kubernetes deployment-config tasks, in greenfield and repair modes, graded by four gated binary check layers (build, readiness, behavior, spec conformance) with no LLM judge. Seven models resolve 52.9–75.0%. A NeurIPS 2026 virtual page for an "FDE-Bench: Evaluating LLM Agents for Deployment Environment Configuration" appeared in search, so the track and acceptance are **unverified**. It does not grade cost or latency. — [arXiv](https://arxiv.org/abs/2609.27571); [NeurIPS page](https://neurips.cc/virtual/2026/160057)
- **"Coding Agents Are Guessing"** (arXiv 2607.02294, Jul 2026). Action-boundary violations on underspecified DevOps instructions. — [arXiv](https://arxiv.org/abs/2607.02294)
- **Terminal-Bench 2.0** (arXiv 2601.11868, Jan 2026). 89 hard CLI tasks, each with a human-written solution and tests; frontier agents score under 65%. TB 2.1 repairs about 30% of tasks (arXiv 2611.08417). Its venue (ICLR 2026) is **unverified**. — [arXiv](https://arxiv.org/abs/2601.11868); [TB2.1 audit](https://arxiv.org/abs/2611.08417)

**Cloud configuration / IaC generation (static correctness via unit tests or intent specs):**
- **CloudEval-YAML** (arXiv 2401.06786, Nov 2023). 1,011 hand-written Kubernetes and cloud YAML problems with unit tests; 12 LLMs. MLSys 2024 from memory (**unverified**). — [arXiv](https://arxiv.org/abs/2401.06786)
- **IaC-Eval** (**NeurIPS 2024 Datasets & Benchmarks**). 458 Terraform/AWS scenarios with intent specs; GPT-4 pass@1 19.36%. — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f26b29298ae8acd94bd7e839688e329b-Abstract.html); [GitHub](https://github.com/autoiac-project/iac-eval)
- **Multi-IaC-Eval** (arXiv 2509.05303, Aug 2025; AWS). CloudFormation, Terraform and CDK generation and mutation. — [arXiv](https://arxiv.org/abs/2509.05303)
- **SWE-InfraBench** (arXiv 2606.05249, Jun 2026). AWS CDK edit tasks from real repos; best model 34%. — [arXiv](https://arxiv.org/abs/2606.05249)
- **ACE-Bench** (arXiv 2604.09564, Feb 2026). Azure SDK usage correctness, execution-free. — [arXiv](https://arxiv.org/abs/2604.09564)
- **LLM misconfiguration detection for AWS serverless (SAM)** (arXiv 2411.00642, Nov 2024). — [arXiv](https://arxiv.org/abs/2411.00642)

**Optimization-reasoning benchmarks (methodological analogs: graded against a solver optimum):**
- **ConstraintBench** (arXiv 2602.22465, Feb 2026). 200 tasks across 10 OR domains with Gurobi-verified optima; 6 frontier models. The best feasibility is 65%, yet feasible answers reach 89–96% of the optimal objective, and no model exceeds 30.5% joint feasibility-and-optimality. — [arXiv](https://arxiv.org/abs/2602.22465)
- **OPT-Engine** (arXiv 2601.19924, Jan 2026). 10 OR problem classes with controllable complexity, from LP to MIP. — [arXiv](https://arxiv.org/abs/2601.19924)
- **R-ConstraintBench** (arXiv 2508.15204, Aug 2025). RCPSP scheduling instantiated as data-center migration. — [arXiv](https://arxiv.org/abs/2508.15204)

**Misattribution in the authors' list:**
- **MAServeBench** (arXiv 2610.40293, Oct 2026) is **not an agent evaluation**. It benchmarks LLM serving systems and hardware on multi-agent workloads, using traces for replay. Cite it as a serving-workload benchmark, not as an agent benchmark. — [arXiv](https://arxiv.org/abs/2610.40293)

### Inferences
- The "first to grade cost, not correctness, in infra-agent evals" framing is **true for the ops/SRE/IaC/DevOps cluster**. ITBench's FinOps is the only cost-themed slice, and it is about anomaly diagnosis.
- These benchmarks are typically much larger than CapacityBench's 24 tasks: 89–1,011 tasks, often with live environments. A reviewer at a D&B track will compare sizes. InfraBench (12 tasks) and ServerBench (3 deployments) show that small task counts get onto arXiv, but I found no evidence of a top-venue main-track acceptance at that size.
- ConstraintBench's finding (feasibility is the bottleneck; feasible answers are near-optimal) parallels CapacityBench's finding that agents which pass are near-optimal cost rather than over-provisioning. This is a supporting citation, and it also lowers the surprise of the CapacityBench result.

### Gaps
- I could not confirm the venues of AIOpsLab (MLSys 2025?), CloudEval-YAML (MLSys 2024?), Terminal-Bench 2.0 (ICLR 2026?) or FDE-Bench (NeurIPS 2026, which track?).
- I could not identify the exact "devops-bench" the authors cite.
- I did not find a Kubernetes-specific "KubeBench" agent benchmark. CloudEval-YAML and FDE-Bench cover Kubernetes configuration correctness.

## Q2. Is there prior or concurrent work (2024–Dec 2026) that evaluates LLMs/agents on capacity planning, autoscaling, FinOps, right-sizing, or serving-config selection?

### Takeaway
Yes, partially, and it is recent (May–Nov 2026). **ServerBench (Nov 2026)** is the closest concurrent work and the main novelty threat. It grades coding agents on latency-SLO-qualified value per GPU dollar on held-out seeds across 11 models. However, it grades **code-level serving design on fixed hardware with real replays and no optimal oracle**. It has no GPU choice, replica or autoscaling knobs, or serverless cold-start/idle-spend trade-offs. **InferenceBench**, **AutoTuneBench** and the **BatchBench** position paper are the next closest. I found no published benchmark that grades agents on **SLO-constrained serverless provisioning/autoscaling configuration against an exact cost-optimal oracle**. That specific combination still appears open, though the gap is narrow and closing.

### Cited Findings
- **ServerBench** (Zhong, ..., Beidi Chen; arXiv 2611.06841, **2026-11-04**, cs.AI, no venue stated). The details are:
  - Coding agents design complete, specialized LLM serving systems. The objective is "dollars per dollar": latency-qualified token value per dollar of GPU cost.
  - It has 3 model-hardware deployments (Gemma E4B on 1×L40, Qwen3.5 9B on 2×L40, Qwen3.8 27B INT4 on 2×L40) and 11 agent models, giving 33 runs. Each run has an 8-hour development budget and a 1,800 s final real replay.
  - Dev and final seeds are disjoint (held-out). Latency SLOs are p90 TTFT/TPOT targets taken from the SGLang cookbook config. The baselines are vLLM and SGLang.
  - There is **no oracle**. GPU allocation is **fixed** by the task. Agents write code (scheduling, batching, memory, kernels) and choose concurrency. Replicas and autoscaling are not mentioned.
  - Sonnet 5.5 reaches 2.97, which is 4.87× the vLLM reference. 22 of 33 runs are verified and 13 beat the strongest baseline. It cites ISO-Bench, Φ-Bench, SWE-Serve, InferenceBench, KernelBench, MLPerf and ADRS, and no config-tuning benchmark.

  — [arXiv abstract](https://arxiv.org/abs/2611.06841); [arXiv HTML](https://arxiv.org/html/2611.06841v1)
- **InferenceBench** (Yeon, Rank, Andriushchenko; arXiv 2607.20468, May 2026). The agent deploys an OpenAI-compatible server on one H100 within 2 hours across 4 scenarios (prefill latency, decode latency, throughput, balanced); 15 agent configurations. Agents beat naive PyTorch by up to 8.08× and default vLLM by 4.05×, but **fall below a simple hyperparameter search (11.53×)**. Agents "test only a few distinct configurations". It measures speed, not cost under an SLO. — [arXiv](https://arxiv.org/abs/2607.20468)
- **AutoTuneBench** (Li Chen; arXiv 2609.18123, Sep 2026). A measurement protocol and benchmark for agent auto-tuning of vLLM/SGLang and kernels. It has pre-registered readouts, anti-cheat checks outside the agent's modification surface, paired-seed statistics and a 5% coefficient-of-variation cap. It shows a speedup of 10.6× against a naive baseline but 2.03× against an honest one. Its methodology is close in spirit to CapacityBench's pre-registration, but it measures speed and has no cost/SLO oracle. — [arXiv](https://arxiv.org/abs/2609.18123)
- **Φ-Bench** (arXiv 2609.10226, Sep 2026). 85 tasks from real LLM training and inference codebases, from kernel completion to repo-wide end-to-end optimization; the best model (Claude Opus 5) scores 36.53%. It grades correctness and speed, not provisioning cost. — [arXiv](https://arxiv.org/abs/2609.10226)
- **ISO-Bench** (arXiv 2602.19594, Feb 2026). 54 vLLM/SGLang optimization tasks from merged PRs, using hard (execution) and soft (LLM-judge) metrics. — [arXiv](https://arxiv.org/abs/2602.19594)
- **SWE-Serve** (arXiv 2609.26777, Sep 2026). 53 SGLang production-feature tasks; best configuration 75% pass@1. It grades functional correctness with performance gates. — [arXiv](https://arxiv.org/abs/2609.26777)
- **BatchBench (autoscaling)** (arXiv 2605.12272, May 2026). A **position paper with no empirical results**. It proposes a benchmark that puts rule-based, learned and **LLM-agent autoscalers** on equal footing for big-data batch processing. It specifies five axes (cost, SLA attainment, responsiveness, thrash, interpretability) and first-class LLM inference-cost accounting, and promises an empirical paper and code. This shows others recognize the gap and intend to fill it. — [arXiv](https://arxiv.org/abs/2605.12272)
- **ITBench FinOps** (ICML 2025). Cost overruns and anomalies; 0% resolved in the preprint, AD F1 0.35 in the ICML version. It is diagnosis, not provisioning. — [PMLR](https://proceedings.mlr.press/v267/jha25a.html)
- **FinOps Agent** (IBM; arXiv 2510.25914, Oct 2025). An agent that consolidates billing data and makes optimization recommendations, evaluated with custom metrics on open and closed LLMs. It has no SLO-constrained optimum. — [arXiv](https://arxiv.org/abs/2510.25914). Follow-up: **FinOps over GraphQL** (arXiv 2612.22973). — [arXiv](https://arxiv.org/abs/2612.22973)
- **AgentCARD / "Specialize Roles, Mix Deployments"** (arXiv 2606.20629). Cost–accuracy frontier of agent teams across API and self-hosted deployment. It evaluates the agents' own cost, not their ability to provision. — [arXiv HTML](https://arxiv.org/html/2606.20629)
- **Database knob tuning with LLMs** is an older adjacent line of "LLM picks performance config". "Is LLM Good at Database Knob Tuning?" (arXiv 2408.02213, Aug 2024) is a comprehensive experimental evaluation; others include MCTuner (2509.06298), PLRTune (2606.14312) and BCTuner (2605.23280). — [arXiv 2408.02213](https://arxiv.org/abs/2408.02213); [MCTuner](https://arxiv.org/abs/2509.06298); [PLRTune](https://arxiv.org/abs/2606.14312); [BCTuner](https://arxiv.org/abs/2605.23280)

### Inferences
- **The novelty claim must be narrowed.** "First eval of agents on cost-efficient LLM serving under SLOs" is false after ServerBench (Nov 2026). A defensible claim is: "first benchmark grading agents on **deployment/provisioning configuration** (hardware choice, batching, replica floor/buffer/ceiling, scale-down) for **serverless** inference under a chance-constrained SLO, scored against an **exact cost-optimal oracle** on held-out traffic, with **deterministic, cheap (CPU-only) grading**."
- These are CapacityBench's real differentiators from ServerBench, InferenceBench and AutoTuneBench:
  1. An exact oracle, giving a normalized optimality gap instead of a ratio to vLLM/SGLang defaults.
  2. The provisioning and autoscaling knob space, including serverless idle-spend/cold-start trade-offs, which none of them cover.
  3. Deterministic, reproducible simulation, so that grading costs nothing and needs no GPU.
  4. A pre-registered hypothesis design.
- Their weaknesses relative to those benchmarks:
  1. Synthetic, simulator-graded latency. ServerBench uses real replays, and the authors' own A9 sensitivity disclosure shows H5 is not robust to latency-scale shifts.
  2. A small grid that can be searched exhaustively, so a reviewer will ask why an agent is needed rather than a 10-line search (InferenceBench's "hyperparameter search beats agents" finding makes this question salient).
  3. 24 tasks.
- InferenceBench's finding that agents beat defaults but lose to simple search is the same axis as CapacityBench's oneshot-vs-loadtest gap. CapacityBench could test it directly: give the agent the same 8-load-test budget that a random or Bayesian search gets, and compare.
- BatchBench signals that an empirical autoscaling-agent benchmark may appear soon, which argues for posting on arXiv quickly.

### Gaps
- I did not read the full text of InferenceBench, AutoTuneBench or BatchBench. Task counts beyond the abstracts are unverified.
- I found no OpenReview submissions under review for ICLR 2027 or MLSys 2027 that match "agent capacity planning benchmark". That search was not exhaustive, since OpenReview is not well indexed by web search.
- I could not find any Modal-, Lambda- or Cloud Run-specific agent configuration benchmark. Absence of evidence is not conclusive.

## Q3. LLM-based autoscalers and LLM agents for Kubernetes/serverless resource management (systems papers a reviewer would cite)

### Takeaway
A growing set of 2025–2026 systems papers put LLM agents in the provisioning and autoscaling loop (KAIROS right-sizing, ARBITER SLO remediation, Glia's AI-designed autoscaling, ADRS cloud scheduling). Alongside them, a large body of classical (non-LLM) SLO-aware LLM-serving autoscalers and capacity planners (Vidur-Search, inference-fleet-sim, SageServe, OpScale, WVA/llm-d, AIBrix) solve the CapacityBench problem directly. The non-LLM optimizers are the most important citations, because they define the oracle-style baseline a reviewer will compare against.

### Cited Findings
**LLM agents in the resource-management loop:**
- **KAIROS** (IBM/UIUC; arXiv 2612.08643, **2026-12-05**). A four-agent Kubernetes plugin, compatible with llm-d, that right-sizes agentic-workload pods through vertical autoscaling. It reads source code to predict demand and refines with monitoring. It saves 24.3% energy at low load and gives 1.16–2.19× job throughput. — [arXiv](https://arxiv.org/abs/2612.08643)
- **ARBITER** (arXiv 2607.19182, Jul 2026). A guarded agentic control plane for SLO-oriented Kubernetes remediation with a typed action interface; an LLM (Sonnet) planner is compared with HPA on DeathStarBench and Online Boutique. — [arXiv](https://arxiv.org/abs/2607.19182)
- **Agentic autoscaling via worker-pool orchestration** (Kumar, Verma, Buyya; arXiv 2609.14898, Sep 2026). — [arXiv](https://arxiv.org/abs/2609.14898)
- **Glia** (MIT; arXiv 2510.27176, Oct 2025). A multi-agent LLM workflow that designs request routing, scheduling and **auto-scaling** algorithms for a distributed GPU LLM-inference cluster at human-expert level, using a simulator and evaluation framework. — [arXiv](https://arxiv.org/abs/2510.27176)
- **ADRS: "Barbarians at the Gate"** (Berkeley; arXiv 2510.06189, Oct 2025) and **"Let the Barbarians In"** (arXiv 2512.14806, Dec 2025, 10 case studies). They use LLM evolution (OpenEvolve, GEPA, ShinkaEvolve) with simulator verifiers on multi-region cloud scheduling, MoE load balancing and other problems, reporting up to 50% cost reductions. They argue that systems performance problems "naturally admit reliable verifiers" (simulators plus workloads), which is the same premise as CapacityBench. — [arXiv 2510.06189](https://arxiv.org/abs/2510.06189); [arXiv 2512.14806](https://arxiv.org/abs/2512.14806)
- **AI-Driven Research for Databases** (arXiv 2604.06566, Apr 2026). — [arXiv](https://arxiv.org/abs/2604.06566)
- **Adaptive GPU allocation for multi-agent reasoning on serverless** (arXiv 2512.22149, Dec 2025). — [arXiv](https://arxiv.org/abs/2512.22149)

**Non-LLM SLO/cost optimizers for the same problem (oracle-style baselines):**
- **Vidur / Vidur-Search** (Microsoft; arXiv 2405.05465, May 2024; MLSys 2024 from memory, **unverified**). An LLM-inference simulator with under 9% latency error. Vidur-Search finds the cheapest deployment config that meets performance constraints in 1 CPU-hour versus 42K GPU-hours of deployment exploration. — [arXiv](https://arxiv.org/abs/2405.05465)
- **inference-fleet-sim** (arXiv 2603.16054, Mar 2026). M/G/c queueing plus discrete-event simulation to find the **minimum-cost fleet meeting a P99 TTFT SLO**, covering A10G, A100 and H100 and several topologies. This is almost exactly CapacityBench's oracle, without the agent. — [arXiv](https://arxiv.org/abs/2603.16054)
- **SLO-Guard** (arXiv 2604.17627, Apr 2026). A crash-aware vLLM autotuner under latency SLOs. It ties random search on best latency (p=0.84) and wins on budget consistency. — [arXiv](https://arxiv.org/abs/2604.17627)
- **SageServe** (Microsoft; arXiv 2502.14617, Feb 2025). Forecast-aware autoscaling for LLM serving. — [arXiv](https://arxiv.org/abs/2502.14617)
- **OpScale** (arXiv 2608.13499, Aug 2026). Operator-level provisioning and autoscaling; average GPUs drop from about 23 to about 11 while SLO attainment goes from about 97% to over 98%, versus AIBrix. — [arXiv HTML](https://arxiv.org/html/2608.13499v1)
- **WVA: global optimization control plane for llm-d** (IBM; arXiv 2603.09730, Mar 2026). — [arXiv](https://arxiv.org/abs/2603.09730)
- **AIBrix** (ByteDance; arXiv 2504.03648, Feb 2025). — [arXiv](https://arxiv.org/abs/2504.03648)
- **Predictive Kubernetes autoscaling for LLM serving under long startup delays** (arXiv 2609.20874, Sep 2026). — [arXiv](https://arxiv.org/abs/2609.20874)
- **Cross-model autoscaling for shared LLM serving** (arXiv 2609.29160). — [arXiv](https://arxiv.org/abs/2609.29160)
- **SLO-aware P/D resource allocation** (arXiv 2603.04716). — [arXiv](https://arxiv.org/abs/2603.04716)
- **Dilu** (serverless DL GPU elasticity; arXiv 2503.05130). — [arXiv](https://arxiv.org/abs/2503.05130)

### Inferences
- A systems reviewer at MLSys, SoCC or EuroSys will see the problem as already solved by optimizers (Vidur-Search, inference-fleet-sim) and will ask why it matters whether an LLM can do it. CapacityBench needs a crisp answer. One answer: agents are already being deployed to make these decisions (KAIROS, ARBITER, coding agents writing Modal configs), so measuring their reliability matters. Another: the eval measures reasoning under a natural-language spec with no access to the optimizer. Either way, CapacityBench should report agents-with-tools (an agent allowed to write and run a search) as a condition.
- The ADRS papers give CapacityBench a ready-made framing: simulator-verified systems tasks as agent evals. They are also the strongest citations for "simulators are acceptable verifiers".

### Gaps
- I did not check whether Glia or ADRS publicly release their autoscaling simulators as benchmarks. If they do, they would be closer competitors.

## Q4. Where were the closest benchmarks published, and how large were they?

### Takeaway
Top-venue infra-agent benchmarks so far are large, live-environment, correctness-graded suites: ITBench (ICML 2025 oral, 94 scenarios), IaC-Eval (NeurIPS 2024 D&B, 458 scenarios) and DevOps-Gym (ICLR 2026, 700+ tasks). The cost/performance-graded serving benchmarks (ServerBench, InferenceBench, AutoTuneBench, Φ-Bench, ISO-Bench, SWE-Serve) are mostly 2026 arXiv preprints with no venue confirmed yet. Their scale is 3–85 tasks with 8–15 models. CapacityBench's 24 tasks × 6 models × 3 epochs is within the range of those preprints, but below the confirmed top-venue D&B scale.

### Cited Findings
| Benchmark | Date / venue | Size | Graded on | Cost/SLO graded? | Optimal reference? |
|---|---|---|---|---|---|
| ITBench | Feb 2025; ICML 2025 oral | 94 scenarios (SRE/CISO/FinOps) | resolution, AD F1 | FinOps cost anomalies only | no — [PMLR](https://proceedings.mlr.press/v267/jha25a.html) |
| AIOpsLab | Jan 2025; MLSys 2025 (unverified) | framework, fault problems | detect/localize/RCA/mitigate | no | no — [arXiv](https://arxiv.org/abs/2501.06706) |
| IaC-Eval | NeurIPS 2024 D&B | 458 | Terraform intent spec | no | reference programs — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f26b29298ae8acd94bd7e839688e329b-Abstract.html) |
| CloudEval-YAML | Nov 2023; MLSys 2024 (unverified) | 1,011; 12 LLMs | unit tests | no | reference YAML — [arXiv](https://arxiv.org/abs/2401.06786) |
| DevOps-Gym | Jan 2026; ICLR 2026 | 700+ | tests | no | — [ICLR](https://iclr.cc/virtual/2026/poster/10008611) |
| Terminal-Bench 2.0 | Jan 2026; venue unverified | 89 | tests | no | human solutions — [arXiv](https://arxiv.org/abs/2601.11868) |
| SREGym | May 2026; arXiv | 90 | mitigation | no | — [arXiv](https://arxiv.org/abs/2605.07161) |
| Cloud-OpsBench | Feb 2026; arXiv | 754 cases; 11 LLMs | RCA + evidence | no | labels — [arXiv](https://arxiv.org/abs/2603.00468) |
| InfraBench | Jul 2026; arXiv | 12 tasks; 18 configs × 3 | repair/durability/cleanup | no | — [arXiv](https://arxiv.org/abs/2608.11234) |
| FDE-Bench (deploy config) | Sep 2026; NeurIPS 2026 page (track unverified) | 136; 7 models | gated binary checks | no | reference solution — [arXiv](https://arxiv.org/abs/2609.27571) |
| **ServerBench** | **Nov 2026; arXiv** | 3 deployments; 11 models; 33 runs | **value per GPU-$ with p90 SLO, held-out seeds** | **yes** | **no (vLLM/SGLang baselines)** — [arXiv](https://arxiv.org/abs/2611.06841) |
| InferenceBench | May 2026; arXiv | 4 scenarios; 15 configs | inference speed on H100 | latency only | HP search baseline — [arXiv](https://arxiv.org/abs/2607.20468) |
| AutoTuneBench | Sep 2026; arXiv | 2 engines; 619-call pilot | speedup vs honest baseline | no | — [arXiv](https://arxiv.org/abs/2609.18123) |
| Φ-Bench | Sep 2026; arXiv | 85; 8 models | correctness + speed | no | — [arXiv](https://arxiv.org/abs/2609.10226) |
| ISO-Bench | Feb 2026; arXiv | 54 | vs expert PRs | no | expert patch — [arXiv](https://arxiv.org/abs/2602.19594) |
| SWE-Serve | Sep 2026; arXiv | 53; 11 models | hidden tests + perf gates | partial (perf gates) | oracle controls — [arXiv](https://arxiv.org/abs/2609.26777) |
| BatchBench (autoscaling) | May 2026; arXiv position paper | none yet | proposed: cost, SLA, thrash | proposed | no — [arXiv](https://arxiv.org/abs/2605.12272) |
| ConstraintBench | Feb 2026; arXiv | 200; 6 models | feasibility + optimality gap | n/a (OR) | **Gurobi optimum** — [arXiv](https://arxiv.org/abs/2602.22465) |

### Inferences
- **Venue realism:**
  - A **workshop** paper is very plausible as is: NeurIPS/ICLR agent, evals or ML-for-systems workshops, the MLSys workshop track, or an ICML "AI for systems" or "agents in the wild" type workshop. The oracle-normalized, deterministic design is a methodological contribution none of the comparators have.
  - A **main-track D&B paper** (NeurIPS D&B 2027) would probably need four things: (a) at least 100 tasks, or a parametric generator with a difficulty-calibration study; (b) real-hardware validation of the latency model, or replay against real Modal across several GPUs, to answer the synthetic-latency criticism the authors already disclose in A9; (c) explicit search-baseline and agent-with-code-execution conditions (InferenceBench, SLO-Guard); and (d) positioning against ServerBench.
  - For **MLSys**, the reviewers will be the authors of Vidur, inference-fleet-sim and OpScale, and they will push hardest on realism.
- Compared with ServerBench, CapacityBench is cheaper to run (CPU-only, deterministic) and has a true optimality gap. That is a legitimate "complementary" pitch: ServerBench grades code-level serving design, CapacityBench grades capacity and provisioning decisions.

### Gaps
- I could not confirm the acceptance status of ServerBench, InferenceBench, InfraBench or SREGym at any venue as of 2026-12-22.
- I could not confirm the size (number of papers) of relevant 2026 workshops, or their acceptance rates.

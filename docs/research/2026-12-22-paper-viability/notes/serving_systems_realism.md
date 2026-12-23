# Serving-systems realism: would CapacityBench satisfy systems-venue reviewers?

Scope: inference-serving simulators and capacity planners, serverless ML inference and autoscaling, public traces, and what a stronger CapacityBench would need. Research done 2026-12-22 using arXiv search, web search and page fetches. "Unverified" means the item was not fetched or confirmed in this session (it comes from a search summary or prior knowledge); treat it with care.

CapacityBench recap, for the reader: an LLM-agent eval over 24 tasks. Each task is a batched (non-token-streaming) inference endpoint on Modal. The agent picks GPU, `max_batch_size`, `wait_ms`, `min/buffer/max_containers` and `scaledown_window`. A custom deterministic discrete-event simulator grades the choice on held-out synthetic traces against an exact cheapest-passing oracle. Fidelity facts from the brief: M/D/1 and Erlang C closed forms reproduced; batch latency profiles are synthetic; cold starts measured on real Modal for one profile; one real Modal calibration matched 11 of 12 per-target verdicts; simulated p95 was 10–36% optimistic; cost error was −7 to −9%. A post-hoc +45 ms per batch made 20/24 targets infeasible, and with shifted targets the Opus–Haiku gap was no longer detectable.

## Q1. What sim-vs-real fidelity do accepted serving simulators report, and how does CapacityBench's 10–36% p95 optimism compare?

### Takeaway
Accepted or well-regarded serving simulators report single-digit error against real hardware, usually under 5–9% on median and P95 latency at realistic load. Most also validate across several models, GPUs and loads. CapacityBench's 10–36% p95 optimism, from one deployment of one profile, is two to four times worse than that bar, and it errs in the dangerous direction: an optimistic simulator passes configs that would fail in reality. The 11/12 verdict agreement is the more relevant metric for a pass/fail grader; AlpaServe's SLO-attainment comparison is the closest precedent. But 12 verdicts from one deployment is far too small a sample to convince reviewers.

### Cited Findings
- **Vidur (MLSys 2024, arXiv 2405.05465).** Headline: "less than 9% error" on inference latency. Static workloads: P95 execution latency error up to 3.33% across 4 models and 3 datasets. Dynamic Poisson workloads at 85% of capacity: "<5% error in almost all scenarios". At 95% of capacity, LLaMA2-7B errors cascade to a 12.65% maximum, which the authors blame on CPU overheads. The authors argue that near capacity small prediction errors become large latency errors, and that production keeps headroom, so they treat 85% as the relevant operating point. — [Vidur HTML](https://arxiv.org/html/2405.05465v1); [MSR page](https://www.microsoft.com/en-us/research/publication/vidur-a-large-scale-simulation-framework-for-llm-inference/)
- **Vidur-Search** maximizes QPS per dollar subject to SLOs (TTFT P90 < 2 s, TBT P99 < 200 ms in the what-if study). For each config it binary-searches the highest QPS that stays within the scheduling-delay limit. The search took about 1 h of CPU (about $9.93) for LLaMA2-70B, against about 42K GPU-hours (about $218K) of deployment-based exploration. — [Vidur HTML](https://arxiv.org/html/2405.05465v1)
- **LLMServingSim 2.0** (arXiv 2602.23036, Feb 2026) reports 0.95% average error on performance, memory and power against real deployments. — [arXiv 2602.23036](https://arxiv.org/abs/2602.23036)
- **BLIS, "Simulate Before You Scale"** (arXiv 2610.14255, Oct 2026; accepted at ACM SIGMETRICS 2027 per its arXiv comments). A CPU-only DES of the full serving pipeline: 6.7% median end-to-end error over 36 experiments (6 models, 3 GPU types). Two policies evolved in simulation were validated on real hardware and merged into llm-d. — [arXiv 2610.14255](https://arxiv.org/abs/2610.14255)
- **ROSS** (arXiv 2611.34978, Oct 2026): below 6% median error on workload end-to-end duration and TPOT, on H200/B200, 7 models, vLLM and SGLang. — [arXiv 2611.34978](https://arxiv.org/abs/2611.34978)
- **TokenSimV3** (arXiv 2611.35704, Nov 2026): 7.1–9.9% error on multi-node agent throughput, and 0.20–7.47% on single-node TTFT, on GB200/GB300. — [arXiv 2611.35704](https://arxiv.org/abs/2611.35704)
- **Simthesizer** (arXiv 2608.24650, Aug 2026): 2.51% average throughput error against vLLM, versus 6.03% for extensions built on existing simulators. — [arXiv 2608.24650](https://arxiv.org/abs/2608.24650)
- **LEDGE** (arXiv 2611.24085, Nov 2026, edge devices): request-level MAPE below 3.6%, and 7.44% zero-shot across model families. — [arXiv 2611.24085](https://arxiv.org/abs/2611.24085)
- **AlpaServe** (arXiv 2302.11665, OSDI 2023) compares *SLO attainment*, not raw latency, between its simulator and a real testbed (e.g. 53.5% real vs 53.2% simulated) and reports error below 2% in all cases. This is the closest precedent for validating a pass/fail grader. — [AlpaServe PDF](https://arxiv.org/pdf/2302.11665) (detail from a search summary; table not fetched directly)
- **Looser precedents, per a search summary (not fetched):** Coral reports 5.6% (prefill) and 7.2% (decode) average deviation; BestServe claims predictions within 20% for disaggregated serving. — [Coral](https://arxiv.org/pdf/2605.04357); [BestServe](https://arxiv.org/html/2506.05871)
- **inference-fleet-sim** (arXiv 2603.16054, Mar 2026, labelled "work in progress") finds the minimum-cost fleet meeting a P99 TTFT SLO using M/G/c queueing plus DES and a physics-informed GPU model, "without requiring real hardware". The abstract reports no sim-vs-real error. A companion work, FleetOpt, validates its analytical model against this simulator (≤3% on utilization), not against hardware. — [arXiv 2603.16054](https://arxiv.org/abs/2603.16054); FleetOpt claim from a [search summary](https://arxiv.org/html/2603.16054) (unverified)

### Inferences
- Bar set by the field: a simulator paper at MLSys, OSDI or SIGMETRICS validates on several models, GPUs and loads and reports under 10% error, usually under 5% at realistic load. CapacityBench's 10–36% p95 optimism from one deployment would be called out as the main weakness by a systems reviewer.
- The direction of the error matters more than its size. If the simulator is optimistic, the oracle (cheapest config passing *in sim*) is probably infeasible in reality. The score then rewards agents for matching a config that would fail an actual SLO, so "score = oracle ÷ agent cost" measures agreement with the simulator, not real competence.
- CapacityBench tasks are deliberately placed near the feasibility frontier (tightness levels), where Vidur itself shows errors amplify. The +45 ms result (20/24 targets infeasible) shows that verdicts are fragile to latency errors that Vidur-class simulators already make (about 3–9%). Verdict stability under ±(simulator error) perturbations is therefore the key validity statistic. The current evidence says verdicts are not stable.
- A defensible reframe that reviewers do accept: treat the simulator as the ground-truth environment (the ADRS and simulator-as-evaluator framing; see Q4) and make no claim about real Modal. This works better at an ML or agents venue (NeurIPS Datasets & Benchmarks, an agents workshop) than at OSDI or NSDI.
- inference-fleet-sim shows that a min-cost-under-SLO capacity planner with no hardware validation can appear on arXiv. It has not been shown to pass peer review, so it is not a usable precedent for acceptance.

### Gaps
- DistServe's and Splitwise's own simulator-vs-real numbers were not found in this session; the DistServe search surfaced only AlpaServe.
- No serving simulator found here validates *serverless autoscaling with cold starts* (container spin-up, keep-alive, buffer containers) against a real serverless GPU platform. Doing that would be a real contribution, but no public benchmark of achievable fidelity exists for it.
- Whether NeurIPS D&B or agent-workshop reviewers would accept 10–36% optimism if it is clearly disclosed is a judgement call; no source addresses it.

## Q2. Is the cheapest-config-meeting-SLO oracle a known formulation? What strong baselines would a reviewer expect?

### Takeaway
Yes. SLO-constrained cost minimization over hardware and scaling configs is the standard formulation in this literature: Vidur-Search, Mélange, inference-fleet-sim, SageServe (ILP), Aladdin, MArk, BATCH and INFaaS all use a version of it. CapacityBench's "≥4 of 5 traces" chance constraint and the exact pruned-exhaustive search over a discrete grid are reasonable engineering, not a novelty. Reviewers would expect three kinds of non-LLM baseline:
1. **Analytical queueing sizing** (Erlang-C / M/G/c / batch-queue models, square-root staffing).
2. **Black-box optimizers** given the same load-test budget (Bayesian optimization as in SCOOT, TPE as in SLO-Guard, plus random search).
3. **Production heuristics** (Modal defaults, reactive autoscaling).

### Cited Findings
- **Mélange** (arXiv 2404.14527, Apr 2024; preprint, no venue shown) frames GPU-type allocation as cost-aware bin packing under request-size, rate and SLO constraints. It reports savings of up to 77% (conversational), 33% (document) and 51% (mixed) against a single GPU type. — [arXiv 2404.14527](https://arxiv.org/abs/2404.14527) (that the solver is an ILP is from prior knowledge, unverified)
- **inference-fleet-sim** combines analytical M/G/c with DES to find "the minimum-cost fleet configuration that empirically meets a P99 TTFT SLO". This is nearly CapacityBench's oracle, for LLM fleets. — [arXiv 2603.16054](https://arxiv.org/abs/2603.16054)
- **SageServe** (POMACS Vol 9 No 3, Dec 2025; arXiv 2502.14617) uses forecast-aware autoscaling with an ILP on Microsoft O365 traces (~10M requests, 3 regions, 4 models): up to 25% fewer GPU-hours and 80% less autoscaling waste. — [arXiv 2502.14617](https://arxiv.org/abs/2502.14617)
- **Aladdin** (arXiv 2405.06856, May 2024) predicts the minimal compute and worker configuration needed to meet SLOs, then places queries. It reports up to 71% lower cost at the same SLO. — [arXiv 2405.06856](https://arxiv.org/abs/2405.06856)
- **MArk** (USENIX ATC 2019): SLO-aware, cost-effective serving with dynamic batching on GPUs and *predictive* autoscaling to hide provisioning latency. Up to 7.8× cheaper than SageMaker. — [USENIX](https://www.usenix.org/node/234999); [PDF](https://home.cse.ust.hk/~weiwa/papers/mark-atc19.pdf)
- **BATCH** (SC20) uses an optimizer for tail-latency guarantees plus cost optimization with adaptive batching on AWS Lambda. Its follow-on, MBS (PVLDB 2022), handles heterogeneous workloads. — [SC20](https://sc20.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap331.html); [PVLDB](https://www.vldb.org/pvldb/vol15/p2071-ali.pdf)
- **HarmonyBatch** (arXiv 2405.05633) characterizes BATCH and INFless as optimizing batching for one application with a single SLO, and extends this to multi-SLO batching across CPU and GPU serverless functions. — [arXiv 2405.05633](https://arxiv.org/html/2405.05633v1)
- **INFaaS** (USENIX ATC 2021; venue from prior knowledge) is model-less: users state performance and accuracy requirements, the system picks variants and hardware, and it claims up to 21.6× (8.5× average) cost savings. — [arXiv 1905.13348](https://arxiv.org/pdf/1905.13348)
- **Cocktail** (NSDI 2022) does cost-effective ensemble serving on transient VMs: 1.45× lower deployment cost and 2× lower latency. — [search summary](https://arxiv.org/pdf/2304.10892) (unverified)
- **SCOOT** (arXiv 2408.04323) tunes inference-engine parameters for SLOs with single- and multi-objective Bayesian optimization, a random forest for hidden constraints, and parallel suggestions. It is deployed at Ant Group. — [arXiv 2408.04323](https://arxiv.org/abs/2408.04323)
- **SLO-Guard** (arXiv 2604.17627, Apr 2026) autotunes vLLM configs under SLOs with feasibility-first annealing plus warm-started TPE. Its only named baseline is random search. No LLM agents are involved. — [arXiv 2604.17627](https://arxiv.org/abs/2604.17627)
- **Analytical queueing models for SLO-driven autoscaling** are an active line: Ramani & Tantawi, "An Approximate Queueing Model of LLM Inference Serving for SLO-Driven Autoscaling" (arXiv 2609.20957, Sep 2026). — [arXiv 2609.20957](https://arxiv.org/abs/2609.20957)

### Inferences
- **Novelty claim to avoid:** "an exact cheapest-config oracle". The formulation is textbook in this subfield. The novel part, if anything, is *using* it as a ground-truth label to score LLM agents, together with held-out-trace generalization (agent sees parameters, graded on unseen traces).
- **Baselines reviewers would demand**, given that CapacityBench already has naive, over-provision, heuristic and random:
  - (a) Erlang-C / M/D/c sizing with batching and square-root staffing for `min_containers` and `max_containers`, using the stated latency profile. If a 20-line closed-form calculator matches or beats frontier LLMs, the benchmark's headline changes, and reviewers will check this.
  - (b) BO or TPE using the same 8 load-test calls as `loadtest` mode.
  - (c) An LLM agent given a queueing-calculator tool.
  - Without (a) and (b), a systems reviewer will say "an LLM is the wrong tool; a solver does this".
- **The ≥4/5-trace chance constraint** is a reasonable stand-in for a P(SLO met) ≥ 0.8 requirement. Reviewers may ask why 5 traces, and why the oracle's own held-out pass rate is not 100%. Reporting that rate (already done, per the thesis) is the right move.

### Gaps
- No source fetched in this session documents square-root staffing (Halfin–Whitt) as a baseline in *ML inference* autoscaling papers specifically. Its relevance is from general queueing knowledge (unverified here).
- Mélange's exact solver and SLO definition (percentile) were not confirmed from the full paper.

## Q3. Serverless ML inference and autoscaling: batching, warm pools and cold starts

### Takeaway
The trade-off CapacityBench models has been studied since at least 2019: dynamic batching (batch size and timeout) against latency, keep-alive and warm-pool size against idle cost, and cold starts against tail latency. Key papers are MArk, BATCH, INFless, Serverless in the Wild, ServerlessLLM, Shepherd, Clipper and Clockwork. That makes the simulator's *mechanics* well motivated, and citing this lineage is essential. It also means a systems venue will see nothing new in the simulator itself; the contribution must be the agent evaluation.

### Cited Findings
- **Serverless in the Wild** (USENIX ATC 2020, arXiv 2003.03423) characterizes the full Azure Functions workload: most functions are invoked very infrequently, and invocation frequencies span 8 orders of magnitude. It proposes a keep-alive/pre-warm policy (hybrid histogram) that cuts cold starts while using fewer resources. — [arXiv 2003.03423](https://arxiv.org/abs/2003.03423)
- **ServerlessLLM** (OSDI 2024, arXiv 2401.14351): multi-tier checkpoint loading, live migration and startup-time-aware scheduling, for 10–200× lower latency than prior serverless systems. — [arXiv 2401.14351](https://arxiv.org/abs/2401.14351)
- **Huawei "Serverless Cold Starts and Where to Find Them"** (EuroSys 2025, arXiv 2410.06145): one month, 85B requests and 11.9M cold starts across 5 data centers. Data released. — [arXiv 2410.06145](https://arxiv.org/html/2410.06145v1); [data mirror](https://gitee.com/pxd1998/data-release)
- **INFless** (ASPLOS 2022) describes itself as the first ML-domain-specific serverless platform, with heterogeneous CPU and accelerator resources and built-in batching. It reports 2–5× throughput over general serverless systems while meeting SLOs. — [PDF](https://ynyang1.github.io/pdf/INFless-ASPLOS-2022.pdf)
- **Torpor** (USENIX ATC 2025) is a serverless GPU inference platform piloted on Alibaba Cloud. — [ATC'25 PDF](https://www.usenix.org/system/files/atc25-yu.pdf) (attribution from a search summary; unverified)
- **Alibaba OSDI '26, "Heterogeneity at Hyperscale":** online inference is over 50% of GPU-hours, with a median SM utilization of only 6%. This motivates idle-spend targets. — [OSDI'26 slides](https://www.usenix.org/system/files/osdi26_slides_suyi-li.pdf) (from a search summary)
- **Modal mechanics.** Modal's cold-start guide names exactly three warm-pool controls: `scaledown_window`, `min_containers` and `buffer_containers`, and warns that a longer idle window is billed. Memory snapshots typically start functions 1.5–3× faster. GPU snapshots (alpha) cut median cold start for some Mistral 3 models from about 2 min to about 10 s. Snapshots do not help when weight loading dominates. — [Modal cold-start guide](https://modal.com/docs/guide/cold-start); [Memory snapshots](https://modal.com/docs/guide/memory-snapshots); [Mistral 3 blog](https://modal.com/blog/mistral-3)
- **Older lineage, not fetched this session (unverified; URLs from prior knowledge):**
  - Clipper (NSDI 2017): adaptive AIMD batching under a latency SLO.
  - Nexus (SOSP 2019): batching-aware GPU cluster scheduling.
  - Clockwork (OSDI 2020): predictable DNN execution for tight tail SLOs.
  - Shepherd (NSDI 2023): flexible scheduling for serving under bursty load.
  - URLs: https://www.usenix.org/conference/nsdi17/presentation/crankshaw ; https://www.usenix.org/conference/osdi20/presentation/gujarati ; https://www.usenix.org/conference/nsdi23/presentation/zhang-hong

### Inferences
- Measuring cold starts for only one profile is a visible weakness. Modal's own documentation shows cold starts range from seconds (with snapshots) to minutes (large weights). Cold start should be a per-task parameter backed by measurements over several model sizes, with and without snapshots.
- **Platform specificity cuts both ways.** Modal's three-knob warm-pool model makes tasks concrete and checkable. Reviewers will still ask whether results transfer to KServe, Knative, SageMaker or Cloud Run. A platform-neutral abstraction (warm pool, buffer, keep-alive, batch timeout), with Modal as one instantiation, would help.
- MArk's predictive autoscaling and Serverless in the Wild's histogram keep-alive are natural "expert policy" baselines, beyond static configs.

### Gaps
- No public trace of *embedding or reranking* endpoints specifically was found (see Q4). The non-LLM batched-inference niche CapacityBench targets has little workload data.
- No exact cold-start distribution for Modal GPUs, across GPU types, from a third party was found.

## Q4. Which public traces fit, what LLM-agent configuration work exists, and what would an expanded version need?

### Takeaway
1. **Traces.** Several real traces could replace or anchor the synthetic ones. For batched non-LLM inference with bursts, the best fit is Azure Functions 2021 (per-invocation, millisecond resolution), with Azure Functions 2019 (per-minute counts, diurnal) and the Huawei 2023/2025 traces. Azure LLM 2023/2024, BurstGPT, Azure LMM 2025, Alibaba's 2025/2026 GPU and MaaS traces, and SageServe's O365 trace cover the LLM extension.
2. **Related work on LLMs configuring serving.** Most of it is LLM-driven *search or evolution* over simulators (ADRS, BLIS-evolved policies, Simthesizer), or LLM autoscaler controllers (ORACL, agentic worker-pool autoscaling). This session found no benchmark that scores LLM agents against an exact oracle on GPU serving capacity configuration. That is the most defensible novelty, but it is not exhaustively verified.

### Cited Findings: traces
- **AzurePublicDataset:**
  - Functions 2019: per-minute invocation counts plus duration and memory distributions ("Serverless in the Wild").
  - Functions 2021: per-invocation timestamps and durations in ms, two weeks from 2021-01-31 (SOSP '21).
  - LLM Inference 2023: Nov 11 2023, input and output tokens, 2 services (Splitwise, ISCA '24).
  - LLM Inference 2024: one week in May 2024 (DynamoLLM, HPCA '25).
  - LMM Inference 2025: images and tokens per request, Oct 2024 (ModServe, SoCC '25).
  - Also a 2026 GitHub Copilot coding-agent session trace and 2026 AKS pod-creation traces.
  - No embedding traces.
  - — [AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)
- **BurstGPT** (arXiv 2401.17644): 10.31M requests from regional Azure OpenAI GPT services over 213 days, including failure records. — [arXiv 2401.17644](https://arxiv.org/abs/2401.17644); [GitHub](https://github.com/hpmll/burstgpt)
- **Huawei traces:**
  - SoCC 2023 "How Does It Function?": over 7 months and 1.4T invocations.
  - EuroSys 2025 cold-start trace: 31 days, 19 metrics per function, including cold starts.
  - — [arXiv 2312.10127](https://arxiv.org/abs/2312.10127); [arXiv 2410.06145](https://arxiv.org/html/2410.06145v1)
- **Alibaba clusterdata:**
  - cluster-trace-gpu-v2025: over 150 inference services, over 20k instances.
  - cluster-trace-gpu-v2026: up to 155,410 GPUs (OSDI '26).
  - cluster-trace-v2026-maas: 6 months of production LLM inference (ATC '26).
  - — [alibaba/clusterdata](https://github.com/alibaba/clusterdata) (details from a search summary)
- **SageServe O365 traces:** about 10M requests, 3 regions, 4 models; claimed public on GitHub. — [arXiv 2502.14617](https://arxiv.org/abs/2502.14617)
- **Mooncake (FAST '25) traces** exist with 512-token hash-block IDs, but the official repository and licence were not confirmed in this session (unverified). — [search summary](https://glennklockwood.com/garden/LLM-inferencing-traces)
- **Precedent:** inference-fleet-sim evaluates on LMSYS and Azure traces plus one synthetic agent-heavy trace, which shows reviewers expect real traces, with synthetic ones as supplements. — [arXiv 2603.16054](https://arxiv.org/abs/2603.16054)

### Cited Findings: LLMs and agents configuring serving or autoscaling (2025–2026)
- **"Barbarians at the Gate" ADRS** (arXiv 2510.06189, Oct 2025): LLM-driven generate–evaluate–refine loops (e.g. OpenEvolve) evaluated in simulators. It reports up to 5.0× runtime improvements or 50% cost reductions. The authors say building cheap, faithful simulators is non-trivial and still open. A follow-up, "Let the Barbarians In" (arXiv 2512.14806), covers 10 tasks with OpenEvolve, GEPA and ShinkaEvolve, including multi-region cloud scheduling. — [arXiv 2510.06189](https://arxiv.org/html/2510.06189v2); [arXiv 2512.14806](https://arxiv.org/html/2512.14806v1)
- **BLIS** evolved admission and flow-control policies in simulation, validated them on hardware and merged them into llm-d. Critical-tier TTFT P90 fell by up to 82%. — [arXiv 2610.14255](https://arxiv.org/abs/2610.14255)
- **Simthesizer** uses a coding agent to extend an LLM-serving simulator under fidelity checks. — [arXiv 2608.24650](https://arxiv.org/abs/2608.24650)
- **LLM-as-autoscaler papers:**
  - ORACL: chain-of-thought LLM autoscaling for microservices (arXiv 2602.05292, Feb 2026). — [arXiv 2602.05292](https://arxiv.org/abs/2602.05292)
  - Agentic worker-pool autoscaling for LLM-driven text classification (Buyya et al., arXiv 2609.14898, Sep 2026). — [arXiv 2609.14898](https://arxiv.org/abs/2609.14898)
  - Agent-based multi-dimensional autoscaling comparison (arXiv 2506.10420). — [arXiv 2506.10420](https://arxiv.org/abs/2506.10420)
  - BatchBench, a *proposed* benchmark framework for autoscaling policies that mentions LLM-agent controllers (arXiv 2605.12272; big-data batch processing, not inference). — [arXiv 2605.12272](https://arxiv.org/abs/2605.12272)
- **Non-LLM config search for LLM serving:**
  - SCOOT (BO). — [arXiv 2408.04323](https://arxiv.org/abs/2408.04323)
  - SLO-Guard (TPE). — [arXiv 2604.17627](https://arxiv.org/abs/2604.17627)
  - InferOpt, constrained multi-objective search over inference knobs (arXiv 2610.04473). — [arXiv 2610.04473](https://arxiv.org/abs/2610.04473)
  - llm-d-planner proposal. — [llm-d](https://llm-d.ai/docs/0.7/proposals/llm-d-planner)
  - NVIDIA Dynamo Planner. — [Dynamo docs](https://docs.nvidia.com/dynamo/latest/components/planner)
  - inference-fleet-sim / vllm-sr-sim. — [PyPI](https://pypi.org/project/vllm-sr-sim/)
- **LLM autoscaling systems the extension would compete with:**
  - Chiron: hierarchical autoscaling (arXiv 2501.08090). — [arXiv 2501.08090](https://arxiv.org/abs/2501.08090)
  - TokenScale: autoscaling for prefill/decode-disaggregated serving (arXiv 2512.03416). — [arXiv 2512.03416](https://arxiv.org/abs/2512.03416)
  - Coordinated heterogeneous P/D autoscaling (arXiv 2508.19559). — [arXiv 2508.19559](https://arxiv.org/abs/2508.19559)
  - OpScale (arXiv 2608.13499). — [arXiv 2608.13499](https://arxiv.org/abs/2608.13499)
  - Predictive Kubernetes autoscaling under 2–10 min startup delays (arXiv 2609.20874). — [arXiv 2609.20874](https://arxiv.org/abs/2609.20874)

### Inferences: what an expanded version needs to be credible to systems reviewers
1. **Real latency profiles.** Profile batch latency as a function of batch size for 5–10 real embedding, reranker, vision and ASR models on each GPU option (T4, L4, A10G, A100, H100). Report measurement variance and include it in the simulator. This removes the "synthetic profiles" objection, which is the root cause of the +45 ms fragility.
2. **Real traces.** Replay Azure Functions 2021 and Huawei arrivals (rescaled), with Azure Functions 2019 for diurnal shape, and keep the synthetic generators as controlled stress tests. For an LLM track, use Azure LLM 2023/2024, BurstGPT and the Alibaba MaaS trace.
3. **Sim-vs-real validation at scale.**
   - Deploy many configs on real Modal: for example 30–50 configs spanning pass/fail boundaries, several profiles, real-trace replay.
   - Report p50/p95 error, cost error and *verdict agreement*, with the AlpaServe SLO-attainment comparison as the model.
   - Target under 10% p95 error, or an explicitly calibrated safety margin.
   - Fix the optimism bias. Likely causes: missing per-request overheads, network and RPC time, container scheduling jitter, input-size variance.
4. **Verdict robustness as a first-class metric.** Report how many oracle verdicts and agent rankings survive ±(measured simulator error) perturbations. Today's result (the Opus–Haiku gap undetectable under +45 ms with shifted targets) must become a sensitivity analysis showing the conclusions are robust, or the claims must be narrowed.
5. **Strong non-LLM baselines.** Erlang-C/M/D/c batching calculator, BO/TPE with the same load-test budget, MArk-style predictive and histogram keep-alive policies, and an LLM agent equipped with a queueing tool.
6. **Multiple cold-start regimes**, measured per model size, with and without Modal memory or GPU snapshots.
7. **Optional LLM extension.** Continuous batching with TTFT and TPOT SLOs could reuse Vidur, BLIS or LLMServingSim 2.0 as the backend instead of a custom simulator. This inherits their validated fidelity and moves the contribution firmly to the *agent evaluation* layer, which avoids competing with well-funded simulator groups.

### Inferences: venue fit
- **OSDI, NSDI, SOSP, EuroSys, ATC.** Unlikely as a benchmark of LLM agents with a custom unvalidated simulator. These venues accept simulators only with strong hardware validation (Vidur-class), and the agent-eval angle is off-centre for them.
- **MLSys or SoCC.** Plausible only with items 1–5 done. SoCC has a strong serverless tradition (Huawei 2023, ModServe 2025).
- **NeurIPS D&B, ICLR/NeurIPS agent workshops, or a systems-for-ML workshop** (e.g. MLSys or NeurIPS ML-for-Systems). Feasible now or with modest expansion, *if* the paper frames the simulator as the environment, discloses the fidelity limits, and adds the analytical and BO baselines. ADRS-style work shows simulator-evaluated LLM systems research gets attention, while its own authors concede simulator fidelity is unsolved.

### Gaps
- The search for a directly competing benchmark ("LLM agents choose serverless GPU deployment configs, scored against an oracle") was not exhaustive: about 4 arXiv queries and 1 web query. The agent-benchmark landscape (e.g. AIOpsLab, ITBench, CloudEval-YAML, SREGym) was not checked in this session and should be covered by the agent-evals researcher.
- No public embedding or reranker endpoint trace was found. Azure Functions per-invocation arrivals are a proxy, not a match.
- AIBrix, KServe and llm-d autoscaler internals were not examined in detail.
- Mooncake trace availability and licence were not verified.

# Analytic latency models of dynamic batching on a pool of replicas sharing one queue (ML serving and systems work)

Scope: what ML-serving and systems papers use to predict latency, especially p95/p99, for dynamic batching with a max batch size B and a timeout W, when several replicas are fed by one queue or one dispatcher. Researched 2026-12-31 by a research subagent. Sources were read in full text where noted. Anything marked "from the abstract only" was not checked further. Inferences about CapacityBench are kept apart from what the papers show.

## Q1. Analytic models of dynamic batching with a timeout (Inoue, BATCH, MArk, Clipper, Nexus, Clockwork, INFaaS, Shepherd, M/G^[1,B]/1). Do any model pooling, and how?

### Takeaway
No ML-serving paper found here gives an analytic tail-latency model for k > 1 batching replicas sharing one queue. The analytic models are single-server. Inoue (2021) gives the mean only, with no timeout and an unbounded B. BATCH (SC'20) gives the full latency CDF with B and a timeout, but for an infinite-server system with no queueing. The multi-replica systems (Clipper, Nexus, Symphony, Shepherd, Clockwork) use per-replica queues tuned by measurement, worst-case bounds, or simulation and binary search. They do not use a queueing model of the pool.

### Cited Findings
- **Inoue (2021), the model.** Y. Inoue, "Queueing analysis of GPU-based inference servers with dynamic batching: A closed-form characterization," *Performance Evaluation* 147 (2021) 102183, doi:10.1016/j.peva.2020.102183, arXiv:1912.06322.
  - It is a single-server batch-service queue with an infinite buffer and Poisson arrivals at rate λ.
  - Batching is greedy with no timeout: when the server frees up, all waiting jobs form one batch.
  - The analysis assumes an unbounded maximum batch size.
  - Service time is deterministic and linear, τ[b] = αb + τ0, with stability condition ρ = λα < 1. — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1912.06322)
- **Inoue (2021), the result.** It is a closed-form upper bound on mean latency, ϕ = min(ϕ0, ϕ1), where:
  - ϕ0 = [(α+τ0)/(2(1−λα))]·[1 + 2λτ0 + (1−λτ0)/(1+λα)]
  - ϕ1 = (3/2)·τ0/(1−λα) + (α/2)·(λα+2)/(1−λ²α²)
  - It comes from bounding the idle probability π0. Exact values need the numerical, matrix-analytic Neuts-type methods that the paper cites (Neuts 1965/1967/1989; Curry & Feldman 1985). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1912.06322)
- **Inoue (2021), limits.**
  - It does not address percentiles or tail latency. Analysis and validation cover the mean E[W] only.
  - It does not discuss multiple GPUs or servers. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1912.06322)
- **Inoue (2021), finite B.** A finite b_max (64 in the MLPerf runs) is studied only numerically and by simulation. The bound deviates near the saturation rate λ = b_max/(α·b_max + τ0). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1912.06322)
- **BATCH (SC'20), the model.** A. Ali, R. Pinciroli, F. Yan, E. Smirni, "BATCH: Machine Learning Inference Serving on Serverless Platforms with Adaptive Batching," SC'20.
  - It models one buffer that collects requests until it holds B or until timeout T after the first request, then sends the batch to a new serverless function instance.
  - The authors describe it as a model of "a traditional infinite server … (i.e., there is no inherent waiting in a queue)." — [NSF PAR full text](https://par.nsf.gov/servlets/purl/10206149), [SC20 page](https://sc20.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap331.html)
- **BATCH (SC'20), the batch-size distribution.** For Poisson arrivals:
  - The buffer is a pure-birth CTMC, π(T) = π(0)e^{QT}, which gives π_k(T) = (λT)^k e^{−λT}/k! for k < B−1, with the remaining mass at B−1.
  - A request's batch-size distribution is size-biased: ρ_k = (k+1)π_k / Σ(i+1)π_i.
  - The latency CDF is then assembled piecewise from deterministic batch service times S_k.
  - It assumes the timeout share of a request's wait is uniform on (0, T) for non-full batches. A full batch closes after τ = (B−1)/λ.
  - The authors note the uniform assumption may be inaccurate when T ≫ S_{k+1} − S_k.
  - The model extends to MMPP(2) and MAP(2) arrivals with a 2B-state chain. — [NSF PAR full text](https://par.nsf.gov/servlets/purl/10206149)
- **BATCH (SC'20), purpose and cost.**
  - It predicts the full latency CDF, and the optimizer constrains the i-th percentile (P95 in the evaluation) against the SLO by exhaustive search over memory, B and T.
  - The state space for all configurations is built "in less than 10 seconds" on a t2.nano instance. — [NSF PAR full text](https://par.nsf.gov/servlets/purl/10206149)
- **Follow-ups to BATCH.**
  - Ali, Pinciroli, Yan, Smirni, "Optimizing Inference Serving on Serverless Platforms," PVLDB 15 (2022) adds Multi-Buffer Serving (MBS), an analytical batching model that accounts for padding overhead. — [PVLDB PDF](https://www.vldb.org/pvldb/vol15/p2071-ali.pdf) (from the search snippet; not read in full)
  - DeepBAT (IPDPS'25) says traditional analytical models often miss these trade-offs and replaces them with a deep surrogate. — [DeepBAT PDF](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/ipdps25deepbat.pdf) (from the search snippet only)
- **Clipper.** D. Crankshaw et al., "Clipper: A Low-Latency Online Prediction Serving System," NSDI'17, arXiv:1612.03079.
  - Batch size is set by AIMD: it "additively increase[s] the batch size by a fixed amount until the latency to process a batch exceeds the latency objective."
  - Optional "delayed batching" waits briefly (2 ms in their example).
  - It does "adaptive batching independently for each replica": each container has its own queue.
  - There is no analytical queueing model. Quantile regression of P99 on batch size was tried and dropped as harder to tune than AIMD. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1612.03079)
- **Nexus-style and Symphony bounds.** L. Chen et al., "Symphony: Optimized DNN Model Serving using Deferred Batch Scheduling," arXiv:2308.07470v2 (2024), gives deterministic worst-case reasoning, not a stochastic model:
  - With uncoordinated per-GPU execution (Nexus-style), the worst queueing delay is one batch latency ℓ(b). That gives b ≈ ⌊(SLO/2 − β)/α⌋ for ℓ(b) = αb + β.
  - With N GPUs staggered by a central scheduler, the worst queueing delay is ℓ(b)/N, so the constraints are (1 + 1/N)·ℓ(b) ≤ SLO and N·b/ℓ(b) ≥ λ.
  - The analysis assumes constant inter-arrival gaps. The authors attribute the gap between analysis and measurement to arrival patterns and real-system delays.
  - The paper does not use M/D/c or other queueing-theoretic models. — [arXiv HTML](https://arxiv.org/html/2308.07470v2)
- **Symphony, empirical findings.**
  - It uses one central scheduler per sub-cluster, with one candidate batch per model, matched to whichever GPU frees first. This is not per-GPU queueing.
  - Nexus with eight frontends (distributed scheduling) had 11% to 45% lower goodput than with one frontend.
  - Nexus's static model-to-backend partitioning lacks statistical multiplexing under bursty load.
  - Symphony's queueing delay is "2x to 3x shorter than Nexus and Clockwork." — [arXiv HTML](https://arxiv.org/html/2308.07470v2)
- **Shepherd.** H. Zhang, Y. Tang, A. Khandelwal, I. Stoica, "SHEPHERD: Serving DNNs in the Wild," NSDI'23, pp. 787–808.
  - It plans by "aggregating request streams into moderately-sized groups," which "greatly improves predictability."
  - Serving uses an online preemptive batching algorithm with a goodput guarantee. — [USENIX page](https://www.usenix.org/conference/nsdi23/presentation/zhang-hong) (from the abstract only; no queueing model visible there)
- **MArk.** C. Zhang, M. Yu, W. Wang, F. Yan, "MArk: Exploiting Cloud Services for Cost-Effective, SLO-Aware Machine Learning Inference Serving," USENIX ATC'19, pp. 1049–1062. It uses dynamic batching on accelerators, predictive autoscaling and serverless spill-over. The abstract page shows no queueing model. — [USENIX page](https://www.usenix.org/conference/atc19/presentation/zhang-chengliang)
- **Recent LLM model with replicas.** V. Ramani, A. N. Tantawi, "An Approximate Queueing Model of LLM Inference Serving for SLO-Driven Autoscaling," arXiv:2609.20957 (Sep 2026).
  - It is a Markovian approximate model: a mean-value analysis of per-iteration work plus a state-dependent Markov chain for batch occupancy.
  - It predicts mean TTFT and mean ITL only.
  - Measured errors: ITL about 5% and 8%, TTFT 14% and 16%, on H100.
  - It sets replica counts, but the abstract does not say whether replicas share a queue. — [arXiv abstract](https://arxiv.org/abs/2609.20957)
- **Queueing literature.**
  - A search found multi-server bulk-service analyses only with exponential service: M/M^(a,b)/c (Sim & Templeton, EJOR 1985), GI/M^(a,b)/c (Chaudhry & Gai, *Mathematics* 10(19):3445, 2022), and heterogeneous-capacity batch multiserver queues (*Queueing Systems*, doi:10.1007/s11134-020-09654-y).
  - With deterministic service, the multiserver results found are for bulk *arrivals*, not bulk service: M^X/D/c (Chaudhry, Templeton & Medhi, *Operations Research* 1992) and GI^X/D/c and BMAP/D/c (Banik & Chaudhry). — [Chaudhry & Gai 2022](https://ideas.repec.org/a/gam/jmathe/v10y2022i19p3445-d921880.html), [Springer QS](https://link.springer.com/article/10.1007/s11134-020-09654-y), [M^X/D/c OR 1992](https://ideas.repec.org/a/inm/oropre/v40y1992i3-supplement-2ps229-s238.html)

### Inferences
- The pooled system's low-load limit is BATCH's model: an idle container is always free, one batch forms at the full rate λ, and there is no queueing. The single-server limit is the existing Neuts chain. BATCH's size-biased Poisson batch-size distribution and its piecewise CDF are a validated, cheap template for the "forming + service" part of pooled latency at rate λ, not λ/k. The per-request forming wait needs more care than BATCH's uniform-on-(0,T) assumption: in CapacityBench the opener waits the full W_e, and request j waits W_e minus its arrival offset.
- Symphony's staggered bound ℓ(b)/N is a deterministic version of the "pool behaves like one server N times faster" idea for the queueing part: when all N replicas are busy, a waiting request is picked up by the next completion, which comes on average about ℓ/N later. This suggests a cheap approximation: when all k containers are busy, run the existing single-server chain with service time s(b)/k, or equivalently treat it as one bulk server with k-fold capacity. When some container is idle, use the BATCH-style no-queue forming model. Mix the two by the probability that all k are busy. No paper found validates this hybrid for batching; it would need checking against the simulator.
- The literature has no ready-made M/G^[1,B]/k model with a timeout and batch-size-dependent deterministic service. Any pooled model CapacityBench builds is new and must be validated directly against the simulator.

### Gaps
- Full texts of MArk, Clockwork (OSDI'20), INFaaS (ATC'21), Nexus (SOSP'19) and Shepherd were not read. From the abstracts, and from Symphony's description of Nexus and Clockwork, none appears to contain a stochastic multi-replica batching model. That is not confirmed.
- I found no paper that analyses an M/G^(1,B)/c or M/D^(1,B)/c queue with a batching timeout. Chaudhry & Templeton's *A First Course in Bulk Queues* (1983) and older work on two-server bulk service (Arora 1964; Ghare 1968) were not retrieved.

## Q2. Pooled versus split queues for batching servers: what splitting traffic over k replicas costs, and when a central queue with one forming batch behaves like one fast server

### Takeaway
The systems evidence points one way: centralised dispatch and aggregation over a pool beat per-replica or partitioned queues. Measured gains are 11–45% in goodput (Nexus with one frontend versus eight) and 2–3x lower queueing delay (Symphony versus Nexus and Clockwork). Symphony's worst-case analysis gives pooled queueing delay ℓ(b)/N against ℓ(b) when uncoordinated. No paper found gives a stochastic p95 formula for the pooled batching case.

### Cited Findings
- **Uncoordinated versus staggered.** Under uncoordinated execution across N GPUs, the worst queueing delay is ℓ(b). Under staggered, centrally coordinated execution it is ℓ(b)/N. So pooling allows larger batches for the same SLO: b ≈ ⌊(SLO/(1+1/N) − β)/α⌋ versus ⌊(SLO/2 − β)/α⌋. — [Symphony, arXiv:2308.07470v2](https://arxiv.org/html/2308.07470v2)
- **Distributed versus central scheduling.** Nexus with eight frontends had 11% to 45% lower goodput than with one frontend. Static model-to-GPU partitioning loses statistical multiplexing under bursty workloads. — [Symphony](https://arxiv.org/html/2308.07470v2)
- **Eager versus deferred batching.** Eager batching dispatches a batch whenever a GPU is idle. Symphony argues it limits batch size under latency targets, and reports up to 5x more goodput with the same GPUs, or up to 60% fewer GPUs for the same workload, with deferred batching. — [Symphony, arXiv PDF](https://arxiv.org/pdf/2308.07470)
- **Shepherd.** Aggregating request streams into moderately sized groups served by a pool "greatly improves predictability." — [Shepherd, NSDI'23](https://www.usenix.org/conference/nsdi23/presentation/zhang-hong) (abstract)
- **Clipper.** It keeps a separate batching queue per replica (split queues), with no pooling analysis. — [Clipper](https://ar5iv.labs.arxiv.org/html/1612.03079)

### Inferences
- CapacityBench's simulator does "eager" pooled batching: a free container opens a batch on arrival, and only one batch forms at a time, filling at λ. That differs from Symphony's deferred scheduling, but the pooling direction is the same.
- The 2x overprediction by the split model is what these results predict. Splitting cuts each forming batch's fill rate to λ/k, which lengthens the timeout wait. It also loses the "next free container" pick-up, which raises the probability of waiting.
- The "one fast server" view should hold best when all k containers are busy and batches are near full. Completions are then staggered, and a waiting request sees the time to the next of k completions, about s(b)/k for deterministic service (Symphony's ℓ/N). It should hold worst at low load, where an idle container is nearly always available. There the right limit is "no queueing, forming at λ", which is the BATCH model, not one fast server, because a single fast server would also shorten the service part, s(b)/k, which is wrong. The service part a request sees is always the full s(b) (or h(b)·m + g for its container).
- Caution: the heterogeneous per-container gaps g and multipliers m in CapacityBench break the symmetry that the staggered-completion argument assumes. LIFO routing to the most recently idle container also means the container that serves a light-load batch is not uniformly random. A mixture over containers, or over the g distribution, is likely needed for the service term.

### Gaps
- I found no paper that quantifies the p95 cost of splitting versus pooling for batching servers as a function of k, load and B.
- I found no paper that states conditions under which one central forming batch on k servers is exactly or asymptotically equivalent to a single bulk server with rate k.

## Q3. Serverless and autoscaling performance models with several instances (for example Mahmoudi & Khazaei): how they compute per-request latency percentiles

### Takeaway
The Mahmoudi & Khazaei models predict instance counts, cold-start probability and *average* response time, not percentiles. The metric-based (Knative) model explicitly assumes per-container load λ/N under a fair load balancer: the split approximation, but fitted to data. BATCH is the serverless model that does produce percentiles. It does so by assuming infinite servers (no queueing), so the latency CDF comes only from batch forming plus deterministic service.

### Cited Findings
- **Mahmoudi & Khazaei, the papers.**
  - N. Mahmoudi, H. Khazaei, "Performance Modeling of Serverless Computing Platforms," *IEEE Trans. Cloud Computing* (2020), doi:10.1109/TCC.2020.3033373. It is an analytical model of scale-per-request platforms (AWS Lambda style) for QoS and cost. — [search result for the York PDF](https://pacs.eecs.yorku.ca/pubs/pdf/mahmoudi2020tccserverless.pdf) (that link returned 404 when fetched, so the full text was not read)
  - The later SimFaaS paper says these earlier analytical models "are limited to Markovian processes." — [SimFaaS, arXiv:2102.08904](https://export.arxiv.org/pdf/2102.08904) (from the search snippet)
- **Mahmoudi & Khazaei, the metric-based model.** "Performance Modeling of Metric-Based Serverless Computing Platforms," arXiv:2202.11247 (2022, TCC). From the full text:
  - It combines a CTMC infrastructure model (exponential provisioning and deprovisioning, µpro = 1 and µdep = 2 events/s) with a DTMC over the number of instances.
  - The metric model assumes that "using a fair load balancer … the service time and concurrency value for a given workload largely depend only on arrival rate per container, i.e., RPS or λ/N."
  - Mean concurrency is fitted by polynomial regression in λ/N.
  - Its performance output is "Average Response Time." No percentile output was found in the text.
  - Validation is real Knative runs, one hour per configuration, with fits reported as MSE and R². — [arXiv:2202.11247](https://arxiv.org/abs/2202.11247v1)
- **BATCH percentiles.** BATCH predicts the latency CDF, and so P95 and P99, by assuming no inherent queueing because each batch gets a fresh instance. The randomness comes from batch size at timeout and from the deterministic service S_k. — [BATCH full text](https://par.nsf.gov/servlets/purl/10206149)

### Inferences
- Neither serverless family offers a ready method for percentiles with a finite pool of k batching instances sharing a queue. Mahmoudi & Khazaei average over λ/N, which is the same split assumption that fails in CapacityBench. BATCH sidesteps queueing altogether.
- For CapacityBench, BATCH and the existing Neuts chain bracket the problem: k → ∞ (no queueing, forming at λ) versus k = 1. A pooled model could interpolate between them using the probability that all k containers are busy.

### Gaps
- The Mahmoudi & Khazaei TCC 2020 full text (the scale-per-request model) could not be retrieved. Whether it gives response-time distributions, rather than means only, is unconfirmed. From memory, it is a semi-Markov or CTMC model over instance count, with concurrency 1 per instance and no queue, but that was not verified here.
- I found no serverless model that computes percentiles for a finite pool with a shared queue and batching.

## Q4. Validation practice: how these papers compare model with simulator or measurement

### Takeaway
Validation is mostly visual, with single summary errors. Inoue overlays mean-latency curves on simulation and MLPerf measurements with no percentage error. BATCH reports latency-CDF agreement with "error consistently less than 9%" (MMPP(2)) and "<8%" (real traces) against AWS Lambda, without defining the error metric in the passage read. Symphony and Shepherd validate by end-to-end goodput at a p99 SLO, found by binary search. None reports percentile-specific error bands or a check on the sign of the error (over- versus underprediction), which is CapacityBench's main concern.

### Cited Findings
- **Inoue.**
  - Simulation comparison (Fig. 4) says ϕ1 is "fairly close" to the exact mean except at small ρ. No percentage error is given.
  - Real measurements: NVIDIA's MLPerf v0.5 implementation on EC2 V100 (FP16) and T4 (INT8), with MobileNet, ResNet50 and SSD-MobileNet, b_max = 64, 10 s per point, Poisson arrivals in the Server scenario.
  - The fit is good except near the stability boundary. The T4 departs earlier because of power-cap clock throttling.
  - Batch times are linear fits with R² ≈ 0.9998. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1912.06322)
- **BATCH, model validation.**
  - It first checks the deterministic-service assumption: the CV of batch service time is below 0.1 in every configuration.
  - It then compares predicted and measured latency CDFs on AWS Lambda over three models, B ∈ {15, 20}, T ∈ {10, 100, 1000} ms and two memory sizes, with MMPP(2) arrivals ("error consistently less than 9%").
  - On NYS Thruway and Twitter traces fitted to MAP(2) with KPC-Toolbox, the error is "consistently smaller than 8%."
  - The regression for service-time means has MAPE below 2% on held-out configurations.
  - The abstract summarises it as "average error is lower than 9%." — [BATCH full text](https://par.nsf.gov/servlets/purl/10206149)
- **BATCH, closed-loop check.** The optimizer's P95 is shown staying "close to the SLO target without violating it" over 24-hour traces. — [BATCH full text](https://par.nsf.gov/servlets/purl/10206149)
- **Symphony.**
  - Goodput is "the highest aggregate throughput … such that the p99 tail latency of each model" meets the SLO, found by binary search over fixed request rates in simulation and on testbeds.
  - It acknowledges a gap between analysis and measurement, attributed to arrival patterns and system delays. — [Symphony](https://arxiv.org/html/2308.07470v2)
- **Ramani & Tantawi (2026).**
  - Mean-latency errors against H100 measurements: ITL about 5% and 8%, TTFT 14% and 16%.
  - In closed-loop control, median in-loop errors are at most 5% (TTFT) and at most 9% (ITL), and the target was missed in 7 of 127 control cycles. — [arXiv:2609.20957](https://arxiv.org/abs/2609.20957)
- **Mahmoudi & Khazaei (Knative).** Validated against real Knative experiments (6 batches totalling one hour per configuration). The regression fit is reported as MSE (for example 0.1004 and 0.004) and R². — [arXiv:2202.11247](https://arxiv.org/abs/2202.11247v1)

### Inferences
- CapacityBench's validation already exceeds this practice. It compares the analytic p95 against the simulator per configuration with a ±10–15% target. For the pooled model, report:
  - the signed relative error of p95 by k, load, B and W;
  - the fraction of configurations that are underpredicted near the target, which is the costly error;
  - the decision-level agreement (predicted pass versus simulated pass).
- BATCH's practice of first checking each sub-assumption separately (deterministic service, CV < 0.1) carries over. Check the pooled model's components separately against the simulator before the end-to-end p95:
  - the probability that all k are busy;
  - the batch-size distribution;
  - the forming-wait distribution.

### Gaps
- BATCH's error metric for comparing CDFs (for example a maximum vertical gap, or the mean relative error of percentiles) is not defined in the passages read.
- I found no paper that reports p95 or p99 prediction error specifically for multi-replica batching against a simulator.

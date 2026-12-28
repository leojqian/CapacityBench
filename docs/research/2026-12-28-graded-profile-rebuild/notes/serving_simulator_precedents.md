# Serving-simulator precedents: how per-hardware profile tables are built and validated

Scope: Vidur, LLMServingSim, DistServe, Splitwise, Clockwork, INFaaS, Nexus, AlpaServe, Frontier (2025 and 2026 versions), and one study of GPU-to-GPU variation (Sinha et al., SC22). Sources are the papers on arXiv or USENIX, and the Vidur GitHub repository, read through `gh api` on 2026-12-28. Where a paper says nothing about a point, these notes say "not stated".

## Q1. How are operator or batch latencies profiled and summarised, and is host-to-host variation modelled?

### Takeaway
None of the precedents profiles more than one machine per hardware type, and none models variation from one host to the next. Each builds one table per (GPU type, model, parallelism setting), from a few warm-up runs and a handful of repetitions, and stores a central value. Vidur uses the median of 5–20 timed steps, fitted with a random forest. Clockwork uses a rolling 99th percentile of the last 10 runs. Nexus fits a linear model αb+β. Splitwise fits a piecewise-linear model. INFaaS measures each variant once, at batch sizes that are powers of two. Two systems make up for that drift at run time rather than in the table: Clockwork keeps a separate profile per worker and updates it continuously, and INFaaS monitors variant latency every 2 s. The only quantitative evidence on host-to-host spread comes from outside serving: GPUs of the same SKU differ by 8% on average and up to 22%.

### Cited findings

**Vidur (MLSys'24)**
- Profiling hardware: Azure Standard_NC96ads_A100_v4 VMs (4× A100 80GB each) and H100 VMs (4× H100 80GB each, pairwise NVLink). Kernels are timed with CUPTI. Token-level operators are profiled on a single GPU for every tensor-parallel sharding, attention prefill and decode are profiled separately, and collectives are profiled per topology. The paper does not say how many machines were used — [Vidur paper](https://arxiv.org/html/2405.05465)
- Warm-up and repetitions, from the code: the MLP profiler uses `WARMUP_STEPS = 2` and `ACTIVE_STEPS = 20`; the attention profiler uses `WARMUP_STEPS = 2` and `ACTIVE_STEPS = 5` — [vidur/profiling/mlp/mlp_wrapper.py](https://github.com/microsoft/vidur/blob/main/vidur/profiling/mlp/mlp_wrapper.py), [vidur/profiling/attention/attention_wrapper.py](https://github.com/microsoft/vidur/blob/main/vidur/profiling/attention/attention_wrapper.py)
- Profiling grid: token counts are dense where they are small. They run 1, 2, 4, then steps of 8 up to 1024, steps of 16 up to 2048, steps of 32 up to 4096, and coarser beyond that, up to 128K — [vidur/profiling/utils](https://github.com/microsoft/vidur/blob/main/vidur/profiling/utils/__init__.py)
- Summary statistic: the timer store records the min, max, mean and median of the repetitions. The predictors are trained on the median, through target columns such as `time_stats.<op>.median`, `time_stats.all_reduce.median` and `time_stats.send_recv.median` — [timer_stats_store.py](https://github.com/microsoft/vidur/blob/main/vidur/profiling/common/timer_stats_store.py), [sklearn_execution_time_predictor.py](https://github.com/microsoft/vidur/blob/main/vidur/execution_time_predictor/sklearn_execution_time_predictor.py)
- Interpolation: a random forest, because "random forest (RF) regression models achieve the right balance between data frugality and fidelity". Polynomial regression was rejected because it misses tile and wave quantization, and MLPs because they need too much data. A batch of P prefills is approximated as a single prefill of length √(Σp_i²) — [Vidur paper](https://arxiv.org/html/2405.05465)
- Model selection: `GridSearchCV` with 10-fold cross-validation (`k_fold_cv_splits=10`), scored by mean absolute percentage error. The random-forest grid is n_estimators ∈ {250, 500, 750}, max_depth ∈ {8, 16, 32} and min_samples_split ∈ {2, 5, 10}. A polynomial linear-regression predictor of degree 1–5 is also offered — [vidur/config/config.py](https://github.com/microsoft/vidur/blob/main/vidur/config/config.py)
- Host overhead: CPU-overhead modelling is off by default (`skip_cpu_overhead_modeling=True`). Other overheads are fixed constants: `nccl_cpu_launch_overhead_ms=0.02`, and batching-overhead fractions of 0.1 for attention prefill and decode — [vidur/config/config.py](https://github.com/microsoft/vidur/blob/main/vidur/config/config.py)
- Variation between hosts or runs: the paper neither models nor discusses it. The higher error on the 7B model is put down to CPU overhead — [Vidur paper](https://arxiv.org/html/2405.05465)

**Clockwork (OSDI'20), batched DNN serving, the closest precedent to CapacityBench**
- Predictability: on a V100 at batch size 1, "The 99.99th percentile latency was within 0.03% of the median latency." Running one inference at a time instead of several concurrently "reduces performance variability by two orders of magnitude while only minimally decreasing inference throughput". Running them concurrently gains up to 25% throughput but substantially increases latency variability — [Clockwork, arXiv 2006.02464](https://arxiv.org/abs/2006.02464)
- Profile structure: "a per-worker, per-model performance profile comprising processing time measurements of recent requests; profiles are updated continuously to tolerate shifts due to external factors". Action profiles are "measurements of past 10 actions duration, stratified by model, worker, and batch size", and take 40 bytes per (model, worker, batch size). A "brief profiling step" produces the seed estimate — [Clockwork](https://arxiv.org/abs/2006.02464)
- Summary statistic: the controller predicts with "a rolling 99th percentile measurement", which is why it "consistently overpredicts more than it underpredicts" — [Clockwork](https://arxiv.org/abs/2006.02464)
- Variance control: Clockwork "disables JIT compilation and the caching of CUDA kernels", pre-allocates memory, and does not run inside a container or VM "to avoid the performance" overhead — [Clockwork](https://arxiv.org/abs/2006.02464)
- Host-to-host variation: handled implicitly, because every worker has its own profile. It is not modelled explicitly — [Clockwork](https://arxiv.org/abs/2006.02464)

**Nexus (SOSP'19)**
- Profile: when a model is uploaded, "A profiler measures the execution latency and memory use for different batch sizes". Batched latency is fitted as `batch_lat(b) = αb + β`, where β is the fixed invocation cost. On a GTX 1080, batching at size 32 raises throughput 4.7–13.3× — [Nexus paper](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- Monotonicity: the scheduler "does not assume the linear relationship"; it assumes only that "the latency per input, ℓ(b)/b, is non-decreasing with batch size b" — [Nexus paper](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- Hardware: 16× GTX 1080Ti, and a deployment on 100× K80. The paper does not describe profiling separate hosts — [Nexus paper](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)

**INFaaS (ATC'21)**
- A one-time profile per variant: the profiler "conducts one-time profiling for each variant", measuring load latency, inference latency and peak memory at batch sizes 1–64 in powers of two, plus sentence lengths for NLP models. The paper does not state the repetitions, the warm-up or the summary statistic — [INFaaS, arXiv 1905.13348](https://ar5iv.labs.arxiv.org/html/1905.13348)
- Hardware: m5.2xlarge (CPU), p3.2xlarge (1× V100) and inf1.2xlarge (Inferentia) — [INFaaS](https://ar5iv.labs.arxiv.org/html/1905.13348)
- Drift is handled at run time, not in the profile. A daemon updates variant latencies every 2 s, and an "Interfered" state flags variants "experiencing higher inference latencies than the profiled values" — [INFaaS](https://ar5iv.labs.arxiv.org/html/1905.13348)

**AlpaServe (OSDI'23)**
- Treats execution as deterministic: "the request serving time is deterministic", since DNN latency "can be got in advance by profiling". It runs on AWS p3.16xlarge nodes (8× V100 16GB), 8 nodes and 64 GPUs in all. The profiling procedure is not detailed, and host noise is not modelled — [AlpaServe, arXiv 2302.11665](https://arxiv.org/html/2302.11665)

**DistServe (OSDI'24)**
- Latency model: an analytical model built from the FLOPs and memory accesses of the prefill and decode phases, with details in Appendix A, which I did not read. Testbed: 4 nodes × 8 A100-80GB SXM, 25 Gbps between nodes. Host variation is not mentioned — [DistServe, arXiv 2401.09670](https://arxiv.org/html/2401.09670)

**Splitwise (ISCA'24)**
- "We build a piece-wise linear performance model using performance profiles at various batch sizes", per machine type (DGX-A100 or DGX-H100). Communication between machines comes from benchmarking the KV-cache transfer over InfiniBand. There is no model of variation between hosts — [Splitwise, arXiv 2311.18677](https://arxiv.org/html/2311.18677)

**LLMServingSim (2024)**
- It does not profile GPUs. Hardware comes from an NPU simulator (GeneSys, a 128×128 systolic array at 1 GHz, tuned "to achieve similar performance to the GPU baseline"). Simulated results are cached and reused per transformer block, a 6.4–12.2× speed-up — [LLMServingSim, arXiv 2408.05499](https://arxiv.org/html/2408.05499)

**Frontier (2025 arXiv 2508.03148; revised May 2026 as arXiv 2605.21312)**
- Profiling: "single-GPU sharded mode", which materialises each rank's slice and stubs out the collectives, on H800 servers. "Each kernel is measured in two modes: kernel-only for GPU-side duration and launch-inclusive for host-side launch overhead." The paper does not state warm-up, repetitions or the summary statistic — [Frontier 2026](https://arxiv.org/html/2605.21312)
- Predictors: linear regression or a small random forest for operators that scale with token count, and random forests over richer features for attention and MoE GroupedGEMM. Examples of those features are percentiles of per-request length and the variance of expert load — [Frontier 2026](https://arxiv.org/html/2605.21312)
- Host overhead follows Vidur's approach, and the authors concede it "may still lack robustness". No noise model is described — [Frontier 2026](https://arxiv.org/html/2605.21312)
- Operator-level prediction error on H800 (BF16, p50/p95): attention 3.5%/14.2%, linear 3.3%/6.4%, GroupedGEMM 1.4%/5.3% — [Frontier 2026](https://arxiv.org/html/2605.21312)

**Variation between GPUs of the same SKU (outside the serving literature)**
- Sinha et al. (SC22) cover more than 18,800 GPU-hours on more than 90% of the GPUs in five clusters (Summit, Vortex, Frontera, Longhorn, Corona). They find "8% (max 22%) average performance variation" despite the same architecture and SKU, with outliers "up to 1.5X slower than the median GPU", and attribute it mainly to GPU power management — [Sinha et al., arXiv 2208.11035](https://arxiv.org/abs/2208.11035)
- A secondary summary of the same paper reports that on Longhorn, 18% of GPUs ran SGEMM 6–7% slower than the fastest GPUs. A follow-up (PAL) reports that the variability is stable over time, so a slow GPU stays slow. I have not checked either claim in the primary text — [search summary of 2208.11035](https://arxiv.org/pdf/2208.11035), [PAL, arXiv 2408.11919](https://arxiv.org/pdf/2408.11919)

### Inferences
- Fitting the median of a few repetitions after 2 warm-up steps is the accepted norm (Vidur). Our sweep is already at least that thorough per point. What it lacks, like every precedent, is samples from several hosts.
- Clockwork's design tells us to keep profiles per worker if hosts differ. A simulator that grades configs on a fleet it has not seen cannot do that, so it needs either a fleet-level central value with a reported spread, or an explicit random effect per host.
- The SC22 figure of 8% average and up to 22% sits in the same range as our ~10% table error. Variation between hosts is therefore a plausible cause, not one to dismiss. That is my inference; SC22 measured HPC GPUs (mostly V100), not Modal's T4, L4, A10, L40S or A100.
- For cross-encoder batches, the right functional form between profiled batch sizes is a monotone or piecewise-linear fit (Nexus, Splitwise), checked for ℓ(b)/b non-decreasing. A random forest pays off only for high-dimensional inputs, such as Vidur's token mixes.

### Gaps
- Vidur, DistServe, Splitwise and Frontier do not say how many physical machines they profiled.
- Nexus and INFaaS do not report repetitions or warm-up.
- I did not read DistServe's Appendix A, so its coefficient-fitting method is not confirmed.
- I did not check LLMServingSim 2.0 or other 2025–26 simulators such as APEX, AIConfigurator and TokenSim beyond what Frontier 2026 says about them.

## Q2. How do they validate end to end, at which loads, and is error higher at high load?

### Takeaway
The headline numbers are a few percent: Vidur under 9%, P95 within 3.33% on static workloads, and under 5% on most dynamic workloads at 85% of capacity. DistServe and AlpaServe are within 2 points of SLO attainment, Splitwise has under 3% model MAPE, and Frontier 2026 has under 4% throughput error. But these numbers are measured on the profiled hardware, and mostly below saturation. Vidur, the one paper that tests close to capacity, reports error rising to 12.65% at 95% load and explains why.

### Cited findings
- **Vidur:** models LLaMA2-7B and 70B, InternLM-20B and Qwen-72B, on the Chat-1M, Arxiv-4K and BWB-4K traces.
  - Static workloads: "Vidur predicts even the tail latency (P95) with upto 3.33% error".
  - Dynamic workloads at 85% of capacity: under 5% error "in almost all scenarios". The abstract claims under 9% overall.
  - Appendix A.1 adds 75% and 95% of capacity. At 95%, LLaMA2-7B reaches a maximum error of 12.65%, because "as we approach capacity point, any small deltas in prediction can lead to significant blow up of the errors."
  - The metric is normalised end-to-end latency (median and P95). Static validation excludes scheduling delay.
  - [Vidur paper](https://arxiv.org/html/2405.05465)
- **Clockwork:** 12 servers, each with 2× V100 32GB, replaying 6 hours of the Microsoft Azure Functions trace with 61 models (4,026 instances) at an average of 9,638 requests/s with a 100 ms SLO. "Out of a total of 208 million requests, only 58 failed due to action timing mispredictions."
  - Per-action prediction error for INFER: the 99th-percentile overprediction is 144 µs and underprediction 55 µs. Errors compound about 4× into a 99th-percentile completion-time error of about 1 ms, and in rare cases exceed 10 ms.
  - Scale-out used emulated workers, which "wait for a period of time according to the pre-profiled model measurements" (10–150 workers, peak about 40,000 requests/s at 40 workers).
  - [Clockwork](https://arxiv.org/abs/2006.02464)
- **DistServe:** SLO attainment in the real system against the simulator, at 1.0–4.0 requests/s, for vLLM and DistServe-Low. Examples: vLLM at 2.0 requests/s, 52.8% real against 51.0% simulated; DistServe-Low at 4.0 requests/s, 70.0% against 68.9%. "The error is less than 2% in all cases". The rows I read show a largest gap of 1.8 points, and the ablation model is OPT-66B on ShareGPT — [DistServe](https://arxiv.org/html/2401.09670)
- **AlpaServe:** SLO attainment in the real system against the simulator, at SLO scales from 0.5× to 10×. "The error is less than 2% in all cases". The largest gap is 1.6 points (79.0% real against 80.6% simulated). Only SLO attainment is validated — [AlpaServe](https://arxiv.org/html/2302.11665)
- **Splitwise:** "a mean absolute percentage error (MAPE) of less than 3% when evaluated with a 80:20 train:test dataset split". This is a held-out split of profile points on the same hardware, not new hosts. The simulator was also "cross-validated ... with hardware experiments" and checked against production load over more than 50K iterations — [Splitwise](https://arxiv.org/html/2311.18677)
- **LLMServingSim:** throughput over time against vLLM on 4× RTX 3090. The abstract says "less than 14.7% error rate" while the introduction says "average 14.7%", which is inconsistent. Against NeuPIMs, the geometric-mean error is 8.88% and below 20% overall. Workloads are ShareGPT and Alpaca with Poisson arrivals — [LLMServingSim](https://arxiv.org/html/2408.05499)
- **Frontier 2025:** reported, in a search summary, as more than 95% of errors below 6%, but throughput within a 19.0–23.2% relative error band — [Frontier 2025, arXiv 2508.03148](https://arxiv.org/html/2508.03148v1). I did not check the full text.
- **Frontier 2026:** on 16× H800, average throughput error is under 4%.
  - Co-located serving: 32 cases, within 9.37% of vLLM.
  - Prefill-decode disaggregation: 32 cases, all within 10.99%, 29 within 9% and 20 within 3%.
  - It claims to cut end-to-end error relative to prior simulators from 44.9% to 6.4% (co-located) and from 51.7% to 2.6% (disaggregated).
  - It finds that AIConfigurator reaches 170–200% error on end-to-end makespan in decode-heavy cases, and that Vidur's token-count proxies give a mean FlashAttention error of 32.6%.
  - It reports no analysis of error against request rate.
  - [Frontier 2026](https://arxiv.org/html/2605.21312)

### Inferences
- The "±2%" claims (DistServe, AlpaServe) are measured on SLO attainment, which saturates near 0% and 100%, and on the profiled testbed. They are easier to meet than a p95 latency error, so they are not like-for-like with our "±10% p95" figure.
- Vidur's result at 95% of capacity is the precedent for our finding that the queueing model is sound while table bias is amplified near the knee. A table error of x% turns into a much larger p95 error near saturation. CapacityBench oracles sit by construction at the cheapest passing config, close to that knee, so we should expect the largest amplification there.
- Clockwork shows that a rolling p99 estimate deliberately over-predicts, which is safe for SLOs but biases cost. CapacityBench needs an unbiased central estimate for grading, so it should use the median or mean, not a high percentile.

### Gaps
- Apart from Vidur, no paper reports validation error as a function of load.
- I did not read the full text of Frontier 2025, so the 19–23% band comes from a search summary.

## Q3. Does any precedent validate on hardware instances other than those profiled?

### Takeaway
I found none. Every simulator validates on the same testbed it was profiled on, or on the same VM type, or with a split that holds out profile points rather than hosts (Splitwise's 80:20). Clockwork sidesteps the question by re-profiling every worker online. Out-of-sample validation on new hosts would therefore be a methodological contribution of CapacityBench, not a standard it has to meet.

### Cited findings
- Vidur lists the same A100 and H100 VM types for profiling and evaluation, and does not describe separate validation hosts — [Vidur paper](https://arxiv.org/html/2405.05465)
- Splitwise's model is validated on an 80:20 split of the profile data, with the model built per machine type — [Splitwise](https://arxiv.org/html/2311.18677)
- DistServe and AlpaServe validate on the testbed they evaluate on (32× A100 and 64× V100 respectively) — [DistServe](https://arxiv.org/html/2401.09670), [AlpaServe](https://arxiv.org/html/2302.11665)
- Frontier 2026 ran its motivation experiments on 8× A800 and its fidelity validation on H800. That is a switch of hardware type between studies, not a test on held-out hosts of the same type. The H20 results are in an appendix I did not read — [Frontier 2026](https://arxiv.org/html/2605.21312)
- Clockwork keeps profiles per worker that are "updated continuously to tolerate shifts due to external factors". It makes no claim that a profile transfers between hosts — [Clockwork](https://arxiv.org/abs/2006.02464)
- LLMServingSim validates a simulated NPU tuned to approximate RTX 3090s against real 3090s. That is a mismatch between hardware models, not held-out hosts — [LLMServingSim](https://arxiv.org/html/2408.05499)

### Inferences
- Variation between hosts of the same SKU is documented at 8% on average and up to 22% (SC22), yet no serving simulator tests on held-out hosts. Their headline errors are therefore probably optimistic for a cloud fleet such as Modal's, where each container may land on a different physical host.

### Gaps
- I did not check whether the Vidur artifact or the later 2025–26 work (LLMServingSim 2.0, APEX, AIConfigurator) reports cross-host validation. The sources I read do not.

## Q4. Lessons for a small batched-inference benchmark (CapacityBench)

### Takeaway
Keep the conventional table recipe: warm-up, a median over repetitions, and a monotone or piecewise-linear interpolation in b. Then add the two things the precedents skip: samples from several hosts per GPU type, and validation on held-out hosts at loads near the knee. Report the spread between hosts alongside the table, and frame residual table error the way Vidur does, as amplified near capacity.

### Cited findings (the basis for each lesson)
- **Summary statistic:** use the median of the repetitions after a short warm-up, as Vidur does (2 warm-up steps, 5–20 timed steps, target `*.median`) — [Vidur repo](https://github.com/microsoft/vidur/blob/main/vidur/execution_time_predictor/sklearn_execution_time_predictor.py). Do not use a high-percentile predictor, which is biased upward by design — [Clockwork](https://arxiv.org/abs/2006.02464)
- **Functional form in b:** αb+β, or piecewise linear, with ℓ(b)/b non-decreasing as the assumption to check — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf), [Splitwise](https://arxiv.org/html/2311.18677). Hold out profile points to measure interpolation error, as Splitwise's 80:20 split does and as Vidur's 10-fold MAPE grid search does — [Splitwise](https://arxiv.org/html/2311.18677), [Vidur config](https://github.com/microsoft/vidur/blob/main/vidur/config/config.py)
- **Measure GPU time and host time separately:** profile kernel-only and launch-inclusive time, as Frontier does, because host and CPU overhead is the component every precedent finds least robust — [Frontier 2026](https://arxiv.org/html/2605.21312), [Vidur paper](https://arxiv.org/html/2405.05465) (7B error put down to CPU overhead)
- **Reduce variance at measurement time:** run one batch at a time, with no concurrent execution (two orders of magnitude less variability), and disable JIT and kernel caching or warm them up — [Clockwork](https://arxiv.org/abs/2006.02464)
- **Expect variation between hosts:** 8% on average and up to 22% between GPUs of the same SKU, persistent per GPU — [SC22](https://arxiv.org/abs/2208.11035), [PAL](https://arxiv.org/pdf/2408.11919)
- **Validate near the knee:** Vidur's error grows from under 5% at 85% of capacity to 12.65% at 95% — [Vidur paper](https://arxiv.org/html/2405.05465)

### Inferences
- **Sampling hosts:** profile k ≥ 3–5 separate containers per GPU type, which on Modal very probably means distinct physical hosts. Store the median across hosts of the per-host medians as the table, and keep the per-host values. That separates within-host noise, which the precedents measure, from between-host spread, which they do not.
- **Held-out hosts:** validate end to end on containers that did not contribute to the table, at loads that include the oracle's operating point. Report p95 error by load band, following Vidur's 75/85/95% presentation.
- **Simple fits:** with 5 GPU types and one model family, a monotone piecewise-linear h(b) is enough, and easier to audit than a random forest. Use leave-one-batch-size-out error as the interpolation check.
- **Tolerance:** if the spread between hosts is around 5–10%, a table can only be as accurate as that spread for an unseen host. The acceptance criterion should be stated relative to the measured spread, not as an absolute 2% borrowed from DistServe or AlpaServe, whose ±2% is on SLO attainment and in-sample.
- **Rolling recalibration:** the in-run host calibration that brought validation within ±10% is the CapacityBench analogue of Clockwork's per-worker profiles. It is legitimate in validation, but it cannot be used in grading, so the grading table must be a fleet-level estimate.

### Gaps
- None of the precedents is a serverless platform with per-container host assignment like Modal's. The extent of host heterogeneity on Modal's T4, L4, A10, L40S and A100-40GB pools has to be measured; no published source covers it.

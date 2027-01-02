# Per-GPU non-blocking per-request overhead: how serving simulators, capacity planners and SLO checks should handle it

Scope: how a GPU-serving simulator and grader (CapacityBench) should treat a fixed per-request overhead that does not occupy the accelerator. This overhead is measured separately per GPU type: A100 16.05 ms, T4 12.29 ms, A10 9.49 ms, L4 0 ms, L40S 0 ms. The grader checks an end-to-end p95 target.

Labels: "Cited" = stated by the linked source and read in this session. "Inference" = my reasoning. Repository facts are cited to file paths.

Repository context read for this note:
- `docs/thesis.md` lines 79, 264, 558, 665, 667 say the simulator leaves out per-call overhead. The calibration measured "about 75–105 ms of per-call overhead on Modal, on CPU sleep containers". Real p95 was 10–36% above simulated on all 4 calibration configs, and the calibration oracle's real margin was 6%.
- `reports/CapacityBench profile measurement design.md` (lines 3, 76) already warns that folding a non-blocking overhead into the batch-latency tables "flips which GPU the oracle picks".

---

## 1. How do established serving simulators and capacity models handle fixed per-request overheads, and do they model them per hardware?

### Takeaway
None of the systems I could check models a separate, per-hardware, non-accelerator per-request overhead as a first-class parameter. The two paths they take:
- Simulators such as Vidur profile accelerator operator time per GPU SKU and leave CPU overhead implicit; their largest errors are attributed to it.
- Serving systems and measurement tools (Clipper, Clockwork, Triton perf_analyzer) decompose latency into queue, compute and "overhead" components and measure that overhead empirically. They then bind the SLO either on the end-to-end time or on batch evaluation time.

Measuring the overhead per GPU and keeping it outside the blocking batch time is therefore consistent with practice. A per-GPU constant has no direct precedent, so it needs its own justification.

### Cited Findings
- **Vidur profiles per GPU.** It ships "profiling information for popular hardware like A100 and H100 GPUs", profiled on Azure NC96ads_A100_v4 (4× A100 80GB) and H100 VMs, and its search chooses between A100 and H100 SKUs. Its runtime estimator covers GPU operator runtimes and scheduling; the paper does not describe any separate CPU-overhead model. — [Vidur, MLSys 2024 (arXiv HTML)](https://arxiv.org/html/2405.05465)
- **Vidur's errors trace to CPU overhead.**
  - The abstract claims "less than 9% error". P95 error on static workloads is "upto 3.33%", and below 5% in almost all dynamic scenarios at 85% of capacity.
  - LLaMA2-7B shows "slightly higher error due to CPU overheads, the errors cascade", "up to 12.65% maximum error" at 95% of capacity.
  - The real baseline used CUDA graphs, "which eliminates unnecessary CPU overheads".
  - — [Vidur (arXiv HTML)](https://arxiv.org/html/2405.05465)
- **Clipper measures system overhead with a no-op container.** "The No-Op Container measures the system overhead of the model containers and RPC system." Its latency decomposition shows a "predict" bar (framework inference), a "queue" bar (waiting for the GPU), and a top bar for "the remaining system overhead, including query serialization and deserialization as well as copying into and out of the network stack". "the RPC overheads are minimal on these workloads". — [Clipper, NSDI 2017 (PDF)](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-crankshaw.pdf)
- **Clipper's batch tuning binds on batch evaluation time, not end-to-end time.** Its AIMD batch sizing defines the optimum as "the batch size that maximizes throughput subject to the constraint that the batch evaluation latency is under the target SLO". It increases the batch "until the latency to process a batch exceeds the latency objective", then backs off 10%. Batching "amortizes the cost of RPC calls and internal framework overheads such as copying inputs". Separately, straggler mitigation keeps a frontend "latency deadline determined by the latency SLO". — [Clipper (PDF)](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-crankshaw.pdf)
- **Clockwork treats GPU execution as predictable and leaves the network out of its model.**
  - Inputs arrive "over the network into main memory", are "copied from main memory to GPU memory over the PCIe interconnect", and outputs are copied back.
  - Its per-model table gives input and output sizes (e.g. 602 kB in, 4 kB out for ResNet-class models) and weight-transfer times (e.g. 95.3 MB → 7.77 ms).
  - For ResNet50 at batch 1 on a V100, "The 99.99th percentile latency was within 0.03% of the median latency."
  - INFER prediction errors at p99 are 144 µs (over-prediction) and 55 µs (under-prediction).
  - "Clockwork does not explicitly consider the network in its scheduling decisions; the occasional network latency spikes of dozens of ms during our experiments had negligible impact on our results." It "does assume that the network has mostly-predictable latency between the controller and workers".
  - — [Clockwork, OSDI 2020 (PDF)](https://www.usenix.org/system/files/osdi20-gujarati.pdf)
- **Triton perf_analyzer splits client-side from server-side latency.**
  - Server side: "Queue", "Compute" (which "includes time copying data to and from the GPU"), and "Overhead": "the average time spent in the endpoint that cannot be correctly captured".
  - Client side: HTTP send/recv, response wait, and gRPC (un)marshal.
  - It reports "latency and throughput as seen from Perf Analyzer and also the average request latency on the server". Its CSV has "Network+Server Send/Recv" and p50/p90/p95/p99 columns.
  - — [Triton perf_analyzer: measurements and metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/measurements_metrics.html)

### Inferences
- **Precedent for each half of the design.** A non-blocking overhead that does not occupy the GPU matches Clipper's picture: the RPC and serialization overhead overlaps with the next batch already queued on the GPU. That supports keeping it out of `latency_ms[b]`. Measuring it per hardware has precedent only for the accelerator part (Vidur per SKU). I found no simulator that profiles the non-accelerator part per GPU type.
- **Clockwork's result is a useful contrast.** The accelerator part is nearly jitter-free (0.03% from median to p99.99). The variable part of serving latency therefore lives in exactly the overhead CapacityBench is adding: network, RPC and host-side work. That bears on question 2.

### Gaps
- I did not read primary text for LLMServingSim, the DistServe or Splitwise simulators, INFaaS, Nexus, AlpaServe or MArk in this session (tool-call budget). I cannot say from a primary source whether any of them models a per-hardware non-accelerator overhead. The report writer should not claim they do or do not.
- I did not find the exact definition behind perf_analyzer's percentile columns (client-observed vs server). The metrics page does not define it.

---

## 2. When is it valid to treat the overhead as a constant shift of the p95, and when must it be applied per request? How large is the jitter?

### Takeaway
For a constant overhead c, "check against target − c" and "add c to every request" give identical verdicts, including under nearest-rank p95 with drops as inf. A real overhead is never exactly constant: network and RPC paths on clouds show jitter of milliseconds to tens of milliseconds, with occasional spikes. With jitter, the p95 of (latency + overhead) is not p95 + mean overhead.

Because CapacityBench's oracle sits just inside its target by construction (thesis line 264), even a few ms of jitter can flip a verdict. So the constant shift is valid only if the overhead's spread is small next to the oracle's p95 margin. Otherwise draw it per request.

### Cited Findings
- **Accelerator execution is nearly constant; system components are not.**
  - DNN execution in isolation: p99.99 within 0.03% of the median.
  - Running inferences concurrently gains "up to 25% throughput" but at "a cost of substantially increased latency variability", owing to interleaved GPU and OS execution.
  - Clockwork lists "out-of-order scheduling, interference from concurrency, power saving modes, and network queuing delays" as sources of tail variability, and observed "occasional network latency spikes of dozens of ms".
  - — [Clockwork (PDF)](https://www.usenix.org/system/files/osdi20-gujarati.pdf)
- **Cloud network latency and bandwidth vary over time and by provider.**
  - Google Cloud latency has "an upper limit of 10ms".
  - On GCE, average RTT is "about 2.3ms" with 9K writes, versus latencies "as high as 10ms" with the default 128K writes.
  - On EC2, latency "increases by two orders of magnitude" once traffic shaping kicks in.
  - Consecutive 10-second bandwidth samples differ by up to 33% (HPCCloud) and 114% (GCE).
  - Base latency "can vary by a factor of almost 10x between clouds".
  - — [Uta et al., NSDI 2020 (ar5iv)](https://ar5iv.labs.arxiv.org/html/1912.09256)
- **Modal's own overhead is variable and depends on routing and region.**
  - "End-to-end Function Call latencies have dropped by roughly 80ms at p50" after a routing rewrite.
  - The legacy routing could add "up to a few 100ms of network latency to each Function Call".
  - Inputs over 2 MiB go through blob storage first, which adds extra network trips.
  - Async Python servers are susceptible to "event loop lag".
  - — [Modal blog: Bringing serverless functions closer to the speed of wire](https://modal.com/blog/bringing-serverless-functions-closer-to-the-speed-of-wire)
- **Further Modal figures, from search summaries only (pages not fetched):** Modal reports cutting p50 from 39 ms to 6 ms on its lighter "Servers" path ([Modal blog: serverless servers](https://modal.com/blog/serverless-servers)), and its LLM guide states network overhead below 100 ms for regionalized deployments ([Modal: High-performance LLM inference](https://modal.com/docs/guide/high-performance-llm-inference)).
- **Modal does not promise a stable overhead.** Its endpoint benchmark results "are point-in-time measurements" affected by fleet size, placement and cold starts. — [Modal: endpoint benchmarks](https://modal.com/docs/guide/endpoint-benchmarks)
- **The repository's own measurements disagree with each other.** The calibration measured about 75–105 ms per-call overhead on CPU sleep containers, and real p95 was 10–36% above simulated. — `docs/thesis.md` lines 665–667.

### Inferences
**Exact equivalence for a constant.**
- `np.percentile(x + c, 95, method="inverted_cdf") == np.percentile(x, 95, method="inverted_cdf") + c` for any constant c. Nearest-rank picks an order statistic, and adding c preserves order.
- Dropped requests stay inf.
- So `p95(L + c_g) ≤ T` exactly when `p95(L) ≤ T − c_g`. The proposed per-GPU target shift is exact under a constant-overhead model, and so is the "add to every request" alternative. Neither affects queueing, because the overhead is non-blocking and does not delay the next batch.

**Per-request variable overhead O, independent of L.**
- Bounds: `p95(L) + min(O) ≤ p95(L + O) ≤ p95(L) + max(O)`.
- p95(L + O) is generally not equal to p95(L) + mean(O). Quantiles are not additive, and the sum can sit on either side of p95(L) + p95(O).
- The constant shift by the mean or median is therefore biased. The size and sign of the bias depend on how heavy the tails of L and O are.

**Rule of thumb.**
- Safe to use a constant shift: when the overhead's IQR or p95−p50 spread is small next to the oracle's slack, T − p95_oracle(L).
- Must convolve per request: when the spread is a sizeable fraction of that slack, or when the overhead has rare spikes (Clockwork's "dozens of ms") on a scale comparable to the 28–50 ms `embed-small` targets.
- Given those targets and an oracle that sits just inside them, a few ms of jitter is already material.

**The repository's measurements are inconsistent.**
- The CPU sleep calibration measured 75–105 ms of per-call overhead (thesis line 665).
- The per-GPU "non-blocking" figures are 0–16 ms.
- They cannot be the same quantity. The per-GPU figures look like a residual: end-to-end minus simulated queueing and handler time, from a saturation or regression fit. That residual soaks up any error in the handler-time tables, so it is not a clean measurement of network or RPC overhead. The team should reconcile the two before either enters grading.

### Gaps
- I found no primary source giving the per-request jitter distribution (p50, p95, p99) of Modal's function-call or web-endpoint overhead. Modal publishes only p50 improvements and bounds.
- I found no published measurement of per-request RPC jitter for embedding or reranker endpoints in particular.

---

## 3. Why would a non-blocking overhead differ by GPU type on a serverless platform? Is the difference stable, and is a 0 ms reading real?

### Takeaway
There are plausible mechanisms for a real per-GPU difference: different host CPUs and instance families per GPU type, different clouds or regions behind each GPU type, PCIe and host-copy paths, and tokenisation on different CPUs. But no source documents a stable per-GPU overhead on Modal.

Systems research shows that "identical" hardware and cloud networks vary between runs and over time. Unless repeated measurements over several containers and sessions give non-overlapping confidence intervals, the difference should be treated as unverified.

A reading of exactly 0 ms is physically implausible for an end-to-end RPC path. It most likely comes from a residual estimate clipped at zero, or from error in the handler-time model, not from a real absence of overhead.

### Cited Findings
- **Inference involves host-side steps.** Network receive into host memory, PCIe copy to the GPU, and a PCIe copy back. — [Clockwork (PDF)](https://www.usenix.org/system/files/osdi20-gujarati.pdf)
- **Hardware variation.** "software run repeatedly on the same server (or a different server with supposedly identical parts) can produce performance results that differ with each execution". This comes from about 900,000 data points on 835 servers over 10 months. — [Maricq et al., "Taming Performance Variability", OSDI 2018](https://www.usenix.org/conference/osdi18/presentation/maricq)
- **Cloud networks vary between providers and over time, and provider policies change underneath experiments.**
  - Base latency differs by "almost 10x between clouds".
  - EC2 token-bucket throttling starts "after about 10 minutes of continuous transfer".
  - EC2 c5.xlarge NICs were "capped to 5 Gbps", "though not consistently", from August 2019.
  - — [Uta et al., NSDI 2020](https://ar5iv.labs.arxiv.org/html/1912.09256)
- **Routing region and compute region both shift Modal latency.**
  - EU users with containers in the EU paid "~200ms spent on the network roundtrips to us-east" under the old routing. — [Modal blog: speed of wire](https://modal.com/blog/bringing-serverless-functions-closer-to-the-speed-of-wire)
  - Routing region and compute region can be set independently. — [Modal: endpoint benchmarks](https://modal.com/docs/guide/endpoint-benchmarks)
- **Modal runs across several hyperscalers.** A Modal blog post notes that hyperscalers "are significantly differentiated at the instance type level". This is from a search summary only, not read in full. — [Modal blog: GPU health](https://modal.com/blog/gpu-health)
- **I found no Modal documentation of per-GPU host CPU or core specs.** The GPU reference page lists the types (T4, L4, A10, L40S, A100 40/80GB, H100, …) but not their host CPUs. — [Modal GPU reference](https://modal.com/docs/reference/modal.gpu)

### Inferences
**Likely real sources of a per-GPU difference.**
- (a) Each GPU type may be sourced from a different cloud, region or instance family, giving a different network path to the routing region and a different host CPU. This would move the serialization and tokenisation time of a CPU-bound Python handler.
- (b) Event-loop or GIL contention in the handler container, which scales with host CPU speed.
- These effects are stable only while Modal's placement for that GPU type stays fixed, which Modal does not guarantee.

**Why the GPU ordering looks suspicious.**
- The ordering is A100 > T4 > A10 > L4 = L40S = 0.
- It does not follow GPU generation or speed (L4 and T4 are both low-end; the A100 is high-end).
- That pattern fits an artefact better: either placement, or a residual that absorbs per-GPU error in `latency_ms[b]`.
- With a fit residual, any underestimate of handler time on A100 and T4 shows up as "overhead", and any overestimate on L4 and L40S is clipped to 0.

**Tests to decide whether the 0 ms readings are real.**
1. Check the estimator. If it computes max(0, ·), report the unclipped value and its confidence interval. A negative point estimate means the handler-time table for that GPU is too high, not that the overhead is 0.
2. Run a no-op or echo handler on every GPU type: the Clipper "No-Op Container" method. Its end-to-end latency minus in-container time is the pure platform overhead, free of any model-time error. If the L4 and L40S echo latency is in line with the other GPUs, the 0 is a fitting artefact.
3. Time every request at four points: client send, handler entry, handler exit, client receive. Report client latency minus handler time per request, in the style of perf_analyzer's split between client and server latency. This yields the distribution, not just a constant.
4. Repeat across at least 3 containers per GPU and at least 2 sessions on different days. Report bootstrap confidence intervals of the median and p95 (Uta et al.: 95% CIs within 1% of the median can need "70 repetitions or more"). Call a per-GPU difference real only if the confidence intervals do not overlap across sessions.

### Gaps
- No primary source states which cloud or host CPU Modal uses for each GPU type, or whether that mapping is stable.
- I could not see how the 16.05, 12.29, 9.49, 0 and 0 ms figures were computed. I found no file in the repository's docs or reports that defines the estimator, so I could not confirm the clipping hypothesis.

---

## 4. How do SLO definitions in the serving literature and in MLPerf separate server-side from end-to-end latency, and which one do benchmark targets bind?

### Takeaway
Benchmark rules bind the latency the load generator sees, which includes the system's own network and pre- and post-processing unless they are explicitly listed as untimed. Batch-tuning mechanisms inside serving systems often bind the server-side batch time instead.

CapacityBench's end-to-end p95 target is therefore the MLPerf-style choice. The overhead it includes must be modelled by the grader and disclosed to the agent. It cannot be silently folded into a lower target that the agent never sees per GPU.

### Cited Findings
- **MLPerf's latency definition.** MLPerf Inference defines latency as "the time from when the LoadGen was scheduled to pass a query to the SUT" until the SUT replies. The Server scenario binds the 99th-percentile latency to a benchmark-specific bound, e.g. Llama2-70b Server TTFT/TPOT 2000 ms/200 ms and DLRMv3 80 ms. — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **What MLPerf times.** "Sample-independent pre-processing that matches the reference model is untimed." That covers an enumerated list: resize, crop, normalization, format conversion, and tokenisation with the reference tokenizer. "Any other pre- and post-processing time is included in the wall-clock time for a run result". — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **MLPerf Network division.** "Everything outside the LoadGen node should be considered as part of the SUT, for instance for counting power and latency". "All queries must be transferred over the network." — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **MLPerf statistical rules for the tail.**
  - Server runs last at least 600 s.
  - For the p99 with 99% confidence and a 0.05% margin, the suggested minimum is 270,336 queries.
  - Early stopping penalises runs that are too short.
  - — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **Clipper binds the SLO at two levels.** AIMD binds batch evaluation latency (server side) to the SLO. The straggler-mitigation deadline at the frontend keeps "model container tail latencies from propagating to frontend applications". — [Clipper (PDF)](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-crankshaw.pdf)
- **Clockwork's SLO and its blind spot.** Clockwork evaluates on "100 ms latency targets for 99.9999% of requests" and goodput "within the SLO". Its scheduler ignores network time, relying on the network being "mostly-predictable". — [Clockwork (PDF)](https://www.usenix.org/system/files/osdi20-gujarati.pdf)
- **Triton perf_analyzer reports both views.** It gives client-observed latency and server-side request latency separately. — [Triton perf_analyzer](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/measurements_metrics.html)

### Inferences
**Binding the end-to-end latency is the MLPerf convention.** The MLPerf analogue to CapacityBench's overhead is "network and non-reference pre- and post-processing". MLPerf includes it in the timed latency.

**Every overhead applied to the grade must be disclosed.** MLPerf's untimed and timed list is public. By the same logic, CapacityBench should state per GPU in `render()` that a non-blocking overhead of x ms is added end to end. Otherwise an agent that plans correctly against the stated service model is graded against a hidden term. That undermines the "measures planning against a stated service model" claim (thesis line 80).

**Comparing the proposed fix with the current simplification:**

| Approach | Whose target it changes | Disclosure needed |
|---|---|---|
| Subtract the maximum overhead for every GPU (current) | All GPUs equally, so it penalises the GPUs with low overhead | Same |
| Target − c_g per GPU (proposed) | The agent's effective target depends on the GPU | Each c_g must be disclosed |

Under the proposed fix the oracle and the agent see the same per-GPU rule only if the agent is told each c_g.

### Gaps
- I did not verify how AlpaServe, DistServe, Splitwise or INFaaS phrase their SLOs: whether they bind end to end or server side. They were not read in this session.

---

## 5. What disclosure or validation is expected when grading depends on such a measured constant?

### Takeaway
The expected minimum has five parts:
- report the measurement protocol and the raw distribution;
- give confidence intervals from repeated runs on fresh instances across time;
- record environment "fingerprints";
- run a sensitivity analysis showing how the ranking or oracle changes across the constant's plausible range;
- keep grading reproducible by freezing the measured values with the task set.

CapacityBench already found that the oracle GPU flips between 0 ms and 16.1 ms. That makes the sensitivity disclosure mandatory, not optional.

### Cited Findings
- **Uta et al.'s guidelines for cloud experiments.**
  - Compute confidence intervals for the median and the tail.
  - Test for normality, independence and stationarity, and use nonparametric methods if they fail.
  - Publish "as much detail as possible about experiment setup".
  - Record performance "fingerprints" (micro-benchmark baselines) and compare only when baselines match.
  - Use fresh VMs for each experiment where feasible.
  - Randomise the order of runs.
  - Repeat across diurnal and calendar cycles.
  - A 95% CI within 1% of the median can need "70 repetitions or more".
  - — [Uta et al., NSDI 2020](https://ar5iv.labs.arxiv.org/html/1912.09256)
- **Maricq et al.** Recommend experiment parameters, such as the number of repetitions, "based on statistical analysis of historical data", implemented in their CONFIRM tool. — [Maricq et al., OSDI 2018](https://www.usenix.org/conference/osdi18/presentation/maricq)
- **MLPerf** enumerates exactly what is untimed and fixes minimum durations and query counts so that tail percentiles are statistically supported. — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **Modal** warns that its benchmark measurements are point-in-time and depend on placement. — [Modal: endpoint benchmarks](https://modal.com/docs/guide/endpoint-benchmarks)
- **The repository's own sensitivity runs.**
  - Adding +45 ms to every batch made 20 of the 24 tasks infeasible; +90 ms made 22 infeasible.
  - With targets shifted to match, the Opus–Haiku gap was "no longer detectable".
  - — `docs/thesis.md` lines 80, 558, 665.

### Inferences
**What to disclose.** CapacityBench should report, in A9 and in the task card:
- each c_g with its CI, its estimator and the number of containers and sessions;
- whether any value was clipped;
- the oracle GPU and the score table under c_g at its CI bounds, and under c_g = 0 and c_g = max.

If the oracle GPU changes within a CI, the task's verdict depends on measurement noise. Such tasks should be flagged or excluded from the headline numbers.

**Freezing the values.** The c_g values become grading inputs. Under AGENTS.md rule 10 they must be frozen with the task set: stored in `data/profiles.json` or the task records, and hashed. Changing them after `frozen-v1` needs a new tag and an A9 disclosure.

### Gaps
- I found no benchmark-specific standard, beyond MLPerf's timed/untimed list, for how an eval should disclose a platform-measured constant that affects which answer is correct.

---

## Recommended modelling for this setting

### Takeaway
- **Use a per-GPU, non-blocking, additive overhead, disclosed to the agent.** Implement it as `p95(L) ≤ T − c_g`, which is exact and cheap. Do not subtract a single maximum overhead for every GPU.
- **Switch to a per-request draw only if verification shows real jitter.** Use a seeded draw from an empirical per-GPU distribution if the overhead's spread is non-trivial next to the oracle's slack.
- **Do not trust the 0 ms L4 and L40S readings,** nor the per-GPU ordering, until a no-op handler test on every GPU confirms them.

### Cited Findings
- A non-blocking overhead belongs outside the blocking batch time. Clipper shows RPC and serialization overhead overlapping with GPU work, with the "next prediction batch is queued as soon as the current batch is dispatched to the GPU". — [Clipper (PDF)](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-crankshaw.pdf)
- The variable part of latency is the system and network part, not GPU execution (p99.99 within 0.03% of the median, versus network spikes of "dozens of ms"). — [Clockwork (PDF)](https://www.usenix.org/system/files/osdi20-gujarati.pdf)
- End-to-end binding, including the system's own non-reference processing and network, is the MLPerf convention. — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- Cloud measurements need repeated, fresh-instance, cross-time runs with CIs and fingerprints. — [Uta et al.](https://ar5iv.labs.arxiv.org/html/1912.09256); [Maricq et al.](https://www.usenix.org/conference/osdi18/presentation/maricq)

### Inferences
**1. Constant shift per GPU (default).**
- Grade and choose the oracle with `p95_nearest_rank(L_sim) ≤ T − c_g` for the config's GPU g. This is exactly equivalent to adding c_g to every request, including drops as inf. It leaves queueing, billing and served fraction unchanged because the overhead is non-blocking.
- Implement it in one place: next to `sim.p95` or in the pass check. The oracle, the acceptance check, `grade` and `load_test` must all use the same function, so the oracle and the agent face identical rules.
- If the task also has a request timeout or a served-fraction rule based on completion time, apply c_g there too. Otherwise the two implementations stop being equivalent.
- Tell the agent c_g per GPU in `render()`, e.g. "each request also incurs a fixed, non-queueing overhead of x ms on this GPU, included in the end-to-end target". A per-GPU term the agent cannot see would grade against hidden information.

**2. Per-request draw (only if justified).**
- Move to `L_i + O_i` with O_i drawn from a seeded empirical per-GPU distribution (`np.random.default_rng(derive_seed(...))`, which keeps the determinism rules) only if both of these hold:
  - verification shows p95(O) − p50(O) is more than about 10–20% of the typical oracle slack, T − p95_oracle;
  - the per-GPU distributions are stable across sessions.
- Do not use a constant equal to mean(O) as a shortcut. It is biased for tail checks.
- If the distribution is not stable, a per-request draw adds false precision. Prefer the constant shift plus a sensitivity band.

**3. Verify before freezing.**
- **(a)** Per GPU, deploy a no-op or echo handler with the production request size. Timestamp client send, handler entry, handler exit and client receive. Overhead per request = (receive − send) − (exit − entry).
- **(b)** Run at least 3 fresh containers per GPU, with at least 2 sessions on different days, in the same routing and compute region as the profiles. Use the order T4, L4, A10, L40S, A100, then reversed.
- **(c)** Report the median, p95 and p99 with bootstrap CIs, per GPU and per session.
- **(d)** Re-derive the production figures without clipping at 0.
- **(e)** Decision rule for L4 and L40S:
  - If the echo overhead on L4 and L40S matches the other GPUs, the 0 ms readings are a fitting artefact. The difference is then in the handler-time tables, so fix the tables instead.
  - If all GPUs' CIs overlap, use one shared constant equal to the pooled median for all GPUs. That is simpler and removes the oracle flip that noise would otherwise cause.
  - Keep per-GPU constants only if the CIs separate in both sessions.
- **(f)** Reconcile the result with the 75–105 ms CPU-sleep per-call overhead (thesis line 665). The two cannot both describe the same quantity.

**4. What to disclose (A9 and the task card).**
- The protocol, the c_g values with CIs, n and dates, and the estimator, including any clipping.
- That the end-to-end target includes the overhead.
- The oracle's GPU, cost and score sensitivity under c_g at its CI bounds and at c_g ∈ {0, max}, including the observed flip from L40S/A100 to A10 at 0 ms.
- Which tasks change oracle within the CI.
- That the values are frozen in the versioned task or profile data, per AGENTS.md rule 10.
- That the overhead is modelled as constant, and what that would miss: the convolution bias under jitter.

### Gaps
- The thresholds in point 2 (10–20% of slack) and the minimum of 3 containers and 2 sessions in point 3 are my engineering judgement. They follow the repetition logic of Uta and Maricq but are not stated by any source; the Uta guideline itself can require 70 or more repetitions for 1% CIs.
- I have no direct evidence on the stability over time of Modal's per-GPU placement. Only the verification run can settle it.

# Load-dependent and warm-up-dependent changes in GPU inference service time, and how simulators calibrate for them

Scope: mechanisms that make per-batch handler time h(b) depend on (a) sustained load / duty cycle and (b) container start-up, typical magnitudes, and calibration practice in serving simulators and benchmarking methodology. Context: two observations from our runs: about +1.3% handler time at load 0.8 vs 0.5 on the same container and batch sizes, and start-up sweep timings 5–19% slower than in-run steady state, with a ratio that depends on batch size. No new GPU measurements are possible.

## Q1. Does GPU service time rise with utilisation or duty cycle for inference? Mechanisms and magnitudes

### Takeaway
Yes, the direction is documented. NVIDIA says that gaps between inferences lower average power, so the clock throttles less, and short or gappy benchmarks overstate sustained throughput. This matters most for low-power-limit parts such as the T4 (70 W). A ~1.3% slowdown at higher duty cycle fits that mechanism. I found no published per-GPU magnitude for T4/L4/A10/L40S, and the effect is small next to documented variation between nominally identical GPUs: 8% average and 22% maximum across same-SKU GPUs in HPC clusters.

### Cited Findings
- **Power throttling by design.** NVIDIA TensorRT performance docs: "Power throttling occurs when the average GPU power consumption reaches the power limit". The driver then lowers clocks. It is most likely "especially for GPUs with lower power limits, such as NVIDIA T4 and NVIDIA A2 GPUs". — [NVIDIA TensorRT: Hardware/Software Environment for Performance Measurements (10.x archive)](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **Duty cycle changes throttling.** In the same doc, gaps between inferences lower average power, so throttling is lighter and the GPU runs at higher average clocks, which overstates throughput. trtexec minimises gaps on purpose so that it measures sustained throughput. This is the documented mechanism behind "higher load means slightly slower kernels". — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **Input data affects power.** Zero or NaN inputs draw less power than realistic data, so throttling also depends on the inputs. trtexec uses random inputs by default and has `--loadInputs`. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **Thermal effects.** Thermal throttling engages at "around 85 degrees Celsius for most GPUs". Higher temperature "also leads to more leakage current", so poorly cooled power-limited GPUs settle at lower clocks even before thermal throttling begins. Ambient temperature "does not usually affect GPU performance as long as the GPUs are properly cooled", except on low-power-limit GPUs. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **Clock locking: no vendor recommendation.** Clocks float by default. Locking them gives more deterministic results, but "the average performance will not be as good as when the clock is floating or is locked at maximum frequency". NVIDIA: "There is no definite recommendation on whether the clock should be locked". — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **Short windows are unstable.** Throttling can cause instability "if the measurements are taken within a short time, such as within 20ms". — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **Throttle reasons can be logged.** NVML exposes clock event reasons: SW power cap ("clocks have been optimized to ensure not to exceed currently set power limits"), HW slowdown and HW thermal slowdown ("reducing the core clocks by a factor of 2 or more"), and sync boost. Flag names changed from `ClocksThrottleReason*` to `ClocksEventReason*` in newer drivers. — [NVML API: nvmlClocksEventReasons](https://docs.nvidia.com/deploy/nvml-api/group__nvmlClocksEventReasons.html)
- **Host-side overhead.** "Most CUDA kernels take the CPU and the driver around 5-15 microseconds to launch per kernel." A workload is enqueue-bound when the reported Enqueue Time is close to or longer than GPU Compute Time. The remedies are larger batches or CUDA Graphs. Spin-wait synchronisation "makes the latency measurements more stable" than the default blocking sync, at a CPU and power cost. Pageable host memory "can interfere with GPU execution"; pinned memory and NUMA-local allocation are recommended. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **Variation between same-SKU GPUs.**
  - Sinha et al. (SC22, 2022) measured GPUs of identical architecture and SKU across Summit, Vortex, Longhorn, Corona (and Frontera in the arXiv version). The arXiv version reports 8% average and 22% maximum performance variation; the SC22 abstract reports 32% average and 72% maximum over a different set.
  - Compute-heavy work (SGEMM, ResNet-50 training) varies far more than memory-bound work (PageRank, ~1%).
  - The follow-up PAL paper attributes the static part to process variation and die binning, and the dynamic part to power and temperature limits and power-management algorithms.
  - Sources: [Sinha et al., arXiv 2208.11035](https://arxiv.org/pdf/2208.11035); [SC22 page](https://sc22.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap186.html); [PAL, arXiv 2408.11919](https://arxiv.org/html/2408.11919v2)
- **Batch size drives latency variance in LLM serving.** throttLL'eM (2024) reports that batch size can raise time-between-tokens and end-to-end latency by up to 45%. This is a batch-size effect, not a pure load effect. — [arXiv 2408.05235](https://arxiv.org/pdf/2408.05235v2)
- **Host CPU throttling can stall GPU inference.** A server power-capping paper notes that throttling the host CPU "may delay the preprocessing tasks, which might stall the subsequent ML inference processing on GPUs". — [par.nsf.gov 10652010](https://par.nsf.gov//servlets/purl/10652010)
- **Idle-side counterpart: the clock ramp is small under default settings.**
  - Vadari (arXiv 2605.23918, 2026), vLLM serving Qwen2.5-7B: with default settings, a CUDA context keeps SM clocks boosted while idle (H100 1980 MHz, A100 SXM 1155 MHz, L40S 2520 MHz).
  - The first request after a 60 s idle soak costs only +10 ms over steady state on H100 (546 vs 536 ms) and +11 ms on A100 (921 vs 910 ms).
  - With `CUDA_DISABLE_PERF_BOOST` (clocks allowed to drop while idle), the first-request penalty becomes +147 ms (H100) and +220 ms (A100). Latency is back to steady state by request 2.
  - Steady-state latency is identical with and without the flag (H100 533.3 vs 533.4 ms mean; all percentiles through p99 within 1.2 ms).
  - Source: [Vadari, "The Model Parking Tax", arXiv 2605.23918](https://arxiv.org/pdf/2605.23918) (single author, preprint, H100/A100 only for latency)
- **Practitioner reports of first-batch-after-idle spikes.**
  - One user reports 13–17 ms per batch in continuous runs, rising to ~160 ms (~12×) for the first batch after a short idle gap. The time is in the first GEMM kernels.
  - The suspected causes are clock ramp or lazy module loading. The thread has no confirmed resolution.
  - Sources: [PyTorch forum](https://discuss.pytorch.org/t/first-batch-after-idle-between-workloads-is-much-slower-even-with-preloaded-data/224902); [NVIDIA forum](https://forums.developer.nvidia.com/t/first-batch-after-idle-between-workloads-is-much-slower-even-with-preloaded-data/369077)

### Inferences
- **Our +1.3% matches the documented direction.** Higher arrival rate means fewer and shorter idle gaps, higher average power, and more time at the power cap. That gives slightly lower average clocks, especially on T4-class (70 W) parts. A difference of about 1% between load 0.5 and 0.8 is plausible. It is far smaller than the 8%/22% variation between GPUs (Sinha et al.), so between-container variance should dominate the within-container load effect. The comparison is imperfect: our containers run on cloud hardware, not HPC clusters.
- **Opposing effects at low load are probably small.** At low load, clocks could drop during idle gaps, making the next batch slower, which is the opposite direction. Under the default driver behaviour a live CUDA context keeps clocks high, so the measured penalty is ~2% on one request (Vadari). Unless the container's runtime disables perf boost, low-load slowdowns from DVFS should be negligible.
- **Model it as nuisance variance, not structure.** Our two-container observation cannot tell a power-cap effect apart from host-side contention (Python batching loop, tokenisation, more queued work per unit time) or drift over time within the run. Given the magnitude (~1%), a load-independent h(b) plus a stated sensitivity check (for example, scale h by 1.01–1.02 at high load) is defensible. A fitted load term from two containers would overfit.

### Gaps
- No primary source gives a sustained-load throttling magnitude in percent for T4, L4, A10, A100-40GB or L40S under inference. NVIDIA's docs give the mechanism but no numbers. The T4's 70 W limit appears in search results citing the [T4 product brief](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-product-brief.pdf); I did not verify L4 power limits from a primary source here.
- I found no study of noisy-neighbour effects (shared host CPU, PCIe, NUMA) on serverless GPU containers such as Modal, nor of memory-clock changes under load for these SKUs.
- I could not tell whether our 1.3% is a clock effect, because we have no logs of `clocks_event_reasons` or SM clock during the runs. Only NVML logging during a future run could separate the mechanisms.

## Q2. Warm-up and start-up effects: do they make first-call timings depend on batch size, and how many iterations until steady state?

### Takeaway
The main start-up costs are per shape (per kernel set) and one-time:
- lazy CUDA module loading on first use of each kernel;
- cuDNN benchmark-mode autotuning per input shape;
- CUDA-graph capture per padded batch size in vLLM-style servers.

So first-call cost depends on which batch sizes have already run. Because these costs are largely additive (a fixed cost on first use of a kernel or shape), the start-up/steady ratio should be larger for small batches. One scale factor fitted on b=1–2 will over-correct larger b, which is what we see. Benchmarking literature shows that a fixed warm-up count is unreliable; steady state should be detected, for example with changepoints.

### Cited Findings
- **CUDA lazy loading.**
  - Kernels are loaded on first reference: the runtime calls `cuModuleGetFunction()` only "when a kernel is used/referenced for the first time".
  - Introduced (off by default) in CUDA 11.7; enabled by default on all platforms from CUDA 12.3. It needs driver ≥515. `CUDA_MODULE_LOADING=EAGER` disables it.
  - NVIDIA: lazy loading may skew performance measurements by moving module initialisation into the measured window, so do "at least one warmup iteration prior to measurement" or preload kernels.
  - Source: [CUDA Programming Guide: Lazy Loading](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html); [CUDA 12.2 archive](https://docs.nvidia.com/cuda/archive/12.2.1/cuda-c-programming-guide/lazy-loading.html)
- **EAGER moves the cost, not removes it.** With EAGER, module-load cost moves to context creation. A user report says EAGER removed a cold-start spike after idle; this is anecdotal. — [CUDA Lazy Loading docs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html); [PyTorch forum thread](https://discuss.pytorch.org/t/first-batch-after-idle-between-workloads-is-much-slower-even-with-preloaded-data/224902)
- **cuDNN benchmark mode (`torch.backends.cudnn.benchmark=True`).** For each new input size, cuDNN benchmarks candidate algorithms and caches the fastest, so "each new input shape will cause a slowdown once". The default is False. The first iteration with a new shape "will be very slow" and should be excluded from timing. Benchmarking also causes VRAM spikes. These are practitioner forum answers, including from PyTorch maintainers, not official docs. — [PyTorch forum: What does cudnn.benchmark do?](https://discuss.pytorch.org/t/what-does-torch-backends-cudnn-benchmark-do/5936); [cudnn.benchmark slowing execution down](https://discuss.pytorch.org/t/cudnn-benchmark-slowing-execution-down/31762)
- **CUDA graphs per batch size (vLLM).** The cudagraph dispatcher precomputes a map from each batch size to a padded capture size. Batches that are not a capture size are padded up to the next one, and only captured keys are dispatched at runtime. Capture happens at start-up, per size. — [vLLM cudagraph_dispatcher API docs](https://docs.vllm.ai/en/stable/api/vllm/v1/cudagraph_dispatcher/)
- **Warm-up protocol in a recent serving study.** Vadari used 3 warm-up requests, then 50 warm requests, for steady-state latency. After an idle period, steady state returned by request 2. — [arXiv 2605.23918](https://arxiv.org/pdf/2605.23918)
- **Steady state often never arrives.**
  - Barrett et al. (OOPSLA 2017), "Virtual Machine Warmup Blows Hot and Cold": only 30.0–43.5% of ⟨VM, benchmark⟩ pairs (depending on machine and OS) consistently reach a steady state of peak performance.
  - Benchmarks fall into flat, warm-up, slowdown and no-steady-state classes.
  - The authors propose automated steady-state detection with changepoint analysis (Killick et al. 2012) and recommend reporting warm-up time and steady-state performance separately.
  - Sources: [arXiv 1602.00602](https://arxiv.org/abs/1602.00602v5); [Morning Paper summary](https://blog.acolyer.org/2017/11/07/virtual-machine-warmup-blows-hot-and-cold/)
- **Georges, Buytaert and Eeckhout (OOPSLA 2007).**
  - Use confidence intervals across VM invocations.
  - Steady state is the iteration where the coefficient of variation of a window of recent iterations falls below a threshold.
  - The exact window and threshold come from a secondary summary.
  - Sources: [paper PDF](https://core.ac.uk/download/55834824.pdf); [summary](https://blog.acolyer.org/2017/11/06/statistically-rigorous-java-performance-evaluation/)
- **Kalibera and Jones (ISMM 2013), "Rigorous Benchmarking in Reasonable Time".**
  - A statistically rigorous design for repetitions at several levels (invocation, iteration).
  - Fixed warm-up counts and simple heuristics such as Georges et al.'s often misplace the end of warm-up, so they recommend manual inspection.
  - This characterisation comes from secondary sources; I did not read the full paper.
  - Source: [Kent repository](https://kar.kent.ac.uk/id/document/3127886)

### Inferences
- **A batch-size-dependent start-up/steady ratio is expected.** Each batch size can select different GEMM/attention kernels (different tile configs), and each first use pays lazy-load cost (plus autotuning and graph capture if enabled). That cost is roughly a fixed number of ms per new kernel or shape, so the relative inflation is largest where h(b) is smallest, at b=1–2. This explains why a factor fitted on b=1–2 over-corrects larger b.
- **Calibration options, from least to most flexible.** The functional form is an inference, not a published recipe.
  1. An additive model, h_start(b) = h_steady(b) + c, or an affine model, h_start(b) = α + β·h_steady(b), fitted across all batch sizes where both measurements exist.
  2. Per-batch-size ratios r(b) with partial pooling (shrinkage towards the affine fit), for batch sizes with few in-run samples.
- **Validate the form you choose.** Use held-out batch sizes: fit on some b, predict the others, and compare residuals. This discriminates "additive" from "multiplicative" with the data we already have.
- **Treat start-up sweeps as biased.** A start-up sweep of a few iterations per batch size is, per Barrett et al. and Kalibera and Jones, unlikely to be at steady state. Unless a changepoint or CoV test shows otherwise, treat start-up timings as biased, and prefer in-run timings wherever they exist for that b.
- **Start-up has other confounders.** Model loading, other start-up threads, and caching-allocator growth all overlap the start-up sweep. They also inflate early timings and do not scale with b in any simple way. This is another reason to avoid a single multiplicative factor.

### Gaps
- No primary source quantifies how many iterations PyTorch or cuBLAS inference needs to reach steady state on these GPUs, or how large the per-kernel lazy-load cost is in ms.
- Not researched or verified here: PyTorch caching-allocator growth (first allocations call `cudaMalloc`), torch.compile recompilation per new shape, and cuBLAS workspace or heuristic caching. They are plausible contributors but uncited.
- Whether our handler enables `cudnn.benchmark`, torch.compile or CUDA graphs determines which mechanisms apply. Check the handler code.

## Q3. How do serving simulators and measurement studies handle this? Per-shape calibration vs global scale factors

### Takeaway
Published LLM-serving simulators calibrate per operator and per input shape from profiled, warmed-up kernel timings, and interpolate between shapes (Vidur with random forests; DistServe with analytical forms plus profiled constants). They do not model load-dependent kernel time. Their errors grow near capacity, and they cite CPU overhead as the main unmodelled term. Benchmarking standards (MLPerf, TensorRT) mandate long runs and minimal gaps rather than modelling the effects. The methodology literature recommends randomising the setup and reporting variance, not applying global correction factors.

### Cited Findings
- **Vidur (MLSys 2024).**
  - Operators are triaged into token-level, sequence-level and communication operators.
  - Token-level operators are profiled with standard PyTorch kernels and timed "using CUPTI".
  - Only "a limited set of data points" is profiled; random-forest regression predicts unprofiled sizes. MLPs were rejected because they need more data, and polynomial regression because it misses tile and wave quantisation.
  - No load- or utilisation-dependent operator time is modelled. CPU overhead is not modelled and is blamed for higher error on the 7B model.
  - Error is under 9% overall, up to 3.33% P95 error on static workloads, and under 5% at 85% of capacity. At 95% of capacity, LLaMA2-7B reaches up to 12.65%, because "as we approach capacity point, any small deltas in prediction can lead to significant blow up of the errors."
  - The paper does not state repetition counts or warm-up iterations.
  - Sources: [Vidur, arXiv 2405.05465](https://arxiv.org/html/2405.05465v1); [MLSys 2024 poster](https://mlsys.org/virtual/2024/poster/2667)
- **DistServe (OSDI 2024), latency model (Appendix A).**
  - Prefill: T = C1·(4th² + 2thm) + C2·(3ht₂/b) + C3, where C3 covers "other overheads like Python Runtime, system noise, and so on".
  - Decode: T = C4·(4h² + 2hm) + C5·(3ht).
  - Coefficients come from "profiling and interpolation".
  - Simulated vs real SLO attainment differs by under 2% in all cases (largest gap 1.8 points: vLLM at 2.0 req/s, 52.8% real vs 51.0% simulated). The paper attributes this to the "high predictability of DNN workloads".
  - Warm-up and load-dependent kernel effects are not discussed.
  - Sources: [DistServe, arXiv 2401.09670](https://arxiv.org/html/2401.09670v3); [OSDI'24 PDF](https://usenix.org/system/files/osdi24-zhong-yinmin.pdf)
- **MLPerf Inference rules (current inference_policies).**
  - Single-stream, server and multistream runs last 600 s; offline is 1 query of at least 24,576 samples and 600 s. Submitters may run longer.
  - The rules say nothing about warm-up. The procedure is that the SUT "starts up and signals readiness" before LoadGen starts the clock, so start-up and warm-up happen untimed before the run.
  - Empirical tuning on the performance set (for example, choosing batch sizes) is allowed. Caching queries or responses is prohibited; caching values derived from input tensor shapes is allowed.
  - The rules say nothing about clocks or power settings and give no numeric run-to-run variance threshold. They do state "Results that cannot be replicated are not valid results."
  - Sources: [MLCommons inference_rules.adoc](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc); [GitHub](https://github.com/mlperf/inference_policies/blob/master/inference_rules.adoc)
- **Older MLPerf duration figures.** Earlier and mobile versions cite a 60 s minimum for single-stream, so durations depend on the rules version. — [MLPerf Mobile, arXiv 2012.02328](https://arxiv.org/pdf/2012.02328); [MLPerf Inference, arXiv 1911.02549](https://arxiv.org/pdf/1911.02549)
- **NVIDIA TensorRT practice.** Measure sustained throughput with minimal gaps. Use representative inputs. Consider spin-wait. Don't trust windows of about 20 ms. Clock locking is a stability-vs-average trade-off. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **Mytkowicz, Diwan, Hauswirth and Sweeney (ASPLOS 2009), "Producing Wrong Data Without Doing Anything Obviously Wrong!"**
  - Innocuous setup changes (UNIX environment size, link order) bias results enough to reverse conclusions, across Pentium 4, Core 2 and m5 O3CPU, gcc and icc, and most SPEC CPU2006 C programs.
  - None of the 133 surveyed papers adequately considered measurement bias.
  - Remedies: setup randomisation and causal analysis.
  - Source: [DOI 10.1145/1508244.1508275 via Unpaywall](https://unpaywall.org/10.1145%2F1508244.1508275); [evaluate.inf.usi.ch entry](https://evaluate.inf.usi.ch/node/4)
- **Multi-level variance.** Georges et al. and Kalibera and Jones both treat variance as hierarchical (between invocations vs within invocations). Their implication is to sample many invocations (here, containers) rather than many iterations on one. — [Georges et al.](https://core.ac.uk/download/55834824.pdf); [Kalibera and Jones](https://kar.kent.ac.uk/id/document/3127886)

### Inferences
- **Per-shape calibration is standard; global factors are not.** Vidur's choice of a nonparametric per-shape model, made specifically because tile and wave quantisation break smooth parametric forms, argues against one global start-up factor for all b. Per-b correction, or at least an affine form checked on held-out b, matches field practice.
- **No surveyed simulator models load-dependent kernel time.** Vidur and DistServe report 2–9% end-to-end error without it. Our ~1.3% load effect is below the error floor these simulators accept. Leaving it unmodelled matches common practice, provided it is disclosed and covered by a sensitivity analysis.
- **Errors amplify near capacity.** Vidur's errors grow towards capacity, and our tasks' p95 targets sit near capacity for tight tiers. A 1–2% service-time bias can therefore move pass/fail for borderline configs. That argues for a sensitivity run (h × 1.013 or similar) over the oracle and pass decisions, rather than a structural model term.
- **Variance across containers matters more.** Per Mytkowicz and Sinha, the bigger risk is that container-level (machine-level) variance, which is in the same 1–20% range as the effects above, is under-sampled with two containers. If the simulator's nuisance-variance model draws a per-container multiplicative factor, its spread should be informed by between-container dispersion, not just the within-container load effect.

### Gaps
- I did not research LLMServingSim, Splitwise (SplitwiseSim) or Mélange calibration procedures, so I cannot confirm whether they model warm-up or load effects. None were fetched.
- Vidur's exact profiling grid, repetition counts and warm-up iterations are not in the paper text I read; they may be in the microsoft/vidur code.
- I found no simulator or study that explicitly calibrates start-up/cold-container timings per batch size against steady state. This appears to be an uncovered niche, and our approach would need to justify itself.

## Q4. Does service time at a higher arrival rate differ because of batching-induced cache or memory effects, independent of batch size?

### Takeaway
I found no evidence that kernel time for a fixed batch size changes with arrival rate through cache or memory effects. The documented arrival-rate-dependent mechanisms are power and thermal (fewer gaps lead to more throttling) and idle-clock ramps (more gaps lead to slower first requests, but only small under default settings). Batch-size effects (throttLL'eM: up to 45%) are about b itself, not load.

### Cited Findings
- Load-linked mechanisms with sources: idle gaps lower average power and reduce throttling ([NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)); the DVFS ramp after idle is +10–11 ms under default settings, or +147–220 ms with perf boost disabled ([arXiv 2605.23918](https://arxiv.org/pdf/2605.23918)).
- Vidur models operator time as a function of input shape only and still reaches under 5% error at 85% of capacity. This indirectly suggests that load-dependent kernel time is not a major error source in LLM serving at moderate load. — [Vidur](https://arxiv.org/html/2405.05465v1)
- DistServe's claim of high predictability of DNN execution "even under parallel settings" supports the same conclusion. — [DistServe](https://arxiv.org/html/2401.09670v3)

### Inferences
- A cache effect would probably go the other way. Back-to-back batches at high load could keep weights or activations warm in L2 and make kernels faster, not slower. For a reranker whose weights exceed L2 (tens of MB on A100/L40S; capacities not verified here), this effect should be negligible.
- Our observed +1.3% at higher load is therefore more plausibly power or clock, host-side contention, or drift over time than a cache effect.

### Gaps
- I found no primary study of the L2 or memory-subsystem effects of back-to-back inference vs gapped inference on these GPUs.
- I found no study of host-side (Python batching loop, GIL, tokenisation) contention scaling with arrival rate in serving systems. Vidur flags CPU overhead as unmodelled but does not quantify how it depends on load.

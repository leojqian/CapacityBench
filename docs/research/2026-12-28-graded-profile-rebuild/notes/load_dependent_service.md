# Load-dependent GPU service time: why sweep-measured h(b) under-predicts latency at sustained open-loop load, and how simulators should model it

Scope: CapacityBench sim uses per-GPU tables h(b) from a sweep, plus a per-container blocking gap and a fixed non-blocking overhead. Endpoint: bge-reranker-v2-m3 behind Modal `@modal.batched` (max 32, wait_ms 20). Observed: at 80% load the shipped tables made the sim 5–10% too fast on T4, L4 and L40S. A10 was 5–11% too slow. Per-host in-run calibration brought every GPU within ±10%.

## Q1. Mechanisms that make per-batch service time grow with utilisation

### Takeaway
The best-documented mechanism is power-limit clock throttling. NVIDIA says it is strongest on low-power-limit parts such as the T4 (and the 72 W L4 is in the same class), and that gaps between inferences inflate measured throughput. A sweep with idle gaps or short windows therefore measures a faster GPU than one held at a sustained 80% duty cycle. Three secondary mechanisms are documented: CPU-side work and launch overhead competing with request handling, PCIe copies from pageable memory, and allocator/cache side effects. Any of them is magnified near capacity, because queueing amplifies small service-time errors.

### Cited Findings
**Clock boost, power throttling and thermal effects (vendor primary source)**
- Default GPU clocks are "floating": they idle with no load and boost when work starts. Locking (`nvidia-smi -lgc`) gives "more deterministic tactic selections and consistent performance measurements", but a lower average speed. — [NVIDIA TensorRT docs, HW/SW environment for performance measurements](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- Power throttling is expected by design. The driver lowers the clock to keep average power below the cap, "especially for GPUs with lower power limits, such as NVIDIA T4 and NVIDIA A2 GPUs". — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- **The key point for CapacityBench**: gaps between inferences lower average power, so clocks run higher and measured throughput is inflated: "the throughput numbers measured this way are inaccurate". NVIDIA recommends trtexec, which minimises gaps, as the reference. Measurements taken over very short windows ("within 20ms") are unstable. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- Input values affect power. All-zero or NaN inputs draw less power, so synthetic inputs can understate throttling; use realistic inputs. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- Thermal throttling typically starts "around 85 degrees Celsius for most GPUs". Passively cooled GPUs such as the A10 depend on chassis airflow. Higher temperature raises leakage current, so on power-limited GPUs like the T4 poor cooling lowers the stabilised clock even before thermal limits are reached. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- Power ratings: T4 is 70 W ([NVIDIA T4 page](https://www.nvidia.com/en-in/data-center/tesla-t4/)); L4 is 72 W max TDP ([Lenovo Press L4](https://lenovopress.lenovo.com/lp1717-thinksystem-nvidia-l4-24gb-pcie-gen4-passive-gpu)); L40S is 350 W max with passive cooling ([NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s.md)).
- Anecdotal: a user reported T4 inference power usually at or below 70 W, with short spikes to 90–100 W. — [NVIDIA dev forum](https://forums.developer.nvidia.com/t/tesla-t4-consumes-more-than-70watt/127304) (forum report, not a spec)

**Idle-to-active clock ramp (the opposite direction: slower at low duty)**
- Anecdotal: the first batch after an idle pause runs "significantly slower" because the GPU dropped to a low P-state and clocks are still ramping. The suggested diagnostic is to lock clocks. — [NVIDIA dev forum](https://forums.developer.nvidia.com/t/first-batch-after-idle-between-workloads-is-much-slower-even-with-preloaded-data/369077) (anecdotal)
- Preprint: on an H100, the first request after 60 s idle took +147 ms over steady state with a clock-dropping setting, versus +10 ms without. The cost is one-time per idle-to-active transition, and a warm-up or keep-alive request mitigates it. — [The Model Parking Tax, arXiv 2605.23918](https://arxiv.org/pdf/2605.23918) (2026 preprint, not peer-reviewed; read via search summary only)

**CPU-side work, launch overhead and synchronisation**
- "Most CUDA kernels take the CPU and the driver around 5-15 microseconds to launch per kernel." Workloads with small kernels become enqueue-bound (the CPU becomes the bottleneck). Fixes are larger batches or CUDA Graphs. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- Blocking-sync "tends to result in relatively unstable overheads". Spin-wait is more stable but uses CPU, which in a Python server competes with request handling. — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- Vidur attributes its higher error on the smallest model (7B) to "higher CPU overhead for smaller models", which it does not simulate. These errors "cascade" at high load. — [Vidur, MLSys'24, arXiv 2405.05465](https://arxiv.org/html/2405.05465v1)
- A preprint reports a "saturation cliff" in Python 3.11 with the GIL: throughput drops ≥20% once threads exceed a workload-specific threshold. The setting is edge devices, not datacentre serving. — [arXiv 2601.10582](https://arxiv.org/html/2601.10582v1)
- A preprint finds that CPU oversubscription and tokenization inflate end-to-end latency in multi-GPU LLM inference, and that adding cores mitigates it. — [arXiv 2603.22774](https://arxiv.org/pdf/2603.22774) (read via search summary only)
- Practitioner/vendor accounts, not controlled studies: GIL-bound tokenisation and templating can starve GPUs, so teams move it to Rust. — [PyTorch blog, SMG](https://pytorch.org/blog/lightseek-smg/); [deepsystems substack](https://deepsystems.substack.com/p/the-preprocessing-barrier-in-llms)

**PCIe and host-device copies**
- H2D/D2H copies can "become the performance bottleneck", "especially if the host memory is pageable, which is the default case". Use pinned memory, overlap copies with compute on separate streams, and allocate on the GPU's NUMA node, because cross-node bandwidth is "much more limited". — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)

**Concurrency, interleaving, allocator and cache state**
- On a V100, isolated ResNet50 batch-1 inference had p99.99 within 0.03% of the median over 11M inferences. DNN execution itself is near-deterministic. — [Clockwork, OSDI'20](https://arxiv.org/abs/2006.02464)
- Running inferences concurrently gains up to 25% throughput, but "substantially increased latency variability … due to interleaved GPU and OS executions". Clockwork therefore runs one inference at a time. — [Clockwork, OSDI'20](https://arxiv.org/abs/2006.02464)
- "Some memory allocators exhibit variable timing for allocation and deallocation", and caches create hit/miss variability. Clockwork pre-allocates workspace and disables JIT and CUDA kernel caching for predictability. It does not run in a container or VM, "to avoid the performance interference such sharing can impose". — [Clockwork, OSDI'20](https://arxiv.org/abs/2006.02464)
- Clockwork's list of external sources it cannot remove: "performance interference through shared network bottlenecks, thermal throttling of CPUs and GPUs". — [Clockwork, OSDI'20](https://arxiv.org/abs/2006.02464)

### Inferences
- **Why the error shows up mainly at 80%.** This is a derivation from standard M/M/1 algebra, not a cited result. With W = S/(1−ρ) and ρ = λS, a relative service-time error ε gives a relative sojourn error of about ε/(1−ρ). That multiplier is 2× at ρ = 0.5 and 5× at ρ = 0.8, so a 1–2% under-estimate of h(b) at 80% load becomes the observed 5–10% latency error. Vidur reports the same effect: "as we approach capacity point, any small deltas in prediction can lead to significant blow up of the errors" ([Vidur](https://arxiv.org/html/2405.05465v1)). The validation error at 80% is therefore not, on its own, evidence of a large load-dependent effect. A small bias in h(b) is enough.
- **The direction on T4, L4 and L40S (sim too fast)** fits a sweep with gaps between batch-size points or short windows, since NVIDIA says gaps inflate throughput. It also fits CPU/GIL contention between the ASGI request path, deserialisation and tokenisation on one side and the `@modal.batched` loop on the other, because that contention grows with arrival rate. T4 and L4 are both ~70 W power-limited parts, where NVIDIA says throttling is most pronounced. The L40S (350 W) is less plausibly power-throttled at 80% duty, which points to CPU-side contention or host variance there. This is untested.
- **The direction on A10 (sim too slow)** fits two explanations: (a) host-to-host variance between the sweep container's GPU and the validation containers' GPUs (see Q2: 8% average spread among identical SKUs, persistent per GPU); or (b) a sweep that caught clocks ramping up after idle. Per-host in-run calibration fixing every GPU fits (a) best. Physical-GPU identity is a first-order term, and the profile measured on one host does not transfer to another.
- A mechanism like the GIL makes the blocking gap and the non-blocking overhead, not only h(b), grow with arrival rate. The CapacityBench decomposition lets these be fitted separately.

### Gaps
- No primary source gave sustained-clock numbers (MHz or % slowdown versus boost) for T4, L4, A10 or L40S under a specific inference duty cycle. NVIDIA describes throttling only qualitatively.
- The A10's 150 W board power was not confirmed from an NVIDIA source in this session.
- No source measured GIL or asyncio event-loop contention specifically for `@modal.batched` or for cross-encoder rerankers. Evidence for CPU-side contention in Python serving is a preprint plus practitioner posts.
- No time constant for thermal or power steady state (how long after load starts the clock stabilises) was found in a primary source.
- It is unknown whether Modal containers allow `nvidia-smi -lgc` (clock locking) or `-pl`. Root access is probably required, but this was not checked.

## Q2. Evidence and magnitudes on inference GPUs

### Takeaway
Measured magnitudes come from HPC and V100-class studies, not the exact SKUs used here. Identical-SKU GPUs differ by about 8% on average (max 22%), outliers run 1.5× slower than the median, and the differences persist over time. Concurrency adds up to 25% throughput at a large cost in variance. Isolated execution varies by under 0.03%. I found no peer-reviewed SKU-specific numbers for T4, L4, A10 or L40S throttling under inference.

### Cited Findings
- Across five large GPU clusters (Summit, Vortex, Frontera, Longhorn, Corona): "8% (max 22%) average performance variation even though the GPU architecture and vendor SKU are identical", "with outliers up to 1.5X slower than the median GPU". The causes given are "manufacturing variability and the chip's PM [power management]". — [Sinha et al., "Not All GPUs Are Created Equal", SC22, arXiv 2208.11035](https://arxiv.org/abs/2208.11035)
- The SC22 proceedings abstract is reported to give a different headline figure, 32% (max 72%), than the arXiv version. I did not verify which metric each uses; cite the arXiv number with its metric. — [SC22 proceedings page](https://sc22.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap186.html) (secondary, via search summary)
- From search summaries of that paper and its follow-ups: variability is larger for compute-intensive workloads (ResNet-50 ~22% versus ~1% for memory-bound PageRank) and is persistent, so slow GPUs stay slow. Follow-up work (PAL) schedules around it. — [Sinha et al. via DeepAI summary](https://deepai.org/publication/not-all-gpus-are-created-equal-characterizing-variability-in-large-scale-accelerator-rich-systems); [PAL, arXiv 2408.11919](https://arxiv.org/pdf/2408.11919) (secondary; verify)
- V100, isolated ResNet50 batch 1: p99.99 within 0.03% of median. Concurrent execution gives up to 25% more throughput with much higher variance. — [Clockwork, OSDI'20](https://arxiv.org/abs/2006.02464)
- Clockwork's online prediction error for INFER (V100, production trace): p99 over-prediction 144 µs, p99 under-prediction 55 µs. Completion-time error compounds about 4× to roughly 1 ms at p99. — [Clockwork, OSDI'20](https://arxiv.org/abs/2006.02464)
- Vidur (LLM inference on A100/H100): P95 latency error up to 3.33% on static workloads, under 5% for dynamic workloads at 85% of capacity, and up to 12.65% for LLaMA2-7B at 95% of capacity. — [Vidur, arXiv 2405.05465](https://arxiv.org/html/2405.05465v1)
- H100 idle-to-active ramp: +147 ms on the first request after 60 s idle with a clock-dropping setting, versus +10 ms without. — [arXiv 2605.23918](https://arxiv.org/pdf/2605.23918) (preprint, via search summary)

### Inferences
- CapacityBench's ±5–11% per-GPU discrepancies are the same size as Sinha et al.'s 8% average identical-SKU spread. On Modal, each container may land on a different physical GPU and host. Host variance alone could produce errors of the observed size and sign pattern without any load dependence, and it would explain why per-host calibration fixes it.
- A sweep that measures h(b) on one container gives one draw from a GPU-population distribution. For a benchmark, the draw-to-draw variance is a nuisance term to report, or to model as a random per-container multiplier, rather than something to calibrate away.

### Gaps
- No peer-reviewed, cloud-specific study of T4, L4, A10G or L40S variability was found in this session.
- Whether Modal's GPU fleet shows the Sinha-style spread is unknown. It would need multiple containers to be measured.

## Q3. How serving simulators and performance models handle load dependence

### Takeaway
Most DNN serving systems and simulators use load-independent per-(model, batch) tables, and they control their environment so the tables hold: isolated one-at-a-time execution and optimised runtimes. Clockwork adds continuous online re-profiling to absorb drift. Classic queueing theory offers explicit load-dependent service centers, μ(n) as a function of the number present. They are more expensive to parameterise, and exact load-dependent MVA has known numerical-stability problems.

### Cited Findings
**Load-independent tables plus environment control**
- Clockwork runs "a brief profiling step to produce a seed estimate for model execution times". The controller then keeps a "per-worker, per-model performance profile comprising processing time measurements of recent requests", "updated continuously to tolerate shifts due to external factors". Concretely, the profile is the "past 10 actions duration, stratified by model, worker, and batch size", predicted with a rolling 99th percentile, so it over-predicts more than it under-predicts. — [Clockwork, OSDI'20](https://arxiv.org/abs/2006.02464)
- Vidur profiles operators with "standard PyTorch kernels", measured with CUPTI, over a minimal set of input sizes, with a runtime estimator for unprofiled sizes. It does not model CPU overheads, and it does not discuss clock or thermal effects. Its baseline vLLM uses CUDA graphs, which "eliminates unnecessary CPU overheads". — [Vidur, arXiv 2405.05465](https://arxiv.org/html/2405.05465v1)

**Load-dependent service centers (queueing theory)**
- Load-dependent centers are "centers at which the service rate (the reciprocal of the service time) varies with the number of customers present". The canonical example is a disk whose seek scheduling gets more efficient with queue length, so service gets faster with load. The main use is flow-equivalent service centers (FESCs). In MVA, a load-dependent center needs the queue-length distribution, not just its mean. Such centers are "more complicated to parameterize than load independent centers", because they need "many service rates instead of a single service demand". — [Lazowska et al., Quantitative System Performance, Ch. 20](https://homes.cs.washington.edu/~lazowska/qsp/Images/Chap_20.pdf) (OCR of scanned chapter)
- A flow-equivalent server is load dependent, "whose service rate with n jobs present is equal to the observed throughput of the original network with n jobs". In other words, it is parameterised by measuring throughput at each population. — [Zhang & Down, VALUETOOLS 2016](https://www.cas.mcmaster.ca/~downd/VALUETOOLS2016.pdf) (via search summary)
- From the abstract as returned by search: exact load-dependent MVA "remains numerically unstable". Conditional MVA and SMVA are stable alternatives, and approximations for limited load-dependent stations reach 1–6% mean absolute relative error. — [Casale et al., CMVA](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/questa09cmva.pdf); [Casale et al., factorization](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/peva21factorization.pdf); [Zhang & Down](https://www.cas.mcmaster.ca/~downd/VALUETOOLS2016.pdf) (search summaries; verify before quoting numbers)

### Inferences
- A discrete-event simulator like CapacityBench's does not need MVA. It can apply a state-dependent service time directly: h(b) × m(state), where the state can be outstanding requests per container, recent duty cycle, or arrival rate. The queueing literature justifies the form. Its warning is about parameterisation cost: m must be measured at several load levels.
- Four modelling options, ordered by cost and fidelity:
  1. **Load-independent tables measured in situ.** Measure h(b) under open-loop traffic at a representative utilisation, steady state, warmed up. This matches the Clockwork and Vidur practice of controlling conditions. It is the simplest option and keeps the simulator unchanged.
  2. **Per-container random multiplier.** Draw a host factor from a fitted distribution, centred on 1 with SD around the observed 5–8%. This models Sinha-style host variance and the A10 sign flip. It has to be deterministic per seed under the CapacityBench determinism rules.
  3. **Utilisation- or duty-dependent multiplier.** Use m(ρ) or m(duty over the last W seconds), fitted from in-situ runs at two or more loads, for example 50% and 80%. This captures power throttling and CPU contention, but needs a run per load level per GPU.
  4. **Separate CPU-side term.** Make the blocking gap and the non-blocking overhead functions of arrival rate, for GIL and request-handling contention, while h(b) stays GPU-only.
- Clockwork's rolling-p99 design shows a deliberate bias choice: over-predicting service time protects the SLO at a cost in goodput. A benchmark oracle needs unbiased predictions instead, so use the mean or median of in-situ measurements, not a high percentile.

### Gaps
- No DNN-serving simulator was found that explicitly models GPU power or thermal throttling or a utilisation-dependent service multiplier. Vidur and Clockwork do not. INFaaS, Nexus, Clipper and Triton-based studies were not examined in this session.
- No published comparison was found between in-situ tables and sweep tables for prediction error at load.

## Q4. Recommended measurement protocol for tables that hold at load

### Takeaway
Measure under conditions that match deployment: sustained, gap-free or realistically gapped open-loop traffic, with realistic inputs and warmed-up clocks, over long windows (MLPerf Server uses at least 600 s of Poisson traffic). Log clocks, power and temperature to detect throttling, and repeat across several containers to capture host variance.

### Cited Findings
- MLPerf Server scenario: "LoadGen sends new queries to the SUT according to a Poisson distribution". Duration is 600 seconds, with 1 sample per query, a benchmark-specific latency bound and 99% tail latency. A run ends only after both the minimum time and the minimum query count. Submitters may run longer to reduce the early-stopping penalty, and "Results that cannot be replicated are not valid results". The rules do not specify warm-up, clock or thermal steady state, or the rationale for 600 s. — [MLCommons inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- NVIDIA's measurement guidance:
  - avoid gaps between inferences, because they inflate throughput;
  - avoid windows of about 20 ms or less;
  - use realistic, non-zero inputs;
  - record `nvidia-smi -q` (power cap, clocks) before the run, and log `nvidia-smi dmon -s pcu` (power, clocks, utilisation, temperature) during it;
  - lock clocks for repeatability, accepting a lower mean;
  - use pinned host memory and NUMA-local allocation;
  - use spin-wait for more stable latency numbers.

  — [NVIDIA TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html)
- Clockwork's protocol is a brief seed profile, then a continuous update from the last 10 actions per (model, worker, batch size). — [Clockwork, OSDI'20](https://arxiv.org/abs/2006.02464)
- A warm-up or keep-alive request removes the idle-to-active clock-ramp penalty. — [arXiv 2605.23918](https://arxiv.org/pdf/2605.23918) (preprint)

### Inferences
Proposed protocol for CapacityBench. This is a synthesis of the sources above, not a published protocol.
1. **Warm-up.** Run sustained load at or above the target utilisation until the clocks and power logged by `nvidia-smi dmon` reach a plateau. Discard that period. No source gives the time constant, so measure it and report it.
2. **In-situ open-loop measurement.** Drive Poisson or trace-shaped traffic through the real `@modal.batched` endpoint at each validation load (for example 50% and 80%). Record per-batch (size, GPU-time, wall-time, gap) inside the container. Fit h(b) from those batches rather than from an isolated sweep. The batch-size mix will then reflect the real `wait_ms` behaviour.
3. **Duration.** Use at least several minutes per load level, in line with MLPerf's 600 s per run, with enough batches per batch-size bin for a stable mean.
4. **Telemetry.** Log SM clock, power, temperature and throttle reasons alongside the batches, so throttling can be attributed rather than inferred. Log host CPU utilisation to separate GPU-side from CPU-side slowdown.
5. **Host replication.** Repeat on ≥3 containers per GPU type. Report the between-host spread, and either average it or model it as a random factor. Do not calibrate it away silently.
6. **Inputs.** Use realistic query/passage pairs with the production length distribution, not zeros or fixed-length dummies.
7. **Back-to-back versus gapped sweeps.** If an offline sweep is kept, run it gap-free at each batch size for long enough to reach steady state. Then check it against an in-situ run at 80% load. A residual bias that rises with load points to the duty-dependent multiplier (Q3 option 3).

### Gaps
- MLPerf's rules give no rationale for 600 s and no warm-up rule, so neither the duration nor the warm-up length has a primary-source justification beyond convention.
- No source in this session quantified how many batches per batch-size bin are needed for a given precision on h(b). That would come from the observed coefficient of variation in CapacityBench's own data.

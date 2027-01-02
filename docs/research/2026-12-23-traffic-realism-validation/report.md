# Real traces split realism from stress

CapacityBench's traffic is realistic only below about 10 req/s. Above that rate every synthetic shape falls outside what real traces show, and the burst shape is furthest out. The analysis compared the generator with 5,286 real 600-s windows from Azure Functions 2021, Azure LLM 2023 and 2024, BurstGPT and Mooncake. **No real window at 10 req/s or more contains a single gap of 12 s or longer, but every synthetic burst window contains 3–14 of them, at 5–472 req/s.** At the same rates, steady traffic is too smooth (inter-arrival CV 1.0, against 1.68 in the real windows), and diurnal traffic squeezes a day's swing into one trace (IDC at 60 s of about 500–3,600, against 10). The service side has a matching problem. GPU prices match Modal's list to the digit. The latency tables, though, are about 5.5× slower than the team's own bge-small measurement, and they spread across GPUs where real small models do not. They also leave out the 75–105 ms of per-call overhead the team measured on Modal, which on its own is larger than the 28–50 ms embed targets. Most of the fix is cheap. Generator changes and checks against traces cost nothing on Modal, and re-measuring the profiles costs roughly $15–40 at list prices. But realism and the benchmark's diversity goal collide head-on: with realistic latencies, a small embedder runs on the cheapest GPU in one container at every rate the traces show, and that hands the template rule more tasks. The recommended order is to fix the generator, re-base the profiles on measured curves and overhead, and win back hard decisions by moving profiles toward work that is genuinely compute-bound (rerankers with long candidate lists, larger models). A labelled stratum of trace-derived tasks should carry the validation. Fully trace-derived traffic should wait: no public trace covers more than 100 req/s, and none comes from an embedding or reranker endpoint. Realism should be claimed only through a pre-registered five-layer test, whose deciding layer asks whether the oracle chosen on synthetic traffic still passes on real windows. The literature supplies the methods but no numeric thresholds, so the thresholds proposed here must be frozen before any result is seen.

Throughout, **S** marks what a source states, **M** what the empirical analysis measured in this session, and **I** an inference, either the research notes' or this report's own.

## The literature validates by envelopes, calibrated distances and decisions, never by one scalar

**What the sources state.** Workload modelling has validated arrival generators in three moves for thirty years.

The first move tests the arrival process inside intervals where the rate is fixed. Paxson and Floyd model traffic as Poisson within one-hour or ten-minute intervals. They test each interval separately for exponential and for independent inter-arrival times, and they judge the result against the 95% pass rate that true Poisson traffic would give ([Paxson & Floyd](https://discmaster.textfiles.com/file/11907/2014.05.ftp.ee.lbl.gov.tar/ftp.ee.lbl.gov/papers/WAN-poisson.ps.Z/WAN-poisson.ps/WAN-poisson.pdf)).

The second move compares burstiness across time scales. Variance-time plots, IDC curves and Hurst estimates are all used. Leland et al. found H ≈ 0.80 on Ethernet from three estimators that agree ([Leland et al.](https://web.stanford.edu/class/cs244/papers/selfsimilar.pdf)). Gusella fitted an MMPP so that its index of dispersion for counts "matches closely that of the data", which makes matching the IDC curve the validation criterion itself ([Gusella](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1991/6378.html)). Lazarou and Xia warn that peak-to-mean, CV, IDI, IDC and H, each taken alone, "do not capture the fluctuation of variability over different time scales" ([Lazarou & Xia](https://www.ittc.ku.edu/publications/documents/Lazarou_IASTEDmas2003-Geroge-traffic-modeling.pdf)).

The third move asks whether the model gives the same performance conclusion as the trace. Paxson and Floyd's sharpest result is of this kind. At equal mean counts (92), exponential inter-arrivals gave a variance of 97 against 240 for the empirical model, and that gap "significantly underestimate[s] the average queueing delay".

Recent serving papers repeat the third move and drop numeric fidelity thresholds altogether. **ServeGen validates by a provisioning test.** On a 10-minute Alibaba slice served by Qwen2.5-14B, its per-client generator provisioned 25 instances, 4% over the real need, while a naive aggregate generator provisioned 12, 50% under ([ServeGen](https://arxiv.org/html/2505.09999v2)). **Bergsma et al. validate by predictive-interval coverage.** Their generator's 90% intervals captured 82.5% of true Azure batch-arrival values, while plain Poisson captured only 18% ([Bergsma et al.](https://tidel.mie.utoronto.ca/pubs/tracegen_camera_20210926.pdf)). FineServe compares only visually. It does measure KS and Wasserstein-1 between adjacent 5-minute windows of real data, and finds drift spanning orders of magnitude ([FineServe](https://arxiv.org/html/2607.19349v1)). In-Vitro picks subsets of Azure functions by minimising the mean Wasserstein distance to the full trace, and reports "up to 10X higher representativity" than random sampling ([In-Vitro](https://dx.doi.org/10.1145/3605181.3626191); [sampler docs](https://github.com/vhive-serverless/loader/blob/08a3fc5e27ef/docs/sampler.md)).

Three findings recur across these sources: real LLM arrivals have CV above 1 and are fitted better by Gamma or Weibull than by Poisson, rates are non-stationary over windows of 5–20 minutes, and naive generators make workloads "misleadingly easier to serve" ([ServeGen](https://arxiv.org/html/2505.09999v2)).

**Why p-values are the wrong instrument here (I).** A 600-s trace at a few hundred req/s holds hundreds of thousands of arrivals, and at that size a KS or Anderson–Darling test rejects every model ([arXiv 1810.09753](https://arxiv.org/pdf/1810.09753)). The field's workarounds are to read KS D or W1 as an effect size, to calibrate that distance against how far real windows sit from each other, or to test only short windows where the rate is fixed. All three carry over to CapacityBench. Hurst estimation does not. It is unreliable even on long series ([arXiv math/0610756](https://arxiv.org/pdf/math/0610756)), and a 600-s horizon is far too short for it, so long-range dependence should be reported as a limitation and never used as a gate.

**Which time scales matter (I).** The time scales worth checking are the simulator's own constants: below 1 s for `wait_ms` and batch fill, 10–30 s for cold start, the `scaledown_window` grid of 10, 60 and 180 s for keep-alive, and 60 s and above for drift and ramps. Serverless keep-alive research models the idle-time distribution directly, because execution and cold-start times are of the same order ([Shahrad et al.](https://arxiv.org/pdf/2003.03423v3)). Gap lengths should therefore be reported relative to the cold start and the scaledown grid, not only as a pooled distribution. No source names "1/10/60 s bins" as a standard; that choice is a synthesis.

**What no source supplies.** No paper found publishes a numeric "close enough" threshold for W1, KS D or coverage on arrival processes. Every threshold in the validation plan at the end of this report is therefore a proposal, justified by a real-versus-real yardstick or by the Bergsma and ServeGen benchmarks, and must be pre-registered.

## Burst tasks put real gap patterns at 20–500× the real rate

**What was measured (M).** The analysis built per-window statistics for real and synthetic traffic in the same way. On the synthetic side it used every task in two sets, with dev seeds only. The first set is a 53-task snapshot of the round-6 development draw (600 s), taken while that round was still being written (`results/v2/tuning/dev6/tasks.jsonl` on the generator branch, not on this branch). The second is the 96 data/v2 (Amendment A) tasks at 300 s ([data/v2 tasks](../../../data/v2/tasks.jsonl)).

On the real side the windows came from five sources. [Azure Functions 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md) arrivals were reconstructed as end time minus duration. [Azure LLM 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) was used whole, and [Azure LLM 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) was seek-sampled at 150 windows per stream. [BurstGPT](https://github.com/HPMLL/BurstGPT)'s integer-second timestamps were jittered. [Mooncake](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release)'s timestamps sit on a 3-s grid, so its fine-scale statistics were excluded.

Windows are classed by mean rate. A synthetic statistic is "inside" when at least 80% of synthetic windows fall within the pooled real p5–p95, and "outside" when fewer than 20% do. The yardstick is W1 between the two real families furthest apart in the class.

### The verdict depends almost entirely on rate class

| Rate class | Real 600-s windows | Synthetic windows (dev6 / data/v2) | Verdict | What drives it |
|---|---|---|---|---|
| < 1 req/s | 4,834 (Azure Functions 3,879; BurstGPT 955) | 1 / 0 | Inside, but n = 1 | Real windows are mostly near-empty; the Azure Functions median is 2 requests per window |
| 1–10 req/s | 159 (5 families) | 6 / 23 | dev6 inside; data/v2 partly outside (0.78) | Synthetic windows sit at the smooth end (IDC at 10 s of 1.17 against 5.37; zero gaps against a real p95 of 8). Five data/v2 bursts at 5–10 req/s have CV 13 and IDC at 60 s of 526 |
| 10–100 req/s | 293 (289 of them Azure LLM 2024) | 26 / 67 | **Outside** on IDC at 1, 10 and 60 s, on peak-10s and peak-60s, on min-60s and on lag-1; partly outside on CV and gaps | Every shape misses, each in its own direction (next table) |
| > 100 req/s | **0** | 20 / 6 | Not represented | The fastest real window runs at 87 req/s; dev6 reaches 683 req/s |

In the 1–10 class the synthetic-to-real W1 is below the real-to-real yardstick on every statistic. For IDC at 10 s, for example, it is 0.64 against 0.87. That makes "inside" there mean "no further from the real pool than one real family is from another". It is a weak verdict, because the five real families differ widely. The data/v2 windows at 300 s reproduce the 600-s picture in both directions.

### At 10–100 req/s each shape fails in its own direction

| Median statistic, 600 s | Real (Azure LLM 2024) | Steady | Diurnal | Burst |
|---|---|---|---|---|
| Inter-arrival CV | 1.68 | 1.00 | 1.25 | 20.3 |
| IDC at 10 s | 4.53 | 0.98 | 124 | 733 |
| IDC at 60 s | 9.96 | 0.58 | 716 | 3,084 |
| Peak-60s / mean | 1.09 | 1.03 | 1.61 | 2.90 |
| Min-60s / mean | 0.90 | 0.97 | 0.40 | 0.001 |
| Lag-1 autocorrelation of 1-s counts | 0.29 | 0.01 | 0.93 | 0.96 |
| Gaps ≥ 12 s per window | 0 | 0 | 0 | 9 |

Steady traffic is **too smooth**. It is Poisson, while real aggregate traffic is overdispersed at every scale, and none of the synthetic steady windows falls inside the real p5–p95 on CV, IDC at 10 s or IDC at 60 s. This is the textbook failure the literature warns of: smooth traffic understates queueing and so makes tasks easier.

Diurnal traffic has **too much slow swing**. Its CV is inside the real band, but it fails every count-based statistic. The swing itself is not unrealistic. Over a week, Azure 2024 code traffic swings 9.5× between the p5 and p95 window rates, against a median peak/base ratio of 4.6× in a dev6 diurnal task. The trouble is speed: the synthetic swing happens about **144× faster than a 24-hour cycle**.

Burst traffic is **outside on every statistic**.

### The joint rate × gap table is the decisive evidence

| Window rate (req/s) | Real windows | Real share with a gap ≥ 12 s | dev6 windows | dev6 share with a gap ≥ 12 s |
|---|---|---|---|---|
| < 0.1 | 4,257 | 0.55 | 0 | – |
| 0.1–1 | 577 | 0.76 | 1 | 1.00 |
| 1–3 | 97 | 0.33 | 5 | 0.00 |
| 3–10 | 62 | 0.11 | 1 | 0.00 |
| 10–30 | 64 | **0.00** | 6 | 0.33 (all burst) |
| 30–100 | 229 | **0.00** | 20 | 0.35 (all burst) |
| 100–300 | 0 | – | 12 | 0.33 (all burst) |
| ≥ 300 | 0 | – | 8 | 0.38 (all burst) |

In the real data, gaps thin out steadily as rate rises, and they vanish at 10 req/s. The longest internal gap in any of the 293 real windows at 10 req/s or more is 1.7 s. The fastest real window with any gap of 12 s or more runs at 6.6 req/s (8.6 req/s for 300-s windows). In the synthetic data, gaps appear in every burst window and in nothing else. Of the synthetic windows at 10 req/s or more, 35% (dev6) and 37% (data/v2) carry such gaps, and every one of them is a burst task (M).

A simple bound shows how strong the zero is (I, this report's arithmetic). Zero events in 293 windows puts the rule-of-three 95% upper bound on how often such gaps occur at about **1.0%**. With the 591 real 300-s windows the bound is **0.5%**.

The gaps themselves look real; they are attached to the wrong rate. Synthetic burst gaps of 12 s or more have a median of about 20 s and a p90 of 44–58 s. Real gaps at 1–10 req/s have a median of 25 s and a p90 of 63 s, a log-scale W1 of only 0.08. Synthetic burst windows hold a median of 6–9 such gaps, and real windows below 1 req/s with at least 20 requests hold a median of 7 (M). **The burst shape grafts a realistic small-tenant on/off pattern onto an endpoint 20–500× busier than any stream that shows it.**

This agrees with full-week statistics computed on the same files. Azure 2024 code averages 27.8 req/s, and its longest gap in a whole week is 8.5 s; the conversation stream's is 0.7 s. Among the per-request public traces, the only gap-rich stream in the 1–10 req/s band is Azure 2023 code, at 2.57 req/s with a median of 4 gaps of 30 s or more per 10 minutes, and its file covers only one hour. No Azure Functions 2021 function averages 1 req/s or more ([Azure 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md); [Azure 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md); [Azure Functions 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)).

Shahrad et al. state the same split for production serverless traffic. The 81% of applications invoked at most once per minute are where idle time matters, while the 18.6% invoked at least once a minute carry 99.6% of invocations ([Shahrad et al.](https://arxiv.org/pdf/2003.03423v3)).

### Rate coverage is the generator's second blind spot

The dev6 window rates have a median of **80 req/s, a p95 of 525 and a maximum of 683**. Real windows reach only 87 req/s (Azure LLM 2024, p95 77), and every other family stays below 10 req/s at its p95. So 20 of the 53 dev6 windows sit above anything observed (M).

Superposing more tenants should push traffic toward Poisson, which would make real streams above 100 req/s even less prone to gaps (I). That is an extrapolation, not a measurement. Azure 2024 is still overdispersed at 50 req/s (CV 1.68), which shows that aggregation does not remove the modulation that comes from shifts in the tenant mix.

### Caveats that bound these verdicts

The 10–100 class is essentially **one service**: 289 of its 293 windows come from Azure LLM 2024. "Outside" there means outside one large Azure tenant mix. A dedicated single-tenant batch endpoint, such as an indexing job, could plausibly be burstier, but no public trace shows one.

Other limits apply too (M). The pooled real envelope is lenient below 10 req/s, so "inside" there means "not refuted". dev6 is a partial round, and each synthetic task contributes one dev-seed window. The analysis scripts are in [`scripts/`](scripts/) (`extract.py` and `report.py`, with a README of exact commands).

## Prices are right; latency, overhead and the cold-start framing are not

**What the sources state, and how CapacityBench compares.**

| Parameter | CapacityBench value | Real reference | Verdict | Basis |
|---|---|---|---|---|
| GPU prices | T4 $0.000150/s, L4 $0.000206/s, A100-40GB $0.000608/s | Identical on Modal's list on 2026-12-23 ([Modal pricing](https://modal.com/pricing)) | **Realistic** | S |
| CPU and memory | Not charged | $0.0000131 per core-second and $0.00000222 per GiB-second on every container ([Modal pricing](https://modal.com/pricing)) | Missing. An illustrative 2 cores + 16 GiB adds about 41% to a T4 and 10% to an A100, which narrows the T4 : A100 price ratio from 4.05× to about 3.2× | S; I |
| v2b price multipliers | ×0.5–1.0, "spot-style" | Modal publishes only increases: ×1.15–1.75 for choosing a region and ×3 for non-preemptible CPU and memory ([Modal pricing](https://modal.com/pricing)) | **No basis.** Call it a stress device, or use 1.0–1.75 | S; I |
| GPU menu | T4, L4, A100-40GB | Modal also sells A10 ($0.000275/s), L40S ($0.000553/s) and H100 ($0.001192/s) ([Modal pricing](https://modal.com/pricing)) | Narrow; leaves out realistic middle options | S |
| `scaledown_window` grid | {10, 60, 180} s | Modal allows 2–3600 s with a default of 60; its own guide example uses 300 ([Modal cold-start guide](https://modal.com/docs/guide/cold-start)) | Valid | S |
| Scale-down semantics | Fixed idle timer per container | Modal looks back over a window of recent demand and "will scale down more aggressively when the Function is substantially over-provisioned" ([Modal scaling guide](https://modal.com/docs/guide/scale)). In the team's one calibration run, Modal also spread bursts across containers instead of routing LIFO, and kept buffer containers up through gaps ([thesis A6](../../thesis.md)) | Simulated idle spend is an upper bound on Modal's behaviour | S; F |
| `max_batch_size` | {1, 4, 16, 32} | Modal advises the "largest value your function can handle" ([Modal batching guide](https://modal.com/docs/guide/dynamic-batching)). Measured bge-small latency stays flat up to batch 16 | Stops short; 64 is realistic | S; M |
| Cold start | 12–27 s | Team measurement 13.1–18.2 s (embed-small). Cloud Run gemma:2b 11–17 s ([Cloud Run](https://cloud.google.com/blog/products/application-development/run-your-ai-inference-applications-on-cloud-run-with-nvidia-gpus)). With Modal GPU snapshots, Parakeet goes from about 20 s to 2 s and vLLM Qwen-0.5B from 45 s to 5 s ([Modal snapshots](https://modal.com/blog/gpu-mem-snapshots)) | **Realistic only for "no snapshots"**, which must be stated | S; F |
| Latency level | embed-small at batch 1: 40 / 25 / 12 ms (T4 / L4 / A100) | Measured bge-small on a Modal T4: 7.3 ms ([embed_small.json](../../../data/measured/embed_small.json)). NVIDIA's 300M embedder: 5.5–8.8 ms on every GPU from L4 to H100 ([NVIDIA Embedding NIM](https://docs.nvidia.com/nim/nemo-retriever/text-embedding/latest/performance.html)) | **About 5.5× too slow**, and a 3.3× spread across GPUs that real small models lack | S; F |
| Curve shape | `t0·(1 + k·(b−1)^0.8)` | Measured: flat to batch 16 (6.9 ms), then linear (13.0 ms at 32, 25.7 ms at 64). A rerank request (one query × N passages) is already compute-bound | Wrong knee for embedders; batching gains for rerankers exaggerated (about 17× modelled against an inferred 1.2–2×) | F; I |
| Per-call overhead | Not modelled | 75–105 ms per batched call on Modal. Adding +45 ms made 20 of 24 v1 targets impossible, and +90 ms made 22 impossible; every oracle that stayed feasible changed ([thesis A9](../../thesis.md)) | **The largest single threat to the optimal config** | F |
| p95 targets | Embed 28–50 ms; rerank up to about 1.06 s | Practitioner budgets: embedding 15–60 ms, reranking 60–150 ms ([Hashblock](https://medium.com/@connect.hashblock/7-rag-latency-budgets-spend-your-milliseconds-wisely-e383f02c06c5)). Reranker medians of 330–715 ms at large K ([arXiv 2511.09545](https://arxiv.org/pdf/2511.09545)) | Embed targets are realistic as a model-server SLO but cannot be met through Modal's call path. Rerank targets are realistic | S; I |

F marks a repository fact.

**What the notes infer about ranking the threats.** The parameter that would most change the optimal config is the latency level relative to the target, including the missing overhead, because it decides whether any config is feasible. Next come the GPU-to-GPU ratios at small batch, which decide the GPU, and then the shape of the batch curve, which decides `max_batch_size` and `wait_ms`. The cold start relative to burst length and scale-down decides the warm pool. Last is the cost model, which shifts the break-even between GPUs by roughly 20–30% (I). Prices themselves are the one parameter that is both accurate and safe.

Two further inferences shape everything that follows.

The first is that per-container throughput in the synthetic tables (356–1,186 req/s for embed-small at batch 32) is plausible against a bge-base on an A10G (450+ req/s, [Hugging Face](https://huggingface.co/blog/inference-endpoints-embeddings)). But the measured bge-small on a T4 reaches about 2,490 req/s at batch 64, **so one real container would absorb nearly every CapacityBench peak**. Rates force several containers only because the synthetic latencies are 5× too slow (I).

The second is that rerank-large's absolute latencies (50–180 ms at batch 1) are realistic for a base cross-encoder over tens of passages. Its 3–4× spread across GPUs also matches compute-bound reranking: NVIDIA's 8B reranker over 40 × 512-token passages takes 26.4 s on an A10G, 8.05 s on an A100 and 2.99 s on an H100 ([NVIDIA Reranking NIM](https://docs.nvidia.com/nim/nemo-retriever/text-reranking/latest/performance.html)). The reranker is the profile where a realistic model still leaves a hard capacity decision (I).

## Trace-derived tasks are feasible, but only where the traces reach

**What the sources state about construction.** Serverless tools sample real functions and replay or rescale their counts.

FaaSRail rescales Azure Functions to a target peak rate. It warns that compressing time "scales down idle times across invocations (e.g. minutes may become seconds)", and recommends its Minute Range mode, which replays real minutes without compression, for keep-alive studies ([FaaSRail §3.3](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)). FaaSRail also fills in sub-minute timing with a Poisson process.

The LLM-serving recipe is to fit a renewal process per window and resample. AlpaServe fits a Gamma (rate, CV) per 60-s or 5.4K-s window and then rescales both ([AlpaServe](https://arxiv.org/html/2302.11665)). BurstGPT refits its Gamma every 20 minutes, but its built-in rate scaling multiplies timestamps, which compresses time ([BurstGPT](https://arxiv.org/html/2401.17644)). ServeGen composes per-client models and shows that the aggregate shortcut under-provisions ([ServeGen](https://arxiv.org/html/2505.09999v2)).

The statistics literature supplies the stationary bootstrap. It resamples blocks of geometric length, which keeps autocorrelation up to about the mean block length ([Politis & Romano](https://gnosis.library.ucy.ac.cy/handle/7/57533)). No serverless benchmark was found that uses it, so adopting it would need disclosure.

**How a trace-derived task would work in CapacityBench (I).** A task becomes a declared tuple of the source file's sha256, the stream or mix of streams, a pool of eligible windows by stratum, a target rate and a transform. Arrivals are reconstructed and ordered by `(t, seq)`. For Azure Functions 2021 the reconstruction is `end_timestamp − duration`, and its timestamps "have been modified from those in the actual production trace" ([Azure Functions 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)), so any sub-second structure there is approximate.

Windows are cut at warm-up plus horizon on a fixed grid. They are then screened by a pre-registered eligibility filter: a minimum number of arrivals, and stratum membership by rate, burstiness and gap class. The filter is needed because naive sampling returns 71–75% empty windows for the BurstGPT API streams. **Source days are split into role blocks**, so that dev, oracle, validation and held-out draws come from disjoint stretches of time. Disjoint seeds alone do not make draws independent when the windows overlap.

Each role seed from `derive_seed` feeds `default_rng`. The rng picks a window from that role's pool without replacement, then applies seeded thinning with keep-probability p = target rate ÷ window rate. Each resulting trace gets its `trace_sha256`. The agent's `render()` text describes the stratum's feature distribution (median and interquartile range of rate, CV, gap quantiles and idle fraction), never a single window. That keeps the rule that the agent sees parameters, never traces.

**The transforms have known side effects (I, derived).**

*Thinning.* Thinning a renewal stream to a fraction p of its rate gives c²_new = p·c² + (1 − p). A CV-3 stream thinned to 10% therefore falls to a CV of about 1.34. Thinning keeps long gaps and the shape of the modulation, which matter for scale-down and idle spend. It does dilute sub-second clustering, which matters for batching. Thinning also cannot raise a rate.

*Superposition.* Combining streams can raise the rate, but it drives traffic toward Poisson.

*Time compression.* Compression shrinks every gap by the same factor, so it is ruled out for anything that touches keep-alive.

*Pool sizes.* Pools set a hard ceiling. Each task needs 16 disjoint windows. Azure 2024 offers 1,007 600-s windows per stream, which is plenty for high-rate tasks. Azure 2023 code, the only gap-rich stream in the 1–10 req/s band, offers about five, so it cannot supply one task without bootstrap.

**Licensing and secrecy.** Licensing permits all of this, with attribution, for the right sources (S). **Azure Public Dataset data is CC BY 4.0** and its code MIT, and each release asks for a specific citation: Zhang et al. (SOSP 2021) for Functions 2021, Splitwise for LLM 2023 and DynamoLLM for LLM 2024 ([AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)). **BurstGPT is CC BY 4.0** and asks that its KDD 2025 paper be referenced ([BurstGPT](https://github.com/HPMLL/BurstGPT)). **Huawei's releases are CC BY 4.0** ([sir-lab](https://github.com/sir-lab/data-release)), and **Mooncake's repository is Apache-2.0** ([Mooncake](https://github.com/kvcache-ai/Mooncake)). **Alibaba clusterdata has no licence file**, only "for research or study purpose" ([clusterdata](https://github.com/alibaba/clusterdata)), so nothing derived from it should be redistributed. CC BY 4.0 requires credit, a licence link and a statement of modification. It does not oblige CapacityBench to publish its derived held-out traces ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)).

The required disclosures follow from this (I). The repository should carry an attribution block that gives, for each source, the dataset name and version, the creator, the licence, the requested citation, the source sha256 and a modification statement ("arrival times reconstructed; windows selected, thinned and resampled by CapacityBench"). The secrecy claim should be worded as **"procedurally hidden, not data-secret"**. The source distribution is public, and an agent with web access could fetch it. It cannot know the stream, window, thinning probability or seed, and thinning makes held-out traces differ byte for byte from any public window. Publishing each `trace_sha256` keeps results verifiable without releasing the traces. No benchmark was found that ships trace-derived held-out sets with secret seeds, so CapacityBench would be setting this standard itself.

## Realism and diversity pull against each other in five specific places

The benchmark's diversity goal is concrete. After five tuning rounds, `template_probe`, a no-LLM rule that load-tests {L4, A100-40GB} × `min_containers` {0, 1, 2, 4}, scored **0.735 against a gate of 0.60**, and 90 of 96 oracles used a 10-s scaledown window (tuning log (`results/v2/tuning/tuning_log.md` on the generator branch)). Each realism fix has to be judged by what it does to that number. In five places the two goals point in opposite directions (I).

**First, realistic small embedders erase the GPU decision.** Real batch-1 latency for 300M–1B embedders is nearly the same on L4, A100 and H100 ([NVIDIA Embedding NIM](https://docs.nvidia.com/nim/nemo-retriever/text-embedding/latest/performance.html)). With measured curves the cheapest GPU would be feasible and optimal in most tasks at low and medium load. The 3.3× GPU spread in the synthetic tables is what forces the A100 under tight targets today.

**Second, realistic overhead flattens the latency budget.** Once 75–105 ms of fixed overhead sits inside every request, service-time differences of a few milliseconds no longer decide feasibility. Either targets become impossible (the +45 ms run) or, once moved above the overhead, loose enough for many configs to pass.

**Third, realistic traffic cannot ask one task to exercise both container caps and keep-alive.** Real high-rate streams never idle at the cold-start scale, and real gap-rich streams run below about 9 req/s, where one container suffices. The current burst tasks are valuable for diversity precisely because they combine hundreds of req/s with 20-s silences, and that combination is the one the traces exclude. Diversity can survive only across tasks, by stratifying: some tasks bind on caps, others on keep-alive. That stratification puts more tasks into the single-knob territory that `template_probe` searches.

**Fourth, honest ramps are nearly steady.** Real 10-minute windows at 10–100 req/s have a peak-60s/mean of 1.04–1.21 (p5–p95). A realistic ramp inside a 600-s trace therefore barely stresses the autoscaler. Testing a real morning ramp honestly needs a horizon of an hour or more, and oracle solve time is already expected to grow up to about 6× over round 5's worst case at 600 s × 1,200 req/s (I).

**Fifth, realistic 2026 cold starts remove the warm-pool decision.** With GPU memory snapshots a small model starts in about 2–5 s ([Modal snapshots](https://modal.com/blog/gpu-mem-snapshots)). Reactive scale-up would then fit inside most bursts, and `min_containers` and `buffer_containers` would fall to 0. The 12–27 s range is realistic only as an explicit "no snapshots" deployment.

**Where the two goals agree.** Burstier steady traffic is both more realistic and probably harder: overdispersion at CV 1.7 raises tail pressure, so buffers matter. Adding A10 and L40S adds realistic middle options to the GPU decision. Moving profiles toward compute-bound work restores a GPU trade-off that is real. There, measured GPU gaps of 3–5× meet price gaps of 2.9–5.8× (L4 → A100-40GB → H100).

A derivation makes the third point concrete (I). With rerank-large's realistic absolute latencies and a realistic 1.2–2× batching gain, an A100 container serves about 24–40 queries/s and a T4 about 7–11. At Azure 2024's median window rate of 50 req/s, that means 2–3 A100 or 5–8 T4 containers. **Cost per query on the two GPUs comes out within about 10–15% of each other**, so the GPU, container and cap decisions all bind at real rates. Under realistic parameters, **the capacity problem is genuinely hard for rerankers and larger models, and nearly trivial for small embedders.**

## Five options compared, and the order to take them in

| Option | Effect on realism | Likely effect on oracle diversity and the template baseline | Effort (I, estimate) | Modal measurement cost (I, at list prices) |
|---|---|---|---|---|
| **A. Fix the synthetic generator**: on/off gaps only where the window rate is at most about 5–9 req/s; above that, bursts ride on a base rate high enough that no gap reaches 12 s. Steady becomes an overdispersed Gamma or two-state MMPP (CV about 1.5–2, IDC at 10 s about 3–8, lag-1 about 0.3). Diurnal becomes an honest ramp (peak-60s/mean ≤ about 1.2), with a compressed day kept only as labelled stress | Large at ≥ 10 req/s, where all three shapes are now outside; closes the joint rate × gap violation | Mixed. Overdispersion probably raises difficulty; honest ramps lower it; rate coupling moves keep-alive decisions into single-container, low-rate tasks, which plays to `template_probe`. Net direction unknown; it must be measured on a development arm | Low to medium: a few days for the generator, plus a re-tuning arm and the validation run | $0 (simulator only) |
| **B. Hybrid: a labelled trace-derived stratum** (for example a quarter of the set) | Large within the stratum: real modulation and real gaps by construction | Probably neutral to negative inside the stratum. Real high-rate windows behave like overdispersed steady traffic, and real gap-rich windows are single-container. Tightness is still set by the reference configs, so control is kept. A small effect at set level | Medium, 1–2 weeks: pinning, eligibility filter, role-disjoint days, `render()` summaries, attribution | $0; optional replay on Modal of a few windows, about $20–60 |
| **C. Fully trace-derived traffic** | Highest where traces exist. Blind above 87 req/s, and no embedding or reranker traces exist | Likely negative: it discards the designed gap bands that were added to defeat the template, and it caps rates below where container caps bind | High: everything in B, plus bootstrap for sparse pools and re-deriving all tightness levels | $0 |
| **D. Re-base the service profiles on measured curves, with per-call overhead**, and fix the cost model and grid (CPU and memory, multipliers ≥ 1, A10 and L40S, `max_batch_size` 64), stating "no snapshots" | Large: it removes the biggest threat to the optimal config, and the bge-small curve is already measured but unused | **Strongly negative for small embedders** (cheapest GPU, one container); neutral for rerankers. Needs E alongside it | Medium: a measurement harness exists; the overhead term changes `sim.py`, which the [v2 redesign spec](../../v2/redesign-spec.md) freezes, so this is a v3 change with re-derived targets | About $15–40: 4 profiles × 5 GPUs × about 30 min of sweeps and cold-start repeats at about $1.30/h average GPU price, plus CPU-only overhead runs and reruns |
| **E. Shift profiles toward genuinely hard capacity work**: rerankers with 20–100 candidates, larger embedders at long sequences, and LLM inference later | Large: matches workloads where capacity planning is hard in practice; LLM cold starts of 45–96 s without snapshots are real ([Modal](https://modal.com/blog/truly-serverless-gpus)) | **Positive**: real 3–5× GPU gaps against 2.9–5.8× price gaps, several containers at real rates, and warm pools that matter | Medium for rerankers and large embedders, which fit the `@modal.batched` request model. High for LLMs, whose continuous batching and token-level latency do not fit that model (I) | About $20–50 for reranker and embedder sweeps including H100 ($4.29/h); about $50–150 with vLLM sweeps and cold starts on L4, A100 and H100 |

**The ranked recommendation (I).**

*First: fix the generator (A).* It closes the largest measured gaps for no Modal money. The literature names its main failure modes (Poisson smoothness, rate-shape combinations no trace contains) as the ones that make workloads "misleadingly easier to serve". Keep the high-rate on/off tasks only as a labelled stress stratum and report their results separately.

*Second: re-base the profiles (D), but only together with E.* D alone makes the benchmark more honest and less discriminating. The cheapest corrections can go in with A immediately: a CPU and memory charge, multipliers of at least 1, the extra GPUs, batch 64 and the "no snapshots" statement.

*Third: shift the profile mix toward compute-bound rerankers and larger embedders (E).* This is where realism and diversity agree, and where the derivation above shows that all three decisions bind at real rates. LLM profiles belong in a later version, because they need a different service model, not new parameters.

*Fourth: add the trace-derived stratum (B).* Build it from Azure 2024 windows for high-rate tasks, and from Azure 2023 code, BurstGPT conversation and busy Azure Functions streams for gap-rich tasks. Its main job is to supply the real windows that the decision-equivalence test needs. Its tasks are a realism anchor, not the core.

*Do not adopt fully trace-derived traffic (C) now.* No public trace covers more than 100 req/s or any embedding or reranker endpoint. Moving entirely onto traces would trade one unrealism (rates and shapes no trace contains) for another (the wrong workload class), and would give up control of tightness.

## A pre-registrable realism validation plan

The plan has five prerequisites, each pinned before any statistic is computed. **The real corpus is pinned by sha256**, the analysis scripts are committed to the repo, and the window-sampling RNG is recorded (the analysis already used `default_rng(20261223)`). **A new seed role is added**: synthetic-side draws use a `derive_seed` role called "realism", disjoint from dev, oracle, validation and held-out, so validation never reads a seed that grades or accepts a task. **Ten core statistics are frozen**: inter-arrival CV, IDC at 1, 10 and 60 s, peak-10s/mean, peak-60s/mean, min-60s/mean, lag-1 autocorrelation of 1-s counts, gaps of 12 s or more per window, and the fraction of time in such gaps, with Mooncake excluded from any statistic finer than 3 s. **Rate classes are fixed** at < 1, 1–10, 10–100 and > 100 req/s, and a class counts as **represented** only if it has at least 100 real windows from at least two independent streams; Azure 2024 code and conversation count as two streams from one provider and are disclosed as such. Finally, **every task gets a label**, "realistic", "stress" or "extrapolated", fixed by Layer 5 before the oracle runs, and results are reported per label.

All thresholds below are proposals (I). They are anchored to the yardsticks and benchmarks shown, and must be frozen in the pre-registration before the first run.

| Layer | What is computed | Reference | Proposed acceptance | If it fails |
|---|---|---|---|---|
| **1. Envelopes per rate class** | Share of synthetic windows, per shape × rate class, inside the pooled real p5–p95 on each core statistic | Real windows of the same class; a sensitivity rerun on real windows with at least 20 requests | ≥ 0.80 inside on **every** core statistic for tasks labelled realistic. A class that is not represented cannot carry the label | The shape × class cell is relabelled stress, and the statistics outside are listed |
| **2. Calibrated distances (real against real)** | Log-scale W1 per statistic, synthetic against pooled real | The largest W1 between two real streams with ≥ 10 windows in the class. For a one-provider class, the p95 of W1 between disjoint days or between streams, FineServe-style | Synthetic W1 ≤ the yardstick on ≥ 8 of 10 statistics, **including all three IDC scales**. (dev6's six 1–10 windows pass today on all ten, for example IDC at 10 s: 0.64 against 0.87; the 10–100 class has no yardstick yet at 600 s) | As Layer 1. A missing yardstick is reported as "untestable", never as a pass |
| **3. Coverage (Bergsma)** | For each shape × class stratum, ≥ 200 generator draws from the task-parameter prior, on realism seeds; the share of real windows inside the generator's central 90% interval per statistic | Real windows in the same stratum; a Poisson-only generator as an ablation (Bergsma's Poisson baseline covered 18%) | Coverage ≥ 0.70 on every core statistic, **and** the generator's interval no more than 2× the width of the real p5–p95 on a log scale, so that a vague generator cannot pass | Recalibrate the generator family on development data only; disclose the before and after |
| **4. Decision equivalence (ServeGen)** | For ≥ 24 tasks stratified by shape × profile × tightness, with target rate ≤ the source window rate: 5 real-derived traces per task, made by thinning windows from realism-block days. Run the oracle on both versions of each task, and the synthetic oracle on the real traces | The same task on real-derived traffic; the pre-registered shortcut family | The synthetic oracle passes ≥ 4 of 5 real traces in **≥ 80% of tasks**; the median ratio oracle cost (synthetic) ÷ oracle cost (real) lies in **[0.85, 1.15]**; Kendall τ of the baseline-family ranking ≥ 0.6. Report exact config agreement and the shortcut-family maximum on both versions, without thresholds | The realism claim is withdrawn for the failing strata; per-stratum results are reported; no task is dropped after the fact |
| **5. Rate × gap plausibility** | For each task, its trace's rate bin and gap count | The real joint table. A cell is "excluded" when it holds ≥ 60 real windows and the rule-of-three upper bound on gap prevalence is < 5% | No task labelled realistic has a gap ≥ 12 s in an excluded cell (today: every bin from 10 req/s up). A task above the real maximum rate (87 req/s) is labelled extrapolated. A diurnal task with peak-60s/mean above the real p95 (1.21) is labelled time-compressed | Relabel before the oracle runs; never re-tune on held-out results |
| **Companion: service parameters** | Simulated latency against Modal measurements per (profile, GPU, batch); the overhead term against the measured 75–105 ms; cold start against measured runs in the declared mode; prices against the list | Fresh Modal measurements on the fetch date | Latency within ±25% at every batch size used; overhead modelled from its measured distribution; cold start inside the measured p5–p95 for the declared mode; prices exact | The profile is labelled synthetic in every results table |

Layer 4 decides the matter, because it asks the question the benchmark cares about. ServeGen's bar for "good" was a 4% provisioning error, against −50% for the naive generator, which makes ±15% on cost generous but defensible for a first realism claim. Layer 4 can run only for tasks whose rate a real window can reach by thinning. Today that is everything at or below about 87 req/s. Tasks above that rate are extrapolated by definition, and the report on Layer 4 should say so in its first sentence.

## Conclusion

The empirical comparison turns a vague worry about realism into one precise defect: **the generator couples a real small-tenant gap pattern to rates no real stream shows**, and it does so in exactly the tasks built to make two knobs bind at once. That reframes the diversity problem. The hard joint decisions CapacityBench rewards are partly an artefact of an unrealistic combination, which explains why realism fixes and template-defeating changes keep trading off. The way out is not to choose between realism and difficulty, but to find the difficulty where it is real. With measured curves, small embedders are an easy capacity problem; rerankers and larger models are a hard one, at the rates the traces actually show.

The plan also changes what "realistic" can mean in the paper. The claim stops being a property of the benchmark and becomes a label on each task, earned layer by layer and lost by any layer that fails. "Stress" and "extrapolated" become disclosed categories rather than hidden ones. The above-100 req/s regime and the single-provider 10–100 class are the two places where no public data can yet confirm or refute the generator. A second high-rate per-request trace, or a measured trace from a real embedding or reranker endpoint, would be worth more to the benchmark's credibility than any further tuning round.

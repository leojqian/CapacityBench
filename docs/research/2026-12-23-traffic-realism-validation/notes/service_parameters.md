# CapacityBench service-parameter realism (prices, autoscaler, cold starts, latency, targets)

Access date for every web source below: 2026-12-23, unless marked otherwise. "Repo" means a file in the CapacityBench repo (`main`, or branch `v2-redesign`).

CapacityBench values checked (from repo `data/v2/tasks.jsonl`, `data/profiles.json`, and `cb-v2-redesign/data/v2/profiles.json`):
- GPUs offered in every task: T4 $0.000150/s, L4 $0.000206/s, A100-40GB $0.000608/s. v2b multiplies each GPU's price by a factor from {0.5, 0.6, 0.7, 0.8, 0.9, 1.0} ("spot-style").
- Grid: `max_batch_size` {1, 4, 16, 32}, `wait_ms` {0, 20, 50, 100}, `min_containers` {0, 1, 2, 4}, `buffer_containers` {0, 1, 2}, `max_containers` {4, 8, 16}, `scaledown_window_s` {10, 60, 180}.
- Cold starts: embed-small 18.2 s (T4), 13.1 s (L4), 15.2 s (A100), measured on Modal 2026-12-05; rerank-large 14/12/20 s (synthetic); embed-large ×1.5 → 27.2/19.6/22.8 s; rerank-xl ×1.25 → 17.5/15.0/25.0 s.
- Latency tables, all synthetic, `t0·(1 + k·(b−1)^0.8)`:
  - embed-small: batch 1 = 40/25/12 ms and batch 32 = 90/56/27 ms (T4/L4/A100);
  - rerank-large: batch 1 = 180/110/50 ms and batch 32 = 348/213/97 ms;
  - embed-large: batch 1 = 120/62.5/21.6 ms;
  - rerank-xl: batch 1 = 252/176/65 ms.
- Measured but unused: the real bge-small-en-v1.5 latency on a Modal T4 (fp16, sequence length 128) is about 7.3 ms at batch 1, 6.9 ms at batch 16, 13.0 ms at batch 32 and 25.7 ms at batch 64 (repo `data/measured/embed_small.json`).
- Targets (v2): p95 28.2–1062.3 ms, served fraction 0.995, idle budget $0.020–0.268. Traffic: base 0.015–110 rps, peak up to 175 rps, horizon 300 s (v2b caps any rate at 1,200 rps).
- Repo thesis A9 (`cb-v2/docs/thesis.md` lines 79–80, 666–668): the calibration measured about 75–105 ms of per-call overhead on Modal that the simulator does not model. Adding +45 ms made 20 of 24 v1 targets impossible, and +90 ms made 22 impossible.

## Modal pricing and autoscaler parameters: do they match the grid?

### Takeaway
The three GPU prices CapacityBench uses match Modal's current list prices exactly. The autoscaler grid is valid Modal syntax and includes Modal's default scaledown (60 s). Two cost terms are unrealistic, though:
- the benchmark leaves out Modal's CPU and memory charges, which are a flat per-container cost that narrows the price gap between GPUs;
- v2b's price discounts down to 0.5× have no Modal counterpart. Modal's real multipliers only raise prices: ×1.15–1.75 for choosing a region, ×3 for non-preemptible CPU and memory.

The simulator's scaledown is a fixed idle timer. Modal's is a window of recent demand, and Modal may scale down sooner when a function is over-provisioned.

### Cited Findings
- Modal per-second GPU prices (Functions): B300 $0.002497, B200 $0.002081, H200 SXM $0.001386, H100 SXM5 $0.001192, RTX PRO 6000 $0.000942, A100 80 GB $0.000747, A100 40 GB $0.000608, L40S $0.000553, A10 $0.000275 (the page says "A10", not "A10G"), L4 $0.000206, T4 $0.000150. — [Modal pricing](https://modal.com/pricing)
- Modal CPU $0.0000131 per physical core per second ("2 vCPU equivalent"). Memory $0.00000222 per GiB per second. The minimum per container is 0.125 cores and 128 MiB. — [Modal pricing](https://modal.com/pricing)
- Multipliers: region selection "1.15 - 1.75x base prices"; non-preemptible execution "3x base prices"; the FAQ says the 3× applies to the CPU and memory list price. Sandboxes cost more: CPU $0.00003942 per core per second. — [Modal pricing](https://modal.com/pricing)
- Plans: Starter $0/month with $30 of credit; Team $250/month with $100 of credit; academics up to $10k. — [Modal pricing](https://modal.com/pricing)
- `scaledown_window`: "defaults to 60 seconds and can be set anywhere between two seconds and sixty minutes". The SDK says it must be an integer between 2 and 3600. The scaledown window sets "how many seconds of recent demand are considered", and "containers will not necessarily remain alive for the entire window, as the autoscaler will scale down more aggressively when the Function is substantially over-provisioned." — [Modal cold-start guide](https://modal.com/docs/guide/cold-start); [Modal SDK Function.update_autoscaler](https://modal.com/docs/sdk/py/latest/Function) (via Context7 `/websites/modal`)
- `min_containers`: a non-negative integer. `max_containers`: a positive integer, or None for no function-level cap (workspace limits still apply). `buffer_containers`: "Extra containers to keep warm beyond current demand", kept "while the Function is active". — [Modal SDK](https://modal.com/docs/sdk/py/latest/Function); [Modal scaling guide](https://modal.com/docs/guide/scale)
- `@modal.batched(max_batch_size, wait_ms)`: a batch runs when it reaches `max_batch_size`, or when `wait_ms` has passed since its first input arrived. Modal's tuning advice: set `max_batch_size` "to the largest value your function can handle", and set `wait_ms` to "the difference between your targeted latency and the execution time". A Modal example uses `max_batch_size=64` on an A10G for Whisper. — [Modal dynamic batching guide](https://modal.com/docs/guide/dynamic-batching); [Modal batched Whisper example](https://modal.com/docs/examples/batched_whisper)

### Inferences
- T4, L4 and A100-40GB prices in `data/profiles.json` (labelled "fetched_at 2026-12-05") still equal the 2026-12-23 list. No price drift.
- **Missing CPU and memory cost.** Every Modal GPU container also pays for CPU and memory. As an illustration (the reservation is my assumption, not a Modal default), 2 cores + 16 GiB = 2×0.0000131 + 16×0.00000222 ≈ $0.0000617/s. That adds about 41% to a T4, 30% to an L4 and 10% to an A100-40GB. The add-on is roughly flat per container, so it narrows the T4 : A100 price ratio from 4.05× to about 3.2×. That moves the GPU-choice break-even, so "price per GPU-second only" is a modelling choice the benchmark should disclose.
- **The v2b price multipliers (0.5–1.0) have no basis in Modal.** Modal's list prices already apply to preemptible capacity, and its published multipliers are all above 1. A range of 1.0–1.75 (region pricing) would be grounded. A range of 0.5–1.0 reads as invented spot pricing. This is fine as a stress test, but it should not be called realistic.
- **The grid uses an old, narrow GPU menu.** Modal now also sells A10 ($0.000275), L40S ($0.000553), A100-80GB, H100, H200, B200 and B300. For small embedding and rerank models, A10 and L40S are realistic middle options that the task set leaves out.
- **Grid ranges fit within Modal's limits.** scaledown {10, 60, 180} is within 2–3600 and includes the default of 60 s. min {0–4}, buffer {0–2} and max {4–16} are realistic for a single endpoint. Real users often set scaledown to 300 s or more: Modal's own guide example uses 300.
- **The grid stops well short of the batch sizes Modal's guidance and real throughput point to.** Modal's advice ("set max_batch_size to the largest value your function can handle") and the measured T4 numbers (latency flat up to batch 16, linear after) favour batches of 64 or more. The `wait_ms` grid {0, 20, 50, 100} is realistic.
- **The simulator's scaledown semantics differ from Modal's.** The simulator uses a fixed idle timer. Modal looks back over a demand window and may scale down early when over-provisioned. CapacityBench idle spend is therefore an upper bound on Modal's behaviour, which mainly affects tasks with tight idle budgets.

### Gaps
- Not re-verified, from memory: limits on `max_batch_size` (about 1000) and `wait_ms` (about 10 minutes) in `@modal.batched`. Context7 did not return them.
- Modal does not document a default CPU and memory reservation for GPU functions in the material I read, so the size of the CPU and memory add-on per GPU type is unknown.
- I found no Modal documentation of a spot or preemptible discount below list price.

## Cold-start times: are 12–27 s realistic?

### Takeaway
12–27 s is realistic for an unoptimised small model on Modal: the team's own measurement was 13–18 s, and Cloud Run with a 2B model takes 11–17 s. But it is the slow end of what is achievable now:
- Modal containers themselves boot in about 1 s;
- Modal GPU memory snapshots cut small-model cold starts to about 2–5 s;
- RunPod FlashBoot reports 95% of cold starts under 2.3 s, on warm hosts.

LLM cold starts are much longer: about 45–95 s without snapshots, and minutes on unoptimised stacks. So the range fits a "no snapshot" deployment of a small model. It has no LLM-scale tasks and no "snapshot-enabled" tasks.

### Cited Findings
- **Modal container boot.** "Containers boot in about one second." The time to become warm "can range from seconds to minutes" because of global-scope code and `modal.enter`. — [Modal cold-start guide](https://modal.com/docs/guide/cold-start)
- **Modal GPU memory snapshots (blog, 2025-07-30):**

  | Workload | Before | After |
  |---|---|---|
  | Parakeet-tdt-0.6b-v2 | "about 20s" | "as low as 2s" |
  | ViT + `torch.compile` (vs CPU-only snapshot) | 8.5 s | 2.25 s |
  | vLLM + Qwen2.5-0.5B-Instruct | 45 s | 5 s |

  "up to 10x times faster than baseline". — [Modal blog: GPU memory snapshots](https://modal.com/blog/gpu-mem-snapshots)
- **Modal "truly serverless GPUs" (blog, 2026-05-12).** Mean boot latency over more than 10,000 cold starts for a 1 GiB model:

  | Server | No snapshot | With snapshot |
  |---|---|---|
  | vLLM | 95,679 ms | 13,797 ms |
  | SGLang | 83,713 ms | 17,486 ms |

  Typical GPU-snapshot speedups are "between 4-10x, reducing container start time from several minutes to tens of seconds". At Reducto, snapshots took cold starts from about 70 s to about 12 s. The blog also says utilisation at peak is usually under 70%, with typical values "closer to 10-20%". — [Modal blog: truly serverless GPUs](https://modal.com/blog/truly-serverless-gpus)
- **Modal, other posts.**
  - Mistral 3: snapshots cut the median cold start "from almost two minutes to just ten seconds" for some models. — [Modal blog: Mistral 3](https://modal.com/blog/mistral-3) (search snippet, page not fetched)
  - ComfyUI with CPU snapshots: cold starts went from 10–15 s to under 3 s on average. — [Modal blog: ComfyUI memory snapshots](https://modal.com/blog/comfyui-mem-snapshots) (search snippet)
- **Google Cloud Run GPUs.**
  - Instances with an L4 or RTX PRO 6000 start in about 5 s, per the docs.
  - The 2024 Ollama tests measured from zero to the first generated word: gemma:2b (1.7 GB) took 11–17 s, and gemma2:9b (5.1 GB) took 25–30 s.
  - The GA post reports a time to first token of about 19 s for gemma3:4b.

  — [Cloud Run GPU blog](https://cloud.google.com/blog/products/application-development/run-your-ai-inference-applications-on-cloud-run-with-nvidia-gpus); [Cloud Run GPUs GA](https://cloud.google.com/blog/products/serverless/cloud-run-gpus-are-now-generally-available); [Cloud Run GPU docs](https://docs.cloud.google.com/run/docs/configuring/services/gpu) (search snippets)
- **RunPod.**
  - FlashBoot launch, measured on a Whisper endpoint: the fastest cold start was 563 ms and the slowest 42 s, with 95% under 2.3 s.
  - The product page now claims "sub-200ms" cold starts.
  - An independent test found that the fast starts all reused a still-running container, and that otherwise a full startup was needed (7 s to 7 min wall clock).
  - RunPod's own vLLM post reports cutting a cold start from 324 s to 91 s.

  — [RunPod FlashBoot blog](https://www.runpod.io/blog/introducing-flashboot-serverless-cold-start); [independent FlashBoot test](https://dev.to/sergeyshmakov/how-runpod-flashboot-actually-works-4-request-test-49of); [RunPod vLLM cold starts](https://www.runpod.io/blog/cut-vllm-cold-starts-runpod-serverless) (search snippets)
- **Beam (a vendor comparison from 2025, possibly out of date).** RunPod without FlashBoot: 6–12 s. Replicate was described only qualitatively: custom models have "longer cold starts". — [Beam: top serverless GPU providers](https://www.beam.cloud/blog/top-serverless-gpu-providers) (search snippet)
- **AWS SageMaker Serverless Inference.** AWS describes cold starts as "in the order of seconds", depending on model size, download time and container start. The only way to pre-warm is Provisioned Concurrency. — [SageMaker serverless docs](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html); [Provisioned Concurrency announcement](https://aws.amazon.com/blogs/machine-learning/announcing-provisioned-concurrency-for-amazon-sagemaker-serverless-inference/) (search snippets)
- **Hugging Face Inference Endpoints.** With scale-to-zero, the endpoint returns 502 or 503 while a replica initialises, and the delay "varies depending on your model's size". Scale-to-zero is configured in minutes, for example after 1 hour of inactivity. The docs give no number for the delay. — [HF Inference Endpoints autoscaling](https://huggingface.co/docs/inference-endpoints/guides/autoscaling) (search snippet)
- **ServerlessLLM (OSDI 2024).**
  - Loading OPT-30B into 4 GPUs takes 34 s with PyTorch; LLaMA-2-70B into 8 GPUs takes 84 s.
  - Downloading 130 GB takes at least 26 s at 5 GB/s.
  - KServe's first-token latency for OPT-6.7B was 128 s, about 114 s of it spent downloading the checkpoint over 1 Gbps.
  - On end-to-end startup latency for OPT-6.7B, ServerlessLLM averages 0.8 s, against 12.1 s for Ray Serve and 8.2 s for Ray Serve with a cache.
  - Checkpoint loading is 3.6–8.2× faster than Safetensors and PyTorch.
  - With a 5-minute keep-alive on the Azure Functions trace, "over 40% of functions exhibit a cold-start rate exceeding 25%."

  — [ServerlessLLM, arXiv 2401.14351v2](https://arxiv.org/html/2401.14351v2); [USENIX OSDI '24](https://www.usenix.org/conference/osdi24/presentation/fu)
- **BlitzScale (OSDI 2025).**
  - Loading Llama3-8B onto one GPU from SSD (10 Gbps) takes 12.8 s.
  - Per-GPU SSD bandwidth is typically 2–10 Gbps, against about 200 Gbps for inter-GPU RDMA.
  - Broadcasting Llama3-8B to 8 GPUs over NVLink takes about 120 ms.
  - Meeting tight SLOs needs scaling in under 500 ms.
  - On BurstGPT the request rate rises "5× within 2 seconds".
  - ServerlessLLM's host cache misses 20–46% of the time with a 5-minute keep-alive.

  — [BlitzScale, arXiv 2412.17246v2](https://arxiv.org/html/2412.17246v2); [USENIX OSDI '25](https://www.usenix.org/conference/osdi25/presentation/zhang-dingyan)
- **λScale (arXiv 2502.09922).** It multicasts the model over RDMA and executes while loading, and reports "up to 5x tail-latency improvement and 31.3% cost reduction". I did not extract absolute scaling times. — [λScale, arXiv 2502.09922](https://arxiv.org/abs/2502.09922) (search snippet)

### Inferences
- **The 12–27 s range is realistic for a plain deployment of a sub-1 GB model:**
  - the measured Modal bge-small figure was 13–18 s;
  - Cloud Run with gemma:2b takes 11–17 s;
  - Modal's Parakeet (0.6B) took about 20 s before snapshots.

  It overstates what a tuned 2026 deployment pays. With Modal memory snapshots a small model plausibly starts in about 2–5 s; this is inferred from the Parakeet, ViT and Qwen-0.5B figures, and no embedding model was measured.
- **embed-large (19.6–27.2 s) and rerank-xl (15–25 s) are plausible for unsnapshotted models of a few hundred MB to about 1–2 GB.** They are far below LLM cold starts:
  - 45–96 s on Modal without snapshots;
  - 34–84 s for multi-GPU loads (ServerlessLLM);
  - 128 s on KServe.
- **What drives the autoscaling decision is the cold start relative to the traffic time scales.** CapacityBench uses a 300 s horizon and 15–45 s bursts, against 12–27 s cold starts. A burst shorter than a cold start cannot be served by scaling up, which makes `min_containers` and `buffer_containers` necessary. With snapshots (2–5 s), the right answer would shift toward scale-to-zero plus reactive scaling. The set's validity therefore depends on stating "no snapshots" as part of the service model.
- **The cold-start rates from the literature line up with CapacityBench's keep-alive trade-off.** On the Azure trace with a 5-minute keep-alive, more than 40% of functions have a cold-start rate above 25%. The benchmark's {10, 60, 180} s scaledown choices sit in the same regime.

### Gaps
- I found no published cold-start measurement for an embedding or reranker model (such as BGE or E5) on Modal or any other serverless platform, with or without snapshots.
- I found no Replicate cold-start figures in seconds.
- I found no absolute λScale scaling times.
- Modal publishes no cold-start distribution (p50/p95). Modal's figures are means or single P0 values.

## Inference latency vs batch size, and throughput per container

### Takeaway
CapacityBench's latency tables differ from measured behaviour in three ways that matter:
1. **Absolute level.** embed-small at batch 1 is 40/25/12 ms. A real bge-small runs in about 7 ms, and real 300M–1B embedders in 5–21 ms.
2. **Spread across GPUs.** The tables have a 3.3× spread at batch 1. Real small models are bound by launch overhead at batch 1, so every GPU from L4 to H100 lands within about 5.5–9 ms.
3. **Shape of the curve.** The tables are concave all the way (`b^0.8`, so batch 32 costs only about 2.2× batch 1). Real curves are flat until the GPU is saturated and then rise linearly. That makes batching gains in the synthetic reranker profiles too large, because a real rerank request (one query with tens of passages) is already compute-bound at batch 1.

Throughput per container in the tables (about 350–1,200 req/s for embed-small at batch 32) is in a realistic range for base-sized embedders.

### Cited Findings
- **Repo measurement, Modal T4, BAAI/bge-small-en-v1.5, fp16, sequence length 128.**

  | Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
  |---|---|---|---|---|---|---|---|
  | Latency (ms) | 7.27 | 7.06 | 6.96 | 6.69 | 6.94 | 12.96 | 25.71 |

  — repo `cb-v2/data/measured/embed_small.json`
- **NVIDIA NeMo Retriever Embedding NIM, page "latest".** Average latency, concurrency 1:

  | Model and input | L4 | A10G | L40S | A100 80GB | H100 |
  |---|---|---|---|---|---|
  | Embed 300m v2, 20-token text, batch 1 (FP16) | 8.77 ms (p95 10.01; 113 inputs/s) | – | 8.58 ms | 5.53 ms (p95 6.98; 180 inputs/s) | 8.02 ms |
  | Embed 300m v2, 300 tokens, batch 64 | 339.6 ms (187 inputs/s) | – | 97.3 ms FP8 (646/s) | 115.7 ms (544/s) | 69.5 ms FP8 (896/s) |
  | Embed 1B v2, 20-token query, batch 1 | 13 ms (FP8) | 21 ms (FP16) | 10 ms (FP8) | 8 ms (FP16) | 7–8 ms |
  | Embed 1B v2, 300-token passage, batch 64 | 724 ms (FP8) | 888 ms | 277 ms (FP8) | 325 ms | 159 ms (FP8) |

  At concurrency 5 (Embed 300m v2, 300 tokens, batch 64), the L4 takes 1,517 ms for 206 inputs/s and the A100 takes 381.6 ms for 817 inputs/s. — [NVIDIA Embedding NIM performance](https://docs.nvidia.com/nim/nemo-retriever/text-embedding/latest/performance.html)
- **Hugging Face (2023).** bge-base-en-v1.5 on one A10G, 512 tokens, batch 32: "450+ req/sec", at $0.00156 per 1M tokens. — [HF blog: Inference Endpoints for embeddings](https://huggingface.co/blog/inference-endpoints-embeddings)
- **TEI's official benchmark** covers bge-base-en-v1.5 on an A10 at 512 tokens, for batch 1 and batch 32. The values are only in charts, which I could not read as text. — [TEI docs](https://huggingface.co/docs/text-embeddings-inference/index) (search snippet)
- **NVIDIA Reranking NIM, Nemotron 3.5 Rerank 8B, FP16.** 40 passages × 512 tokens per query, concurrency 5:

  | GPU | p50 latency | Throughput |
  |---|---|---|
  | A10G | 26.4 s | 7.6 inputs/s |
  | L40S | 10.4 s | 19.4 inputs/s |
  | A100 80GB | 8.05 s | 24.8 inputs/s |
  | H100 | 2.99 s | 66.8 inputs/s |

  — [NVIDIA Reranking NIM performance](https://docs.nvidia.com/nim/nemo-retriever/text-reranking/latest/performance.html)
- **Reranking 100 candidates on an H100 PCIe** (a secondary aggregator, setup not fully stated): bge-reranker-base 176 ms, bge-reranker-v2-m3 527 ms, mxbai-rerank-xsmall 87 ms. — [AIMultiple rerankers](https://aimultiple.com/rerankers) (search snippet, not fetched)
- **bge-reranker-v2-m3 at batch 128** (GPU not stated in the snippet): mean 275.7 ms, p95 320.7 ms. A separate paper reports mean 241.0 ms and p95 271.4 ms. — [arXiv 2610.15642](https://arxiv.org/pdf/2610.15642); [arXiv 2605.06132](https://arxiv.org/pdf/2605.06132) (search snippets)
- **MiniLM-L12 cross-encoder:** 470 ms per batch of 128 × 512-token documents on a TITAN V. — [MICE, arXiv 2602.16299](https://arxiv.org/pdf/2602.16299) (search snippet)

### Inferences
- **The embed-small latency is about 5.5× slower than measured.** It is 40 ms on the T4 at batch 1, against the measured 7.3 ms. It also sits above the 300M NIM model on any GPU (5.5–8.8 ms). The tables match a base or large model at long sequences better than bge-small. The thesis already discloses this as "3–5× faster" (repo `data/profiles.json` provenance).
- **The cross-GPU ratio runs the wrong way at small batch, and this is the biggest threat to which GPU is optimal.**
  - Real batch-1 latency for 300M–1B models is nearly the same on L4, L40S, A100 and H100. The A100 at 5.5 ms beats the H100 at 8 ms, so this is overhead-bound.
  - CapacityBench gives T4 : L4 : A100 = 40 : 25 : 12 ms (3.3×) at batch 1.
  - In reality, under tight p95 targets at low load, the cheapest GPU (T4 or L4) would usually be feasible and optimal. The synthetic tables instead force the A100 at tight targets.
  - Real GPU gaps appear only at large batch × long sequence: L4 : A100 ≈ 2.9× and L4 : H100 ≈ 4.9×, from the NIM rows at batch 64 × 300 tokens.
- **The shape of the curve is wrong.** The measured T4 curve is flat to batch 16 (about 7 ms), then roughly linear (13 ms at 32, 26 ms at 64). The `b^0.8` curve with k = 0.06–0.08 never becomes linear, so batch 32 costs only 1.9–2.25× batch 1. That roughly matches embedding with short sequences, where the gain from batch 1 to 32 is about 18× measured against about 14× in the profile. But:
  - for **rerank-large and rerank-xl**, a request is one query × N passages and is already a compute-bound batch. Batching queries should give close to linear latency, maybe a 1.2–2× throughput gain, not about 17×. The rerank profiles therefore exaggerate the value of `max_batch_size`.
  - for **embed-large at long sequences**, the NIM data show latency roughly linear in batch, for example 340 ms at batch 64 × 300 tokens on the L4 against 8.8 ms at batch 1 × 20 tokens.
- **Throughput per container is plausible.** The profile's batch-32 throughput is embed-small T4 356, L4 570 and A100 1,186 req/s, and rerank-large T4 92, L4 150 and A100 331 queries/s. Comparable real figures:
  - bge-base on an A10G: 450+ req/s at 512 tokens;
  - NIM 300M: 187 (L4) to 896 (H100) inputs/s at 300 tokens;
  - measured bge-small on a T4: about 2,490 req/s at 128 tokens and batch 64.

  The embed numbers sit inside the real range, and the rerank numbers fit roughly 10–20 passages per query on a base-size cross-encoder.
- **rerank-large's absolute latency (batch 1 = 50–180 ms) is realistic** for a base-size cross-encoder scoring tens of passages. bge-reranker-base does 100 candidates in 176 ms on an H100, and practitioner budgets are 60–150 ms (see the next section).

### Gaps
- I found no primary, tabulated TEI or MTEB latency-vs-batch numbers for BGE, E5 or GTE on T4, L4 or A10G (the TEI charts are images). MTEB's efficiency data was not retrieved.
- I found no primary benchmark of bge-reranker-base or bge-reranker-large on T4, L4 or A10G with a stated passage count. The 100-candidate H100 figures come from an aggregator.
- I did not verify that the NIM page's undated "latest" version matches any particular NIM release.

## Typical SLOs and traffic rates for embedding and rerank endpoints

### Takeaway
Practitioner budgets put self-hosted query embedding at about 15–60 ms p95 and reranking at about 60–150 ms p95, within a RAG request of about 0.8–2 s p95. CapacityBench's embed targets (about 28–50 ms) and rerank targets (up to about 1 s) are in range. However, the embed targets leave no room for the 75–105 ms of per-call overhead the team measured on Modal, so as stated they cannot be met through Modal's function-call path. I found no reliable public per-tenant request rates for embedding endpoints. The closest data is serverless traces, where most functions are invoked rarely and a few account for nearly all traffic.

### Cited Findings
- **RAG latency budgets (practitioner blogs, not measurements).**
  - One worked budget gives embedding 15–60 ms and optional reranking 60–150 ms, for a total p95 of about 800 ms.
  - Another works through a 2 s p95 budget with about 150 ms for a small reranker, and says a cross-encoder "commonly" adds about 120 ms at p95.
  - Self-hosted GPU query embedding takes about 15–40 ms p95, against about 300–500+ ms p95 for hosted embedding APIs.
  - Generation is 60–85% of total latency.

  — [Hashblock: 7 RAG latency budgets](https://medium.com/@connect.hashblock/7-rag-latency-budgets-spend-your-milliseconds-wisely-e383f02c06c5); [Technovice: latency budget for production RAG](https://www.technovice.net/post/latency-budget-production-rag); [Boundev: RAG latency budget](https://www.boundev.ai/blog/latency-budget-rag-pipeline) (search snippets; blog quality, treat as indicative)
- **Measured reranker medians** of about 330–715 ms that grow with candidate count K. The paper recommends K ≤ 100 to keep the median under about 0.5 s. — [arXiv 2511.09545](https://arxiv.org/pdf/2511.09545) (search snippet)
- **The BurstGPT LLM trace** reports an average time to first token of 771 ms including queueing, and rates that rise 5× within 2 s. — cited in [BlitzScale](https://arxiv.org/html/2412.17246v2)
- **Azure Functions production trace.** 81% of applications are invoked once per minute or less on average, and 45% once per hour or less. Per a secondary summary, the most frequently invoked 19% account for more than 99.5% of invocations. — [Shahrad et al., "Serverless in the Wild", ATC 2020, arXiv 2003.03423](https://arxiv.org/abs/2003.03423); [Mikhail Shilkov summary](https://mikhail.io/2020/05/serverless-in-the-wild-azure-functions-usage-stats/)
- **Repo calibration.** About 75–105 ms of per-call overhead on Modal (CPU sleep containers, one trace). The simulated p95 was 10–36% optimistic. With +45 ms, 20 of 24 v1 targets became impossible. — repo `cb-v2/docs/thesis.md` A6 and A9

### Inferences
- **The embed targets (28.2–50 ms) are realistic as a model-server SLO,** matching the 15–60 ms budgets. They are not realistic as end-to-end SLOs through a Modal function call: 75–105 ms of overhead alone exceeds them. Two realistic framings are possible:
  - targets of about 100–150 ms end to end, with the overhead modelled;
  - stating explicitly that the target excludes the network and platform hop.
- **The rerank targets (hundreds of ms up to about 1.06 s) are realistic.** They fit inside the 120–150 ms p95 practitioner figure plus queueing, and the 330–715 ms measured medians at large K.
- **The traffic range spans real low-traffic and busy endpoints.** CapacityBench covers base rates of 0.015–110 rps and peaks to 175 rps; v2b allows up to 1,200 rps. 0.015 rps (about 1 per minute) matches the Azure "81% at most once per minute" mass, and 10–100+ rps matches the busy minority that carries most traffic. A bge-small on a T4 can serve about 2,000 req/s, so one real container would absorb most CapacityBench peaks. Rates only force multiple containers because the synthetic latencies are 5× too slow.
- **served_frac = 0.995** is a plausible availability-style floor. I found no source for embedding-API served-fraction SLOs.

### Gaps
- I found no public data on per-tenant request rates for embedding or rerank APIs (for example from OpenAI, Cohere or Voyage), and no published p95 SLAs from those vendors.
- I found no primary measurement of the latency an embedding API adds inside a production RAG system. The budgets above come from blogs.
- I did not retrieve Modal's own figure for the per-call overhead of web endpoints or `.remote()` calls. The only number is the repo's calibration (75–105 ms, CPU containers).

## Which parameters, if wrong, would most change the optimal config?

### Takeaway
In descending order of threat:
1. **The latency level relative to the p95 target, including the unmodelled per-call overhead.** It decides whether any config is feasible, and it already flipped every feasible oracle in the sensitivity run.
2. **The cross-GPU latency ratios at small batch.** They decide the GPU choice, and real small models make the cheap GPUs nearly as fast.
3. **The shape of the latency-vs-batch curve.** It decides `max_batch_size` and `wait_ms`, and it is overstated for rerankers.
4. **The cold start relative to burst length and scaledown.** It decides `min_containers` and `buffer_containers`, and memory snapshots would cut it 4–10×.
5. **The cost model.** Missing CPU and memory charges and sub-1.0 price multipliers shift the GPU break-even.

Prices themselves are accurate.

### Cited Findings
- The sensitivity run: +45 ms per batch made 20 of 24 targets impossible, and +90 ms made 22 impossible. "Every oracle that stayed feasible changed". With adjusted targets, Opus's lead over Haiku "was no longer detectable". — repo `cb-v2/docs/thesis.md` A9 (lines 80, 666)
- Batch-1 latency for small embedders is nearly independent of GPU: 5.5–8.8 ms across L4, L40S, A100 and H100. GPU gaps of 2.9–4.9× appear only at batch 64 × 300 tokens. — [NVIDIA Embedding NIM performance](https://docs.nvidia.com/nim/nemo-retriever/text-embedding/latest/performance.html)
- GPU memory snapshots cut cold starts 4–10× (for example 20 s → 2 s, 45 s → 5 s). — [Modal blog: GPU memory snapshots](https://modal.com/blog/gpu-mem-snapshots); [Modal blog: truly serverless GPUs](https://modal.com/blog/truly-serverless-gpus)
- Modal's CPU charge is $0.0000131 per core per second and memory $0.00000222 per GiB per second, on top of the GPU. Region selection adds ×1.15–1.75. — [Modal pricing](https://modal.com/pricing)

### Inferences
- **1. Absolute latency and overhead relative to the targets.** A constant shift of 45–90 ms is the size of real Modal overhead (75–105 ms) and larger than the embed targets. Any result that depends on embed-small tasks with targets under about 100 ms describes a stated service model, not Modal. The fix is to add a fixed per-request overhead term (for example 75–105 ms, as calibrated) to the simulator and set targets above it. Re-deriving the oracle under that model would show whether headline comparisons survive.
- **2. The cross-GPU ratios.** Using measured small-model curves (T4 ≈ L4 ≈ A100 at batch 1 or less) would make "pick the cheapest GPU" right in most low-to-mid-load tasks. That removes the GPU trade-off the benchmark currently tests. To keep a real GPU trade-off, use workloads that are actually compute-bound, such as long sequences, larger models or many rerank passages. There the measured gaps are 3–5×, against price gaps of 2.9–5.8× (L4 → A100-40GB → H100).
- **3. The batch curve.** For rerank profiles, replacing `b^0.8` with "flat to saturation, then linear" (saturation near batch 1–2 for 20–100 passages per query) would push the optimal `max_batch_size` down and make extra containers matter more. The embed-small curve shape is roughly right in total gain, but its knee is wrong: the measured curve is flat to 16, then linear.
- **4. Cold start.** With 2–5 s (snapshotted) cold starts, many oracles would drop `min_containers` and `buffer_containers` to 0, because reactive scale-up would fit inside 15–45 s bursts. The 12–27 s values are defensible only if the task text says the deployment does not use snapshots.
- **5. The cost model.** Adding about $0.00006/s of CPU and memory per container (illustrative) or region multipliers of 1.15–1.75× changes the break-even container count between T4 and A100 by about 20–30%. That probably flips the oracle only in tasks near a GPU-choice boundary. This is secondary, but cheap to fix.
- **What is accurate and low-risk:** the GPU list prices for T4, L4 and A100-40GB; the grid ranges for min, buffer, max and scaledown, which are valid Modal values and include the default; and the rerank absolute latencies and targets.

### Gaps
- I did not re-run the oracle under any of these alternative parameters. The ranking above comes from the mechanisms and the repo's existing sensitivity result, not from new simulation.
- I could not get Modal's default CPU and memory reservation for GPU functions, so the CPU and memory cost estimate is illustrative.

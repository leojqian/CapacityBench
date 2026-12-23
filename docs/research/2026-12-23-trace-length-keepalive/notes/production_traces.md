# Public production traces of serverless and ML/LLM inference traffic, and whether CapacityBench should replay or fit them

Method note: besides literature, this note includes statistics **computed in this session** (2026-12-23) from the downloaded public files: Azure LLM 2023 (code, conv), Azure LLM 2024 one-week (code, conv), Mooncake FAST'25 (conversation, toolagent), BurstGPT_1.csv (v2.0 release) and the Azure Functions 2021 invocation trace. Scripts: `analyze.py` (local scratch script, not committed) and `af2021.py` (local scratch script, not committed) (scratchpad, may be cleared). Definitions used: windows are non-overlapping and aligned to trace start. "Max gap" is the longest stretch inside the window with no arrival, counting the edges of the window. "Gaps ≥30 s" counts gaps between consecutive arrivals inside the window. "Peak10s/mean" is the busiest 10-s bin in a window divided by that window's mean 10-s count. For Azure Functions 2021, arrival = `end_timestamp − duration`. These computed figures are cited as "computed here" with the dataset URL.

## Which public traces exist and what do they contain (resolution, duration, licence, size)

### Takeaway
Only a few public traces have **per-request timestamps**: Azure Functions 2021, Azure LLM 2023 and 2024, Azure LMM 2025, BurstGPT and Mooncake. The canonical Azure Functions 2019 trace and the Huawei public 2023 trace are **per-minute counts**, so they cannot resolve the 1–30 s structure that matters for cold starts of 12–27 s. Azure, BurstGPT and Huawei use CC BY 4.0, and Mooncake uses Apache-2.0, so all four allow redistribution with attribution. Alibaba's clusterdata has no licence file, only a "research or study purpose" statement.

### Cited Findings

**Azure Functions 2019 (MAF1): per-minute aggregate**
- It covers July 15–28, 2019 (14 days) and holds four datasets: per-function invocation counts in 1-minute bins; the trigger per function; execution time per function (avg/min/max/count for each 30-second interval, per worker); and memory per app (sampled every 5 s, averaged each minute) — [Shahrad et al., ATC'20](https://www.usenix.org/system/files/atc20-shahrad.pdf)
- The authors state the limitation themselves: "the invocation counts are binned in 1-minute intervals, i.e. our dataset does not allow the precise reconstruction of inter-arrival times that are smaller than one minute" — [Shahrad et al., ATC'20](https://www.usenix.org/system/files/atc20-shahrad.pdf)
- Release format: 14 daily CSV files with 1,440 minute columns each; IDs are HMAC-SHA256 hashed; the sampling rate is "small and unspecified", sampled per application. Memory has 12 files, "last 2 are missing". Licence: "made available and licensed under a CC-BY Attribution License" — [AzureFunctionsDataset2019.md](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md)
- The Clockwork paper describes it as about two weeks of per-minute counts over roughly 46,000 functions. This figure comes from a search summary of the Clockwork paper and was not checked against the CSVs — [Clockwork OSDI'20](https://arpangujarati.github.io/pdfs/osdi2020_paper.pdf)

**Azure Functions 2021 (MAF2): per-invocation**
- It covers two weeks from 2021-01-31. Fields: `app`, `func`, `end_timestamp` (seconds, sub-ms precision) and `duration` (s). "Invocation timestamps have been modified from those in the actual production trace." It ships as one RAR file. Licence: CC-BY. Paper: Zhang et al., "Faster and Cheaper Serverless Computing on Harvested Resources", SOSP'21 — [AzureFunctionsInvocationTrace2021.md](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)
- Computed here: 1,980,951 invocations, 119 apps, 424 (app, func) pairs and a 14.0-day span. Median duration 0.031 s, p99 72.2 s. The RAR is 18.4 MB and extracts to a 305 MB text file. RAR5 needs a real unrar; bsdtar and Homebrew 7zz both failed — [dataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)

**Azure Functions Blob 2020**
- A sample of blob accesses, Nov 23 – Dec 6, 2020, used in Faa$T (SoCC'21). It has no per-request invocation arrivals relevant here — [AzurePublicDataset README](https://github.com/Azure/AzurePublicDataset)

**Azure LLM Inference 2023 (Splitwise): per-request**
- Fields: `TIMESTAMP`, `ContextTokens` and `GeneratedTokens`, with two files (Code, Conversation). The page says it was "collected on November 11th 2023". Licence: CC-BY. Paper: Splitwise, ISCA'24 — [AzureLLMInferenceDataset2023.md](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)
- Computed here:
  - Code: 8,819 requests over 0.95 h (2.57 req/s).
  - Conversation: 19,366 requests over 0.97 h (5.53 req/s).
  - Timestamps have 100-ns precision.
  - Both files' timestamps read **2023-11-16 18:15–19:15**, which does not match the "Nov 11" on the page.
  - File sizes: 320 KB (code) and 719 KB (conv).
  
  [data/AzureLLMInferenceTrace_code.csv](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)
- The Splitwise paper describes its characterization traces as 20 minutes long, from Nov 11, 2023. That differs from the roughly 1-hour files now published — [Splitwise arXiv v2](https://arxiv.org/html/2311.18677v2)

**Azure LLM Inference 2024 (DynamoLLM): per-request, one week**
- It was collected May 10–19, 2024; the file names say "1week". It has the same three fields and is licensed CC-BY. Paper: DynamoLLM, HPCA'25 — [AzureLLMInferenceDataset2024.md](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)
- Computed here:
  - Code: 16,803,695 requests, 168.0 h, 27.8 req/s on average, 692 MB.
  - Conversation: 27,303,999 requests, 168.0 h, 45.1 req/s, 1.14 GB.
  
  [release dataset-llm-2024](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv)

**Newer Azure releases (2025–2026)**
- AzureLMMInferenceDataset2025 holds per-request image count, input and output tokens for a multimodal cluster: a one-week sample collected in Oct 2024, used in ModServe (SoCC'25).
- GitHubCopilotCodingAgentDataset2026 holds agentic coding sessions from June 1–7, 2026: about 301K sessions and 1.19M user turns, with LLM call metadata and tool calls.
- AzurePodDataset2026 holds 85,570,448 AKS pod lifecycle records over seven relative days.

  [AzurePublicDataset README](https://github.com/Azure/AzurePublicDataset)
- Repo licences: data is CC-BY-4.0 (LICENSE) and code is MIT (LICENSE-CODE). The downloaded LICENSE file is the standard "Attribution 4.0 International" legal code — [AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)

**BurstGPT: per-request, about 4 months per file**
- Fields: `Timestamp` (seconds from 0:00:00 on the first day, local time zone), Session ID, Elapsed time, Model, Request/Response/Total tokens, and Log Type (Conversation log or API log). The served models are ChatGPT (GPT-3.5) and GPT-4, served on Azure.
  - BurstGPT_1 and _2 together cover 121 consecutive days.
  - BurstGPT_3 covers 110 days.
  - Rows: 1,429.7k in _1, 3,858.4k in _2 and 5,344.0k in _3; "without_fails" variants drop failures.
  - Release v2.0. Licence: CC-BY-4.0. Paper: KDD'25.
  
  [BurstGPT repo](https://github.com/HPMLL/BurstGPT)
- Asset sizes (GitHub API, this session): BurstGPT_1.csv 52.3 MB, _2 144.8 MB, _3 231.7 MB. Releases v1.0, v1.1 and v2.0 exist — [BurstGPT releases](https://github.com/HPMLL/BurstGPT/releases)
- The paper's full collection is 213 days and 10.31M traces: 8.69M ChatGPT API, 0.95M GPT-4 API, 0.30M ChatGPT conversation and 0.16M GPT-4 conversation — [BurstGPT arXiv](https://arxiv.org/html/2401.17644)
- Computed here: BurstGPT_1 spans 1,463.9 h (61 days) with 1,429,737 rows, 0.27 req/s on average. Timestamps are integer seconds — [BurstGPT](https://github.com/HPMLL/BurstGPT)

**Mooncake (Kimi), FAST'25: per-request, 1 hour**
- conversation_trace has 12,031 requests and toolagent_trace has 23,608, both "sampled from one hour of online request data". There is also synthetic_trace (3,993 requests, Poisson timestamps) and a historical arXiv trace. Fields: `timestamp` (relative ms), input_length, output_length and hash_ids (512-token prefix blocks) — [Mooncake FAST25-release](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release)
- The repo licence is Apache-2.0 (LICENSE-APACHE, per the GitHub API this session). No separate data licence was found — [Mooncake](https://github.com/kvcache-ai/Mooncake)
- Computed here: both real traces span 3,537 s. Arrivals are **quantised to roughly 3-s ticks**: consecutive differences are 0 ms or 2,997–3,003 ms only. Structure below 3 s is therefore not real — [Mooncake traces](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release)

**Huawei Cloud (SIR lab)**
- 2023 "How Does It Function?" (SoCC'23) has two traces:
  - Private: **per-second** request counts for 200 functions over 234 days (141 days with data). Some metrics are per-minute.
  - Public: **per-minute** arrivals for about 5,000 functions in one region over 26 days. The paper gives 5,019 and 5,093 in different sections.
  - Together they hold more than 1.4 trillion invocations.
  
  [arXiv 2312.10127](https://arxiv.org/html/2312.10127v1)
- The 2025 cold-start traces ("Serverless Cold Starts and Where to Find Them", EuroSys'25) cover 31 days and 5 regions, with 19 metrics per function, "raw user requests plus aggregated time series", 85B requests and about 11.9M cold starts. Licence, exact: "Licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license." — [sir-lab/data-release](https://github.com/sir-lab/data-release)

**Alibaba**
- clusterdata contains:
  - cluster-trace-gpu-v2020: PAI, 6,500+ GPUs, 2 months (NSDI'22).
  - gpu-v2023: 6,200+ GPUs (ATC'23).
  - gpu-v2025: DLRM inference, 150+ services and 20,000+ instances (NSDI'25).
  - gpu-v2026: Alibaba Serverless Infrastructure, 6 months, up to 155,410 GPUs (OSDI'26).
  - v2026-GenAI: stable-diffusion serving.
  - v2026-maas: production LLM inference over 6 months (ATC'26).
  - v2026-spot-gpu.
  - microservices-v2021: 20,000+ microservices over 12 h.
  
  [alibaba/clusterdata](https://github.com/alibaba/clusterdata)
- Access terms, exact: "You may use trace however you want as long as it is for reseach or study purpose." and "We encourage anyone to use the traces for study or research purposes." The GitHub API returned no licence file (404) — [alibaba/clusterdata](https://github.com/alibaba/clusterdata)
- ServeGen (Alibaba Bailian, NSDI'26):
  - It characterises 3.54B requests from 12 models over Jan–Apr 2025.
  - It releases only "parameterized and sanitized data", not raw traces.
  - The ServeGen code repo is Apache-2.0 (GitHub API, this session).
  
  [ServeGen arXiv](https://arxiv.org/html/2505.09999v2)

**Google Borg**
- Not researched in this pass. Borg traces record cluster jobs and tasks, not inference requests, so they are unlikely to give request arrivals.

### Inferences
- Of the per-request traces, only two give per-endpoint streams over many days: Azure Functions 2021 (424 functions) and BurstGPT (2 models × 2 log types). Azure LLM 2023 and Mooncake each give 1 hour of 2 services.
- MAF1 and Huawei Public cannot resolve gaps shorter than 60 s. Using them at 1-s resolution needs a within-minute arrival model, such as uniform or Poisson within each minute, or AlpaServe-style Gamma fits. That is a "fit", not a "replay".

### Gaps
- No primary source found for the exact number of functions in MAF1, or for its file size.
- Whether the Huawei 2025 release has per-request timestamps or only time series could not be confirmed from the landing page.
- The Alibaba v2026-maas trace's time resolution was not stated on the landing page.
- Licence of Mooncake trace data separate from code: none found. The Apache-2.0 repo licence presumably covers it.

## Measured burstiness and inter-arrival statistics at 1 s – 30 min

### Takeaway
High-volume aggregate LLM services (Azure conv 2023, both 2024 weeks, Mooncake) are smooth at native rate. Their inter-arrival CV is about 1–2. Their busiest 10 s is only about 1.2–1.7× the 10-min mean. They have **no gap ≥12 s in any 5- or 10-min window**. Gaps longer than cold starts appear only in low-rate, per-tenant or per-function streams: BurstGPT per model and log type, Azure 2023 code, and Azure Functions per function. Those streams are very bursty, with CV often above 2 and peak10s/mean of 5–12. Diurnal swings run from about 1.7× (conversation) to about 3× (code) peak over mean.

### Cited Findings

**Azure Functions 2019 (Shahrad et al.)**
- 45% of apps are invoked once per hour or less on average, and 81% once per minute or less. The 18.6% most popular apps (at least 1/min) account for 99.6% of invocations. Daily invocations vary "by over 8 orders of magnitude" — [Shahrad ATC'20](https://www.usenix.org/system/files/atc20-shahrad.pdf)
- Load shows clear diurnal and weekly patterns over "a constant baseline of roughly 50% of the invocations that does not show variation" (platform hourly volume) — [Shahrad ATC'20](https://www.usenix.org/system/files/atc20-shahrad.pdf)
- IAT CV:
  - Only about 50% of timer-only apps have CV 0; for apps with at least one timer the share is under 30%; across all apps about 20% have CV 0.
  - About 10% of apps with no timers have CV near 0.
  - "Only a small fraction of applications has a CV close to 1, meaning that simple Poisson arrivals are not the norm."
  - 40% of apps have IAT CV above 1.
  
  [Shahrad ATC'20](https://www.usenix.org/system/files/atc20-shahrad.pdf)
- Idle times: for most apps the average execution time is at least two orders of magnitude smaller than the average IAT, so idle time and IAT distributions are "extremely similar" — [Shahrad ATC'20](https://www.usenix.org/system/files/atc20-shahrad.pdf)

**Huawei 2023**
- About 50% of Private functions are invoked at least once per second. Fewer than 10% of Public functions are invoked at least once per minute. About 30% of Public functions are invoked only once per day, and about 70% at most once every 12 hours.
- Dominant periods are 1 day, 12 h and 8 h, plus "smaller minute-level intervals".
- At per-second granularity, some functions are burstier than per-minute sums suggest; the authors argue per-second forecasting is needed.

  [Huawei SoCC'23](https://arxiv.org/html/2312.10127v1)

**BurstGPT (paper)**
- Burstiness is modelled as Gamma(α, β) inter-arrivals, re-fitted every 20 minutes during weekday working hours, with CV = 1/√α. Conversation traffic is periodic (weekday and working-hour peaks); API traffic is "aperiodic and bursty". No numeric α, β or CV values are given in the text. Average rates are about 0.019 req/s (ChatGPT conversation), 0.21 req/s (ChatGPT API) and 1.64 req/s (MAF).
- The generator uses Gamma arrivals plus Zipf θ=1.1 token lengths, with demo defaults α=0.5 and β=2. It rescales rate by multiplying timestamps.

  [BurstGPT arXiv](https://arxiv.org/html/2401.17644)

**ServeGen (Alibaba Bailian)**
- Language workloads have short-term IAT CV above 1 (measured in 5-min windows). The best fit differs by workload: Gamma for M-large, Weibull for M-mid, Exponential for M-small. Reasoning workloads have CV ≤ about 1 and are roughly Poisson.
- Burstiness changes over time: M-large was bursty for 2 days, then stable.
- Rate is diurnal, with afternoon peaks and early-morning troughs.

  [ServeGen](https://arxiv.org/html/2505.09999v2)

**DynamoLLM (Azure 2024 week)**
- Coding: peak is 2.8× average and 34.6× valley. Conversation: peak is 1.7× average and 3.3× valley.

  [DynamoLLM](https://arxiv.org/html/2408.00741)
- Computed here on the same files: hourly max/mean is 3.01 (code) and 1.65 (conv); hourly p95/p5 is 16.8 (code) and 2.66 (conv). This agrees with the paper — [Azure 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)

**AlpaServe**
- It describes MAF1 as steady and dense, and MAF2 as "very bursty" and skewed across functions. It cites demand spikes of up to 50× the average — [AlpaServe arXiv](https://arxiv.org/html/2302.11665)

**Computed here, per-request traces at native rate**

Columns:
- **max gap ≥30 s**: fraction of 600-s windows whose max gap is at least 30 s.
- **≥2 gaps ≥30 s**: fraction of non-empty 600-s windows with at least two such gaps.
- **peak10s/mean**: median, then p90, over non-empty 600-s windows.

| Stream | req/s | IAT CV | CV of 1-s counts | max gap in trace | max gap ≥30 s | ≥2 gaps ≥30 s | peak10s/mean |
|---|---|---|---|---|---|---|---|
| Azure 2023 conv (1 h) | 5.53 | 1.09 | 0.50 | 4.3 s | 0% | 0% | 1.46 / 1.53 |
| Azure 2023 code (1 h) | 2.57 | 13.15 | 2.27 | 217 s | 100% (5/5) | 100% | 9.14 / 11.24 |
| Azure 2024 code (1 wk) | 27.8 | 1.96 | 0.89 | 8.5 s | 0% (of 1,007) | 0% | 1.39 / 1.67 |
| Azure 2024 conv (1 wk) | 45.1 | 1.69 | 0.34 | 0.7 s | 0% | 0% | 1.18 / 1.26 |
| Mooncake conversation (1 h) | 3.40 | 3.03* | 1.52 | 3.0 s* | 0% | 0% | 1.58 / 1.74 |
| Mooncake toolagent (1 h) | 6.67 | 4.36* | 1.49 | 3.0 s* | 0% | 0% | 1.69 / 1.92 |
| BurstGPT_1 all (61 d) | 0.27 | 13.3 | 3.76 | 15,240 s | 82.7% | 64.5% | 5.45 / 23.3 |
| BurstGPT_1 ChatGPT conv | 0.020 | 4.9 | 7.2 | 17,416 s | 100% | 83.8% | 8.57 / 30 |
| BurstGPT_1 GPT-4 conv | 0.010 | 4.5 | 10.2 | 23,746 s | 100% | 74.8% | 12 / 60 |
| BurstGPT_1 ChatGPT API | 0.22 | 98 | 4.3 | 279,391 s | 87.8% (70.6% empty) | 20.5% | 2.4 / 24 |
| BurstGPT_1 GPT-4 API | 0.033 | 34 | 11.7 | 150,297 s | 95.8% (74.5% empty) | 48.4% | 6.67 / 31.4 |

\*Mooncake timestamps are quantised to about 3 s, so its CV and gaps are artefacts of that quantisation.

Sources: [Azure 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), [Azure 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md), [Mooncake](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release), [BurstGPT](https://github.com/HPMLL/BurstGPT).

- The 300-s windows give similar results. Two values: for Azure 2023 code, 100% of windows have a max gap ≥30 s and 36% have a gap ≥120 s; for BurstGPT ChatGPT conv, 99.7% have a gap ≥30 s and 23.3% of windows are empty — computed here.

**Computed here, Azure Functions 2021 per function (424 functions, 14 days)**
- Mean-rate classes: **0** functions at ≥1 req/s; 16 at 1/min–1/s; 112 at 1/h–1/min; 296 below 1/h — [Azure Functions 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)
- Pooled over all functions: 87.9% of IATs are under 10 s, **11.5% fall in 10–600 s**, and 0.63% are ≥600 s. The pool is dominated by the busy functions.
- Per function, the fraction of IATs in 10–600 s has quantiles 0 / 0 / 0.129 / 0.605 / 0.999 at p10/p25/p50/p75/p90. 119 of 424 functions have at least half their IATs in 10–600 s.
- Per-function IAT CV has quantiles 0.28 / 1.08 / 2.41 / 6.19 / 24.2 at p10/p25/p50/p75/p90; 59% of functions have CV > 1. This is consistent with Shahrad's 40% of MAF1 apps above 1.
- For the 16 "busy" functions (at least 1/min), the fraction of 10-min windows with any traffic has median 0.21 (p90 0.42). So even the busiest functions are idle in most 10-min windows. Among their active windows, the median share with at least one gap ≥30 s is 0.71, and 0.48 have at least two.
- Windows that have at least 20 requests **and** a gap ≥30 s are a median 14% of all windows for busy functions. Only 11 of 424 functions have such windows ≥10% of the time.

### Inferences
- Arrival streams split in two. A big aggregated endpoint (tens of req/s) never idles at the 10–30 s cold-start scale; only diurnal ramps matter, with a 1.7–3× peak/mean over hours. A small tenant or function stream (well under 1 req/s) is dominated by idle gaps and on/off bursts. The middle ground (about 1–10 req/s) that also has gaps of tens of seconds shows up only in Azure 2023 code: 2.6 req/s, with 4 gaps ≥30 s per 10 min.
- Thinning reveals gaps, but compressing time destroys them. Rescaling a high-rate trace down to a target peak by **random thinning** (keeping each request with probability p) preserves burst timing and creates long gaps at low rates. Rescaling by **time-stretching or compression** (BurstGPT's "multiply timestamps" method) scales every gap by the same factor. Compressing BurstGPT conversation traffic 10× to reach about 0.2 req/s shortens a 300-s gap to 30 s. Which method is used largely decides whether real-trace tasks have gaps longer than a cold start.
- On BurstGPT, a 10× time-compression turns its multi-hour gaps into 25-min or longer gaps, so many 600-s windows would be empty or single-burst. That is a sampling-design issue, not a property of real traffic.

### Gaps
- No published idle-time CDF in seconds for LLM endpoints was found. The figures above are computed only on the five per-request datasets, not on MAF1, Huawei or ServeGen.
- Huawei per-second gap statistics were not computed. The data is per-second counts, which would allow it.
- No source reports a "fraction of functions with gaps in 10–600 s" directly. The 119/424 and 11.5% figures are this session's computations.

## How autoscaling and serving papers build evaluation traffic, and over what windows

### Takeaway
Three patterns dominate:
1. Fit a Gamma process per window to the Azure Functions traces and scale rate and CV. This is the AlpaServe, Clockwork and InferLine lineage, reused by ServerlessLLM.
2. Use pure Poisson or Gamma arrivals with real token lengths (Splitwise, Llumnix, DistServe-style).
3. Replay real timestamps, often rescaled (DynamoLLM, Clockwork, Cocktail, INFaaS, and 2025–26 autoscalers on Azure and BurstGPT).

Evaluation windows run from a few minutes (Splitwise sweeps of 2–20 min; ServeGen 10 min) to 1–6 h (AlpaServe, Clockwork, DynamoLLM) and up to 1 day or 1 week (DynamoLLM, simulated).

### Cited Findings
- **AlpaServe (OSDI'23).** It assigns Azure functions to models round-robin and slices the trace into windows. It fits a Gamma process (rate, CV) per window: 60-s windows for MAF1, following Clockwork, and 5.4K-s windows for MAF2. It then scales rate and CV and resamples. The robustness test uses two 1-hour MAF1 slices — [AlpaServe](https://arxiv.org/html/2302.11665)
- **ServerlessLLM (OSDI'24).** Traffic follows the Azure Functions trace, with "CV=8 drawn from a Gamma distribution, following AlpaServe", scaled to 0.2–1.4 req/s. Keep-alive is set equal to loading latency, following INFaaS, with a 300-s request timeout. The paper notes that with a 5-min keep-alive, more than 40% of Azure functions have a cold-start rate above 25% — [ServerlessLLM](https://arxiv.org/html/2401.14351)
- **Clockwork (OSDI'20).** It replays the MAF trace on 12 workers; some versions describe a 6-hour slice with about 4,000 model instances. This comes from a search summary and was not checked against the full text — [Clockwork](https://arpangujarati.github.io/pdfs/osdi2020_paper.pdf)
- **Llumnix (OSDI'24).** Arrivals are Poisson and Gamma with varied CV. Each trace has 10,000 requests, with lengths from ShareGPT and BurstGPT. Auto-scaling is tested with Poisson at varying rates and Gamma with varying CVs at 2 req/s — [Llumnix](https://arxiv.org/html/2406.03243)
- **Splitwise (ISCA'24).** It takes only size distributions from the production traces: "We tune the Poisson arrival rate to increase and decrease the load". Characterization traces are 20 min; design-space sweeps use a 2-min coding trace — [Splitwise](https://arxiv.org/html/2311.18677v2)
- **DynamoLLM (HPCA'25).**
  - It replays real traces at three scales: a 1-hour cluster run, a 24-hour replay of a workday Conversation trace on 11 H100 servers, and week-long Coding and Conversation runs in a simulator.
  - Poisson is used only in its load sensitivity study.
  - It reconfigures instance counts every 30-min epoch and sharding every 5 min.
  
  [DynamoLLM](https://arxiv.org/html/2408.00741)
- **ServeGen (NSDI'26).** It generates per-client workloads from fitted processes. Its provisioning case uses a 10-minute M-large slice of 30,000 requests: ServeGen provisioned 25 instances (4% over need) while "Naive" generation provisioned 12 (50% under) — [ServeGen](https://arxiv.org/html/2505.09999v2)
- **BurstGPT.** It rescales by multiplying timestamps to reach a target mean rate, for example ×10 to 0.326 req/s — [BurstGPT](https://arxiv.org/html/2401.17644)
- **Cocktail (NSDI'22).** It uses Wikipedia (diurnal) and Twitter (bursty) arrival traces; its predictor was pre-trained on 60% of the Twitter trace — [Cocktail](https://arxiv.org/html/2106.05345v1)
- **INFaaS (ATC'21).** It maps the Twitter trace onto a QPS range (10–1K, or 50–500 in another setup) — [INFaaS](https://www.usenix.org/system/files/atc21-romero.pdf)
- **2025–26 autoscalers.**
  - TokenScale (arXiv 2512.03416) evaluates on Azure Conversation, Azure Code and mixed traces, plus BurstGPT. It scales Azure Conversation by the ratio of memory capacity — [TokenScale](https://arxiv.org/html/2512.03416)
  - SplitScaling (IJCAI'26) "replays the requests strictly following the original timestamps to preserve the inter-arrival time distributions" on BurstGPT and Azure — [SplitScaling](https://ijcai.org/proceedings/2026/568)
  
  These two come from a search summary and were not read in full.

### Inferences
- No surveyed paper uses MMPP explicitly. The field's default "fit" is a Gamma renewal process per window, with window length 60 s to 1.5 h. Gamma arrivals are i.i.d. within a window, so a single window cannot produce structured on/off gaps. The on/off structure comes only from changing the rate between windows.
- 600-s evaluation windows are at the short end of the literature but not unusual: Splitwise uses 2–20 min and ServeGen 10 min. Papers about keep-alive or cold starts use days to weeks (Shahrad: a 1-week simulation; DynamoLLM: weeks).

### Gaps
- MArk (ATC'19), Clipper, InferLine, SpotServe, DistServe, BlitzScale and λScale were not checked against primary text in this pass. Their methods (believed to be Twitter trace, synthetic, Gamma CV, Poisson) are left unverified rather than reported.

## Can a benchmark derive tasks from real traces while keeping held-out traces secret and generation deterministic? Which licences permit redistribution?

### Takeaway
Yes, mechanically. Pin a trace file by sha256, then use a seeded RNG to choose (stream, window start, thinning seed). Rescale by thinning, which preserves gaps. Dev, oracle, validation and held-out seeds then pick disjoint windows. CC BY 4.0 (Azure, BurstGPT, Huawei) and Apache-2.0 (Mooncake) permit redistributing derived windows with attribution. Alibaba is research-only with no licence, so do not redistribute it. Held-out "secrecy" weakens because the source traces are public, though recovering a specific thinned, seeded window from them is impractical.

### Cited Findings
- Licences:
  - Azure data: "made available and licensed under a CC-BY Attribution License" — [Azure 2019 page](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md)
  - Azure 2024 page: "By downloading it or using them, you agree to the terms of this license." — [Azure 2024 page](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)
  - BurstGPT: CC-BY-4.0, and its LICENSE file is the CC "Attribution 4.0 International" text — [BurstGPT](https://github.com/HPMLL/BurstGPT)
  - Huawei: "Licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license." — [sir-lab](https://github.com/sir-lab/data-release)
  - Mooncake: Apache-2.0 — [Mooncake](https://github.com/kvcache-ai/Mooncake)
  - Alibaba: "You may use trace however you want as long as it is for reseach or study purpose." — [clusterdata](https://github.com/alibaba/clusterdata)
- Azure Functions 2021 timestamps "have been modified from those in the actual production trace", so even the public data is perturbed — [Azure 2021 page](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)
- ServeGen releases only fitted parameters, because of confidentiality, and argues that per-client composition matters: naive generation under-provisioned by 50% — [ServeGen](https://arxiv.org/html/2505.09999v2)
- AlpaServe-style generation (fit Gamma per window, then resample with a seed) is deterministic given the seed and keeps the fitted rate and CV per window — [AlpaServe](https://arxiv.org/html/2302.11665)

### Inferences
- CapacityBench's design (show parameters only, grade on unseen traces from `derive_seed`) maps onto three options:
  - **(a) Window sampling from real per-request streams.** Show the agent summary statistics only, such as mean and peak rate, burst and gap quantiles, and source family.
  - **(b) Per-stream fitted models.** Examples are a Gamma renewal per 60-s window (AlpaServe), a two-state MMPP (on/off) fitted to a stream's gap and burst durations, or ServeGen's per-client mix. The agent sees the fitted parameters, as now, and traces come from seeds.
  - **(c) Hybrid.** Take the rate envelope from a real trace and generate arrivals within it.
  
  Option (b) or (c) fits the "parameters only" rule best. Option (a) is the most realistic, but whatever the agent is shown must summarise the window distribution rather than describe the trace exactly.
- Determinism: commit the derived windows, not the 1 GB sources, with a `trace_sha256` per window. This matches the existing per-seed hash rule. Licences allow committing derived subsets for CC BY 4.0 and Apache-2.0 sources, with attribution in the README.
- Secrecy risk: an agent with web access could fetch BurstGPT or the Azure traces. It cannot know which stream, window, thinning p or seed was drawn. The risk is low, but worth one sentence of disclosure in the thesis.

### Gaps
- No benchmark was found that already derives graded, held-out autoscaling tasks from public traces with secret seeds, so there is no direct precedent to cite.

## Would a 600 s window drawn from real traces typically contain multiple bursts and gaps longer than cold starts (10–30 s)?

### Takeaway
It depends on the source stream's rate. Aggregated LLM services at native rate: **never**. In 1,007 windows of Azure 2024 code and conversation, and in all Azure 2023 conversation and Mooncake windows, no gap reached 12 s. Low-rate tenant or function streams: **usually**. BurstGPT conversation windows have a gap ≥30 s 100% of the time and at least two such gaps 75–84% of the time, with peak10s/mean of 8–12. A naively sampled real window (BurstGPT API, Azure Functions) is, however, often **empty**: 71–75% of BurstGPT API 10-min windows, and about 79% for the median busy Azure function. So the sampler must condition on activity.

### Cited Findings
- All per-window figures below are computed here and appear in the table in the burstiness section. Sources: [Azure 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), [Azure 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md), [BurstGPT](https://github.com/HPMLL/BurstGPT), [Azure Functions 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md).
  - Azure 2024 code and conv: the maximum gap in the whole week is 8.5 s (code) and 0.7 s (conv). 0% of 600-s windows have a gap ≥12 s.
  - Azure 2023 code at 2.57 req/s: every 600-s window has at least one gap ≥60 s; 60% have one ≥120 s; the median is 4 gaps ≥30 s per window; the median peak10s/mean is 9.1.
  - BurstGPT ChatGPT conversation (0.02 req/s): every 600-s window has a gap ≥30 s; 70.7% have one ≥120 s; the median is 5 gaps ≥30 s; 17% of windows are empty.
  - Azure Functions 2021, busy functions: among active 10-min windows, the median share with a gap ≥30 s is 71% and with two or more is 48%. Only a median 14% of all windows have at least 20 requests and a gap ≥30 s.
- Shahrad's keep-alive results imply that real idle times are mostly minutes to hours. With a fixed 10-min keep-alive, the 75th-percentile app has cold starts 50.3% of the time, falling to 25% at 1 hour. A fixed 10-min policy has about 2.5× more cold starts than the hybrid histogram at equal memory — [Shahrad ATC'20](https://www.usenix.org/system/files/atc20-shahrad.pdf)
- About 3.5% of MAF1 apps have 100% cold starts even with no unloading, because they have one invocation per week — [Shahrad ATC'20](https://www.usenix.org/system/files/atc20-shahrad.pdf)

### Inferences
- These inferences address why tasks get a short scaledown window and only 1–4 containers. Real traffic points to two task families that would move the oracle away from the short-window template:
  1. **Thinned, gap-rich windows** from low-rate streams. Examples: Azure 2023 code at about 2–3 req/s, BurstGPT conversation, busy Azure functions. Each has several gaps of 30–300 s per 10 min, so the cheapest config trades scaledown against the 12–27 s cold start.
  2. **Diurnal-ramp windows** from week-long traces, where the rate within one window changes by a factor of about 1.2–3. A 600-s window samples only a sliver of the 24-h cycle, so a ramp needs time compression (for example, 1 h → 600 s). Compression shortens gaps, so it should be applied only to the rate envelope.
- Real idle times are minutes to hours (Shahrad). A 600-s trace can only exercise scaledown windows shorter than about 300 s. Keep-alive values in the 5–20 min range that real policies use (OpenWhisk 10 min; Shahrad's sweep from 10 min to 2 h) are untestable inside 600 s. This argues that some tasks need longer traces, or a grid capped near half the trace length.
- Sampling whole real windows without filtering produces many empty or near-empty windows. Condition window selection on at least N requests and at least one gap ≥ the cold start, as the "rich window" metric above does. Record the filter as part of the generator.
- The 600-s choice itself is fine. At about 2–3 req/s the real gap-rich streams already show 2–5 gaps of at least 30 s per 600 s, against roughly 1–2 per 300 s at 300 s. Doubling to 600 s about doubles the number of keep-alive decisions per trace.

### Gaps
- It is untested whether real-trace windows actually change CapacityBench's oracle. That would need the CapacityBench simulator run on thinned Azure 2023 code, BurstGPT conversation and Azure Functions windows, which this pass did not do.
- No source gives the joint distribution of burst length and gap length for LLM endpoints at 1–600 s. An MMPP fit would need to be computed.

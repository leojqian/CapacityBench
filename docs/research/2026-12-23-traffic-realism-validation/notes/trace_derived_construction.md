# Building experiment workloads from real production traces: sampling, windowing, rate scaling, determinism (for CapacityBench)

Scope note: This file covers how serverless and LLM-serving papers and tools turn public per-request traces into experiment workloads, and which of those methods fit CapacityBench. A task in CapacityBench needs a *distribution* that yields 1 dev, 5 oracle, 5 validation and 5 held-out disjoint seeded traces, and the agent sees only a parameter description. Claims marked **[memory, not re-verified]** come from prior knowledge and were not checked against a source in this session. Items marked **[derived]** are short derivations, not citations. Research date: 2026-12-23.

---

## Q1. In-Vitro and other serverless load generators: how they sample Azure Functions, check representativeness, and scale traces

### Takeaway
Serverless tools split into two families. One samples a subset of real functions and replays their per-minute counts, choosing the subset that minimises a distributional distance to the full trace (In-Vitro sampler). The other downscales the trace to a target peak RPS and duration (FaaSRail). Both rebuild sub-minute timing with a synthetic process, usually Poisson within each minute. Neither defines a parametric family with disjoint seeded draws. FaaSRail warns in writing that compressing time shrinks idle gaps, so cold-start and keep-alive studies should replay real minute ranges rather than compress time. That matches CapacityBench's earlier finding on thinning versus time compression.

### Cited Findings
**In-Vitro (vHive sampler and loader)**
- In-Vitro has two tools. The *sampler* builds small workload summaries from production traces, and the *loader* rebuilds invocation traffic from a trace and drives it against vHive or OpenWhisk. The standard sampled traces come from the Azure Functions production traces and are stored under `data/traces/reference`. — [vhive-serverless/invitro repo](https://www.github.com/vhive-serverless/invitro)
- Paper: "Enabling In-Vitro Serverless Systems Research", DOI 10.1145/3605181.3626191. It reports that its workload summaries reach "up to 10X higher representativity" than random function sampling. Representativity is measured as the average of the Wasserstein distances of the distributions of interest. — [DOI](https://dx.doi.org/10.1145/3605181.3626191); [ETH Research Collection record](https://www.research-collection.ethz.ch/items/61a6cd6e-3c28-42a3-84fe-deffd8f74b81). (One search snippet called it an OPODIS 2023 paper. The DOI prefix 3605181 points to an ACM workshop proceedings, so treat the venue as unverified. Authors are Ustiugov et al. **[memory, not re-verified]**.)
- Exact sampler procedure, from `docs/sampler.md`: [loader sampler docs](https://github.com/vhive-serverless/loader/blob/08a3fc5e27ef/docs/sampler.md)
  1. **Preprocess.** Keep only functions and apps present in all trace files. Split app-level memory evenly across that app's function rows. Cut an excerpt by start time and duration. The reference excerpt is day 1, 09:00 to 11:30, i.e. **150 minutes**.
  2. **Metric.** Compute the Wasserstein distance (WD) against the original trace, per minute, on two marginals:
     - invocations per minute;
     - "resources" per minute, i.e. invocations × mean duration × memory, summed.
     The resource WD is divided by 10^6 to bring it into the same range as the invocation WD.
  3. **Search.** Run random-sampling trials at each sample size (`-tr`). Keep the sample with the smallest mean of the two WDs. Each smaller sample is drawn from the previous, larger one, which guarantees monotonic load across sizes.
  4. **Sizes.**
     - 3,000 to 24,000 functions in steps of 1,000, from the 150-minute trace, 16 trials each;
     - 200 to 3,000 in steps of 50, 16 trials;
     - 10 to 200 in steps of 10, 16 trials.
  The doc does not say how the random draws are seeded and does not describe any rate rescaling.

**FaaSRail (HPDC '24, Katsakioris, Alverti, Nikas, Siakavaras, Psomadakis, Koziris; NTUA)** — [paper PDF](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf); [DOI 10.1145/3625549.3658684](https://dl.acm.org/doi/10.1145/3625549.3658684); code at github.com/cslab-ntua/faasrail, per the paper's footnote.
- **Inputs.** A target maximum request rate and a target total experiment duration. Output: scaled-down load built from about 2,300 (function, input) workloads, made from 10 FunctionBench benchmarks and fitted to Azure's execution-time distribution. — [paper §3](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Four statistical properties it treats as critical** — [paper §2.1](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf):
  1. the per-function average execution-time distribution;
  2. popularity (share of the day's invocations per function);
  3. the invocation-weighted execution-time distribution;
  4. arrival rates over time.
- **Single-day sampling.** About 90% of Azure functions have a CV below 1 across days, both for daily mean execution time and for daily invocation count. The paper therefore concludes it is "statistically safe to randomly pick a single day" (it uses day 1). — [paper §3.1.2, Fig. 3](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Aggregation.** Functions are aggregated into "super-Functions" by their mean execution time, giving 12,757 new Functions. Apart from 3 outliers, popularity is misrepresented by at most about 1%. — [paper §3.1.2, Fig. 4](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Spec mode, rate scaling.** Per-minute counts are normalised so that the total across all functions in the busiest minute equals the target max rate and no other minute exceeds it. The paper admits that "misrepresentation of some functions' popularity is inevitable" when downscaling a skewed trace. — [paper §3.2.1.1](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Spec mode, time scaling.**
  - *Thumbnails* (the default) sums adjacent minutes. For a 2-hour experiment, the day's 1,440 minutes become 120 groups of 12 minutes, and each group maps to one wall-clock minute. The paper says this keeps diurnal shape but "ends up smoothening the time series… can hide any steep peaks manifested among minutes".
  - *Minute Range* replays a real contiguous range of minutes with no time downsampling. The paper calls this "favorable when prioritizing the study of extremely bursty invocation request rates at a minute granularity", but notes it loses daily trends.
  — [paper §3.2.1.2](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Sub-minute model.** By default, a minute's count is used as the intensity λ of a Poisson process, with exponential gaps inside the minute. Alternatively the count can be emitted exactly, spaced uniformly at random or equidistantly. — [paper §3.2.1.3](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Smirnov mode.** Inverse-transform sampling from the invocation-weighted empirical execution-time CDF, with linear interpolation, driven by a PRNG. Arrivals then come from an independent IAT distribution: exponential, uniform or constant. — [paper §3.2.2](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Explicit warning on idle times:** "Not every kind of experimentation benefits from scaling the input trace in time. E.g., scaling in time, scales down idle times across invocations (e.g. minutes may become seconds). For that reason, experiments that focus on sandbox caching policies, or predictive sandbox preallocation optimizations, might be better off using FaaSRail's Minute Range mode that does not scale load in time." — [paper §3.3](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Validation.** The Azure trace (about 908M invocations on day 1) was scaled to 2 hours at a peak of 20 RPS, giving about 118K invocations. The paper compares the CDF of invocation execution times, normalised invocations per minute over the 2 hours against plain Poisson, and the popularity curve. Plain Poisson fails to follow the trace's local minima and maxima; FaaSRail follows them. — [paper §4.2](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Prior practice criticised.** Random function sampling plus proportional count reduction plus a random time window "leads to inconsistent experimentation" and distorts the runtime distribution and overall load (Fig. 1). Plain Poisson emulation keeps burstiness but breaks popularity and load-over-time. — [paper §2.3.1](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)

**Trace up- and downscaling (Penn State / Microsoft line)**
- TraceUpscaler (EuroSys 2024; Sajal, Zhu, Urgaonkar, Sen):
  - Says most prior work upscales traces with ad-hoc methods that had never been systematically studied.
  - Shows that inaccurate upscaling "can lead to incorrect conclusions about a system's ability to handle high load".
  - Treats upscaling as trace reconstruction: it decouples arrival timestamps from request parameters, and preserves overload periods present in the original trace.
  - A journal extension, TraceScaler, combines it with TraceSplitter (EuroSys 2021) for downscaling.
  — [PSU Pure record](https://pure.psu.edu/en/publications/traceupscaler-upscaling-traces-to-evaluate-systems-at-high-load/); [GitHub](https://github.com/smsajal/TraceUpscaler); [TraceScaler record](https://par.nsf.gov/biblio/10680067-tracescaler-framework-scaling-load-real-world-traces-system-evaluation); [TraceSplitter EuroSys'21](https://microsoft.com/en-us/research/uploads/prod/2021/04/tracesplitter-eurosys21.pdf). (I could not retrieve TraceUpscaler's quantitative results: the PDF exceeded the fetch limit and the slides returned 404.)
- TraceSplitter downscales by splitting one trace into several sub-traces, one per "virtual server", rather than random sampling, so that per-request timing structure survives. **[memory, not re-verified]**

**Azure Functions 2021 trace specifics (relevant pitfalls)**
- Fields: `app`, `func`, `end_timestamp` and `duration`, both in seconds. Two weeks starting 2021-01-31. Data are CC-BY. Cite Zhang et al., "Faster and Cheaper Serverless Computing on Harvested Resources", SOSP 2021. **"Invocation timestamps have been modified from those in the actual production trace."** — [AzureFunctionsInvocationTrace2021.md](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)
- The counts of 424 functions and 119 apps come from the coordinator's brief and prior notes. The dataset doc fetched here gives no counts.

### Inferences
- The trace records *end* timestamps. Arrival time therefore has to be reconstructed as `end_timestamp − duration`, and those arrivals are not sorted. Because the timestamps were modified, any sub-second structure should be treated as approximate. Disclose both points.
- In-Vitro's selection rule (minimum WD to the population over 16 random trials) is a good template for picking *which* functions or windows go into the CapacityBench pool. It optimises representativeness of the pool, not of each task.
- FaaSRail's Minute Range mode is the closest precedent to "replay a real window". Its warning supports CapacityBench's choice to keep real gap lengths (thinning) over time compression, because `scaledown_window` and keep-alive decisions depend on absolute gap lengths.

### Gaps
- I did not obtain In-Vitro's full paper text. The exact list of "distributions of interest" behind the 10X figure, and its venue, are unverified beyond the sampler doc.
- vHive loader internals beyond the sampler (how per-minute counts become IATs: Poisson, uniform or equidistant, and how it is seeded) were not checked this session. Sizeless and faas-sim were not researched. Sizeless is a function memory-sizing model, not a trace generator **[memory, not re-verified]**.
- TraceUpscaler's numeric results are not retrieved.

---

## Q2. How LLM-serving work constructs workloads: replay versus fitted models, and window choice

### Takeaway
Most LLM-serving system papers do not replay real arrival times. They draw lengths from a real dataset and generate arrivals with Poisson, or Gamma with a CV knob, at a swept rate (vLLM, DistServe, Splitwise/SplitwiseSim, Vidur). Workload papers fit per-window Gamma or Weibull arrivals:
- BurstGPT re-fits Gamma every 20 minutes;
- AlpaServe fits a Gamma process per window of 60 s (MAF1) or 5.4K s (MAF2), then rescales rate and CV and resamples;
- ServeGen composes per-client models and shows that a single "naive" aggregate model under-provisions by 50% in a capacity-planning test.

Windows are picked by convention: 20-minute fitting windows, 5-minute CV windows, 3-hour or 10-minute evaluation periods. No paper found uses a formal stationarity test.

### Cited Findings
**vLLM benchmark**
- `--request-rate`: "we use Poisson process or gamma distribution to synthesize the request arrival times". `--burstiness` defaults to 1 (Poisson); values below 1 are burstier and values above 1 more uniform. `--seed` covers "dataset sampling and shuffling". `--ramp-up-strategy` moves linearly from a start RPS to an end RPS. `--self-timed` replays trace timestamps, with `--timed-trace-sec-multiplier` setting the timestamp unit. — [vLLM bench serve docs](https://docs.vllm.ai/en/latest/cli/bench/serve.html)
- How burstiness maps to Gamma shape is not in the docs. In the source, shape = burstiness and scale = 1/(rate·burstiness), so the mean gap is 1/rate and CV = 1/√burstiness. **[memory, not re-verified]**
- vLLM, DistServe and FastServe give the same rationale: datasets have no timestamps, so arrivals are generated with Poisson at several request rates. — [LLM workload survey blog (secondary)](https://jeffxing.com/blog/llm-inference-system-workload-survey/)

**Splitwise, Vidur, DynamoLLM**
- SplitwiseSim uses the Azure trace's length distributions and generates arrivals with a Poisson process at a tunable rate. The Azure 2023 public release is a subset with arrival times and token counts, collected November 2023. — [Splitwise ISCA'24 PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf) (via search summary)
- Vidur's dynamic-fidelity evaluation assumes Poisson arrivals and runs near the capacity point, "the maximum arrival rate the system can sustain without overloading". — [Vidur arXiv 2405.05465](https://arxiv.org/pdf/2405.05465) (via search summary)
- One third-party repository says Vidur's generator clips gaps at 3/qps, which makes the effective rate about 5% above nominal. Treat this as unverified. — [slackSched repo](https://github.com/Rbetesh22/slackSched)
- DynamoLLM (HPCA 2025) is the paper behind the AzureLLMInferenceDataset2024. — [AzurePublicDataset README](https://github.com/Azure/AzurePublicDataset). I found no source describing DynamoLLM's own replay or rate-scaling method.

**AlpaServe (OSDI '23), the closest precedent for "trace to parametric family"**
- AlpaServe maps functions to models round-robin. Following Clockwork and InferLine, it slices the original traces into time windows and fits each window with a Gamma process (rate, CV). "By scaling the rate and CV and resampling from the processes", it controls load and burstiness. Window sizes: 60 s for MAF1, following Clockwork; 5.4K s for MAF2. MAF1 traffic is steady and dense with gradually changing rates; MAF2 is very bursty and highly skewed across functions. — [AlpaServe arXiv 2302.11665](https://arxiv.org/html/2302.11665)

**BurstGPT (KDD '25)**
- Repository facts — [BurstGPT repo](https://github.com/HPMLL/BurstGPT):
  - Trace extended to 121 consecutive days (BurstGPT_1 and _2) and 110 days (BurstGPT_3). The often-cited "61 days" is the original release.
  - Integer-second timestamps; conversation and API logs; ChatGPT and GPT-4.
  - CC-BY-4.0, and "please ensure to reference our paper".
- Paper facts — [BurstGPT arXiv 2401.17644](https://arxiv.org/html/2401.17644):
  - Arrivals are modelled as Gamma, with CV = 1/√α, and α and β re-fitted "at intervals of 20 minutes" during weekday working hours.
  - Request lengths follow a Zipf law (θ = 1.1 in §5).
  - The generator (BurstGPT-Perf) steps through a predetermined sequence of (λ, α, β).
  - RPS scaling: "multiply the timestamp, making the average RPS in the scaled trace equal to the given RPS". This is time compression.
  - Suggested starting values: α = 0.5, β = 2, with β tuned to about 30–40% KV-cache utilisation.
  - Window guidance: "sample a period of the trace and scale it", or randomly sample a time range and split it into conversation and API subsets.

**ServeGen (arXiv 2505.09999; NSDI '26; Alibaba Bailian)** — [arXiv HTML v2](https://arxiv.org/html/2505.09999v2); [NSDI '26 page](https://www.usenix.org/conference/nsdi26/presentation/xiang-servegen)
- **Data.** Billions of requests over four months.
- **IAT fits.** Inter-arrival times were fitted in a 20-minute window with Exponential, Gamma and Weibull, checked by KS test. Gamma fit best for M-large and Weibull for M-mid; Exponential was "not necessarily inferior" for M-small. The paper concludes arrivals should be modelled "flexibly using different distributions".
- **Burstiness.** Rate and CV in 5-minute windows: CV above 1 for language workloads, near or below 1 for reasoning workloads. Burstiness is unstable across days; M-large was bursty for two days, then stable.
- **Client skew.** In M-small the top 29 of 2,412 clients produce 90% of requests. For deepseek-r1, the top 10 of 25,913 clients produce half.
- **Generator.** The user gives the number of clients and a target total rate. Clients are sampled from a pool of parameterised real clients "according to real rates and CV rankings"; per-client rates are scaled to the total rate and parameterised by time t.
- **"Naive" baseline.** Resamples the whole workload to match its overall rate and burstiness. It is less variable in stable periods and misses the correlation between rate and data.
- **Provisioning test.** A 10-minute period of M-large (30,000 requests), served by Qwen2.5-14B on 2×A100 with vLLM, under a grid of P99 TTFT and TBT SLOs. In the cell TTFT 2.25 s / TBT 0.5 s, ServeGen gives 25 instances (4% over the real need) and Naive gives 12 (50% under-provisioned). The headline "50%" is from that single cell.
- **Windows used.** 20 min for IAT fits; 5 min for CV; 1 h, 12 h, 3 h and 3 s for accuracy plots; 10 min for provisioning. No formal stationarity window.
- A secondary survey reports that the ServeGen public release fits Gamma in 61% and Weibull in 38% of entries, has a median CV of 1.61, and that the busiest 10% of 10-minute intervals carry 53.4% of requests. — [survey blog (secondary)](https://jeffxing.com/blog/llm-inference-system-workload-survey/)

**Other 2025–2026 items**
- Mooncake trace timestamps fall on an approximately 3 s grid (3000 ms occurs 651 times; median 10 requests per timestamp). Its reported CVs (3.03, 4.36) are therefore aggregation artefacts and cannot reproduce within-bucket queueing. — [survey blog (secondary)](https://jeffxing.com/blog/llm-inference-system-workload-survey/)
- FineServe (arXiv 2607.19349, April 2026) is a multi-model marketplace dataset with a generator that composes model-aware workloads into configurable mixtures. Per the secondary survey it shows no clear daily cycle, attributed to users across time zones. — [arXiv abs](https://arxiv.org/abs/2607.19349); [survey blog](https://jeffxing.com/blog/llm-inference-system-workload-survey/)

### Inferences
- The field's "fit Gamma per window, then rescale rate and CV" recipe (AlpaServe, BurstGPT, vLLM's burstiness knob) is the standard way to get many statistically similar traces from one source. It is directly seedable. Its known weakness is that a renewal process inside each window loses within-window correlation and long idle gaps beyond the window.
- ServeGen's result says that aggregate-only models are dangerous for capacity decisions. CapacityBench grades single-endpoint capacity decisions, so ServeGen's provisioning-outcome check (compare the decision made on generated traffic with the decision made on real traffic) is the right validation template.
- BurstGPT's built-in "RPS scaling by multiplying timestamps" is time compression. For CapacityBench that would distort scale-down and idle-spend behaviour; see Q1, FaaSRail's warning.

### Gaps
- DistServe, Llumnix and DynamoLLM evaluation workload details were not read first-hand.
- I found no LLM-serving paper that uses Hawkes or MMPP for workload *generation* from traces.

---

## Q3. Turning a trace into a parametric family of statistically similar traces: methods, precedents, pitfalls

### Takeaway
The candidates are:
1. per-window renewal fits (Gamma/Weibull) with resampling: AlpaServe, BurstGPT, ServeGen;
2. inverse-CDF or empirical-distribution resampling: FaaSRail Smirnov mode;
3. block or stationary bootstrap of per-second counts or of inter-arrival sequences (statistics literature; no systems-benchmark precedent found);
4. window bootstrap: randomly drawing real windows from a pool (In-Vitro, BurstGPT guidance, FaaSRail Minute Range);
5. self-exciting or modulated processes (Hawkes, MMPP/MAP): established in queueing, but I found no serverless or LLM trace-generator precedent.

Thinning and superposition both push traffic toward Poisson. That is the main pitfall when scaling rate.

### Cited Findings
- **Stationary bootstrap.** Politis & Romano, "The Stationary Bootstrap", *JASA* 89(428):1303–1313, 1994. It resamples blocks of random, geometrically distributed length with mean 1/p, so the resampled series stays stationary, unlike fixed-block resampling. Suggested p ≈ Ĉ·T^(−1/3). — [UCY repository record](https://gnosis.library.ucy.ac.cy/handle/7/57533); [UZH lecture notes](https://uzh.ch/cmsssl/econ/dam/jcr:ffffffff-935a-b0d6-0000-00007cdb20cb/joeOld.pdf)
- Related work **[memory, not re-verified]**:
  - the moving-block bootstrap (Künsch 1989, *Ann. Stat.*);
  - Lahiri, *Resampling Methods for Dependent Data* (Springer 2003);
  - automatic block-length selection (Politis & White 2004; Patton, Politis & White 2009 correction).
- **Per-window Gamma refit plus rescale.** AlpaServe (60 s and 5.4K s windows) and BurstGPT (20-minute refits) are covered in Q2. — [AlpaServe](https://arxiv.org/html/2302.11665); [BurstGPT](https://arxiv.org/html/2401.17644)
- **Inverse-CDF resampling** of an empirical distribution with a PRNG: FaaSRail Smirnov mode. — [FaaSRail §3.2.2](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Hawkes.** No cloud trace generator found. One related synthetic-queue paper uses Hawkes and nonlinear-Hawkes arrivals, describing a Hawkes process as one where "user arrivals increase the probability of other users to arrive". — [search result (Recurrent Adversarial Service Times)](https://arxiv.org/pdf/1906.09808). There is also theoretical analysis of queues with Hawkes arrivals. — [arXiv 2311.02577](https://arxiv.org/pdf/2311.02577)
- **Learned generators.** The Huawei Cloud RNN-based VM workload trace generator models arrivals and scheduling and was validated against two providers' production VM workloads. — [tracegen paper](https://tidel.mie.utoronto.ca/pubs/tracegen_camera_20210926.pdf). There is also a clustered-renewal request-stream generator. — [UIUC paper](https://assured-cloud-computing.illinois.edu/files/2014/03/Generating-Request-Streams-on-Big-Data-using-Clustered-Renewal-Processes.pdf)
- **MAP/MMPP fitting toolkits** exist, e.g. the KPC-Toolbox by Casale et al., which fits Markovian arrival processes to traces by matching moments and autocorrelations. **[memory, not re-verified]**
- **Pitfall: CV = 1 does not mean Poisson.** A non-homogeneous Poisson process also yields a CV above 1. — [survey blog (secondary)](https://jeffxing.com/blog/llm-inference-system-workload-survey/)
- **Pitfall: time compression shrinks idle gaps.** — [FaaSRail §3.3](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Pitfall: aggregation smooths peaks.** FaaSRail thumbnails "smoothen the time series… hide any steep peaks". — [FaaSRail §3.2.1.2](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- **Pitfall: burstiness itself is non-stationary across days.** — [ServeGen §3.1](https://arxiv.org/html/2505.09999v2)

### Inferences
- **[derived] Thinning erodes short-scale burstiness.** Independently keep each arrival of a renewal process with probability p, where the inter-arrival times have mean μ and squared CV c². Each new gap is a Geometric(p) sum of old gaps, so c²_new = p·c² + (1 − p). Thinning a CV = 3 stream to 10% of its rate gives c² = 0.1·9 + 0.9 = 1.8, so CV ≈ 1.34.
  - For modulated (non-renewal) traffic, thinning scales the intensity λ(t) to p·λ(t). The *shape* of on/off periods and long gaps is preserved, but Poisson noise is added at short scales.
  - So thinning preserves long gaps, which matter for `scaledown_window`, `min_containers` and idle spend, better than compression does. It does *not* preserve within-burst batching opportunity, which matters for `max_batch_size` and `wait_ms`.
  - Report CV before and after thinning per task.
- **Superposition also pushes toward Poisson.** Stacking many functions, days or windows to raise rate drives the aggregate toward Poisson (Palm–Khintchine) **[memory, not re-verified]**. ServeGen's per-client composition keeps heterogeneity because a few heavy clients dominate.
- **Candidate families for CapacityBench, ranked by fit:**
  1. **Window bootstrap with a pinned source and thinning.** The task's distribution is a declared pool of real windows (function × start-time) plus a target-rate rule. Each seed draws one window via `rng.choice` and applies seeded thinning. Pros: real gaps and real modulation; easy to describe; deterministic given the source file's sha256. Cons: a finite pool (16 traces need at least 16 disjoint windows), and windows differ, so the oracle's 4-of-5 acceptance may fail more often. That variance is real, but it must be reported.
  2. **Stationary bootstrap of per-second (or per-100 ms) counts from one long source segment**, with arrivals placed uniformly within each bin. Pros: unlimited seeded draws; keeps autocorrelation up to roughly the mean block length 1/p. Cons: breaks structure longer than the blocks (set 1/p at least as large as the longest gap that matters, e.g. above the `scaledown_window` grid maximum); within-bin timing is synthetic. The resampled series is stationary, so diurnal trend is lost (fine for 10-minute tasks).
  3. **Per-window Gamma/Weibull renewal with (rate, CV) drawn from the empirical joint distribution of fitted window parameters** (AlpaServe/BurstGPT style). Pros: unlimited draws; the agent's parameter description maps one-to-one to generator parameters; the strongest published precedent. Cons: renewal within windows misses long correlated idle gaps unless windows are short and chained; this is effectively what the current synthetic generator already does, so "realism" gains are limited to the parameter values.
  4. **MMPP/Hawkes fitted per function.** Pros: captures on/off and self-excitation compactly. Cons: no direct precedent in this domain; fitting is fragile on sparse functions; harder to describe to the agent.
- **Recommended hybrid.** Use (1) or (2) to *generate* traces. Validate against raw windows with a decision-relevant metric (Q4). Derive the agent-facing description from the summary statistics of the *distribution* (mean rate, CV of 1 s counts, gap quantiles, fraction idle), not from any single trace.

### Gaps
- I found no published serverless or LLM-serving benchmark that uses block or stationary bootstrap of arrival counts. It is a statistics-literature method applied by analogy, and that novelty would need to be disclosed.
- No Hawkes or MMPP workload-generator precedent was found for serverless or LLM traces in this session. A targeted search ("self-exciting point process cloud trace") was not run.

---

## Q4. How papers choose windows and functions (stratification, empty-window exclusion) and how they report it

### Takeaway
Selection is mostly by convention, and is reported as a fixed excerpt or a rule:
- In-Vitro: day 1, 09:00–11:30, then WD-minimising subsets;
- FaaSRail: day 1, with an argument from the across-day CV;
- AlpaServe: round-robin functions, 60 s or 5.4K s windows;
- ServeGen: "stable" versus "variable" periods, 3-hour targets, 10-minute provisioning slice;
- BurstGPT: random time range, weekday working hours.

Stratifying by rate class or burstiness is done implicitly (MAF1 steady versus MAF2 bursty; ServeGen samples clients "according to real rates and CV rankings"). No paper found states an empty-window exclusion rule. Representativeness is reported as distribution distances (WD), CDF overlays, or downstream decision accuracy.

### Cited Findings
- In-Vitro: a fixed 150-minute excerpt (day 1, 09:00–11:30); keep functions present in all files; choose subsets by minimum mean WD (invocations/min and resources/min) over 16 trials per size. — [sampler docs](https://github.com/vhive-serverless/loader/blob/08a3fc5e27ef/docs/sampler.md)
- FaaSRail: one day (day 1), justified because about 90% of functions have a cross-day CV below 1. Minute Range mode for bursty or idle-sensitive studies. Validation by CDF overlays and normalised per-minute rate plots. — [FaaSRail](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- AlpaServe: two named trace regimes. MAF1 (Azure 2019) is steady, dense and slowly changing; MAF2 (Azure 2021) is bursty and skewed. Each has its own window size. — [AlpaServe](https://arxiv.org/html/2302.11665)
- ServeGen:
  - accuracy shown on 3-hour target periods, split into "stable" periods (rate fluctuates around a value) and "variable" periods (rising or falling);
  - provisioning on one 10-minute, 30K-request slice;
  - clients sampled by real rate and CV rankings.
  — [ServeGen](https://arxiv.org/html/2505.09999v2)
- BurstGPT: Gamma refits every 20 minutes over weekday working hours; recommends sampling a period and scaling it. For provisioning, a 10-minute bin gave NMSE 0.21 against 0.50 for 1-minute bins. — [BurstGPT](https://arxiv.org/html/2401.17644)
- Vidur: evaluates near the capacity point, i.e. rate is chosen relative to system capacity rather than to the trace. — [Vidur](https://arxiv.org/pdf/2405.05465) (via search summary)
- Sparse-function reality in Azure 2019 (from FaaSRail's background): "90% of the functions are invoked once per minute or less"; 99% of day-1 invocations come from 8% of functions. — [FaaSRail §2](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)

### Inferences
- Earlier CapacityBench notes found that most raw 10-minute windows are empty or gap-free. Combined with Azure's skew (90% of functions at most 1 invocation per minute), uniform random window sampling would mostly produce degenerate tasks. CapacityBench needs an explicit, pre-registered eligibility filter, for example:
  - at least N arrivals in the measured window;
  - at least one gap above the smallest `scaledown_window` grid value, and at least one second above the p95 rate;
  - stratification cells by (rate class × burstiness class × gap class), mirroring the current 3 scenarios × 2 profiles × 4 tightness structure.
- Reporting template drawn from these papers:
  1. source dataset, version and file sha256;
  2. arrival reconstruction (for Azure 2021, end minus duration);
  3. eligibility filter and how many windows or functions pass it;
  4. stratification cells;
  5. selection rule and seed derivation;
  6. scaling transform (thinning p, any compression);
  7. distance metrics between generated and raw windows, for example WD on per-second counts and gap distributions, like In-Vitro;
  8. a decision-level check, like ServeGen: does the oracle config or cost on generated traces match the oracle on held-out raw windows?
- Keep raw source days disjoint across roles. For example, oracle and validation draws come from days 1–7 and held-out draws from days 8–14, or alternate days. Disjoint seeds alone do not give independence if windows overlap in time.

### Gaps
- No paper found states an explicit empty-window exclusion rule or reports the fraction of windows excluded. This appears to be an unreported practice.
- I found no published stratification by gap structure (idle-period distribution) for serverless benchmarks.

---

## Q5. Licensing, attribution and secrecy of held-out traces derived from public data

### Takeaway
Azure Public Dataset data (including Functions 2021 and the LLM 2023/2024 traces) and BurstGPT are CC BY 4.0, so derived traces can be redistributed if CapacityBench gives attribution, links the license and states that changes were made. Each dataset also asks for a specific paper citation. Held-out traces derived from public data are not secret in the strong sense, because anyone with the source and the procedure could regenerate the *distribution*. With secret seeds and a generative or bootstrap step, the *exact* held-out traces are not recoverable. Disclose this as "procedurally hidden, not data-secret".

### Cited Findings
- **Azure Public Dataset.** The repository lists "CC-BY-4.0, MIT licenses" (LICENSE and LICENSE-CODE; data presumably CC-BY, code MIT). Its stance is "We provide the traces as they are". Requested citations:
  - Functions 2021: Zhang et al., SOSP '21, "Faster and Cheaper Serverless Computing on Harvested Resources";
  - LLM 2023: Splitwise (ISCA 2024);
  - LLM 2024: DynamoLLM (HPCA 2025).
  — [AzurePublicDataset README](https://github.com/Azure/AzurePublicDataset); [Functions 2021 doc](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md) ("The data is CC-BY licensed")
- **BurstGPT.** CC-BY-4.0, and "If the trace is utilized in your research, please ensure to reference our paper" (KDD '25, DOI 10.1145/3711896.3737413). — [BurstGPT repo](https://github.com/HPMLL/BurstGPT)
- **ServeGen.** Code is Apache-2.0, per a mirror listing. — [gitee mirror](https://gitee.com/alibaba/ServeGen)
- **CC BY 4.0 §3(a) conditions:** credit the creator, give a copyright and license notice, link the license, and indicate whether the material was modified. No NoDerivatives restriction. Additional restrictions (DRM, extra terms) that block downstream reuse of the licensed material are not allowed. **[memory, not re-verified]** — [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode)
- I found no benchmark paper in this session that explicitly discusses keeping held-out traces secret when they derive from public traces.

### Inferences
- **Attribution block to ship with `data/` (template):**
  - dataset name and version (for example "Azure Functions Invocation Trace 2021, AzurePublicDataset");
  - creator (Microsoft Azure / the paper's authors);
  - the license and its link;
  - the requested paper citation;
  - the statement "Modified: arrival times reconstructed as end_timestamp − duration; windows selected, thinned and resampled by CapacityBench (procedure in docs/…)";
  - the source file sha256.
  Put this in a `DATA_LICENSES` or README section and in the paper's appendix.
- **Secrecy.** CC BY 4.0 does not oblige CapacityBench to publish its derived traces, only to attribute any it does distribute. Held-out traces can stay unreleased (or released only after the evaluation) and still be lawful. The real issue is validity, not licence:
  - *Raw-window replay:* if held-out traces are literal public windows, an agent with internet or memorised data could in principle identify them. With a parameter-only description that risk is low but non-zero. Disclose it, and prefer seeded bootstrap or thinning so that held-out traces are not byte-identical to any public window.
  - *What the public data does leak:* the *distribution* family, which the agent is meant to reason about anyway. This matches CapacityBench's design: the agent sees parameters, never traces.
  - *Disclosure:* state that held-out traces are derived from CC BY public data by a published procedure with unpublished seeds. Store their `trace_sha256` publicly so results stay verifiable without revealing the traces.
- Mixing Apache-2.0 code (ServeGen) or MIT code (Azure tooling) into the generator carries its own notice obligations. Keep code and data licences separate.

### Gaps
- I did not fetch the LICENSE files directly. That the data specifically is CC BY 4.0 and the code MIT is inferred from the README and the Functions 2021 doc.
- No precedent found for how trace-derived benchmarks disclose held-out secrecy. Contamination literature for LLM benchmarks (e.g. dynamic or regenerated test sets) is analogous but was not researched here.

---

## Assessment for CapacityBench (synthesis of Q1–Q5)

### Takeaway
The best fit is a **pinned-source, stratified window pool plus seeded thinning or stationary bootstrap**, validated at the decision level. A task is defined as (source dataset sha256, function or function-mix, eligible-window pool by stratum, target rate, transform). Each role draws from disjoint source days. Pure per-window Gamma refits are the most-cited precedent, but they reproduce roughly what CapacityBench's synthetic generator already does. Pure replay of single windows gives only as many draws as there are windows and tends to degenerate on sparse Azure functions.

### Cited Findings
- Time compression distorts idle gaps; replay real minute ranges for keep-alive-type studies. — [FaaSRail §3.3](https://www.cslab.ece.ntua.gr/~knikas/files/papers/2024-hpdc-faasrail.pdf)
- Aggregate-only generation under-provisioned by 50% in one SLO cell; per-client composition matched within 4%. — [ServeGen §6.3](https://arxiv.org/html/2505.09999v2)
- Choosing subsets to minimise WD to the population was up to 10X more representative than random sampling. — [In-Vitro DOI](https://dx.doi.org/10.1145/3605181.3626191); [sampler docs](https://github.com/vhive-serverless/loader/blob/08a3fc5e27ef/docs/sampler.md)
- Per-window Gamma fit and resample with rate and CV scaling is the established LLM and model-serving recipe. — [AlpaServe](https://arxiv.org/html/2302.11665); [BurstGPT](https://arxiv.org/html/2401.17644)

### Inferences
- **Concrete procedure sketch (deterministic):**
  1. Pin the source files by sha256. Reconstruct arrivals (Azure 2021: `end − duration`, then sort by `(t, seq)`).
  2. Slice into windows of length T = warm-up 60 s + measured duration, on a fixed grid.
  3. Compute per-window features: rate; CV of 1 s counts; maximum gap; fraction of seconds idle; peak-to-mean ratio.
  4. Apply a pre-registered eligibility filter (no empty or gap-free windows; minimum count). Assign strata by feature quantiles.
  5. Split source days into role blocks (dev, oracle, validation, held-out). This gives temporal disjointness on top of seed disjointness.
  6. For each task and role seed from `derive_seed`:
     - `rng = default_rng(seed)`;
     - pick a window from that role's stratum pool;
     - thin with keep-probability p = target_rate / window_rate (or stationary-bootstrap per-second counts with mean block length set above the largest `scaledown_window` grid value);
     - place arrivals deterministically.
  7. The agent-facing description is the stratum's feature *distribution* (median and interquartile range), never a single window.
  8. Validate:
     - WD between generated and raw-window feature distributions;
     - a decision-level check: oracle config and cost on generated traces against oracle on raw held-out windows, in the spirit of ServeGen;
     - CV before and after thinning, using the [derived] formula c²_new = p·c² + 1 − p.
- **Limits to state up front:**
  - Thinning cannot *raise* the rate. Windows below the target rate must be excluded or combined by superposition, which moves toward Poisson.
  - Thinning dilutes sub-second burstiness, which affects batching-parameter difficulty.
  - The Azure 2021 timestamps are modified by the provider.
  - Azure LLM 2023/2024 traces are sub-second and denser, so they suit high-rate tasks. Azure Functions 2021 suits sparse, idle-heavy tasks.
- **Mixed design** is defensible: keep synthetic tasks as the controlled core and add a trace-derived stratum, labelled separately in results. The literature splits between controlled synthetic (vLLM, Vidur, Splitwise) and trace-faithful (FaaSRail, ServeGen). Reporting both answers the "realism" critique without losing control of the tightness levels.

### Gaps
- It is untested here whether trace-derived windows yield oracles that pass the 4-of-5 validation check at a useful rate. That needs an empirical pilot on the actual pool.
- I did not find whether any benchmark has shipped trace-derived *held-out* sets with secret seeds, so CapacityBench would be setting its own disclosure standard.

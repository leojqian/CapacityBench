# Serverless keep-alive, scale-down windows and warm pools: when does the window change cost and tail latency?

Scope: the economics of keep-alive (idle timeout) windows and warm pools in the literature, and what they imply for CapacityBench's `scaledown_window_s` grid {10, 60, 180} s with 12–27 s cold starts, 300 s → 600 s traces and pooled p95. Internal facts about CapacityBench are cited to `docs/thesis.md` in this repo.

## Q1. Canonical results (Azure "Serverless in the Wild", keep-alive as caching, ski rental, IceBreaker, Aquatope, GPU/LLM serverless)

### Takeaway
The literature treats keep-alive as a rent-or-buy (ski-rental) or TTL-cache decision. Fixed windows are a worst-case 2-approximation. The optimal window is set by the shape of the idle-time distribution (its hazard rate), not by its mean. Under memoryless (Poisson) arrivals the optimum is bang-bang: keep alive forever, or never. A finite, non-trivial window is optimal only when idle times are bursty (decreasing hazard) or clustered near a known value. GPU/LLM work (2024–2026) mostly attacks the cost of the cold start itself (faster loading, sleeping in host memory), because keeping GPUs warm is expensive.

### Cited Findings
**Shahrad et al., "Serverless in the Wild", USENIX ATC 2020 (Azure Functions, two weeks of the full production workload)** — [arXiv PDF](https://arxiv.org/pdf/2003.03423)
- 45% of applications are invoked once per hour or less on average, and 81% once per minute or less. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- The 18.6% most popular applications (invoked at least once per minute on average) account for 99.6% of all invocations. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- Invocation frequencies span 8 orders of magnitude. — [Shahrad et al. 2020 (abstract)](https://arxiv.org/abs/2003.03423)
- 40% of applications have an inter-arrival-time CV above 1, i.e. burstier than Poisson. Timer-only applications tend to CV ≈ 0. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- Execution times are on the same order as cold-start times: 50% of functions run under 1 s on average, and 75% have a maximum execution time of 10 s. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- For 81% of applications (at most one invocation per minute), the idle-time (IT) and inter-arrival-time distributions are "extremely similar", because executions are about two orders of magnitude shorter than inter-arrival times. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- Fixed keep-alive results:
  - Under a 10-minute fixed keep-alive, the 75th-percentile application has cold starts on 50.3% of its invocations. A 1-hour keep-alive cuts this to 25%.
  - Even "no unloading" leaves about 3.5% of applications with 100% cold starts: they are invoked once in the whole week, so their single invocation is the unavoidable first cold start.
  - A fixed 2-hour keep-alive wastes almost 30% more memory-time than the 10-minute baseline.
  - — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- Hybrid histogram policy:
  - Each application gets a histogram of idle times with 1-minute bins and a 4-hour range.
  - The pre-warm window is set at the 5th percentile (head) of the IT distribution and the keep-alive at the 99th percentile (tail), with a 10% margin: pre-warm is shortened and keep-alive lengthened by 10%.
  - If the histogram is not representative (bin-count CV below 2), the policy falls back to a standard keep-alive equal to the histogram range.
  - Applications with many out-of-bound idle times use ARIMA prediction.
  - The 5th/99th cutoffs reduce wasted memory-time by 15% versus no cutoff, with no noticeable rise in cold starts.
  - — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- Headline trade-off:
  - At the same memory cost as the 4-hour hybrid, the 10-minute fixed policy has about 2.5× more cold starts at the 75th-percentile application.
  - A fixed 2-hour keep-alive matches the 4-hour hybrid's cold-start rate but uses about 50% more resources.
  - Wasted memory time is defined as the time an application image is loaded but not executing.
  - — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- Simulator convention: "the first invocation is always assumed to be a cold start." — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)

**Keep-alive as ski rental / TTL caching (Narayana & Kash)**
- "Keep-Alive Caching for the Hawkes process" (submitted to UAI 2023):
  - The model trades the cost of keeping an object cached (c_p per unit time) against a cold-start (miss) cost c_cs. — [Narayana & Kash, UAI 2023 submission](https://par.nsf.gov//servlets/purl/10519019)
  - Ski rental: setting the TTL to τ_ka = c_cs / c_p always costs within a factor of 2 of the optimal history-dependent policy. — [Narayana & Kash](https://par.nsf.gov//servlets/purl/10519019)
  - The optimal windows lie at 0, at ∞, or at solutions of an equation in the hazard rate.
    - If the hazard rate is weakly increasing, the optimum is a single window.
    - If it is single-peaked, pre-warm plus keep-alive is optimal.
    - For Hawkes processes, a single window starting immediately (no pre-warm) is optimal.
    - — [Narayana & Kash](https://par.nsf.gov//servlets/purl/10519019)
  - **Poisson arrivals (constant hazard λ):** if c_p / c_cs ≤ λ, keep alive at all times; if c_p / c_cs > λ, always take the cold start. The expected cost per inter-arrival is then min(c_cs, c_p/λ). There is no interior optimum. — [Narayana & Kash](https://par.nsf.gov//servlets/purl/10519019)
  - **Hawkes arrivals (self-exciting, bursty):** the optimal window depends on recent history, τ_opt = (1/β)[log α + log Σ_j e^{β(t_j − t_{m−1})} − log(c_p/c_cs − λ0)]. It is infinite when the background rate λ0 > c_p/c_cs. A history-independent "optimized TTL" fitted to the process parameters is near-optimal. — [Narayana & Kash](https://par.nsf.gov//servlets/purl/10519019)
  - They note that AWS Lambda and Azure Functions use fixed TTL keep-alive. — [Narayana & Kash](https://par.nsf.gov//servlets/purl/10519019)
- "Custom Keep-Alive Cache Policies" (arXiv 2603.03091, March 2026, cs.GT; no peer-reviewed venue stated):
  - Per inter-arrival x under window τ, cold start cs(τ,x) = 1[x > τ], and wasted memory wm(τ,x) = c_p·x if x ≤ τ, else c_p·τ.
  - Loss = Σ wm + θ·Σ cs, where θ is the customer-reported cold-start cost.
  - It is evaluated on 3,173 Azure applications with at most 180 arrivals each.
  - — [Narayana & Kash 2026](https://arxiv.org/html/2603.03091v1)
- INFOCOM 2022 serverless-edge work maps a joint caching/offloading problem to ski rental with an online competitive algorithm. It reports up to 94.5% lower system cost than existing platform caching. — [INFOCOM 2022](https://fangmingliu.github.io/files/INFOCOM22-serverless-edge.pdf)

**IceBreaker (ASPLOS 2022) and Aquatope (ASPLOS 2023)**
- IceBreaker warms functions on heterogeneous (cheap vs costly) nodes. It reports a 45% cut in overall keep-alive cost and 27% in execution time. — [IceBreaker, ASPLOS '22 (NSF PAR)](https://par.nsf.gov/servlets/purl/10355252)
- Aquatope covers multi-stage workflows with a pre-warmed container pool plus resource allocation. It reports 5× fewer QoS violations, and cost 34% lower on average (up to 52%) than other QoS-meeting methods. — [Aquatope, ASPLOS '23 (NSF PAR)](https://par.nsf.gov/servlets/purl/10417349)
- Caveat: these are the authors' own evaluations, on different workloads and baselines. They are not comparable to each other.

**FaaSCache (Fuerst & Sharma, ASPLOS 2021)**
- I could not retrieve the paper in this session; the arXiv ID I tried (2104.13869) is Faa$T, a different system. Its framing (keep-alive as Greedy-Dual caching) is widely cited, but I have no verified numbers. See Gaps.

**GPU/LLM serverless, 2024–2026**
- ServerlessLLM (OSDI 2024), motivation:
  - On the Azure trace with a 5-minute keep-alive, "over 40% of functions exhibit a cold-start rate exceeding 25%" and about 25% exceed 60%.
  - LLaMA-2-70B (130 GB) needs at least 26 s to download at 5 GB/s. Loading OPT-30B into 4 GPUs with PyTorch takes 34 s, and LLaMA-2-70B into 8 GPUs 84 s.
  - Its result is 10–200× lower latency, from faster checkpoint loading (3.6–8.2× faster than Safetensors/PyTorch), not from keep-alive tuning.
  - — [ServerlessLLM](https://arxiv.org/html/2401.14351v2); [USENIX OSDI '24](https://www.usenix.org/conference/osdi24/presentation/fu)
- λScale (arXiv 2502.09922, 2025; preprint) avoids keeping instances warm by multicasting models over RDMA and running inference while the model loads. It reports up to 5× better tail latency and 31.3% lower cost. — [λScale](https://arxiv.org/abs/2502.09922)
- SLINFER (arXiv 2507.00507) found that prefill instances spent 93% of their lifetime in cold start or idle. In its setting, extending the keep-alive threshold could worsen TTFT through contention. — [SLINFER](https://arxiv.org/pdf/2507.00507) (from search summary; not opened in full)
- ModelLess (arXiv 2611.32634, preprint):
  - Idle LLM services sleep with weights in host memory: about 1 s to release and 2.9–4.4 s to wake, versus a cold start of over 4 minutes.
  - Replaying a week of traces from 1,100 H20 GPUs, it estimates about 38% of GPU-time could be lent under a coarse latency target with one fixed idle threshold.
  - — [ModelLess](https://arxiv.org/html/2611.32634) (from search summary)
- Torpor (USENIX ATC 2025) argues that keeping idle models in GPU memory wastes capacity, and keeps them in host memory instead. — [ATC '25](https://www.usenix.org/system/files/atc25-yu.pdf) (from search summary)

### Inferences
- The theory says a window strictly between "minimum" and "very long" is optimal only for a specific idle-time shape: mass concentrated just past the short window, with a light tail beyond the long one. Memoryless or near-uniform gap structure pushes the optimum to an extreme. With an extreme grid like {10, 60, 180}, that means 10 (or a min_containers warm pool) unless the gaps are designed into the band.
- The GPU/LLM literature's main answer to expensive cold starts is to shrink c, not to lengthen keep-alive. That is evidence that, at GPU prices, long keep-alives often lose.

### Gaps
- FaaSCache: no verified numbers retrieved (paper not fetched).
- BlitzScale (OSDI 2025), DeepServe, HydraServe, WarmServe: named in search results but not opened, so no numbers.
- No randomized competitive ratio (e/(e−1)) was confirmed in the sources read. It is the textbook randomized ski-rental bound but is not cited here.

## Q2. The break-even condition, and how a tail-latency SLO changes it

### Takeaway
With dollars only, keep a container warm through an idle gap g iff g × (idle price rate) < cold-start cost (ski rental: break-even idle time = c_cs / c_p). In CapacityBench the cold start is billed GPU time, so its dollar cost is c × price. A window W' > W therefore beats W only for gaps in (W, W + c), and loses (W' − W) of billed time on every gap longer than W'. A latency SLO adds a non-linear penalty to each cold start, but under a *pooled* p95 that penalty is zero until the cumulative cold-affected requests exceed the ~5% allowance, after which it becomes a hard failure. I found no paper that analyzes keep-alive under a pooled-percentile versus a per-window SLO.

### Cited Findings
- The ski-rental TTL τ_ka = c_cs / c_p is within 2× of optimal in the worst case. — [Narayana & Kash](https://par.nsf.gov//servlets/purl/10519019)
- Poisson case: keep alive iff λ ≥ c_p / c_cs, i.e. iff the mean gap 1/λ ≤ c_cs / c_p (the break-even idle time). — [Narayana & Kash](https://par.nsf.gov//servlets/purl/10519019)
- Per-gap cost model: a gap x shorter than τ costs c_p·x of idle; otherwise it costs c_p·τ plus one cold start. — [Narayana & Kash 2026](https://arxiv.org/html/2603.03091v1)
- Modal bills idle resources during the scaledown window: "you will be billed for any resources used while the container is idle (e.g., GPU reservation or residual memory occupancy)." — [Modal cold-start guide](https://modal.com/docs/guide/cold-start) (via Context7 `/websites/modal`)
- CapacityBench billing and the idle-spend target:
  - Each container is billed continuously "from its start request until shutdown, including cold start."
  - Idle spend = (billed − executing − cold-start time) × price.
  - The grid is `scaledown_window_s ∈ {10, 60, 180}`.
  - — `docs/thesis.md` (lines 124–125, 153)
- Shahrad et al. say execution times are comparable to cold starts, so "eliminating a cold start is the same as making it infinitely fast". The latency value of avoiding a cold start is therefore large when execution is short. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)

### Inferences (derived here; not from a paper)
- **Dollar break-even per container idle gap g**, for cold start c and the CapacityBench billing rule:
  - With W = 10, a gap g > 10 costs 10 s idle + c s billed restart.
  - With W = 60:
    - a gap g ≤ 60 costs g, so 60 is cheaper iff **g < 10 + c (22–37 s for c = 12–27 s)**;
    - a gap g > 60 costs 50 s more than with W = 10.
  - 180 vs 60: 180 is cheaper iff 60 < g < 60 + c (72–87 s), and costs 120 s more on every gap > 180.
  - So on dollars alone, 60 s is optimal only if per-container gaps fall mostly in roughly (10, 10 + c) s and rarely exceed 60 s. That is a narrow band, and it is easy for a trace generator to miss.
- **The idle-spend budget pushes against long windows twice.** Keep-alive time counts as idle spend, but a cold restart's billed time does not (it is subtracted). A container that dies and restarts therefore *lowers* measured idle spend while raising cost. The only pressure toward longer windows is latency.
- **Latency side, pooled p95.**
  - A cold start under arrival rate λ delays about λ·c requests by up to c (plus the queue drain).
  - If the p95 limit L is above roughly c plus service, cold starts are latency-free. The problem then reduces to dollars, and the window-10 bias follows from the break-even above.
  - If L < c, each cold event uses about λ·c / N of the 5% allowance.
  - A config that lets every burst start cold passes iff Σ_bursts λ_b·c ≲ 0.05·N (minus the other tail). For bursts of rate λ_b and duration d_b separated by near-empty gaps, that is roughly **c / d_b ≲ 0.05, i.e. d_b ≳ 20c (240–540 s)**, unless off-burst traffic dilutes it.
  - If the generator sets L so that the forced cold first burst fits, then any later cold burst of the same shape costs the same share. Whether all-cold passes then depends on the number of bursts times the per-burst share, not on trace length.
- **Pooled vs per-window p95.** Under a pooled p95, cold-start damage is fungible across the trace, so it can be "spent" on every burst start. Under a per-window SLO (for example p95 over each 60 s window), each cold burst start is judged alone. A window that contains a cold burst start would fail whenever L < c and the burst's cold-affected share in that window exceeds 5%. That would make warm pools or keep-alive necessary far more often.

### Gaps
- No paper found that formally treats keep-alive under a percentile-over-all-requests SLO versus a windowed SLO. The analysis above is my derivation.
- No paper found that gives a closed form for keep-alive with multiple replicas, where idle gaps are per-replica and depend on routing (CapacityBench uses LIFO routing).

## Q3. Real gap distributions versus typical keep-alive windows, and cold-start shares

### Takeaway
Production FaaS gaps are dominated by long idle periods: most applications are invoked at most once a minute, and nearly half at most once an hour. As a result, a 10-minute fixed window still leaves the 75th-percentile application with about 50% cold starts, and a 5-minute window leaves over 40% of functions above 25% cold starts. Provider windows are minutes long (AWS about 5–60 min, observed and undocumented; Azure/OpenWhisk 10 min). Modal's default is 60 s (range 2 s – 60 min). Seconds-scale windows matter only for traffic that has seconds-scale gaps, which is what CapacityBench tasks have.

### Cited Findings
- Azure: 45% of applications are invoked once per hour or less, 81% once per minute or less, and 40% have IAT CV > 1. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- Cold-start rates under fixed windows:
  - 10-min fixed: 50.3% cold starts at the 75th-percentile application; 1 h: 25%. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
  - 5-min keep-alive on the Azure trace: over 40% of functions have a cold-start rate above 25%, and about 25% above 60%. — [ServerlessLLM](https://arxiv.org/html/2401.14351v2)
- Provider keep-alive windows:
  - OpenWhisk uses a 10-minute keep-alive period, and the authors' OpenWhisk implementation "implements a fixed 10-minute keep-alive policy". — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
  - AWS Lambda's idle timeout is undocumented and has changed over time:
    - [Wang et al., ATC 2018](https://www.cs.princeton.edu/~lw19/pub/atc18-final298.pdf) (about 27 minutes per a secondary summary; not verified in the paper);
    - 10 minutes after a July 2019 change ([Mikhail Shilkov 2019](https://mikhail.io/2019/08/aws-lambda-cold-starts-after-10-minutes/));
    - reduced from 10 to 5 minutes per a 2022 study ([arXiv 2203.10227](https://web3.arxiv.org/abs/2203.10227));
    - 45–60 minutes per a vendor blog ([Pluralsight](https://www.pluralsight.com/resources/blog/cloud/how-long-does-aws-lambda-keep-your-idle-functions-around-before-a-cold-start)).
- Other platforms:
  - Knative's `scale-to-zero-grace-period` defaults to 30 s and `scale-to-zero-pod-retention-period` to 0 s. — [Knative docs](https://knative.dev/docs/serving/autoscaling/scale-to-zero/)
  - fal.ai's `keep_alive` defaults to 60 s, and idle time is billed. — [fal.ai](https://fal.ai/learn/serverless/serverless-inference-autoscaling) (search summary)
  - Baseten changed its autoscaling-window default to 60 s (from 1200 s) and set its scale-down delay default to 900 s. — [Baseten changelog](https://www.baseten.co/changelog/updated-defaults-and-language-for-autoscaling-settings)

### Inferences
- CapacityBench's cold starts (12–27 s) and window grid (10–180 s) are in the regime of GPU inference platforms (Modal, fal, Knative), not FaaS. The Azure FaaS gap statistics, which are minutes to hours, do not transfer directly. The relevant gaps are intra-trace lulls of seconds to minutes, which the task generator controls entirely.

### Gaps
- I found no public trace of per-replica idle-gap distributions for GPU inference endpoints at seconds resolution. Azure LLM inference traces and BurstGPT exist, but I did not retrieve gap percentiles from them.

## Q4. Implications for a 600 s trace with 12–27 s cold starts: how many gaps of what length make a window above 10 s optimal? Do short horizons understate keep-alive?

### Takeaway
The literature and the break-even analysis both say the *gap-length distribution relative to (W_min + c)* decides the window, not the trace length. Lengthening traces from 300 s to 600 s with the same burst process scales both the number of cold events and the request count. That leaves the all-cold-passes condition, and the per-gap dollar comparison, roughly unchanged. Its main effect is to dilute the unavoidable first cold start, which Shahrad et al. and the Azure simulators also treat as forced. Raising rate caps so that tasks need several containers may help more, because it creates per-container idle gaps from load fluctuation inside bursts. Those gaps can land in the (10, 10 + c) s band where window 60 wins. Whether they do depends on routing and the rate process, and should be measured in the simulator rather than assumed. I found no paper showing that short-horizon evaluations understate the value of keep-alive.

### Cited Findings
- First-invocation-cold convention, and an unavoidable cold floor (about 3.5% of applications are 100% cold even with no unloading, from a single invocation per week). This is the long-horizon analogue of CapacityBench's forced cold first burst. — [Shahrad et al. 2020](https://arxiv.org/pdf/2003.03423)
- The Azure-trace evaluation in Narayana & Kash 2026 restricts to applications with ≤ 180 arrivals. The paper does not discuss horizon effects. — [Narayana & Kash 2026](https://arxiv.org/html/2603.03091v1)
- Modal's real scale-down is not a fixed window: "containers will not necessarily remain alive for the entire window, as the autoscaler will scale down more aggressively when the Function is substantially over-provisioned." — [Modal cold-start guide](https://modal.com/docs/guide/cold-start)
- CapacityBench's own calibration agrees:
  - Containers started by a burst stopped 12–48 s after their last batch, and containers left after traffic stayed up 97–133 s.
  - Modal kept buffer containers up through gaps (3 starts in total), whereas the simulator restarted them (9 cold starts).
  - — `docs/thesis.md` (A6 calibration, lines 298–299)
- CapacityBench oracles: of 24, 22 use `scaledown_window_s = 10` and 20 use `buffer_containers = 0`. — `docs/thesis.md` (line 417)

### Inferences (derived here)
- **Condition for 60 to beat 10 (dollars, one container):** Σ_{gaps in (10, 10+c)} (10 + c − g) > Σ_{gaps in (10+c, 60]} (g − 10 − c) + 50 × #{gaps > 60}.
  - Example with c = 20 s: gaps of about 15–25 s save 5–15 s each, and every gap over 60 s costs 50 s.
  - So one long inter-burst gap cancels about 4–10 short lulls.
  - A 600 s trace needs several (≥ 4–10) per-container lulls of 10–30 s for every lull > 60 s. A shape of "bursts separated by long gaps" does the opposite.
- **Condition for 60 to be required (latency, L < c):** the number of cold events under W = 10, times λ·c / N, must exceed the 5% allowance, while under W = 60 it must not. This needs gaps (per container) between 10 s and 60 s that would otherwise trigger cold restarts while traffic is high. Long trace-level gaps (> 60 s) hit both windows equally and do not separate them.
- **Trace length alone:** if burst density is fixed, doubling the trace doubles the bursts and the requests. The cold-affected share per burst, and so whether "all bursts cold" passes, is unchanged. The only change is that the forced first cold burst is half as large a share. If the generator's p95 tolerance was calibrated to absorb that forced burst, a longer trace with the same calibration rule gives *more* slack, not less. To make keep-alive matter, either:
  - (a) remove the forced cold start: start warm, or lengthen the warm-up so the first measured burst is warm when min ≥ 1, and calibrate L without it; or
  - (b) design gap distributions with mass at 10–35 s per container; or
  - (c) judge p95 per window. Any of these changes the optimum more directly than length does.
- **Multiple containers:** under LIFO routing, the marginal (highest-index) container sees the idle periods of the upper tail of load. Within a burst those are short and frequent, which is the regime where a 10 s window causes repeated scale-down/cold-start churn and W = 60 wins on both dollars and latency. This is the autoscaler-hysteresis argument behind scale-down stabilization windows. I did not verify Kubernetes HPA's default stabilization value in this session.
- **Modal realism check:** Modal's actual scale-down is demand-based and early when over-provisioned. A simulator that treats `scaledown_window` as an exact per-container idle timer may overstate how much a long window costs on real Modal (thesis calibration: buffer containers survived gaps on Modal).

### Gaps
- No paper found on evaluation horizon versus the measured value of keep-alive (short-trace bias).
- No closed-form or empirical result found for per-replica idle gaps under LIFO routing with Poisson or MMPP arrivals. This would need simulation in CapacityBench itself.

## Q5. Modal's documented semantics and defaults (`scaledown_window`, `min_containers`, `buffer_containers`)

### Takeaway
`scaledown_window` defaults to 60 s and may be 2–3600 s. Modal describes it as "seconds of recent demand considered when deciding whether to scale down", which is a demand-window rule, not a strict per-container idle timer. `min_containers` defaults to 0 (scale to zero). `buffer_containers` defaults to None (0) and applies only "while the Function is active" / "under active load".

### Cited Findings
- `scaledown_window`:
  - "Defaults to 60 seconds and can be set anywhere between two seconds and sixty minutes." — [Modal cold-start guide](https://modal.com/docs/guide/cold-start)
  - The SDK autoscaler: "Maximum duration (in seconds) idle containers wait before scaling down. Must be a positive integer between 2 and 3600, inclusive." — [Modal SDK `Function.autoscaler.update`](https://modal.com/docs/sdk/py/latest/Function)
  - The scaling guide: "Seconds of recent demand considered when deciding whether to scale down containers." A longer window "lets Modal hold capacity for longer after load drops". Containers "may not wait for the entire scaledown window before shutting down if the App is substantially overprovisioned." — [Modal scaling guide](https://modal.com/docs/guide/scale)
- `min_containers`:
  - "The minimum number of containers that should be kept warm, even when the Function is inactive", and "By default, Modal Functions will scale to zero when there are no inputs to process." — [Modal scaling guide](https://modal.com/docs/guide/scale)
  - In the SDK, `None` is equivalent to 0. — [Modal SDK](https://modal.com/docs/sdk/py/latest/Function)
- `buffer_containers`:
  - "The size of the buffer to maintain while the Function is active, so that additional inputs will not need to queue for a new container." — [Modal scaling guide](https://modal.com/docs/guide/scale)
  - The SDK parameter defaults to None and is described as "Number of additional idle containers to maintain under active load", and elsewhere as "Extra containers to keep warm beyond current demand." — [Modal SDK App](https://modal.com/docs/sdk/py/latest/App); [Modal SDK Function](https://modal.com/docs/sdk/py/latest/Function)
- `max_containers`: "The upper limit on containers for the specific Function", with a hard limit of 4,000 concurrent containers per Function. `None` disables the Function-level bound. — [Modal scaling guide](https://modal.com/docs/guide/scale); [Modal SDK](https://modal.com/docs/sdk/py/latest/Function)
- Cost: "Maintaining a larger warm pool or idle buffer will increase costs." — [Modal scaling guide](https://modal.com/docs/guide/scale)

### Inferences
- CapacityBench's grid minimum of 10 s is well above Modal's floor of 2 s, and its 60 s grid point equals Modal's default. An agent that leaves the default scores against an oracle that almost always picks 10. That is a reasonable "beat the default" test, but only if some tasks reward 60 or 180.
- Modal does not define "active" for `buffer_containers`. CapacityBench's rule ("at least one request outstanding") is stricter than what the calibration observed (`docs/thesis.md` line 299). This also biases against warm capacity across short gaps.

### Gaps
- Modal does not document the exact scale-down algorithm (how "recent demand" is aggregated, or what "substantially over-provisioned" means).
- Modal does not define when a Function counts as "active" for buffer purposes.

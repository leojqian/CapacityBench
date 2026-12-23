# Validating synthetic request-arrival models against real traces (for CapacityBench)

Scope: how systems research validates synthetic workload or arrival generators, which statistics and tests it uses and with what thresholds, how recent LLM and serverless papers do it, and a recommended battery for CapacityBench's per-task traces (steady/diurnal, bursty with idle gaps, ramps; peak up to ~1200 rps; gaps 5–200 s; 60 s warm-up; 300–600 s measured).

Marking convention: **[verified]** means I read the primary text this session (PDF text or HTML). **[snippet]** means a search-result summary of the source, not the full text. **[memory, not re-verified]** means it comes from my training knowledge and was not checked this session.

---

## Q1. What does the workload-modelling literature prescribe for validating a synthetic arrival model?

### Takeaway
The classic method has three parts:
1. Test the arrival process within fixed-rate intervals, as Paxson & Floyd do: an exponential-interarrival test plus an independence test, judged against an expected 95% pass rate.
2. Compare burstiness across time scales with variance-time or IDC curves, as Leland et al., Gusella and Paxson & Floyd do.
3. Treat the decisive test as whether the model reproduces the *performance conclusions* that the real trace gives.

No single scalar such as CV or Hurst is considered sufficient. The literature explicitly notes that the common burstiness scalars miss how variability changes across time scales.

### Cited findings

**Paxson & Floyd (1995), "Wide-area traffic: the failure of Poisson modeling"** [verified, from PDF text]
- **Piecewise-Poisson method.** The simplest non-stationary model postulates "that during fixed-length intervals (say, one hour) the arrival process might be well modeled by a homogeneous (fixed-rate) Poisson process" ([PDF](https://discmaster.textfiles.com/file/11907/2014.05.ftp.ee.lbl.gov.tar/ftp.ee.lbl.gov/papers/WAN-poisson.ps.Z/WAN-poisson.ps/WAN-poisson.pdf)).
- **What each interval is tested for.** Arrivals in each 1-hour or 10-minute interval are tested for consistency with exponentially distributed interarrivals, and separately for independent interarrivals.
- **Pass criterion.** "If the arrivals during the interval are truly Poisson, then we would expect 95% of the tested intervals to pass each test." Results are plotted as the percentage of intervals passing the exponential test (x-axis) against the percentage passing the independence test (y-axis), with dashed lines at a 95% pass rate.
  - Ten-minute intervals are expected to pass more often, because the rate "change[s] six times each hour."
- **Test details.** The tests are given in the paper's Appendix A. The Appendix did not extract from the PDF this session. That it is an Anderson–Darling A² test at the 5% level, with a lag-1 autocorrelation independence check, is **[memory, not re-verified]**.
- **Main findings.**
  - Only user-initiated session arrivals (TELNET, FTP control) are "well-modeled as Poisson with fixed hourly rates."
  - Within-connection packet arrivals are heavy-tailed. Exponential interarrivals "grievously underestimate the burstiness" ([PDF](https://discmaster.textfiles.com/file/11907/2014.05.ftp.ee.lbl.gov.tar/ftp.ee.lbl.gov/papers/WAN-poisson.ps.Z/WAN-poisson.ps/WAN-poisson.pdf)).
- **Multiplexing does not save Poisson.** With Tcplib interarrivals the aggregate count had mean 92 and variance 240; with exponential interarrivals it had mean 92 and variance 97. "Even a high degree of statistical multiplexing failed to smooth away the difference." Using exponential interarrivals "significantly underestimates the average queueing delay" (same PDF).
- **Variance-time method, as P&F describe it** (same PDF):
  1. Take a count process, for example counts per 0.1 s over 2 h (72,000 observations).
  2. Average blocks of M observations. M = 100 gives the 10-second time scale.
  3. Plot the variance of the aggregated process against M. This is "a valuable tool for assessing burstiness over different time-scales."
- **Validation by side-by-side synthesis.** P&F synthesize traces with the same per-connection start times and sizes but different interarrival models (Tcplib, EXP, VAR-EXP). They then compare burstiness at multiple time scales.
  - The EXP and VAR-EXP schemes "sacrifice burstiness at larger time scales."
  - The authors restrict attention to time scales ≥ 0.1 s (same PDF).

**Leland, Taqqu, Willinger & Wilson (1994), "On the self-similar nature of Ethernet traffic"** [verified, from PDF text]
- Three graphical estimators of the Hurst parameter H are applied to 360,000 observations of bytes per 10 ms ([PDF](https://web.stanford.edu/class/cs244/papers/selfsimilar.pdf)):
  - R/S pox plot: slope ≈ 0.79.
  - Variance-time plot: slope ≈ −0.40, so H ≈ 0.80 via H = 1 − β/2.
  - Periodogram, fitting the lowest 10% of frequencies: H ≈ 0.82.
  - Conclusion: H ≈ 0.80.
- **Reference lines.**
  - On the variance-time plot, a slope of −1 (H = 0.5) is the short-range-dependent or Poisson reference.
  - On the R/S plot, slopes of 0.5 and 1.0 bound the range.
- Self-similarity (H) typically rises with utilisation and is proposed as a burstiness measure ([snippet](https://web.stanford.edu/class/cs244/papers/selfsimilar.pdf)).

**Caveat on estimating H.** "A practical guide to measuring the Hurst parameter" warns that real-world estimates are hard to get right and that off-the-shelf estimators can mislead ([arXiv math/0610756](https://arxiv.org/pdf/math/0610756)) [snippet].

**Index of dispersion (Gusella)** [snippet]
- Gusella (1990–91) proposes the indices of dispersion for intervals (IDI) and for counts (IDC) for packet-arrival burstiness, arguing they carry more information than the CV ([Berkeley TR](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1991/6378.html); [abstract](https://ftp.eecs.berkeley.edu/projects/tenet/Papers/Gusella90.abstract)).
- **Validation by matching the curve.** An MMPP is fitted "so that the index of dispersion for counts of the MMPP model matches closely that of the data." Matching the IDC curve is itself the validation criterion.
- **Definition:** IDC(τ) = Var[N(τ)] / E[N(τ)], where N(τ) is the count in a window of length τ. For Poisson, IDC(τ) = 1 at every τ. A rising IDC(τ) indicates burstiness at larger scales ([Lazarou & Xia](https://www.ittc.ku.edu/publications/documents/Lazarou_IASTEDmas2003-Geroge-traffic-modeling.pdf)).
- **Scalars are insufficient.** "Commonly used measures of traffic burstiness, such as the peak-to-mean ratio, the coefficient of variation of interarrival times, the indices of dispersion for intervals and counts, and the Hurst parameter, do not capture the fluctuation of variability over different time scales." The authors propose an "index of variability" ([Lazarou & Xia](https://www.ittc.ku.edu/publications/documents/Lazarou_IASTEDmas2003-Geroge-traffic-modeling.pdf)).
- The IDV generalises H across scales and is related to the IDC ([Pothuri et al. 2002](https://www.ittc.ku.edu/publications/documents/Pothuri2002_IEEE-paper.pdf)).
- **Service-side analogue.** Casale et al. use the index of dispersion for burstiness in multi-tier systems ([Middleware'08](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/middleware08burstiness.pdf)) [snippet].

**Feitelson, *Workload Modeling for Computer Systems Performance Evaluation* (CUP 2015)**
- The book's table of contents has §4.5 "Tests for Goodness of Fit" with §4.5.1 "Using Q-Q Plots" and §4.5.2 "The Kolmogorov-Smirnov Test" (pp. 155–159) ([CUP front matter](https://assets.cambridge.org/97811070/78239/frontmatter/9781107078239_frontmatter.pdf)) [snippet].
- The online PDF (cs.huji.ac.il/~feit/wlmod/wlmod.pdf) returned HTTP 404 this session, so the body text was not read.
- Feitelson's general positions are **[memory, not re-verified]**:
  - Q-Q plots are preferred for judging fit, especially in the tails.
  - With large samples, formal tests reject every model, so the test statistic is better used as a distance for *comparing* candidate models.
  - A model is validated by whether it yields the same performance-evaluation results as the original trace.
  - Locality, burstiness and self-similarity (including the variance-time plot and R/S) have their own chapter.
- In a JSSPP paper, Feitelson notes that distributions have been proposed "based on direct observations of the CDF and goodness of fit metrics, in lieu of trying to match the moments" ([JSSPP'01](https://www.cse.huji.ac.il/~feit/parsched/jsspp01/p-01-11.pdf)) [snippet].

**Calzarossa et al. surveys.** Not retrieved this session; see Gaps.

### Inferences
- The defensible core is a **multi-timescale comparison of count statistics**: an IDC or variance-time curve plus per-bin CV and peak-to-mean, against real traces. It is not a single CV or Hurst number.
- Paxson & Floyd's "x% of fixed-rate intervals pass a Poisson test, against 95% expected" is a well-cited and directly reusable format. It tells you whether a piecewise-Poisson generator is adequate within each segment of a real trace.

### Gaps
- I did not read Feitelson's text on KS with large samples, or his validation chapter, because the PDF returned 404.
- The exact Appendix A test of Paxson & Floyd (A², significance level) did not extract.
- I did not retrieve the Calzarossa, Massari & Tessera "Workload characterization: a survey revisited" (ACM CSUR 2016).

---

## Q2. Which goodness-of-fit tests and thresholds are used, and how is the large-sample KS problem handled?

### Takeaway
Classical tests are KS, Anderson–Darling and chi-square at α = 0.05, with Q-Q plots as the visual check. With large n they reject almost any model. Practice shifts to three approaches:
- Use the KS statistic D or Wasserstein-1 as an **effect-size distance**.
- Compare that distance to the **real-vs-real variability** of the trace itself; FineServe uses KS and W1 between adjacent windows of real data.
- Apply tests to **subsamples or short fixed-rate windows**, as Paxson & Floyd do, or bootstrap.

Recent LLM generators mostly validate *visually* and publish no numeric threshold.

### Cited findings
- **Large-sample power.** "Goodness-of-Fit Tests for Large Datasets" proposes a method that works "without the drawback of too high discriminatory power." It notes that for Big Data "typically there is no appropriate known distribution model that would fit the data" ([arXiv 1810.09753](https://arxiv.org/pdf/1810.09753)) [snippet].
- **Bootstrap KS on real inter-arrival times.** A 2026 data-centre load model uses a bootstrap KS test at p = 0.05 to check exponential inter-arrival times on real traces ([arXiv 2602.07859](https://arxiv.org/pdf/2602.07859)) [snippet].
- **FineServe (2026): KS and W1 as drift measures.** FineServe uses the KS statistic and Wasserstein-1 between *adjacent 5-minute windows* of real traces to characterise drift. It reports W1 shifts spanning "orders of magnitude." It does **not** use these metrics to validate its generator ([arXiv 2607.19349 §3.1.1](https://arxiv.org/html/2607.19349v1)) [verified, HTML].
- **Prediction-interval coverage (Bergsma et al., SOSP'21).** Bergsma et al. sample 500 traces per test period and compute 90% prediction intervals ([PDF](https://tidel.mie.utoronto.ca/pubs/tracegen_camera_20210926.pdf)) [verified, PDF text]. They report the *coverage* of the true values:
  - Azure batch-arrival PIs capture 82.5% of true values.
  - "Modeling raw job arrivals with Poisson greatly underestimates the variance in the arrival process (only 18% of true values are captured in the 90% prediction interval)."
  - On Huawei Cloud, the Poisson model covers 52.9%.
  - Adding sampled day-of-history features raises coverage to 51.4% (Azure) and 68.2% (Huawei).
- **Recommendation from memory.** Q-Q plots for tails, and the KS D statistic as a ranking distance between candidate fits, are Feitelson's recommendation **[memory, not re-verified]**.

### Inferences
- For CapacityBench the most defensible numeric criterion has two forms:
  - **(a) Coverage.** Do statistics computed from real trace windows fall inside the generator's 90% predictive interval at close to the nominal rate? This is Bergsma's criterion: Poisson scored 18% against a nominal 90%.
  - **(b) Calibrated distance.** Is the synthetic-vs-real distance (KS D or W1 on log inter-arrival times or per-bin counts) no larger than the real-vs-real distance between windows of the same trace? FineServe's adjacent-window drift supplies this baseline.
  - Both avoid the problem that KS rejects everything at large n.
- With 300–600 s traces at up to 1200 rps, a trace has up to ~720k arrivals. Any p-value test on raw IATs will reject. Use effect sizes, or test only short fixed-rate windows.

### Gaps
- I found no published numeric threshold for "close enough" W1 or KS D for arrival processes in systems venues. Thresholds must be self-calibrated against real-vs-real variability. This is an inference, not a standard.

---

## Q3. How do recent LLM and serverless workload papers validate their generators, what do they match, and how close is close enough?

### Takeaway
None of the recent LLM generators publishes a numeric fidelity threshold.
- ServeGen validates by visual comparison of rate–data scatter plots and by a **downstream provisioning test**: a naive generator under-provisions by 50%, while ServeGen over-provisions by 4%.
- FineServe validates by visual per-second rate comparison.
- Bergsma et al. use PI coverage plus downstream scheduler metrics.

The common substantive findings: real arrivals have CV > 1 at fine scales; Gamma or Weibull fits better than Poisson; rates are non-stationary over 5–20 min windows; and naive generators make workloads "misleadingly easier to serve."

### Cited findings

**ServeGen (Alibaba, NSDI'26)** [verified, HTML] ([arXiv 2505.09999v2](https://arxiv.org/html/2505.09999v2))
- **Data.** Billions of requests over 4 months, from language, multimodal and reasoning models.
- **Arrival fits (§3.1).** Inter-arrival times are fitted in 20-minute windows. Arrivals are bursty (CV > 1), so "Poisson … often poorly model[s] the IATs."
  - Best fits: Gamma for M-large, Weibull for M-mid, Exponential for M-small. There is no universal winner.
  - Rate and CV are computed in 5-minute windows and show diurnal swings (afternoon peak, early-morning trough).
- **Reasoning workloads (§5.2).** CV is "close to or even less than 1," and Exponential fits well.
- **Generator (§6.1).** Clients are sampled *per client* and aggregated. Each client's rate is a function of time.
- **Validation (§6.2).** Average input length against request rate is computed in 3-second windows over 3-hour periods, with stable and variable periods analysed separately. The comparison is a scatter plot of Actual against ServeGen against Naive (Figure 19). **No KS, IDC, distance or threshold is reported.**
  - Naive workloads "can be less variable in terms of request rate, despite their overall burstiness."
- **Downstream validation (§6.3).** The setup is a 10-minute M-large window with 30k requests, on 2×A100 instances running Qwen2.5-14B.
  1. For a grid of P99 TTFT/TBT SLOs, raise the rate on one instance until the SLO is just met, and derive the instance count.
  2. Replay the real workload on that count.
  - At P99 TTFT 2.25 s and TBT 0.5 s, ServeGen provisions 25 instances (4% over the required count), while Naive provisions 12 (50% under).
- ServeGen cites Bergsma et al. that "naively-generated workloads are misleadingly easier to serve than real historical ones."

**FineServe (2026)** [verified, HTML] ([arXiv 2607.19349v1](https://arxiv.org/html/2607.19349v1))
- **Arrival model.**
  - Gamma(α_s, β_s) inter-arrival times per 300 s window: α captures regularity, β sparsity.
  - Negative Binomial counts in 1 ms slots, applied only where millisecond counts are over-dispersed. Only the Dense <10B group qualifies.
- **Millisecond variance-to-mean ratios:** Dense <10B 1.13; Dense 10–30B 0.11; Dense 30–100B 0.003; MoE >100B 0.01.
- **Burstiness statistics.** CV and MSSD of per-second counts in 5-min windows; MoE has the highest CV. The top 5% of seconds carry about 9.5% of hourly requests in the least burst-dominant group, and 15–18% for Dense <10B.
- **Validation (§5.2).** 1,000 requests are generated per group and per-second rates compared with replayed traces (Fig. 12). The paper claims only a visual match "in terms of arrival intensity, burst frequency, and temporal fluctuation patterns," with no numeric metric.
- **Critiques.**
  - BurstGPT's single-distribution fixed windows (e.g., 20 min) "capture coarse-grained arrival rates but overlook short-term burstiness at fine time scales."
  - Gamma-only modelling "fails to represent fine-grained clustering when multiple requests arrive within the same instant."
  - Proxy generators "impose simplified arrival assumptions (e.g., stationary Poisson-like processes)."

**BurstGPT** [snippet]
- 10.31M requests from regional Azure OpenAI GPT services over 213 days. Burstiness variation causes memory bottlenecks and failure spikes ([arXiv 2401.17644](https://arxiv.org/html/2401.17644v5)).
- A 2026 queueing-model preprint states that BurstGPT fits a Gamma inter-arrival distribution and shows higher burstiness than the Azure Functions trace at the same mean rate. It also notes Poisson fixes CV = 1 ([arXiv 2609.20957](https://arxiv.org/pdf/2609.20957)).

**Serverless in the Wild (Shahrad et al., ATC'20)** [verified, PDF text] ([arXiv 2003.03423](https://arxiv.org/pdf/2003.03423v3))
- **Rates and skew.**
  - Invocations per day vary by more than 8 orders of magnitude.
  - 45% of applications are invoked at most once per hour on average, and 81% at most once per minute.
  - The 18.6% most popular apps (≥ 1 per minute) account for 99.6% of invocations.
- **Platform-wide pattern.** There are clear diurnal and weekly patterns, plus a constant baseline of roughly 50% of invocations.
- **IAT CV per application (Fig. 6).**
  - Only about 50% of timer-only apps have CV 0, and about 20% of all apps.
  - About 10% of apps without timers are periodic (CV ≈ 0).
  - "Only a small fraction of applications has a CV close to 1, meaning that simple Poisson arrivals are not the norm."
  - 40% of applications have IAT CV > 1.
- **Idle time (IT).** IT is the end of one execution to the start of the next. For the 81% low-rate apps, the IT and IAT distributions are "extremely similar."
- **Hybrid keep-alive policy.** The histogram range is 4 hours. The policy falls back to fixed keep-alive when the CV of the histogram's bin counts is below a threshold. The paper picks CV = 2 as the default.
- **Implication for CapacityBench.** Long idle gaps are a property of *low-rate* apps in this trace. High-rate apps are the ones that dominate volume.

**Downstream-property validation (Bergsma et al., SOSP'21)** [verified, PDF text] ([PDF](https://tidel.mie.utoronto.ca/pubs/tracegen_camera_20210926.pdf))
- The authors generate 500 traces per test period and check that the scheduling-relevant properties match the actual test data. The two properties are reuse distance, which drives cache sizing, and packing fragmentation, which drives capacity.
- Naive traces show less reuse, so a scheduler tuned on them would get "an unnecessarily-large memory footprint."
- SimpleBatch matched on Azure "but very small variance" and overestimated reuse on Huawei.
- Only the LSTM traces matched across both clouds.

**Other autoscaling studies** [snippet]
- An autoscaling paper reports CV, P99/P50 and autocorrelation per Azure Functions workload from invocations per minute ([BACC, arXiv 2606.20575](https://arxiv.org/pdf/2606.20575)).
- A 2026 FaaS characterisation finds that short-term burstiness differs across platforms. Autoscalers "cannot rely on a universal assumption of burstiness" ([arXiv 2611.05081](https://arxiv.org/pdf/2611.05081)).

**From memory, not re-verified this session:**
- **AlpaServe (OSDI'23)** and **ServerlessLLM (OSDI'24)** drive experiments with a Gamma process, sweeping or rescaling CV (e.g., CV up to 4–8) and rate, and use the Azure Functions trace for per-model rate patterns. These papers *parameterise* burstiness. They do not validate a generator against a trace.
- **Splitwise (ISCA'24)** released Azure LLM inference traces (coding and conversation, about 1 h, Nov 2023).
- **DynamoLLM (HPCA'25)** used week-long Azure LLM traces, with diurnal and weekly patterns.
- **Mooncake (FAST'25)** released a Kimi trace with timestamps.
- These papers characterise traffic or replay traces, and do not publish generator acceptance thresholds.

### Inferences
- "Close enough" in this literature is defined in practice by **decision equivalence**: the same provisioning or scheduling decision and cost as the real trace. It is not defined by a distributional p-value.
  - ServeGen's metric is the provisioning error (−50% against +4%).
  - Bergsma's are PI coverage and downstream property matching.
  - This maps directly onto CapacityBench's oracle: the cheapest passing config should be the same, or cost about the same, on real-derived and synthetic traces.
- The time scale used for stationarity is 5–20 minutes: ServeGen 20 min for IAT fits and 5 min for rate/CV; FineServe 300 s. A 300–600 s CapacityBench horizon is therefore about one stationary window. A full "diurnal" cycle inside 10 minutes is a **time-compressed** pattern; it should be disclosed as such, or reframed as a ramp.

### Gaps
- I did not verify the exact Gamma CV ranges used by AlpaServe or ServerlessLLM, or the Splitwise, DynamoLLM and Mooncake trace statistics.
- I found no paper publishing sub-second IDC curves for embedding or reranker endpoints specifically. The LLM traces are generative-chat workloads, so they are proxies.

---

## Q4. Is matching per-timescale statistics (1 s, 10 s, 60 s bins) the standard way to show realism for autoscaling experiments, where gap length relative to cold start matters?

### Takeaway
Yes, in substance. Multi-timescale count statistics (variance-time, IDC(τ)) are the canonical burstiness validation, and autoscaling papers characterise traffic in per-second or per-minute bins. For cold-start and keep-alive policies, the community standard is the **idle-time distribution**, which Serverless in the Wild models directly. The time scales of interest should bracket the system's own time constants: cold start, `scaledown_window` and batching `wait_ms`.

### Cited findings
- Paxson & Floyd aggregate counts at 0.1 s up to M = 10³ multiples and show that exponential models "sacrifice burstiness at larger time scales" ([PDF](https://discmaster.textfiles.com/file/11907/2014.05.ftp.ee.lbl.gov.tar/ftp.ee.lbl.gov/papers/WAN-poisson.ps.Z/WAN-poisson.ps/WAN-poisson.pdf)) [verified].
- FineServe uses statistics at several scales: 1 ms counts (NB over-dispersion), per-second counts (CV, MSSD, top-5%-seconds share) and 300 s windows (Gamma fits, KS/W1 drift) ([arXiv 2607.19349](https://arxiv.org/html/2607.19349v1)) [verified].
- ServeGen uses 3 s windows for rate–data correlation, 5 min windows for rate/CV and 20 min windows for IAT fits ([arXiv 2505.09999v2](https://arxiv.org/html/2505.09999v2)) [verified].
- Serverless in the Wild models idle-time distributions over a 4-hour range. Execution times are of the "same order of magnitude as the cold start times," which makes idle-gap modelling central ([arXiv 2003.03423](https://arxiv.org/pdf/2003.03423v3)) [verified].
- The bin width for the idle-time histogram is 1 minute ([ATC'20 slides](https://www.usenix.net/system/files/atc20-paper593-slides-shahrad.pdf)) [snippet].
- BACC characterises Azure Functions workloads with per-minute CV, P99/P50 and autocorrelation ([arXiv 2606.20575](https://arxiv.org/pdf/2606.20575)) [snippet].

### Inferences
- For CapacityBench, the relevant scales follow from the simulator's own constants:
  - **≤ 0.1–1 s:** batching `wait_ms`, and batch fill at high rps.
  - **10–30 s:** cold start.
  - **`scaledown_window` grid values:** whether idle gaps trigger scale-down.
  - **60 s+:** rate drift and ramps.
- Bins of {0.1 s, 1 s, 10 s, 60 s} plus an explicit idle-gap-length distribution cover these, and are well-motivated by the literature.
- Gap lengths should be reported as a ratio to cold start and to the `scaledown_window` grid. What matters is whether gaps fall either side of these thresholds. Matching a real gap-length distribution only in aggregate is not enough.

### Gaps
- I found no paper that states "1/10/60 s bins" as a formal standard. That choice is a reasonable synthesis, not a quoted norm.

---

## Q5. What are the recognised failure modes of synthetic generators?

### Takeaway
The documented failure modes:
- Poisson or exponential interarrivals underestimate burstiness and queueing delay, even under heavy multiplexing.
- Stationary models miss rate drift.
- Coarse windowed fits miss sub-second clustering.
- Naive composition breaks the correlations between rate and request properties.
- The overall effect is that naive traces are **easier to serve**, so capacity is under-provisioned.

Long idle gaps in a high-rate stream are atypical in the serverless data. Gaps are concentrated in low-rate applications.

### Cited findings
- **Poisson underestimates variance and delay.** Variance 97 against 240 at equal mean 92. Exponential interarrivals "significantly underestimate the average queueing delay" ([Paxson & Floyd](https://discmaster.textfiles.com/file/11907/2014.05.ftp.ee.lbl.gov.tar/ftp.ee.lbl.gov/papers/WAN-poisson.ps.Z/WAN-poisson.ps/WAN-poisson.pdf)) [verified].
- **Poisson misses variance in job arrivals.** Only 18% of true values fall in the 90% PI on Azure ([Bergsma et al.](https://tidel.mie.utoronto.ca/pubs/tracegen_camera_20210926.pdf)) [verified].
- **Coarse fixed-window fits miss short-term burstiness.** BurstGPT-style fits "overlook short-term burstiness at fine time scales." Gamma-only fits miss same-instant clustering ([FineServe](https://arxiv.org/html/2607.19349v1)) [verified].
- **Naive generators.** They are less variable in rate, miss the rate–data correlation and are "misleadingly easier to serve," which causes 50% under-provisioning ([ServeGen](https://arxiv.org/html/2505.09999v2)) [verified].
- **Naive multi-turn upsampling** that scales IATs produces "a highly bursty workload," while the ITT-preserving method is "even more stable than the original" ([ServeGen §5.2](https://arxiv.org/html/2505.09999v2)) [verified]. Rescaling a trace's time axis changes its burstiness.
- **Over-burstiness is also a risk.** Reasoning workloads have CV ≤ 1 and are well fit by an exponential ([ServeGen §5.2](https://arxiv.org/html/2505.09999v2)). In FineServe, three of four model groups are *under-dispersed* at the millisecond level, with variance-to-mean 0.003–0.11 ([FineServe Table 2](https://arxiv.org/html/2607.19349v1)) [verified].
- **Rate and idle gaps.** 81% of apps average at most one invocation per minute, and these low-rate apps are where idle time matters. The 18.6% of apps at ≥ 1/min carry 99.6% of invocations ([Serverless in the Wild](https://arxiv.org/pdf/2003.03423v3)) [verified].
  - There is a platform-wide constant baseline of about 50% of invocations, plus diurnal and weekly cycles (same).
- **No universal burstiness.** Burstiness differs across platforms, so autoscalers "cannot rely on a universal assumption of burstiness" ([arXiv 2611.05081](https://arxiv.org/pdf/2611.05081)) [snippet].
- **Self-similarity and long-range dependence.** These are pervasive in measured traffic (H ≈ 0.8 for Ethernet), and short-range models miss them ([Leland et al.](https://web.stanford.edu/class/cs244/papers/selfsimilar.pdf)) [verified]. H estimation is fragile ([arXiv math/0610756](https://arxiv.org/pdf/math/0610756)) [snippet].

### Inferences
These are the specific risks for CapacityBench:
- **(i) Poisson within bursts.** At up to 1200 rps with a 300–600 s horizon, this may *understate* fine-scale burstiness for chat-like traffic (CV > 1). It may be accurate, or *overstate* it, for smoothed or aggregated embedding traffic (FineServe's under-dispersion). Either way, the claim must be checked against a reference trace, not assumed.
- **(ii) High peak rate combined with long full-silence gaps of 5–200 s.** This is atypical for a single interactive endpoint in Azure Functions, where high-rate apps carry the volume and long idles belong to low-rate apps. It is plausible for *batch- or job-driven* embedding traffic, such as indexing jobs that start and stop. The scenario needs an explicit real-world rationale, or a trace showing that the rate class and the gap class coexist.
- **(iii) Diurnal shape compressed into 10 minutes.** This exaggerates the ramp rate compared with real diurnal swings, which change over hours. Call it a "ramp" with a stated slope, or compare its slope with real per-minute rate changes.
- **(iv) No long-range dependence.** With 300–600 s traces, LRD barely matters and cannot be estimated reliably. Note it as a limitation; don't gate on it.

### Gaps
- No public trace was found for **embedding or reranker** endpoints specifically. All the LLM traces are generative. Realism for this workload class rests on proxies: Azure Functions; Azure LLM traces (BurstGPT, Splitwise); Alibaba (ServeGen/FineServe); Mooncake.
- No source quantified how common "high rate plus long idle" is, for example as P(gap ≥ 30 s | mean rate ≥ 100 rps). It would need computing from the Azure Functions 2019/2021 per-minute data, or from the BurstGPT or Azure LLM traces.

---

## Recommended validation battery for CapacityBench (synthesis)

### Takeaway
Validate in three layers: reference-trace envelopes, calibrated distribution distances, and decision equivalence through the simulator. Then add one plausibility check on rate–shape combinations. Use effect sizes and coverage, not raw-IAT p-values. Fix the thresholds and freeze them before looking at the results. This is my synthesis; citations mark which literature each part follows.

### Cited findings
These are the methods the battery reuses:
- **Fixed-rate-interval Poisson tests** with an expected 95% pass rate ([Paxson & Floyd](https://discmaster.textfiles.com/file/11907/2014.05.ftp.ee.lbl.gov.tar/ftp.ee.lbl.gov/papers/WAN-poisson.ps.Z/WAN-poisson.ps/WAN-poisson.pdf)).
- **Variance-time and IDC curves** ([Leland et al.](https://web.stanford.edu/class/cs244/papers/selfsimilar.pdf); [Gusella](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1991/6378.html)).
- **90% PI coverage from 500 generated traces** ([Bergsma et al.](https://tidel.mie.utoronto.ca/pubs/tracegen_camera_20210926.pdf)).
- **Downstream provisioning error** ([ServeGen §6.3](https://arxiv.org/html/2505.09999v2)).
- **Per-second CV, MSSD, top-5%-seconds share, ms-level variance-to-mean, and adjacent-window KS/W1** ([FineServe](https://arxiv.org/html/2607.19349v1)).
- **Per-app IAT CV and the idle-time distribution** ([Serverless in the Wild](https://arxiv.org/pdf/2003.03423v3)).

### Inferences: the proposed battery

**Reference data.** Use at least two public traces, with windows of 300–600 s cut and rescaled to each task's peak rate:
- Azure Functions 2019/2021, for gaps and idle times.
- One LLM-serving trace (BurstGPT, Azure LLM 2023/2024, or Mooncake), for sub-second structure.
- Optionally the ServeGen/FineServe releases.

Rescaling the rate by thinning or superposition is preferable to compressing the time axis. ServeGen shows that IAT scaling distorts burstiness.

**Layer A: statistic envelopes (realism of shape).** Compute these for each synthetic trace and each reference window:
1. IDC(τ) for τ ∈ {0.1, 1, 10, 60} s, as Var/Mean of counts in bins of width τ.
2. CV of per-second counts.
3. Peak-to-mean: p99 of the 1 s rate over the mean rate.
4. Top-5%-seconds share of requests.
5. IAT CV within active periods.
6. Fraction of time in gaps ≥ g, for g ∈ {5, 10, 30, 60, 120} s. Express these relative to cold start (10–30 s) and the `scaledown_window` grid.
7. Lag-1 autocorrelation of 1 s counts.

*Acceptance.* For each scenario class, the synthetic statistic must fall within the [p5, p95] envelope of reference windows of the same scenario class. Report each scenario's coverage, and disclose any statistic outside the envelope.

**Layer B: calibrated distances (no large-n p-values).** Compute KS D and W1 on log-IAT, and on 1 s counts, for synthetic vs reference.

*Acceptance.* D_syn-ref ≤ the p95 of D_ref-ref between windows of the same class. This is the FineServe drift baseline.

**Layer C: coverage, the Bergsma criterion.** Generate N ≥ 100–500 seeds from each task's parameters. Check that real-window statistics fall inside the generator's 90% predictive interval at roughly nominal coverage. Bergsma's Poisson baseline managed only 18% against a nominal 90%.

*Acceptance (proposed).* Coverage ≥ 70–80%, and Poisson-within-burst coverage reported as an ablation.

**Layer D: decision equivalence, the ServeGen/Bergsma downstream test.** This is the most important layer for an eval. For a sample of tasks, run the oracle and the baselines (naive, over-provision, heuristic, random) on rescaled real-trace windows and on synthetic traces. Report:
- the oracle-config agreement rate;
- the cost ratio, oracle_cost(syn) ÷ oracle_cost(real);
- whether the synthetic-oracle config passes on real windows;
- Kendall τ of the baseline rankings.

*Acceptance (proposed, not from the literature).* The synthetic-oracle config passes on real windows in ≥ 80% of sampled tasks, and the median cost ratio is within ±15%. ServeGen's benchmark for "good" was 4% provisioning error, against −50% for naive.

**Layer E: rate–shape plausibility.**
- Tabulate P(gap ≥ g | mean-rate bin) from Azure Functions or an LLM trace.
- Flag any task whose (peak rate, gap length) combination falls in a cell with near-zero empirical mass. Either give it a documented "batch/job traffic" rationale or drop it.
- Rename 10-minute "diurnal" traces as ramps with a stated slope.

**Ablations to report.**
- Poisson against Gamma(CV ∈ {1, 2, 4}) or NB within bursts. Show that oracle decisions are, or are not, sensitive to this, as AlpaServe-style CV sweeps do **[memory, not re-verified]**.
- If decisions are insensitive, Poisson-within-burst is defensible. If sensitive, burstiness must be calibrated to a reference.

**Do not gate on** the Hurst parameter or long-range dependence. A 300–600 s horizon is too short for reliable H estimation ([arXiv math/0610756](https://arxiv.org/pdf/math/0610756)). Report the IDC(τ) slope instead.

### Gaps
- The numeric acceptance thresholds in Layers C and D (70–80% coverage, ±15% cost, ≥ 80% pass) are **proposals**. I found no published standard. Pre-register them before running.
- I did not confirm the license, availability or exact schema of the Azure LLM 2023/2024 and Mooncake traces this session.

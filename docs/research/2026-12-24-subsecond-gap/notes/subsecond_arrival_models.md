# Sub-second arrival models for CapacityBench steady traffic (research notes, 2026-12-24)

Scope: which stochastic arrival processes reproduce the sub-second overdispersion of real inference traffic at 10–100 req/s over ~600 s windows, and what a seeded numpy generator should use.

Method:
- Literature and tool sources were read on the web on 2026-12-24.
- I re-measured the real target directly, because the published papers give almost no sub-second numbers. I used 80 random 600 s windows at 10–100 req/s from the Azure LLM 2024 code and conv traces, from the `az24_{code,conv}.csv` trace files (the Azure LLM 2024 trace, downloaded separately; microsecond timestamps).
- I then simulated 12 candidate generators at 20, 50 and 80 req/s, 4 seeds each, with the same statistics the realism study uses.
- The scripts are in [`scripts/`](scripts/) (`real.py`, `tick.py`, `sim.py`, `sim2.py`).

Important context:
- In the realism study, 289 of the 293 real 10–100 req/s windows are Azure LLM 2024 (`research_notes/CapacityBench traffic realism validation/empirical_comparison.md`). So "real at 10–100 req/s" effectively means one provider's trace.

## Q1. Candidate models: how CV, multi-scale IDC and autocorrelation depend on parameters

### Takeaway
Every standard family has a simple CV and IDC(∞) relationship:
- Gamma renewal: CV² = IDC(∞) = 1/k.
- Hawkes: IDC(∞) = 1/(1−n)².
- Compound Poisson with geometric clusters: CV² = IDC(∞) = (1+q)/(1−q).
- A slowly modulated Cox/MMPP adds ≈ λ̄·σ²·T at windows shorter than the modulation time, so that excess grows with the rate.

All of Cox, MMPP, Hawkes, Neyman–Scott and Gamma(k<1) renewal have pair correlation g(r) ≥ 1, so their IDC(T) can only rise with T. The real trace's IDC falls from 2.4 at 10 ms to 1.46 at 1 s, and none of these families can reproduce that dip (see Q2).

### Cited findings
- **vLLM Gamma renewal.** vLLM's benchmark draws gaps as `np.random.gamma(shape=burstiness, scale=1/(request_rate*burstiness))`. The default is burstiness = 1 (Poisson); burstiness < 1 is "more bursty"; burstiness = inf gives constant gaps. The generated schedule is then rescaled so that its total duration equals N/rate. — [vLLM vllm/benchmarks/serve.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/benchmarks/serve.py)
- **NVIDIA AIPerf.** It exposes `--arrival-pattern {constant, poisson, gamma}`, with `--arrival-smoothness` as the Gamma shape k. Its docs state CV = 1/√k, recommend 0.3–0.7 for stress testing and 2–5 for low-noise runs, and say to use the same value as vLLM's `--burstiness` to match it. — [AIPerf arrival patterns docs (v0.7.0)](https://docs.nvidia.com/aiperf/v0.7.0/tutorials/load-patterns-scheduling/arrival-patterns-simulating-realistic-traffic)
- **BurstGPT.** It models burstiness with a Gamma fit every 20 minutes and states CV = 1/√α (smaller α means burstier). Its generator seeds α = 0.5 and β = 2. — [BurstGPT, arXiv:2401.17644v5](https://arxiv.org/html/2401.17644v5)
- **Hawkes stationarity.** The branching ratio n must be in (0,1), and the mean rate is μ/(1−n). — [Hawkes process (Wikipedia)](https://en.wikipedia.org/wiki/Hawkes_process); [Laub, Taimre & Pollett, arXiv:1507.02822](https://arxiv.org/pdf/1507.02822). I found no web source stating IDC(∞) = 1/(1−n)² directly; my simulation reproduces it (below).
- **Simulated check of the closed forms** (my runs, `sim.py`, 600 s, median of 4 seeds):

| Model | Simulated | Expected |
|---|---|---|
| Gamma k = 0.36 | CV 1.67; IDC 2.4–2.9 at 0.1–60 s (flat) | 1/k = 2.78 |
| Hawkes n = 0.4, kernel mean 2 ms | IDC1 ≈ 2.9–3.1, of which ≈ 0.3 comes from the added OU modulation | 1/(1−n)² = 2.78 |
| Geometric clusters, q = 0.4, Poisson centres | CV 1.52 (CV² 2.31); IDC 2.2–2.4 | (1+q)/(1−q) = 2.33 for both |

### Inferences
- **Renewal.** IDC(T) → c² within a few mean gaps, which is under 1 s at 10–100 req/s. Lag-1 autocorrelation of 1-s counts is ≈ 0. So renewal alone cannot produce IDC rising from 4.5 at 10 s to 10 at 60 s, nor a count lag-1 of 0.3.
- **Cluster with renewal centres** (cluster size N, centre-count IDC_c): IDC(∞) = Var(N)/E[N] + E[N]·IDC_c. With zero spread and Poisson-like centre gaps, CV² ≈ E[N](1 + CV_c²) − 1. For geometric N this gives CV² ≈ IDC(∞): the gap variance and the 1-s count variance are locked together.
- **Slow modulation** (lognormal-OU or MMPP with relative variance σ² and correlation time τ): it adds ≈ λ̄σ²·2τ[1 − (τ/T)(1 − e^{−T/τ})] to IDC(T), and CV² = 2E[λ]E[1/λ] − 1 (the arrival-weighted mixture of exponentials).
  - This explains the earlier finding that integer-second modulation could not reach CV ≥ 1.11 without breaking IDC-60. A CV of 1.11 needs E[λ]E[1/λ] ≈ 1.12, i.e. σ ≈ 0.3–0.35. At λ̄ = 50 and T = 60 that gives an IDC excess of order λ̄σ²T ≈ 300.
  - Real windows have peak-60/mean 1.09 and min-60/mean 0.90, which means σ is about 5%. The CV must therefore come from sub-second structure.
- **Rate independence.** To keep IDC-10 and IDC-60 independent of the rate, as in the real trace (Spearman of IDC vs rate is only 0.24–0.31), scale the modulation as σ² ∝ 1/λ̄. Concretely, fix the product s := σ²λ̄. From the real IDC-10/IDC-60 ratio, τ ≈ 15–25 s and s ≈ 0.25–0.35.
- **Fast 2-state MMPP.** It is a Cox process, so IDC(T) = 1 + Var(Λ(T))/E[Λ(T)] ≥ 1 and is non-decreasing. Fast states can raise CV and IDC at 10 ms to 1 s, but cannot make IDC at 1 s lower than IDC at 10 ms. I did not simulate it, because it falls under the same g ≥ 1 argument as the Cox processes.

### Gaps
- I found no source that fits Hawkes branching ratios or Neyman–Scott cluster parameters to LLM or serverless inference traffic.
- The MMPP IDC closed form (Heffes & Lucantoni 1986) was not fetched. The expression above is the standard Cox-process result, and I checked it only through the OU simulation.

## Q2. What real traces show at sub-second scale

### Takeaway
The published characterizations report only "CV > 1" and Gamma or Weibull fits at 5–20 minute granularity. My direct measurement of Azure LLM 2024 at 10–100 req/s shows the following:
- **Sub-ms clusters.** 35% of gaps are under 1 ms. Cluster sizes are geometric with q ≈ 0.4 (mean ≈ 1.65).
- **A refractory deficit** of pairs 7–80 ms apart, and a weak quasi-periodicity near 100–150 ms.
- **Negatively correlated gaps** (lag-1 −0.12).
- **CV and the sub-ms share both rise steeply with rate,** while IDC barely does.

This signature fits upstream gated or tick-based release (a dispatcher or batcher in front of the logged timestamp) far better than any bursty-client model.

### Cited findings
- **ServeGen (Alibaba Bailian, 2025).** Short-term arrivals are "often bursty (CV >> 1), exhibiting complex patterns beyond any single stochastic process."
  - Interarrival distributions were fit on 20-minute windows; by KS ranking, Gamma fits best for M-large, Weibull for M-mid, and Exponential can fit M-small.
  - Rate and CV are tracked in 5-minute windows and shift over the day.
  - Reasoning workloads (deepseek-r1) have CV "close to or even less than 1" and fit Exponential.
  - No numeric CVs or shape values appear in the text.
  - A few top clients drive the aggregate: 29 of 2,412 clients make up 90% of requests.
  - — [ServeGen, arXiv:2505.09999v3](https://arxiv.org/html/2505.09999v3)
- **BurstGPT.** It reports α varying sharply during working hours, but publishes no numeric fits. Mean rates are low: 0.019 RPS for ChatGPT conversation and 0.21 RPS for the API. — [BurstGPT, arXiv:2401.17644v5](https://arxiv.org/html/2401.17644v5)
- **Azure Functions 2021.** `end_timestamp` and `duration` are both "in seconds" with decimals, and the start time must be reconstructed. "Invocation timestamps have been modified from those in the actual production trace." — [AzurePublicDataset AzureFunctionsInvocationTrace2021.md](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)
- **Other traces in the earlier realism study** (from `empirical_comparison.md`):
  - BurstGPT timestamps are whole seconds and were jittered U[0,1).
  - Mooncake is quantised to 3 s.
  - So neither can inform sub-second structure; only the Azure LLM 2023 and 2024 traces (fractional seconds) can.
- **Azure LLM 2023.** It is the Splitwise sample of two services, collected 2023-11-11. — [AzurePublicDataset](https://www.github.com/Azure/AzurePublicDataset)
- **My measurement of Azure LLM 2024** (80 windows, code + conv, 10–100 req/s, median rate 49.7; `real.py`):

| Statistic | Median [p5, p95] |
|---|---|
| CV | 1.66 [1.15, 2.03] |
| IDC 10 ms | 2.44 [1.51, 3.26] |
| IDC 100 ms | 2.01 [1.28, 2.66] |
| IDC 1 s | 1.46 [1.11, 1.99] |
| IDC 10 s | 4.26 [1.86, 8.22] |
| IDC 60 s | 9.97 [2.74, 24.5] |
| lag-1 of 1-s counts | 0.30 |
| lag-1 of gaps | −0.12 [−0.14, −0.07] |
| share of gaps < 1 ms | 0.35 [0.14, 0.46] |
| median gap / mean gap | 0.14 |
| p99 gap / mean gap | 6.7 |
| max gap / mean gap | 12.8 |

  These reproduce the realism study's medians (CV 1.68; IDC 1.5 / 4.5 / 10).
- **Rate dependence** (Spearman vs window rate): CV 0.97, share of gaps < 1 ms 0.96, IDC1 0.31, IDC10 0.26, IDC60 0.24.

| Rate band (req/s) | Windows | CV | Share of gaps < 1 ms | IDC 0.1 s | IDC 60 s |
|---|---|---|---|---|---|
| 10–25 | 9 | 1.15 | 0.14 | 1.30 | 10.6 |
| 25–50 | 31 | 1.49 | 0.28 | 1.75 | 8.0 |
| 50–100 | 40 | 1.83 | 0.40 | 2.26 | 11.3 |

- **Fine structure** (`tick.py`, 6 windows per stream at 30–100 req/s):
  - Sub-ms gaps have median 0.25–0.47 ms (p10 ≈ 0.1 ms).
  - Pair correlation, relative to Poisson = 1, is 7.5–10.4 at 0–1 ms and 2–4.7 at 1–5 ms.
  - It falls below 1 from about 6 ms to 80 ms, reaching 0.54–0.65 in code and as low as 0.31 near 60–70 ms in conv.
  - It shows weak peaks of 1.2–1.5 near 90–150 ms.
  - Cluster sizes (runs of gaps < 1 ms) for sizes 1 to 4 are 0.61, 0.25, 0.09 and 0.03, which is geometric with q ≈ 0.4.

### Inferences
- **Why no standard family fits.** For a stationary process, IDC(T) = 1 + 2λ∫₀ᵀ(1 − r/T)(g(r) − 1)dr. Because the real g(r) < 1 between about 6 and 80 ms, IDC falls from 2.4 (10 ms) to 1.46 (1 s), and only then rises with slow modulation. The equivalent gap-level view: IDC(1 s) ≈ CV²(1 + 2Σρ_k) gives Σρ_k ≈ −0.24.
  - This excludes, as the sole sub-second mechanism: Gamma or Weibull renewal with CV > 1, compound Poisson, Neyman–Scott, Hawkes, and fast MMPP. All have g ≥ 1.
- **Likely origin.** A fixed-tick release with Poisson input predicts the share of non-first-in-tick arrivals as 1 − (1 − e^{−λP})/(λP). Fitting the measured shares (0.14 at about 17 req/s, 0.40 at about 60 req/s) gives P ≈ 18–20 ms in both bands.
  - This consistency, plus the refractory deficit and the rate-rising CV, suggests the logged timestamp is taken after an upstream batched or polled dispatch. That is my inference; Microsoft does not document where the TIMESTAMP is taken.
  - A real batched endpoint behind a gateway would see similar input, so the structure is arguably relevant. But it should be disclosed as one provider's pipeline artifact, not "user burstiness".
- **Implication of the rate dependence.** A rate-independent Gamma shape (as in vLLM or AIPerf) over-states CV at 10–25 req/s (1.67 against a real 1.15) and under-states it at 80 req/s.

### Gaps
- There is no published sub-second characterization of the Azure LLM 2024 trace (DynamoLLM's dataset) or of Splitwise 2023. I could not confirm where the timestamps are recorded.
- No real data above 87 req/s was available (from the realism study).
- Only one provider contributes at 10–100 req/s, so the "real band" is not multi-source.

## Q3. How serving benchmarks and load generators implement burstiness

### Takeaway
- The mainstream tools use either Poisson or a single Gamma renewal shape (vLLM `--burstiness`, AIPerf `--arrival-smoothness`), or they replay traces.
- ServeGen composes per-client processes with time-varying rate and CV.
- MLPerf Server is pure Poisson.
- None of them models sub-second clustering combined with inter-cluster regularity.

### Cited findings
- **vLLM `benchmark_serving` / `vllm bench serve`.** It offers Gamma renewal with shape = burstiness, an optional linear or exponential RPS ramp, `--self-timed` trace replay, and `--max-concurrency` (which caps in-flight requests and does not change arrival times). — [vLLM serve.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/benchmarks/serve.py)
- **NVIDIA AIPerf.** It offers constant, Poisson and gamma arrivals (k = smoothness), plus a separate warm-up pattern. — [AIPerf docs](https://docs.nvidia.com/aiperf/v0.7.0/tutorials/load-patterns-scheduling/arrival-patterns-simulating-realistic-traffic)
- **MLPerf Inference Server scenario.** LoadGen issues single-sample queries on a Poisson schedule. Duration is 600 s in current rules (60 s in older ones). The metric is the maximum Poisson rate meeting a p99 latency bound. — [MLCommons inference rules](https://github.com/mlperf/inference_policies/blob/master/inference_rules.adoc); search-result summary, not re-read in full
- **ServeGen generator.**
  - It samples clients "according to real rate and CV."
  - Each client's timestamps can be parameterized, for example with Gamma.
  - It rescales to a target total rate, with rates time-varying in t.
  - Its accuracy is validated in 3-second windows over 3-hour periods.
  - — [ServeGen §6](https://arxiv.org/html/2505.09999v3)
- **BurstGPT generator.** It either scales real timestamps by a factor c to hit a target RPS, or draws from Gamma(α, β) updated in 20-minute segments. — [BurstGPT §4](https://arxiv.org/html/2401.17644v5)

### Inferences
- ServeGen's validation in 3-second windows cannot see the 1–100 ms structure that matters for `@modal.batched(wait_ms)`.
- CapacityBench would be going beyond the existing tools if it validated at 10 ms to 1 s, and the write-up can say so.

### Gaps
- I did not check Vidur, LLMServingSim or Locust source code; I believe they offer Poisson, fixed-rate or trace replay, but this is unverified.
- I did not re-read the current MLPerf rules revision in full.

## Q4. Fitting and validation methods, and pitfalls

### Takeaway
- Fit to the full IDC(T) curve (10 ms to 60 s), plus the share of gaps under 1 ms, gap lag-1 and count lag-1, per rate band. CV and two IDC points alone are not enough.
- Fit the sub-second and the slow components separately, because they act on disjoint time scales.
- Exclude timestamp-coarsened sources from any sub-second statistic.

### Cited findings
- **Coarsened timestamps.** BurstGPT has whole-second timestamps and Mooncake is quantised to 3 s, so the realism study set their sub-second statistics to NaN or jittered them (`empirical_comparison.md`, "Real traces" table). Azure Functions 2021 records the end time only, and Microsoft states its timestamps were modified. — [AzurePublicDataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)
- **Aggregate structure is client-driven.** The aggregate is steered by a few top clients; some clients stay bursty for 48 h while others are stable. — [ServeGen §3.3](https://arxiv.org/html/2505.09999v3)

### Inferences
- **Two-stage fit.**
  1. Fit the slow component (s = σ²λ̄, τ) to IDC10/IDC60 and the count lag-1. These are dominated by modulation once the sub-second term has saturated at about 1 s.
  2. Fit the sub-second component to IDC at 10 ms, 100 ms and 1 s, the share of gaps under 1 ms, and gap lag-1.
  - The time change (operational-time warping, below) keeps the two components nearly orthogonal. My simulations confirm IDC1 shifts by only about 0.3 when the OU term is added.
- **Jitter pitfall.** U[0,1) jitter on whole-second data, as used for BurstGPT, creates artificial Poisson-like structure below 1 s. Never use jittered sources for CV targets.
- **Superposition pitfall.** Superposing many independent sources drives the aggregate toward Poisson at fine scales (the Palm–Khintchine theorem). This is consistent with ServeGen's top-client finding: when a few clients dominate, the aggregate stays non-Poisson.
- **Rate dependence.** Simulating more independent "clients" is not a substitute for the measured rate dependence, which comes from the release mechanism and not from the number of clients.
- **Sample size per window.** At 600 s, IDC60 has only 10 bins. Its sampling spread is large, of order IDC·√(2/9), about ±47%. Compare medians and bands, not single windows; this matches the real p5–p95 of [2.7, 24.5].

### Gaps
- No published joint fit of CV and multi-scale IDC for LLM traffic was found.
- The classic self-similarity literature (Leland et al. 1994, Hurst-parameter fits) is not useful here: at 600 s with σ ≈ 5%, there is not enough range to estimate a Hurst parameter. I did not re-fetch those papers.

## Q5. Recommendation for a deterministic numpy generator

### Takeaway
Use a two-layer generator.
- **Slow layer:** a lognormal-OU rate multiplier applied by time change, with s = σ²λ̄ ≈ 0.25–0.30 and τ ≈ 20 s. It gives IDC10 ≈ 3–5 and IDC60 ≈ 6–11, independent of rate, with count lag-1 0.1–0.2.
- **Sub-second layer, option A (simplest).** Gamma renewal with k ≈ 0.36, i.e. vLLM `--burstiness` 0.36. It hits every target band in the brief (CV 1.67, IDC10 4.6–5.5, IDC60 8.5–15) and is citeable as standard practice. Its weaknesses: IDC1 ≈ 3 against a real 1.46 (above the real p95 of 1.99), no gap anti-correlation, and a CV that does not depend on rate.
- **Sub-second layer, option B (most faithful).** Poisson input released on a jittered tick, P ≈ 20 ms with Gamma jitter CV ≈ 0.5–1, then a 0.3 ms exponential spread. It reproduces the real signature: low IDC1 (1.25–1.3), gap lag-1 of −0.09 to −0.14, and CV and sub-ms share that rise with rate. Its CV is about 1.1 at 20 req/s and 1.3–1.7 at 80 req/s (jitter CV 0.5–1), a little below the real 1.66 median at 50 req/s.
- **A hybrid may close the remaining CV gap:** geometric sub-ms clusters (q ≈ 0.3–0.4) on top of the tick release. This was not simulated.

### Cited findings
- The vLLM and AIPerf Gamma parameterization (shape = burstiness, CV = 1/√k) is the community-standard "bursty" knob. — [vLLM serve.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/benchmarks/serve.py); [AIPerf](https://docs.nvidia.com/aiperf/v0.7.0/tutorials/load-patterns-scheduling/arrival-patterns-simulating-realistic-traffic)
- **Simulated results** (my runs; median of 4 seeds, 600 s with 60 s warm-up; reported at 20 / 50 / 80 req/s):

| Model | CV | IDC 10 ms | IDC 1 s | IDC 10 s | IDC 60 s | count lag-1 | gap lag-1 | gaps < 1 ms |
|---|---|---|---|---|---|---|---|---|
| **Real median** (Azure LLM 2024, 10–100 req/s) | 1.66 | 2.44 | 1.46 | 4.26 | 9.97 | 0.30 | −0.12 | 0.35 |
| Poisson | 1.00 | 1.0 | 1.0 | 1.0 | 0.8–1.1 | 0 | 0 | 0.02–0.08 |
| Gamma k = 0.36 | 1.67 | 1.7–2.1 | 2.6–2.9 | 2.4–2.6 | 1.6–2.7 | 0 | 0 | 0.19–0.31 |
| **A:** Gamma k = 0.36 + OU (s = 0.30, τ = 20 s) | 1.67 | 1.7 / 2.0 / 2.1 | 2.99 / 2.94 / 3.05 | 4.7 / 4.6 / 5.5 | 8.5 / 8.8 / 15.0 | 0.07–0.12 | 0 | 0.19–0.31 |
| Geometric clusters, q = 0.4, Poisson centres, spread 0.4 ms | 1.52 | 2.2 | 2.2–2.4 | 2.2–2.4 | 1.8–2.1 | – | – | 0.38–0.40 |
| Geometric clusters, q = 0.4, Gamma(2) centres, + OU (0.30, 20) | 1.21–1.23 | – | 1.7–1.8 | 3.6–3.9 | 6.3 / 7.9 / 10.4 | – | ≈ 0 | – |
| Geometric clusters, q = 0.5, Poisson centres, + OU (0.30, 20) | 1.71–1.75 | – | 3.4–3.5 | 5.2–6.6 | – | – | – | – |
| Hawkes n = 0.4, kernel 2 ms, + OU | 1.47–1.54 | – | 2.9–3.1 | 4.9–5.6 | 7–13 | – | +0.05 to +0.07 | – |
| **B:** tick P = 20 ms, jitter CV 0.5, + OU (s = 0.25, τ = 20) | 1.04 / 1.16 / 1.33 | – | 1.26–1.31 | 3.1–3.9 | 8.0–9.3 | 0.18–0.23 | −0.02 / −0.09 / −0.14 | 0.20 / 0.40 / 0.53 |
| **B:** tick P = 20 ms, jitter CV 1.0, + OU (s = 0.25, τ = 20) | 1.12 / 1.41 / 1.71 | 1.6 / 2.5 / 3.4 | 1.24–1.28 | 2.7–2.9 | 5.6–7.0 | – | −0.06 to −0.12 | 0.28 / 0.49 / 0.61 |
| Gated dispatcher, Gamma(2) cycle mean 40 ms, + OU (s = 0.25, τ = 20) | 0.99 / 1.45 / 1.94 | – | 1.2–1.3 | 3.1–3.3 | 7.3–8.1 | – | +0.07 to −0.09 | – |

  In the table, "a / b / c" gives the value at 20 / 50 / 80 req/s and a range covers all three rates. Notes on individual rows:
  - Geometric clusters with Poisson centres, no OU: IDC is flat.
  - Geometric clusters with Gamma(2) centres: matches IDC1 but CV is too low.
  - Geometric clusters, q = 0.5: CV fine but IDC1 too high.
  - Gated dispatcher: it releases a waiting batch at the end of each busy cycle. Its CV rises with rate as in the real trace, but its IDC at 10 ms overshoots at 80 req/s (4.7).
  - "–" marks a value I did not record.

### Inferences
- **Implementation sketch (numpy only).**
  - Generate the sub-second process in operational time s at mean rate λ̄.
  - Build the multiplier m(t) = exp(σX_t − σ²/2) on a 50 ms grid, where X is an AR(1) process with a = e^{−dt/τ} and σ = √(s/λ̄).
  - Integrate to get Λ(t), and map each arrival with t = Λ⁻¹(s) via `np.interp`.
  - Draw everything from one `np.random.default_rng(seed)`, in a fixed draw order, so the generator stays deterministic.
  - The time change compresses or stretches sub-second gaps by only about ±5%, so the sub-second statistics survive.
- **Parameter ranges for the brief's targets** (CV 1.5–2, IDC-10 3–8, IDC-60 5–15, at 10–100 req/s):
  - Option A: k ∈ [0.25, 0.45] (CV 1.5–2.0), s ∈ [0.2, 0.4], τ ∈ [15, 30] s.
  - Option B: P ∈ [15, 30] ms, jitter CV ∈ [0.5, 1.0], s ∈ [0.2, 0.35], τ ∈ [15, 30] s.
  - Expected effect of option B's settings (not simulated): CV rises with P and with rate, and at fixed P you cannot get CV ≥ 1.5 at 20 req/s, nor should you, since the real value there is 1.15.
- **Choosing between them.**
  - Option A meets the stated bands with the fewest assumptions. It suits a benchmark that should cite "vLLM-standard burstiness".
  - Option B matches what the batcher would actually see from Azure-like front ends, including the 1-s count variance that drives `max_batch_size`/`wait_ms` trade-offs. It also behaves physically across rates.
  - Option A's IDC1 of about 3 means twice the real 1-s count variance. That makes short-window overload, and so p95 violations under small `max_containers`, more frequent than in the real trace, which biases oracle configs toward over-provisioning.
- **What to target.** Re-target the brief: the real 10–100 req/s envelope is CV 1.15–2.03 and IDC1 1.1–2.0, and CV depends on rate. A rate-independent CV target of about 1.68 is itself a simplification.
- **Disclosure.** Whichever option is chosen, disclose that it is fitted to one provider's trace and that the sub-second structure may be a pipeline artifact.

### Gaps
- Option B and the hybrid (tick release plus geometric clusters) were not tuned beyond 5 settings. A small grid fit over (P, jitter, q, s, τ) against per-rate-band real medians is the next step.
- The effect on CapacityBench oracle configs or scores (option A vs B) was not measured.
- Behaviour above 100 req/s is untested against real data.

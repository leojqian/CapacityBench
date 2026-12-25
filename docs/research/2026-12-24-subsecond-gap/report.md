# Tick-released bursts and drawn gaps stay gradeable

> **Revised by the literature check (2026-12-24).** An adversarial review of this report ([`notes/review_literature_check.md`](notes/review_literature_check.md)) overrides it in six places. The text below is kept as written; where it disagrees with this box, the box and the [pre-registration](../../v2/preregistration.md) (Amendment B1, section 3.2) win.
>
> 1. **Arrival framing.** The tick release is not a model "no standard family can produce". Poisson input cleared at Poisson-like ticks is a BMAP (stochastic clearing, Lucantoni 1991), a member of the MAP family. A fitted general MAP adds nothing here, and a rate-matched block bootstrap is the validation reference, not the generator.
> 2. **Tick is a conditional default.** The 20 ms tick may be a pipeline artifact, and it equals the grid's `wait_ms` of 20. Tick becomes the graded default only if the artifact tests and the Modal input-plane probe support it and it beats plain Poisson plus the slow layer on oracle agreement; otherwise Poisson is the default and tick is a labelled arm.
> 3. **Gap distribution.** Not a lognormal truncated to [111, 159] with median 132. It is a log-Student-t (df 8, scale 0.072) with location 134.0 ms (the maximum-likelihood median of the nine values), a lower floor of 111 ms, and no 159 cap (a sanity cap at 1.5 times the median, 201 ms). The report's claim that less than 1% is truncated is corrected to 1.10% (0.75% below, 0.34% above) under the old lognormal bounds ([`notes/review_literature_check.md`](notes/review_literature_check.md), section 2). Under the new log-t, about 1.6% of the mass sits as an atom at the 111 ms floor (the clip, ruling R3) and about 2.2% lies above 159 ms, which is not capped.
> 4. **Handler and straggler arms.** Added as sensitivity arms: a per-container handler-speed multiplier (the measured T4 hosts ran at 0.90 to 1.11 of the median table), a straggler mixture on the gap, and routing to the most-recently-idle container against random routing.
> 5. **Validation statistics.** The predictive-band point check is replaced by mechanism checks conditional on each host's measured gap (equivalence tests with a plus or minus 10% margin and block-bootstrap variance) and one pooled predictive-percentile (PIT) value per condition under a single family-wise rule, with the consequence of failure stated in advance.
> 6. **Reliability audit.** Three oracle re-solves are too few. The audit reports per-config pass probabilities with Clopper-Pearson intervals over at least 100 stability seeds, 10 or more re-solves, a chance-constrained oracle arm and seed-set bootstrap intervals on scores, all report-only.
>
> Controller rulings R1 (tick estimator) and R3 (gap clip form) are recorded in prereg B1.3 and B1.4.

CapacityBench should make steady traffic at 10–100 req/s bursty with a **gated tick release**: Poisson input released at Gamma-jittered ticks (mean 20 ms, jitter CV 1.0, 0.3 ms spread inside a release), on top of a slow lognormal-OU rate multiplier applied by time change (s = σ²λ̄ = 0.30, τ = 20 s). The four numbers are fitted per rate band on a pre-registered grid before anything is frozen. The obvious alternative, the vLLM/AIPerf Gamma renewal at shape 0.36, does hit the brief's headline numbers (CV 1.67, IDC-10 about 5, IDC-60 about 9–15). But it puts the 1-s IDC at 2.9–3.1, above every real window's p95 of 1.99. So it fails the project's own Layer-1 realism envelope, and it doubles the short-window overload that drives p95 failures. The headline target was itself misleading. Real CV rises steeply with rate (Spearman 0.97), so at the 10–40 req/s where the measured rerank-std profile actually runs, real CV is 1.15–1.49, not 1.68. For the per-batch gap, the recommendation is a **persistent per-container draw**: a lognormal with median 132 ms and σ_log 0.07, truncated to [111, 159] ms, for us-west only, independent of GPU type. Each container gets its draw once, at creation, from a per-trace stream keyed by container ordinal. There is no per-batch noise. Grading stays deterministic and paired, because every draw is a function of the trace seed and an entity key, never of event order. The oracle's lower bound stays valid if its per-item term uses the **support floor, 111 ms**, rather than the median; that loosens it by at most about 12% (A100, batch 1). Validation moves from a point comparison to a predictive band, plus an out-of-sample check on newly measured container gaps, for about $2–3 of Modal time. Every rule, parameter and sensitivity arm has to be written into the pre-registration before the fit or the Modal runs. Throughout, **S** marks what a source states, **M** what a simulation or measurement in this research measured, **F** a repository fact, and **I** an inference.

## Real traffic at 10–100 req/s clusters inside a millisecond, then evens out

The realism study found steady traffic too smooth: Poisson, with inter-arrival CV 1.0, against real medians of CV 1.68, IDC-10 4.5 and IDC-60 10 (F, earlier realism round). The obvious reading is that real traffic is "a burstier Poisson". The sub-second measurement shows it is not. A re-measurement used 80 random 600-s windows at 10–100 req/s from the Azure LLM 2024 code and conversation streams, at microsecond resolution ([Azure LLM 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)). It reproduced the headline medians and exposed a structure no standard bursty model has (M, scripts in [`notes/scripts/`](notes/scripts/)).

| Statistic (600-s windows) | 10–25 req/s | 25–50 req/s | 50–100 req/s | All, median [p5, p95] |
|---|---|---|---|---|
| Windows | 9 | 31 | 40 | 80 |
| Inter-arrival CV | 1.15 | 1.49 | 1.83 | 1.66 [1.15, 2.03] |
| Share of gaps < 1 ms | 0.14 | 0.28 | 0.40 | 0.35 [0.14, 0.46] |
| IDC at 10 ms | – | – | – | 2.44 [1.51, 3.26] |
| IDC at 100 ms | 1.30 | 1.75 | 2.26 | 2.01 [1.28, 2.66] |
| IDC at 1 s | – | – | – | **1.46 [1.11, 1.99]** |
| IDC at 10 s | – | – | – | 4.26 [1.86, 8.22] |
| IDC at 60 s | 10.6 | 8.0 | 11.3 | 9.97 [2.74, 24.5] |
| Lag-1 of gaps | – | – | – | −0.12 [−0.14, −0.07] |
| Lag-1 of 1-s counts | – | – | – | 0.30 |

The process has three regimes. Below a few milliseconds, arrivals come in tight clumps. Cluster sizes are geometric with q ≈ 0.4, sub-ms gaps have a median of 0.25–0.47 ms, and pair correlation is 7.5–10.4 times Poisson at 0–1 ms. From about 6 to 80 ms there is a **refractory deficit**: pair correlation falls to 0.54–0.65 (as low as 0.31 near 60–70 ms in conversation traffic). As a result, IDC *falls* from 2.4 at 10 ms to 1.46 at 1 s, and consecutive gaps are anti-correlated (lag-1 −0.12). Above about 1 s, slow modulation takes over, and IDC climbs to 4.3 at 10 s and 10 at 60 s (M).

That dip rules out every textbook family as the sub-second mechanism. Gamma or Weibull renewal with CV > 1, compound Poisson, Neyman–Scott clusters, Hawkes and fast MMPPs all have pair correlation g(r) ≥ 1. Their IDC(T) can therefore only rise with T (I, from the standard identity IDC(T) = 1 + 2λ∫(1 − r/T)(g(r) − 1)dr). Hawkes stationarity, for example, requires a branching ratio n in (0, 1), with IDC(∞) = 1/(1 − n)² ≥ 1, which the simulation reproduced ([Laub, Taimre & Pollett](https://arxiv.org/pdf/1507.02822); M).

The signature instead fits **gated release**: Poisson input held and released on a tick. For Poisson input released every P ms, the share of arrivals that are not first in their tick is 1 − (1 − e^{−λP})/(λP). Fitting that to the measured sub-ms shares (0.14 at about 17 req/s, 0.40 at about 60 req/s) gives P ≈ 18–20 ms in *both* bands (I). Release also conserves counts over windows much longer than P, which is exactly what produces the deficit and the negative gap correlation. So the logged timestamp is probably taken after some upstream dispatcher or poller. That is an inference: Microsoft does not document where the timestamp is taken.

Two caveats bound any claim built on this. First, the 10–100 req/s evidence is essentially one provider: 289 of the 293 real windows in that class are Azure LLM 2024 (F, earlier realism round). Second, the timestamped requests are LLM requests, not reranker queries. A reranker endpoint behind a similar gateway would plausibly see similar input, but no public embedding or reranker trace exists to confirm it.

The rate dependence matters more for task design than any single number. **CV and the sub-ms share rise almost monotonically with rate (Spearman 0.97 and 0.96), while IDC barely moves (0.24–0.31)** (M). The owner-approved rerank-std profile draws rates in 5–40 qps, and rerank-deep in 2–10 qps ([generate_v2.py](../../../capacitybench/generate_v2.py), F). So most bursty steady tasks will sit at 10–40 req/s, where real CV is about 1.15–1.5. A rate-independent generator tuned to CV 1.68 would overstate burstiness at exactly the rates the benchmark uses.

Published tools do not model any of this. vLLM draws gaps from `np.random.gamma(shape=burstiness, scale=1/(request_rate*burstiness))`, with burstiness 1 meaning Poisson ([vLLM serve.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/benchmarks/serve.py)). NVIDIA AIPerf exposes the same Gamma shape as `--arrival-smoothness`, with CV = 1/√k ([AIPerf arrival patterns](https://docs.nvidia.com/aiperf/v0.7.0/tutorials/load-patterns-scheduling/arrival-patterns-simulating-realistic-traffic)). BurstGPT refits a Gamma every 20 minutes ([BurstGPT](https://arxiv.org/html/2401.17644v5)). MLPerf Server is pure Poisson ([MLCommons inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)). ServeGen finds short-term arrivals "often bursty (CV >> 1), exhibiting complex patterns beyond any single stochastic process", but it validates its generator only in 3-second windows ([ServeGen](https://arxiv.org/html/2505.09999v3)) (S). A benchmark whose `wait_ms` grid is {0, 20, 50, 100} ms ([schema.py](../../../capacitybench/schema.py), F) lives at the scale those validations cannot see. Validating at 10 ms to 1 s would be a genuine contribution, and the write-up can say so.

## Gated tick release on a slow OU layer fixes steady traffic; Gamma renewal does not

Twelve candidate generators were simulated at 20, 50 and 80 req/s, 4 seeds each, over 600 s with a 60-s warm-up, using the realism study's statistics (M). The current v2 steady path is also shown. Above 10 req/s it is a two-level MMPP on integer-second windows, applied by thinning, with λa² ∈ [0.5, 0.9] and 10-s mean sojourns ([generate_v2.py](../../../capacitybench/generate_v2.py), F). Its sub-second structure stays Poisson, which is why it carries the disclosed CV exemption.

| Generator (M; "a / b / c" = 20 / 50 / 80 req/s) | CV | IDC 1 s | IDC 10 s | IDC 60 s | Gap lag-1 | CV rises with rate? | Inside real p5–p95 on IDC 1 s (≤ 1.99)? | Precedent |
|---|---|---|---|---|---|---|---|---|
| **Real median** (Azure LLM 2024) | 1.15 / 1.49 / 1.83 by band | 1.46 | 4.26 | 9.97 | −0.12 | Yes | – | – |
| Poisson (v1 steady) | 1.00 | 1.0 | 1.0 | 0.8–1.1 | 0 | No | Yes | MLPerf |
| v2 MMPP by thinning (F) | ≈ 1.0 (exempted) | – | ≈ 4–7 (design) | ≈ 5–10 (design) | 0 | No | – | – |
| **A:** Gamma k = 0.36 + OU (0.30, 20 s) | 1.67 flat | 2.94–3.05 | 4.6–5.5 | 8.5 / 8.8 / 15.0 | 0 | No | **No** | vLLM, AIPerf, BurstGPT |
| Geometric clusters q = 0.4, Poisson centres | 1.52 | 2.2–2.4 | 2.2–2.4 | 1.8–2.1 | – | No | No | – |
| Geometric clusters q = 0.5 + OU | 1.71–1.75 | 3.4–3.5 | 5.2–6.6 | – | – | No | No | – |
| Hawkes n = 0.4, 2-ms kernel, + OU | 1.47–1.54 | 2.9–3.1 | 4.9–5.6 | 7–13 | +0.05 to +0.07 | No | No | – |
| **B:** tick 20 ms, jitter CV 0.5, + OU (0.25, 20 s) | 1.04 / 1.16 / 1.33 | 1.26–1.31 | 3.1–3.9 | 8.0–9.3 | −0.02 / −0.09 / −0.14 | Yes | Yes | – |
| **B:** tick 20 ms, jitter CV 1.0, + OU (0.25, 20 s) | 1.12 / 1.41 / 1.71 | 1.24–1.28 | 2.7–2.9 | 5.6–7.0 | −0.06 to −0.12 | Yes | Yes | – |
| Gated dispatcher, Gamma(2) cycle 40 ms, + OU | 0.99 / 1.45 / 1.94 | 1.2–1.3 | 3.1–3.3 | 7.3–8.1 | +0.07 to −0.09 | Yes | Yes | – |

The table settles the choice. **Option A meets the brief's stated bands but fails the frozen realism test.** The realism plan's Layer 1 requires at least 80% of synthetic windows inside the pooled real p5–p95 on *every* core statistic, IDC at 1 s included, before a task can be labelled realistic (F, earlier realism round). Gamma k = 0.36 puts IDC-1s at 2.9–3.1 against a real p95 of 1.99, so essentially none of its windows can pass. The damage is not cosmetic. A 1-s count variance twice the real one makes short-window overload more frequent, and short-window overload is precisely what breaks p95 under small `max_containers`. **A Gamma generator would therefore bias oracle configs toward over-provisioning** (I). It also has no rate dependence and no gap anti-correlation. And its CV would jump from 1.0 to 1.67 at the 10 req/s boundary where steady stops being Poisson, a discontinuity no real stream shows. Option B starts at CV ≈ 1.1 at 20 req/s, so it meets the Poisson regime almost seamlessly.

**Option B reproduces the signature that matters, and its known misses are fixable by fitting.** With jitter CV 1.0 it tracks the per-band CVs closely (1.12 / 1.41 / 1.71 against 1.15 / 1.49 / 1.83). It holds IDC-1s at 1.24–1.28, inside the band, and reproduces the negative gap correlation. Its misses run in opposite directions. It overshoots the sub-ms share (0.28 / 0.49 / 0.61 against 0.14 / 0.28 / 0.40), and IDC at 10 ms at 80 req/s (3.4). With s = 0.25 it undershoots IDC at 10 s and 60 s (2.7–2.9 and 5.6–7.0, against 4.3 and 10). Jitter CV 0.5 swaps the first error for a CV shortfall. A hybrid with geometric sub-ms clusters on the tick release could close the remaining CV gap, but it was not simulated (M).

### The recommended generator and its parameters

The new steady kind generates the sub-second process in operational time at the mean rate λ̄. It then maps arrivals to clock time through a lognormal-OU multiplier (I, from the notes' design).

The **sub-second layer** draws Poisson input at λ̄, held and released at tick instants. Tick intervals are Gamma with mean P = 20 ms and CV 1.0. Each released arrival gets an exponential 0.3 ms offset, which keeps order and gives the observed sub-ms clump width.

The **slow layer** sets m(t) = exp(σX_t − σ²/2), where X is an AR(1) process on a 50-ms grid with a = e^{−dt/τ}, τ = 20 s and σ = √(s/λ̄), s = 0.30. Holding s = σ²λ̄ fixed is what keeps IDC-10 and IDC-60 independent of rate, as in the real data.

The **mapping** integrates Λ(t) = ∫m and sets t = Λ⁻¹(operational time) with `np.interp`. Because m stays within about ±5%, sub-second gaps stretch by only about ±5%, and the sub-second statistics survive the mapping (M: adding the OU layer shifts IDC-1s by about 0.3).

**The slow layer must be a time change, not thinning** (I). Thinning a stream to a fraction p of its rate gives c²_new = p·c² + (1 − p), which would dilute exactly the clustering the sub-second layer creates (F, earlier realism round, derived).

OU is preferred to reusing the v2 MMPP as the time change, for a reason the IDC curve shows (I, this report's arithmetic). The notes' Cox-process approximation puts the slow-layer excess at about s·2τ[1 − (τ/T)(1 − e^{−T/τ})]. The real excess, once the sub-second contribution of about 1.4 is removed, rises roughly threefold from 10 s to 60 s (about 2.9 to 8.6). OU with τ = 20 s gives a 3.2× rise (2.6 to 8.2). The v2 MMPP, whose correlation time is about 5 s, gives only about 1.6× (4.0 to 6.4), so it is the wrong shape of curve. The MMPP remains the frozen v2 path; the new kind supersedes it only for new tasks.

These are starting values, not frozen ones. The fit is a small offline grid, at $0, over P ∈ {15, 18, 20, 25} ms, jitter CV ∈ {0.5, 0.75, 1.0}, s ∈ {0.20, 0.25, 0.30, 0.35} and τ ∈ {15, 20, 30} s, at 20, 30 and 60 req/s, the midpoints of the three bands. The objective is the summed |log(simulated median ÷ real median)| per band over CV, IDC at 10 ms, 100 ms, 1 s, 10 s and 60 s, gap lag-1, count lag-1 and the sub-ms share. **The real windows should be split by day blocks into fit and check halves.** That guards against tuning to one sample of one provider, and splitting by stream would confound code with conversation traffic. Synthetic draws must use a new "realism" seed role from `derive_seed`, never dev, oracle, validation or held-out seeds.

### Scope, seed keying and what the agent sees

The kind applies where it is evidenced, at 10 ≤ λ̄ ≤ 100 req/s. Below 10 req/s steady stays Poisson, consistent with the 1–10 envelope. A task above 87 req/s, the fastest real window, is labelled extrapolated, because B's CV keeps rising with λP and no data constrain it there (F, earlier realism round; I).

**Keying.** Each layer gets its own stream: `SeedSequence(seed, spawn_key=(0,))` for the Poisson input, `(1,)` for ticks and offsets, and `(2,)` for the OU path. NumPy defines the k-th child of `SeedSequence(seed)` this way, and it documents spawning as the supported route to independent streams. It warns that `root_seed + worker_id` is "UNSAFE!" ([NumPy parallel RNG](https://numpy.org/doc/stable/reference/random/parallel.html)) (S). Separate layer streams mean an ablation that changes only the sub-second layer (Poisson, Gamma or tick) keeps the identical slow path. That is common random numbers across generator variants, for free (I). v1 and v2 kinds keep calling `default_rng(seed)` unchanged, so their `trace_sha256` values never move. The new kind's traces get new hashes under a new tag (AGENTS.md rule 9, F).

**The `wait_ms` = 20 ms coincidence.** The grid's 20 ms equals the fitted tick (F; I). With jitter CV near 1, tick intervals are nearly memoryless, so no strict periodicity can lock onto a `wait_ms` value. That is a second reason to prefer CV 1.0 over 0.5. Even so, the pre-registration should state the coincidence and report how often oracles pick `wait_ms` = 20 under B, against Poisson.

**Rendering.** `render()` may describe traffic only by its parameters (AGENTS.md rule 2, F). It should give the mean rate, a plain description ("arrivals come in sub-second clumps released roughly every 20 ms; the rate drifts slowly by about ±5%"), and the expected CV and IDC at 1, 10 and 60 s for that rate. Those statistics should be computed from realism-role draws, never from a grading trace.

**The sensitivity arm.** Option A deserves a place, because it is the community-standard knob and readers will ask about it. It should run as a pre-registered sensitivity arm on the balanced 24-task subset, labelled "vLLM-standard burstiness (stress)", next to a Poisson arm. Its results go in the report whatever they show, and it never becomes the graded generator (I).

## Container gaps in us-west spread 1.4×, persist, and hurt fast GPUs most

Since v2's profile re-base, the per-batch blocking gap has been folded into each latency table as one constant per GPU. In us-west, O3 saturation runs at a realistic 40-KB payload put it at 129.5 ms on a T4, 126.2 on an A10, 140.7 on an L4 and 132.2 on an A100 (`bge-reranker-v2-m3.json`, F). CPU-only gap probes add containers in both regions, under two driver locations and two `wait_ms` values (`gap_probe.json`; `gap_probe_us-west.json`, F).

| Measurement (F) | us-west gap, ms | us-east gap, ms | Within-container IQR, ms |
|---|---|---|---|
| CPU probe, 100-B payload (4 cells per region) | 110.6–131.0 | 60.1–65.4 | 3.2–4.5 |
| CPU probe, 40-KB payload (4 cells per region) | 123.1–142.7 | 70.3–78.0 | 3.6–7.8 |
| GPU O3 at saturation, 40 KB (T4, A10, L4, A100) | 126.2–140.7 | 84.2 (T4) | – |
| T4 validation host, in-run, post-hoc | 147–159 | 43–51 | – |
| **Envelope** | **111–159 (≈ 1.4×)** | **43–84 (≈ 2×)** | |

Four facts follow from this data. **The gap is a property of the container's region, not the driver's.** Moving the driver from us-east to us-west left us-east containers at 61–78 ms and us-west at 111–132 (`progress log`, F). **It is GPU-independent within the noise:** four GPU types and the CPU-only probes all fall in the same us-west envelope (F; I). **Payload raises it:** in the same container, 40 KB adds 8–17 ms over 100 B in 8 of 8 comparisons (F). **And `wait_ms` may lower it:** wait 100 sits 5–18 ms below wait 10 in all 4 container pairs. But each pair is two different containers, so container luck and `wait_ms` cannot be separated, and the 4-of-4 agreement could occur by chance with probability 1/16 (F; I).

The owner switched the fixed benchmark region to us-west because the us-east gap varied about 2× by container. A pre-registered T4 check there, with a declared 130 ms, then passed (+3.4% at 50% load, −9.0% at 80%). Post hoc, its own in-run gaps were 147–159 ms, above the declared value (`progress log`, F). The fixed-gap model passed once, with a thin margin and a gap that did not match the host.

The literature says this pattern is normal and persistent. Sinha et al. found "8% (max 22%) average performance variation" across GPUs with identical SKUs, "with outliers up to 1.5× slower than the median". Run-to-run variance within one GPU was only 0.12–6%, and "several nodes repeatedly cause outlier results" ([Not All GPUs Are Created Equal](https://arxiv.org/pdf/2208.11035)) (S). Fifty identical AWS Lambda functions showed a CPU-bound CV of 1–6% across instances, variation "stable enough to exploit" ([Ginzburg & Freedman](https://www.cs.princeton.edu/~mfreed/docs/serverless-wosc20.pdf)) (S). EC2 performance "often falls into two bands", which map to different host CPU types ([Schad et al.](https://bigdata.uni-saarland.de/publications/SDQ10.pdf)) (S). Within-instance RSD for CPU-bound work is under 1% on non-burstable types ([Leitner & Cito](https://arxiv.org/abs/1411.2429)) (S).

The layers line up with CapacityBench's data (I). Region is the "band", with us-east and us-west 2–3× apart. Within a region there is a persistent per-container offset (1.4× in us-west). Within a container, the IQR of 3–8 ms is a 2–5% jitter. Uta et al. show that few repetitions misplace medians and especially tails, so nine us-west containers probably understate the true range ([Uta et al., NSDI'20](https://files.usenix.org/s3fs-public/cdn/nsdi20-paper-uta.pdf)) (S; I).

Simulators split on whether to model this. DynamicCloudSim draws a per-machine heterogeneity factor once at creation (default CPU CV 0.4). It adds rare baseline shifts (0.5 per hour, CV 0.054), per-task noise (CV 0.028) and a 1.5% chance of a straggler at 0.5× speed ([Parameters.java](https://github.com/marcbux/dynamiccloudsim/blob/master/src/de/huberlin/wbi/dcs/examples/Parameters.java)) (S). faas-sim samples a fitted log-normal per invocation, which is per-request noise, not a persistent offset ([faas-sim](https://dsg.tuwien.ac.at/team/sd/papers/Zeitschriftenartikel_2023_P_Raith_faas_sim.pdf)) (S). Vidur models no per-replica heterogeneity ([Vidur](https://arxiv.org/abs/2405.05465)) (S). Per-request noise averages out over many batches and barely moves p95. A persistent offset is what moves p95 when only a few containers carry the load (I).

| Gap model | Realism | Effect on p95 and the oracle | Lower bound | Verdict (I) |
|---|---|---|---|---|
| G0. One fixed value per region (v2 today, 130 ms) | Misses the 1.4× spread; the validation host ran at 147–159 | Optimistic for configs with 1–3 containers | Unchanged | Keep as the "fixed at median" sensitivity arm |
| G0′. One fixed conservative value (e.g. 159 ms) | Pessimistic for most containers | Over-provisions; honest about worst luck | Unchanged | Keep as the "slowest container" arm, already pre-registered in the profile design |
| **G1. Persistent per-container draw, bounded parametric** | Matches the persistent layer; extrapolates smoothly | Configs must survive the luck of the draw on 4 of 5 traces | Valid with the support floor | **Recommended** |
| G2. Persistent draw, bootstrap over the 9 measured containers | Exact on observed values; cannot exceed them | As G1, but lumpier | Floor = smallest measured | Fallback if the owner rejects a parametric fit |
| G3. Per-batch i.i.d. noise only | Matches the 2–5% within-container jitter, misses the persistent part | Averages out; barely moves p95 | Needs a floor per batch | Reject as the main model |
| G4. G1 plus per-batch noise (DynamicCloudSim style) | Most complete | Adds little beyond G1 at 2–5% jitter | Floor on both | One sensitivity arm at most |
| G5. Region mixture, us-east and us-west | Real for an unpinned deployment | Doubles the spread, and is bimodal | Floor = us-east minimum | Reject: the region is fixed to us-west |
| G6. Straggler mixture | Supported by Sinha and Schad in general | Heavy tail | Floor unchanged | Reject: no straggler seen in our data |

### The recommended gap model and its parameters

The nine us-west containers at realistic payload have per-container gaps of 123.1, 126.2, 129.5, 129.9, 131.6, 132.2, 140.7, 142.7 and about 153 ms (the validation host, taken as its in-run midpoint). Their median is 131.6, their CV 7.0% and their log-scale standard deviation 0.068 (F for the values; M for the arithmetic). The graded model draws each container's gap as **g = exp(ln 131.6 + 0.07·z), truncated to [111, 159] ms**. The bounds are the full observed us-west envelope. The lower bound comes from the 100-B probes, which makes it conservative for the lower bound of the oracle search, and the truncation removes less than 1% of the mass (M).

The same distribution serves every GPU, because the data show no GPU dependence. A container's gap is fixed for its lifetime, because within-container jitter is a few percent. There is no per-batch noise in the graded model. The latency table becomes handler time h(b), and the simulator executes a batch on container k in h(b) + g_k. With no gap distribution present, the simulator falls back to today's `lat_tab[len(batch)]` exactly. That keeps v1 and v2 byte-identical, as the owner's amendment of the spec's no-change rule (R6) requires (`progress log`, F).

The variance matters through the same mechanism as the gap's level: **a fixed cost hurts fast GPUs most** (I, this report's arithmetic from the measured rerank-std tables in `profiles_measured.json`).

| Per-batch time, rerank-std | Handler h(b) | g = 111 ms | g = 132 ms | g = 159 ms | Slowest ÷ fastest container |
|---|---|---|---|---|---|
| A100-40GB, b = 1 | ≈ 24 ms | 135 | 156 | 183 | **1.36×** |
| A100-40GB, b = 32 | ≈ 677 ms | 788 | 809 | 836 | 1.06× |
| T4, b = 1 | ≈ 158 ms | 269 | 290 | 317 | 1.18× |
| T4, b = 32 | ≈ 5,283 ms | 5,394 | 5,415 | 5,442 | 1.01× |

On an A100 at small batch, a slow container has about 26% less capacity than a fast one. On a T4 at large batch the spread disappears. The oracle will feel this through order statistics. Under the fitted lognormal, the median of the slowest of K containers' gaps is about 137 ms for K = 2, 141 for K = 4, 145 for K = 8 and 148 for K = 16 (M, untruncated approximation). A config that passes at the median gap but not at about 140 ms will now fail on some held-out traces. **The oracle shifts toward margin on fast GPUs and toward larger batches that amortise the gap.** Real operators provision for the slow container for the same reason (I).

Three things stay open, and each must be disclosed rather than guessed. First, the `wait_ms` effect: a CPU probe of about $0.1 that alternates `wait_ms` 10 and 100 on *one* container would settle it. If the effect is real, the gap becomes config-dependent, and the model needs a `wait_ms` term before the freeze. Second, payload: rerank-deep and bge-m3 passages carry more bytes than the 40-KB measurement, so their gap medians may be higher. Each profile should either get its own median or declare the 40-KB median as an assumption. Third, handler speed also varies per host. The measured T4 hosts ran at 0.90–1.11 of the median table (`region_exp bge-reranker-v2-m3.json`, F), which is Sinha-scale variation. It is not modelled here. It could later become a multiplicative per-container factor keyed exactly like the gap.

## Keyed draws keep grading paired and the lower bound admissible

### Common random numbers need entity keys, not just a shared seed

The agent's config and the oracle's are already graded on the same 5 held-out traces, so the arrival process gets common random numbers (CRN). CRN is "the simplest and probably the most widely used" way to sharpen simulated comparisons ([Glasserman & Yao 1992](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.38.6.884)). It reduces the variance of a difference only "whenever there is positive correlation", and it "might backfire" otherwise ([Rossetti, JSL Book §8.6](https://rossetti.github.io/JSLBook/simoa-comparingSystems.html)). The standard warning is that the same seed is not enough: each random number must serve the same purpose in every compared model ([FU Berlin lecture](https://www.mi.fu-berlin.de/inf/groups/ag-tech/teaching/2012_SS/L_19540_Modeling_and_Performance_Analysis_with_Simulation/12.pdf), from a search snippet) (S). The existing `service="exp"` path in `sim.py` shows the trap. It draws from one generator in event order ([sim.py](../../../capacitybench/sim.py), F), so a config with more batches consumes the stream differently. That path is confined to the Erlang C test, and the gap model must not copy it.

| Keying scheme | Deterministic (rule 6) | CRN across configs | Leakage risk | Lower bound | Verdict (I) |
|---|---|---|---|---|---|
| One stream, drawn in event order | Yes | **Broken**: batch k of container j differs between configs | None | Must cover every desynchronised path | Reject |
| One gap table per *task*, shared by all seeds | Yes | Full | **Dev load tests reveal the held-out gaps** | Realised minimum | Reject |
| **Per trace seed, indexed by container creation ordinal** | Yes | Partial: warm containers 0…min−1 match exactly; later ordinals match in order | None | Support floor | **Recommended** |
| Per trace seed, indexed by slot (lowest free index) | Yes | Stronger: slot j matches across scale cycles | None | Realised minimum over ≤ 32 slots (tighter) | Reject: a restarted container would inherit its predecessor's host, which Modal does not do |
| Per (trace, ordinal, batch index) | Yes | Partial | None | Floor per batch | Only for the G4 sensitivity arm |

The recommended mechanics are short. The simulator already numbers containers in creation order (`_Container(len(containers), …)`, [sim.py](../../../capacitybench/sim.py), F). Per trace seed, a table of 4,096 uniforms is drawn once from `SeedSequence(seed, spawn_key=(3,))`, a stream disjoint from the three arrival layers. Container k gets g_k = Q(U_k), where Q is the quantile function of the truncated lognormal, and the run raises an error if a config ever needs more than 4,096 containers.

Inverse-CDF keying makes the coupling monotone. Container k is equally "lucky" on a T4 and on an A100, which is the synchronisation that Glasserman–Yao-style guarantees require (I). Keying by trace seed rather than by task matters for a second reason. The agent's `load_test` calls run on the dev trace, which gets its own draws, so the agent sees *realistic* container luck but never the luck it will be graded on. That preserves AGENTS.md rule 2 (F; I).

Determinism needs one more guard. `trace_sha256` hashes arrivals only ([schema.py](../../../capacitybench/schema.py), F). An optional `gap_sha256: dict[int, str]`, the sha256 of each seed's 4,096-entry gap table, should be added, announced per AGENTS.md §5, and enforced by the grader like the trace hash.

### More environment noise pushes the oracle toward the feasibility boundary

Choosing the best of several noisy alternatives biases the winner's estimate upward: the optimizer's curse ([Smith & Winkler 2006](https://www.gwern.net/doc/statistics/decision/2006-smith.pdf)) (S). The oracle is the cheapest config passing 4 of 5 traces, so it tends to sit where its per-trace pass probability p is only moderately high (I). Suppose a config meets every target on each independent trace with probability p. Then P(≥ 4 of 5) = p⁵ + 5p⁴(1 − p) (M, arithmetic).

| Per-trace pass probability p | 0.70 | 0.80 | 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| P(pass ≥ 4 of 5) | 0.528 | 0.737 | 0.919 | 0.977 | 0.999 |

An oracle at p ≈ 0.8–0.9 therefore passes the held-out traces only 74–92% of the time. Under a one-sided 95% Clopper–Pearson bound, one failure in five is consistent with a per-trace failure rate up to 0.66, and five of five with up to 0.45 (I, the notes' arithmetic). The 4-of-5 rule is a grading convention, not a reliability certificate, and the write-up must not call it one. Both changes in this report widen each config's per-trace p95 distribution, which moves more configs into the intermediate-p zone. Expect the oracle's held-out pass rate to fall and its identity to change more often between seed sets (I).

The rule should stay as it is (thesis A5, F). What changes is that its stability is measured, with **pre-registered metrics computed only on non-held-out seeds** (AGENTS.md rule 14, F).

**Pass rates.** Report the oracle's validation and held-out pass counts under v2 fixed-gap Poisson-MMPP and under the new model, side by side.

**Seed-set jackknife.** Re-solve the oracle on three alternative 5-seed oracle sets from a new "stability" `derive_seed` role. Report the share of tasks whose oracle GPU or config changes, and the max/min spread of the oracle's cost.

**Near-optimal flatness.** Report the number of configs within 5% of the oracle cost that also pass 4 of 5. A flat region makes `min(1, oracle ÷ agent)` forgiving; a brittle one is the problem case.

Peers do less. MLPerf fixes seeds announced four weeks before submission ([MLCommons rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)). ADRS repeats experiments three times and keeps feedback and evaluation trace sets separate ([ADRS](https://arxiv.org/html/2512.14806v4)). Agarwal et al. argue for interval estimates over point estimates from a few runs ([Agarwal et al.](https://arxiv.org/abs/2108.13264)) (S). None documents oracle stability under a k-of-n rule, so CapacityBench would set the standard (I).

### The lower bound stays valid if it uses the gap floor

The current bound is LB = price × max(min_containers × horizon, 0.8 × served_frac × n_min × latency(b)/b ÷ 1000), with b = `max_batch_size` and n_min the smallest measured arrival count over the oracle seeds ([oracle.py](../../../capacitybench/oracle.py), F). With per-container gaps, a batch of size b_i on container c costs h(b_i) + g_c of busy time. Total busy time is therefore at least Σ(h(b_i) + g_floor), which is at least n × (h(b) + g_floor)/b. That holds because h(b)/b is non-increasing (the existing profile check) and g_floor/b falls with b, so their sum is non-increasing too (I). **The rule is: replace latency(b) by h(b) + g_floor, where g_floor = 111 ms, the lower truncation bound — never the median or the mean.** A median-based bound would overstate the cost of a trace whose live containers all drew fast gaps. Pruning would then discard the true oracle, which is exactly what `test_pruned_equals_exhaustive` exists to catch (I).

The floor costs some pruning power: the per-item bound at b = 1 falls to 0.88 of its median-gap value on an A100 and 0.93 on a T4, and at b = 32 to 0.97–1.00 (M, arithmetic from the table above). Its effect on oracle wall time must be measured on the dev draw and recorded in thesis A8. An unbounded gap distribution would drive the floor toward zero and make the bound nearly useless, which is one more reason the truncation is part of the model, not a convenience (I).

The arrival change needs no new rule. The bound counts the *realised* arrivals of each oracle trace, so burstier traces change n_min and nothing else (I). Fail-fast stays exact too. Its p95, drop and idle aborts compare realised counts against the target inside the run ([sim.py](../../../capacitybench/sim.py), F), and each container's gap is known the moment it is created. The analytic baselines that call `interp_latency` should use the median gap and declare it, since they are baselines and not bounds (I).

Rule 8 then requires re-running `test_lower_bound_valid` and `test_pruned_equals_exhaustive` (F). Three tests should be added. The first is a property test: on fixture tasks with gap variance enabled, LB ≤ mean full-simulation cost for every passing config. The second is a golden-file test that v1 and v2 tasks grade byte-identically with the gap model off. The third is exhaustive equality on every task of the new frozen set, not a sample. That is offline compute at $0, and its wall time goes into A8.

## Validate predictive bands, and freeze every rule before the next Modal run

Sargent's validation framework says three things that apply directly. Agree "the decision-making approach and a minimum set of specific validation techniques" and the "acceptable range of accuracy" before development. Use confidence intervals or tests over graphs where possible. Compare under "several different sets of experimental conditions" ([Sargent, WSC 2015](https://www.informs-sim.org/wsc15papers/182.pdf)) (S). Trace-driven ("correlated inspection") validation pairs simulated and real outputs. Bootstrapping the simplest statistic "gives the correct type I error probability, and has relatively high power" ([Kleijnen, Cheng & Bettonvil 2001](https://ideas.repec.org/a/inm/ormnsc/v47y2001i11p1533-1538.html)) (S).

Once the gap is random, a simulated p95 is one draw from a distribution. Validation must therefore ask whether the measurement falls inside the simulator's predictive band, and the band may legitimately be wider than ±10% (I).

| Check | What runs | Pre-registered pass rule (I, proposed) | Cost |
|---|---|---|---|
| **R1. Arrival fit** | Grid fit of B on the fit half of the real day blocks | Chosen parameters recorded with the objective value; no later change | $0 |
| **R2. Arrival envelopes (Layers 1–3)** | ≥ 200 realism-role draws per band on the check half | ≥ 80% of windows inside the real p5–p95 on every core statistic, IDC-1s included. Coverage ≥ 0.70, with the interval no wider than 2× the real band on a log scale. Sub-second statistics (IDC at 10 and 100 ms, gap lag-1, sub-ms share) reported against per-band bands | $0 |
| **G1. Out-of-sample gaps** | Every us-west O3 or validation gap measured after the pre-registration (L40S and any re-runs) | All inside [111, 159]. Any outside triggers the bounds rule (widen to the new envelope) *before* any task is generated, disclosed | Already in the approved sweep |
| **G2. `wait_ms` confound** | One CPU container alternating `wait_ms` 10/100, 3 times | Within-container difference < 5 ms means no `wait_ms` term; otherwise one is added and disclosed | ≈ $0.1 |
| **P1. Per-host mechanism** | Single-container replay with the host's own handler table and its in-run gap; Poisson at 50% and 80% load | \|error\| ≤ 10% at both loads, as in the existing checks | ≈ $0.2 (T4) |
| **P2. Predictive band** | Same measured run, simulated with R = 50 gap draws from the fitted distribution | Measured p95 inside the simulated 5–95% band at both loads | $0 extra |
| **P3. Bursty condition** | A100 single container replaying a B trace (realism seed) at 50% and 80% load (about 16–27 req/s, inside B's scope) | P1 and P2 rules both met | ≈ $0.7 |
| **P4. Multi-container** | `min = max = 3` on L4, B traffic at 70% load | Measured p95 inside the band; reported. A failure points to routing (thesis A6), not to the tables | ≈ $0.8 |

The Modal items total about $2, so a $3 cap is reasonable (I, from booked validate-only costs of $0.15–0.21 per T4 run with the region multiplier (the v2 redesign lane progress log, not committed)). Each session ends with `scripts/modal_teardown.sh` and a `modal app list` check (AGENTS.md §7, F). P3 runs on an A100 on purpose. At 50% of T4 capacity, rerank-std arrives at about 3 req/s, which is below B's scope, so a T4 cannot test bursty arrivals (F, earlier validation rates; I). The previous T4 checks were pre-registered as point comparisons, so P2's band rule is a *change of rule*. It counts only if it is written down before the next measurement (I).

The pre-registration and disclosures follow the precedents above. Fix the techniques and tolerances in advance (Sargent), fix the seed discipline (MLPerf), keep feedback and evaluation sets separate (ADRS), and report intervals (Agarwal) (S for the precedents; I for the items).

| Item | Content | Where | When |
|---|---|---|---|
| Arrival model | Process; parameters after R1; fit data with source sha256 and day blocks; rate scope 10–100; > 87 req/s labelled extrapolated; one provider; structure possibly an upstream dispatcher artefact; LLM traffic used as a proxy for reranker traffic | Thesis A5 and A7; v2 prereg | Before R1 |
| Gap model | Truncated lognormal (131.6 ms, 0.07, [111, 159]); the nine source containers; us-west only; GPU-independence assumption; payload; no per-batch noise; per-host handler variation not modelled; `wait_ms` result from G2 | A5; A9 limitations | Before the remaining sweep sessions |
| Seed keying | Spawn keys (0–2 arrivals, 3 gaps); new "realism" and "stability" roles; `gap_sha256` field | A5; schema announcement (§5) | Before code merges |
| Lower bound | g_floor rule; the three new tests; exhaustive equality on the whole set; oracle wall time | A6; A8 | Before generation |
| Validation | R1–R2, G1–G2 and P1–P4 rules and costs, exactly as above | A8 | Before any Modal run |
| Sensitivity arms | Gamma k = 0.36 (vLLM-standard) and Poisson arrivals; gap fixed at the median and at 159 ms; optionally G4 per-batch noise | A7 | Before the full run |
| Stability metrics | Pass rates; three-set jackknife on stability seeds; near-optimal flatness; no rejection on held-out seeds | A8 and A9 | Before the full run |
| Directional hypotheses | Oracle cost rises under B and gap variance. The oracle shifts toward larger batches and more margin on fast GPUs. Held-out oracle pass rate falls. Model ranking can change, as H5 already proved sensitive to +45/90 ms of latency (F, dridteam commit 44d1631) | A7 | Before the full run |
| Versioning | New tag; v1 and v2 hashes untouched; changes to frozen files `sim.py` and `traffic.py` recorded as an owner amendment; `docs/explainer.md` flagged as out of step | A9 | At the freeze |

## Conclusion

The research turns "make traffic burstier" from a dial into a mechanism. The burstiness that matters for a batched endpoint is not overdispersion in general. It is tight clumps that a dispatcher releases about every 20 ms, followed by a regularity that pushes 1-s counts *back toward* Poisson, and both scale with rate. A generator tuned to one headline CV would create the wrong pressure at the wrong rates. It would overstate CV by up to about 1.45× at the 10–40 req/s where rerank-std tasks live, and double the 1-s count variance that decides `max_containers`. Because the fitted tick coincides with the grid's 20 ms `wait_ms`, this is not a realism footnote: the sub-second model can change which batching config is optimal, so the pre-registration should measure that directly.

The gap work leads to the same lesson the profile re-base did: fixed per-call costs reorder hardware. Variation in the gap, like its level, matters mainly on fast GPUs at small batches, and it turns the oracle from "provision for the average container" into "provision for the slow one you might get". That is the realistic decision, and keying draws by trace and container keeps it deterministic, paired across configs and invisible to the agent's load tests. What no amount of modelling settles is the evidence base: one provider's trace at 10–100 req/s, and nine containers in one region. A second high-rate per-request trace, or twenty more us-west containers at about $0.2 each, would do more for the credibility of both changes than further tuning.

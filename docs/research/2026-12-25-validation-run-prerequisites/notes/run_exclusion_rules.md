# Run-length-independent rules for excluding runs whose scheduling deviates from a FIFO dynamic-batching model

Scope: replacing the current extreme-value rule (exclude a run if slack = min_i U_i − max_i L_i < −2 ms, where [L_i, U_i] is the clock-offset interval that FIFO order implies for batch i). The rule is used to validate a FIFO/batching simulator against real GPU serving runs. Existing data: 4 runs of 120 s. Future runs: 600 s.

Source-reading note: Paxson (1998), Moon et al. (1998/1999), Maricq et al. (2018), Li et al. (2014) and Marouani & Dagenais (2008) were read from full text, extracted locally with pdftotext. MLPerf rules and RFC 5905 were read from their primary text. Zhang et al. (2002) and Veitch et al. (2004) were seen only as abstracts or index pages. Each is flagged where it is used.

---

## 1. How measurement communities estimate clock offset and skew from bounded one-way constraints, and make the estimate robust to violating samples

### Takeaway
The classic one-way-delay literature treats offset and skew estimation as fitting a line to a lower envelope (minimum filtering, LP "line under all points", convex hull). Those hard-envelope methods are exactly as fragile to a single violating sample as our min/max slack. The robustness devices the literature actually uses are: de-noise by taking minima over windows, fit a slope with a robust estimator, apply rank or probability tests (Paxson's cumulative-minima test), and re-check self-consistency after the skew is removed. NTP instead keeps the minimum-delay sample of a short sliding window. None of these is a fixed tolerance on a global min/max.

### Cited Findings
- **Paxson's setting.** Paxson calibrates one-way transit times (OTTs) between two unsynchronised clocks using forward and reverse paths. He first "de-noise[s]" OTTs by selecting the minimum value observed during an interval, on the grounds that network noise only ever adds delay. — [Paxson, SIGMETRICS 1998, "On Calibrating Measurements of Packet Transit Times"](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf)
- **Line fits failed for skew.** Least-squares fitting to de-noised OTTs "fails to provide solid skew detection ... All it takes is one period of elevated queueing at either end of a connection to throw off the fit." Robust fitting with the median of all pairwise slopes (Theil–Sen style, citing Hoaglin, Mosteller & Tukey 1983) also gave false positives and false negatives "due to queueing fluctuations", so Paxson wanted "an even more robust technique". — [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf)
- **Cumulative-minima test.** Paxson's chosen method is a rank test. Under independence, a point is a new cumulative minimum with probability 1/n. A skew candidate needs a probability below 10^-3 (which rules out fewer than 7 points, since 1/7! ≈ 1.4·10^-4), or points "tightly clustered" around a robust trend line. "Tightly clustered" means an inter-quartile range of distances to the line no larger than max(joint clock resolution, 1 ms). — [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf)
- **Self-consistency re-check.** After removing skew, tcpanaly re-analyses the trace. If skew is still detected, "either its initial assessment ... was wrong, or the skew was not linear". It flags the case and refrains from further timing analysis. This self-consistency test "failed less than 2% of the time". — [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf)
- **Removing outlier clocks by median offset.** To find well-synchronised hosts, Paxson clustered clocks by the median absolute relative offset and iteratively removed outliers. For data set N1 he removed 8 clocks; the remainder all had median offsets < 1.25 s. For N2, removing 7 outliers left 24 clocks with median offsets below 250 ms. — [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf)
- **Moon, Skelly & Towsley: the LP method.** The LP finds a line that "lies under all the data points, but as closely to them as possible". Constraint: every skew-corrected delay must be ≥ 0. Objective: minimise the sum of the vertical distances between the line and all points. They claim O(N) time and an error margin "independent of the magnitude of the skew". — [Moon, Skelly & Towsley, UMass TR 98-43 (INFOCOM 1999)](https://web.cs.umass.edu/publication/docs/1998/UM-CS-1998-043.pdf)
- **Moon et al.'s comparison.** Linear regression "is not robust in the presence of outliers" and "fails miserably" on a congested trace: it reverses the sign of the trend. The piecewise-minimum method mistakes a congestion period for skew. The LP and Paxson's method both recovered the skew. Simulations used 600 or 3,000 packets, at 20 ms spacing (12 s to 1 min) or 1 s spacing (10 min to 1 h). — [Moon et al. TR 98-43](https://web.cs.umass.edu/publication/docs/1998/UM-CS-1998-043.pdf)
- **Convex hull.** Zhang, Liu & Xia estimate and remove relative skew by computing convex hulls of the delay points, claiming advantages over regression and LP. They give linear-time algorithms that detect clock resets and fit the best skew lines between them, and an extension for an NTP-disciplined clock. Only the abstract was read. — [Zhang, Liu & Xia, INFOCOM 2002](https://doi.ieeecomputersociety.org/10.1109/INFCOM.2002.1019257)
- **NTP's offset estimate.** Offset θ = ½[(T2−T1)+(T3−T4)] and delay δ = (T4−T1)−(T3−T2) (§8). The clock filter keeps the last 8 samples, sorts them by delay and takes the lowest-delay sample as "the best sample, but it might be old" (§10). — [RFC 5905](https://www.rfc-editor.org/rfc/rfc5905.txt)
- **NTP's error budget.** RFC 5905 defines the synchronisation distance as Λ = ε + δ/2 (§4), which is the half-round-trip error bound. — [RFC 5905](https://www.rfc-editor.org/rfc/rfc5905.txt)
- **RADclock.** Veitch, Korada & Pásztor build a TSC-based clock calibrated from NTP timestamps. Against a GPS reference, it reaches a median absolute error of about 30 µs with a nearby stratum-1 server. Abstract only. — [Veitch et al., IMC 2004](https://infoscience.epfl.ch/record/110272)

### Inferences
- **Our slack is the LP feasibility margin.** [L_i, U_i] bounds the offset θ. The current slack min U − max L is the "line under all points / over all points" feasibility margin with the slope fixed at 0. So it inherits the LP's one-point fragility, and it does not fit skew at all.
- **Paxson's lesson carries over.** Envelope methods are right for estimating θ (minima are the informative samples). Deciding whether the model is violated needs a statistic that is not a single extreme: a rank or probability test, a share of points, or a re-check after detrending.
- **Moon's objective suggests a soft version for our case.** Minimising the summed distances to the envelope can be adapted: minimise the total violation Σ_i max(0, L_i − θ(t_i), θ(t_i) − U_i). This hinge-loss LP has hard feasibility as a special case and degrades gracefully when a few batches violate.

### Gaps
- I could not read the full Zhang–Liu–Xia paper, so its exact robustness properties (for example, how one point below the true envelope affects the hull) are unverified.
- I found no paper that treats the two-sided case ("offset must lie in [L_i, U_i]" from an ordering constraint, rather than delay ≥ 0) with an explicit tolerance for k violators. The trimmed or k-violation formulation recommended below is my adaptation, not a cited method.

---

## 2. Should the check allow linear clock skew? Typical drift over 10 minutes

### Takeaway
Yes. Relative frequency errors of 1 to tens of ppm are normal even for NTP-era hosts, and 10–30 ppm over 600 s is 6–18 ms of offset drift. That is several times the current 2 ms tolerance. Frequency is, however, very stable over a session of minutes to hours, so a single linear skew term is the right model. Clock steps or slews need a separate check.

The four existing runs already show the signature of drift. In runs 3 and 4 both 60 s halves are feasible on their own, but their offset intervals are disjoint.

### Cited Findings
- **NTP's design assumption.** RFC 5905 assumes a frequency tolerance PHI = 15 ppm ("typically 15 ppm", §4; 15e-6 in the code skeleton). Dispersion grows by about 1.3 s/day at that rate (§9.2). The step threshold STEPT is 125 ms, the stepout interval WATCH is 900 s, and the panic threshold is 1000 s (Figure 27). Offsets below STEPT are slewed, not stepped. — [RFC 5905](https://www.rfc-editor.org/rfc/rfc5905.txt)
- **1990s Internet hosts.**
  - Data set N1: 13% of trace pairs (295/2,335) showed relative skew. Data set N2: 3% (487/15,492).
  - Median skew magnitude was ~0.023% (230 ppm) in N1 (mean 0.035%) and ~0.011% (110 ppm) in N2 (mean 0.016%), after removing broken clocks.
  - A 0.9% skew produced ~70 ms of OTT change in an 8 s connection.
  - Clock adjustments appeared in 1.5% (N1, 36/2,335) and 0.8% (N2, 128/15,492) of pairs, with median size "on the order of 10–20 msec".
  - Some adjustments were made "via temporary skew", that is slewing.

  — [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf)
- **A 1998 trace.** Moon et al.'s Trace 1 shows an increasing delay trend of about 100 ms over 70 minutes, which they attribute to skew. That is ≈ 24 ppm by my arithmetic (0.1 s / 4,200 s). — [Moon et al. TR 98-43](https://web.cs.umass.edu/publication/docs/1998/UM-CS-1998-043.pdf)
- **Crystal stability within a session.** "Values of 1ppm ... are typical for computer grade crystals (1µs every second or 0.6s per week)." CPU clock frequency fell by ~150 Hz per °C (Pentium II 350 MHz). The frequency "may remain fairly stable over a tracing session (which may last anything from a few seconds to a few hours)" and "exhibited an excellent stability even over several days". Short-term variation came mostly from interrupt latency, which "does not accumulate over time". — [Marouani & Dagenais 2008](https://www.dorsal.polymtl.ca/files/publications/marouani-2008.pdf)
- **Unverified figures.** A secondary summary in search results says PC oscillators vary "on average by only 0.1 ppm", and an unattributed survey of ~20,000 NTP hosts reports a median frequency error of 78 ppm. Neither was verified at primary source; see Gaps. — [CACM 2010, Veitch et al., "Principles of robust timing over the Internet"](https://cacm.acm.org/magazines/2010/5/87261-principles-of-robust-timing-over-the-internet)
- **Disabling NTP during measurement.** "Tales of the Tail" timestamps with one host's system clock and disables NTP "to avoid measurement errors arising from time updates". — [Li, Sharma, Ports & Gribble, SoCC 2014](https://www.comp.nus.edu.sg/~lijl/papers/latency-socc14.pdf)
- **Reconciling the two kinds of figure.** The figures above are consistent once two quantities are separated. Absolute frequency error is the constant skew between two hosts: 1 to 100+ ppm. Frequency stability is how much that skew changes during a run: ~0.1 ppm or better. A constant-skew (linear) model is therefore adequate for 10 minutes, unless NTP slews or steps the clock during the run. — [Marouani & Dagenais 2008](https://www.dorsal.polymtl.ca/files/publications/marouani-2008.pdf); [RFC 5905](https://www.rfc-editor.org/rfc/rfc5905.txt)

### Inferences
These are my own calculations from the numbers in the brief. I do not have the per-batch data.

- **Runs 3 and 4 show disjoint intervals.** Whole-run slack is min(U1,U2) − max(L1,L2).
  - Run 3: halves +0.64 and +0.11 ms, whole −1.74 ms. The two half-window feasible intervals are each non-empty but separated by a 1.74 ms gap.
  - Run 4: halves +0.79 and +0.73 ms, whole −0.64 ms. The gap is 0.64 ms.
  - That is what a moving offset (skew or a slew) produces, not a FIFO violation inside either half.
- **Implied drift rates.** The binding batches are between 0 and 120 s apart.
  - Run 3: at least 14.5 ppm if they are 120 s apart, ~29 ppm if ~60 s apart.
  - Run 4: at least 5.3 ppm (120 s apart), ~11 ppm (~60 s apart).
  - These are squarely in the typical range above.
- **Runs 1 and 2 bind inside the first half.** The whole-run slack equals the first-half slack (−0.49 and −0.64 ms), so the binding constraints lie inside the first 60 s. That points to a few early batches, such as a start-up transient, rather than drift. A share-based rule would tolerate a handful of such batches; inspect which batches they are.
- **Consequence for 600 s runs.** At 5–30 ppm, a 600 s run accumulates 3–18 ms of offset drift. Without a skew term, the current −2 ms rule would exclude most or all 10-minute runs regardless of FIFO validity.
- **Illustrative simulation (not evidence about the real system).** I ran a toy model: 10 batches/s, per-batch timestamp jitter N(0, 0.15 ms), interval half-widths Exp(mean 1.5 ms). Script: a throwaway `sim_excl.py`, run with argument 0.15; it is not kept in the repository.
  - With no skew, the median global slack eroded only slowly with length: −0.57, −0.65 and −0.81 ms at 60, 120 and 600 s. That is extreme-value growth in log n.
  - At 10 ppm it went −0.87, −1.47, −6.28 ms, and P(slack < −2 ms) rose from 0.000 at 60 s to 1.000 at 600 s.
  - At 30 ppm, P(slack < −2 ms) was 0.25, 1.00 and 1.00 at 60, 120 and 600 s.
  - The skew-detrended share of batches more than 2 ms off the fit stayed ≈ 0 (99th percentile ≤ 0.0002) at every length and skew.
- **Fit the skew, but constrain it.** Bound |δ| (for example ≤ 100 ppm), and test linearity Paxson-style: refit per sub-window and check that the per-window slopes or offsets agree. That way a genuine scheduling drift is not absorbed silently into "skew".
- **Better: remove the offset problem.** If the server logs its own request-receipt time, arrival and batch-start share one clock and FIFO can be checked with no offset at all. This is the single-clock approach of Li et al. Alternatively, read a non-slewed clock during runs (for example, Linux CLOCK_MONOTONIC_RAW; that choice is mine and not cited).

### Gaps
- No primary source found for modern cloud VMs or containers (such as Modal GPU hosts, chrony-disciplined to a provider time service). Neither residual frequency error over 10 minutes nor slew-rate settings were found.
- The 0.1 ppm stability figure and the 78 ppm median-frequency-error survey were not read at primary source.
- I don't know which clock APIs the client and server use (wall clock vs monotonic, whether NTP slews them), so I can't say whether a mid-run slew is likely.

---

## 3. Statistical principles: outlier rules whose rate depends on n, and the alternatives

### Takeaway
A rule on a sample extreme (min or max of n per-batch margins) with a fixed threshold has a false-exclusion probability of 1 − (1 − p)^n. That probability tends to 1 as n grows whenever each batch has any probability p > 0 of a small violation, and for Gaussian-like noise the extreme drifts by about σ√(2 ln n). Rules with a fixed rate are built from a share of violations, a quantile or a robust location (median, trimmed or Hodges–Lehmann). Their false-exclusion rate stays bounded, or shrinks, as n grows. A binomial or Clopper–Pearson bound on the share, as in MLPerf's early-stopping rule, gives a guarantee that holds at every n.

### Cited Findings
- **Hodges–Lehmann.** The estimator is the median of the n(n+1)/2 pairwise (Walsh) averages. Its breakdown point is 0.29, so it stays bounded with nearly 30% contamination. Under normality it is "nearly as efficient as the sample mean". — [Wikipedia: Hodges–Lehmann estimator](https://en.wikipedia.org/wiki/Hodges%E2%80%93Lehmann_estimator)
- **MLPerf's early-stopping criterion.** It is an n-aware binomial rule. Given tail percentile p, tolerance d and confidence c, a run passes if F(t; h+t, 1−(p−d)) ≤ 1−c, where t is the count of over-latency queries, solved by binary search. MLPerf uses d = 0 and c = 0.99. The stated purpose is that the penalty "counteracts the increased variance inherent to runs with few queries". Reference point: 90th percentile at 99% confidence with a 0.50% margin needs 23,886 inferences, rounded to 3·2^13 = 24,576. — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **Nonparametric statistics for performance data.**
  - Maricq et al. reject normality with Shapiro–Wilk for 710 of 713 configurations (over 99%), and recommend nonparametric statistics, "unless normality can" be confirmed.
  - They use the median with order-statistic confidence intervals. The ranks are ⌊(n − z√n)/2⌋ and ⌈1 + (n + z√n)/2⌉, with z = 1.96 for 95%.
  - They test stationarity with the Augmented Dickey–Fuller test, because CIs assume a stationary distribution.

  — [Maricq et al., OSDI 2018](https://www.usenix.org/system/files/osdi18-maricq.pdf)
- **Rank tests beat line fits for skew.** Paxson's cumulative-minima test uses a known null probability (1/n per new minimum) rather than a raw extreme. — [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf)

### Inferences
These are standard results; no single source was fetched for them.

- **Why the min/max rule scales with n.** If each batch independently violates by more than τ with probability p, then P(min-rule fires) = 1 − (1−p)^n.
  - With p = 10^-4, that is 11% at n = 1,200 (120 s at 10 batches/s) and 45% at n = 6,000 (600 s).
  - If per-batch bound noise is Gaussian with scale σ, the expected extreme grows like σ√(2 ln n). So even with zero skew, the slack distribution moves left as runs lengthen. The simulation above shows this (−0.57 → −0.81 ms).
- **Share-of-violations rule.** Exclude if the share of batches with violation > τ exceeds p_max. When the true per-batch rate p_true < p_max, Hoeffding gives P(false exclusion) ≤ exp(−2n(p_max − p_true)²), which falls with n. With a one-sided binomial test at level α (exclude only if the lower 1−α Clopper–Pearson bound exceeds p_max), the false-exclusion rate is ≤ α at every n whenever p_true ≤ p_max. That is the run-length-independent guarantee requested.
- **Per-batch quantile rule.** Take the q-quantile of signed margins (for example the 1st percentile of min(U_i − θ̂(t_i), θ̂(t_i) − L_i)) and compare it with −τ. This is equivalent to a share rule with p_max = q. Its sampling variance shrinks with n instead of its expectation drifting.
- **Robust location rules** (median or Hodges–Lehmann of margins) are very stable. But they detect only wholesale violation, not a minority of reordered batches, so they suit a secondary check better than the primary one.
- **The one thing to give up.** No fixed-rate rule can catch a single genuine reorder in a long run without also tolerating a single timestamp glitch. The tolerance p_max must be chosen as a substantive statement, such as "up to 0.5% of batches may disagree with FIFO by more than τ", and pre-registered.

### Gaps
- I did not fetch an extreme-value-theory text (for example Gumbel, or Leadbetter, Lindgren & Rootzén) for the σ√(2 ln n) rate. It is stated from standard theory, not a fetched source.
- Hodges–Lehmann efficiency figures (0.955 under normality is the textbook value) were not confirmed at a primary source; Wikipedia only says "nearly as efficient".

---

## 4. How systems benchmarks define and exclude invalid runs, and whether the rules are fixed in advance and independent of run length

### Takeaway
MLPerf Inference is the clearest precedent. Validity criteria are fixed in the published rules before runs: a minimum duration of 600 s, a minimum query count, fixed seeds announced in advance, and a binomial early-stopping test on the tail-latency share. The tail criterion is explicitly n-aware: it penalises short runs and does not penalise long ones. There is no rule for excluding individual runs after the fact. The academic methodology papers recommend nonparametric, stationarity-checked statistics. They compare measurements against an idealised queueing model, but report deviations rather than exclude runs.

### Cited Findings
- **MLPerf durations.** The Server, Single-stream and Multistream scenarios use a 600 s duration; Offline uses at least 24,576 samples. Submitters may run longer "to decrease the effect of the early stopping penalty". — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **MLPerf run conditions.**
  - A run whose percentile latency is worse than target "will never terminate successfully".
  - LoadGen "errors if all queries fail to complete".
  - "All random numbers must be based on fixed random seeds"; the seeds "will be announced four weeks before the benchmark submission deadline".
  - One run per scenario. "Replicability is mandatory. Results that cannot be replicated are not valid results."
  - The rules document contains no provision for excluding individual runs; the only "exclusion" language concerns audit selection.

  — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **LoadGen logs** report per-run validity checks, for example "Min duration satisfied : Yes" with min_duration 600000 ms (a vendor reproduction log). — [AMD ROCm MLPerf v5.0 reproduction](https://rocm.blogs.amd.com/artificial-intelligence/reproducing-amd-mlperf-inference-submission/README.html)
- **Maricq et al.'s study.** Nearly 900,000 data points from 835 servers over ~10 months. They recommend nonparametric CIs, testing normality and stationarity, and enough repetitions for tight CIs. CONFIRM is a resampling-based tool that estimates how many repetitions are needed. — [Maricq et al., OSDI 2018](https://www.usenix.org/system/files/osdi18-maricq.pdf)
- **Li et al.'s queueing baseline.** They derive an "ideal" latency distribution by simulating an M/D/c queue with deterministic service time, and compare measured distributions with it. Measured medians were similar to ideal, but measured 99th percentiles were "10–1000× the ideal latencies". Timestamps were NIC-to-NIC on a single server clock with NTP disabled. Headline: Memcached at 80% utilisation went from 14 ms to 32 µs at the 99.9th percentile once interference sources were fixed. — [Li et al., SoCC 2014](https://www.comp.nus.edu.sg/~lijl/papers/latency-socc14.pdf)

### Inferences
- **Precedent to copy.** MLPerf's pattern is to fix the criterion and its parameters in public rules before any runs, and to make the latency criterion a binomial test whose false-failure probability is controlled at c = 0.99 for any query count. This is the closest precedent to the rule needed here.
- **Li et al.'s model-vs-measurement design** is the closest methodological analogue to validating a FIFO/batching simulator. They avoid clock-offset issues entirely with single-clock timestamps.

### Gaps
- **AIPerf (NVIDIA)** run-validity and exclusion rules were not researched in the call budget.
- **No explicit run exclusion in Maricq.** I found no explicit run-exclusion rule in Maricq et al. One passage mentions data "that are outliers removed", but its context was not checked.
- **Neither paper pre-registers.** No source found for either paper stating pre-registered exclusion criteria.
- **LoadGen internals.** The exact LoadGen source conditions that set "INVALID" were not read.

---

## 5. How to size such a rule offline on existing data before registering it

### Takeaway
Size the tolerances from the physical error budget (timestamp resolution, logging jitter, plausible skew range), not from four runs' extremes. Then use the four runs, cut into sub-windows, for three checks: that the chosen statistic does not trend with window length; that all four runs pass; and that synthetic FIFO violations injected into them are detected. Extrapolate to 600 s with a model-based or block bootstrap. Register the rule, its parameters and the analysis code before the first 10-minute run.

### Cited Findings
- **Resampling to plan repetitions.** Maricq et al. use resampling (CONFIRM) to estimate how many repetitions are needed for a target CI width, instead of parametric formulas. They check stationarity (ADF) before trusting CIs. — [Maricq et al., OSDI 2018](https://www.usenix.org/system/files/osdi18-maricq.pdf)
- **Sizing from the physical floor.** Paxson sized his "tightly clustered" tolerance from the physical floor, max(clock resolution, 1 ms). He validated detectors by hand-inspecting flagged cases (false positives) and random unflagged traces (false negatives). — [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf)
- **Fixing criteria in advance.** MLPerf fixes criteria, seeds and durations in advance, and announces seeds four weeks before submission. — [MLPerf Inference rules](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)

### Inferences
1. **Sub-window stability check.** Recompute the candidate statistic on non-overlapping windows of 30, 60 and 120 s (and on random contiguous windows) in each run. A valid run-length-independent statistic shows no monotone trend in length. The current min/max slack shows one by construction: whole-run values are never above the half-window values.
2. **Explain the existing failures.** Fit (θ, δ) on each 120 s run and check that the fitted skew reconciles the disjoint half-window intervals of runs 3 and 4, at an implied 5–30 ppm. For runs 1 and 2, list the batches that bind in the first 60 s.
3. **Null distribution of the share.** Pool the detrended per-batch residuals from all four runs (thousands of batches, even though there are only 4 runs). Estimate p̂ = share with violation > τ, and its 95% Clopper–Pearson upper bound. Set p_max well above that bound, for example ≥ 3×.
4. **Extrapolate to 600 s.** Use a parametric bootstrap. Simulate 600 s runs with δ drawn from the observed range (plus a margin up to ~30 ppm), and resample residuals in contiguous blocks, a moving-block bootstrap that keeps autocorrelation. Report the false-exclusion rate at 60, 120 and 600 s; it should be flat or falling.
5. **Power.** Inject synthetic non-FIFO events into the real runs: swap the service order of adjacent batches, or move one request to a later batch. Measure the detection probability per injected event and per run. Choose τ and p_max to reach a stated power, for example a run with ≥ 1% reordered batches is flagged with probability ≥ 0.9.
6. **Register.** Fix the statistic, τ, p_max, α, the skew bound, the window length and the code commit before the 10-minute runs. Keep the old min/max slack as a reported secondary diagnostic only.
7. **Caveat.** Four runs cannot estimate a run-level false-exclusion rate below ~25% resolution. All run-level claims must rest on the batch-level model plus the bootstrap, not on the run count.

### Gaps
- None of the cited sources sizes a FIFO-consistency rule specifically; steps 1–7 are my synthesis from general practice.
- I don't know the batch rate per run, so I can't compute n or the concrete Clopper–Pearson bounds.

---

## 6. Recommended rule for this setting

### Takeaway
Replace "min U − max L < −2 ms" with a **skew-fitted share-of-violations rule backed by a binomial bound**. Fit a constant-skew offset line θ(t) = θ0 + δ·t by an LP that minimises total violation. Count the batches whose FIFO interval misses the line by more than τ. Exclude the run only if a one-sided binomial test shows that the violating share exceeds a pre-registered p_max. Add a sub-window linearity check that flags steps or slews for manual review.

Under this rule the false-exclusion probability is at most α at any run length when the true per-batch glitch rate is ≤ p_max, and it falls with run length when the true rate is below p_max. Sizes are below.

### Cited Findings
- **Linear skew and robust fitting.** Paxson (robust fitting, self-consistency re-check), Moon et al. (LP envelope fit, error independent of skew) and Zhang et al. (convex hull with reset detection). — [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf); [Moon et al. TR 98-43](https://web.cs.umass.edu/publication/docs/1998/UM-CS-1998-043.pdf); [Zhang et al. 2002](https://doi.ieeecomputersociety.org/10.1109/INFCOM.2002.1019257)
- **Typical skews.** 15 ppm NTP design tolerance, ~24 ppm in a 1998 trace, 110–230 ppm medians on 1990s hosts, and stable frequency within a session. — [RFC 5905](https://www.rfc-editor.org/rfc/rfc5905.txt); [Moon et al.](https://web.cs.umass.edu/publication/docs/1998/UM-CS-1998-043.pdf); [Paxson 1998](https://www.eecis.udel.edu/~mills/fractal/p11-paxson.pdf); [Marouani & Dagenais 2008](https://www.dorsal.polymtl.ca/files/publications/marouani-2008.pdf)
- **Binomial, n-aware validity rule fixed in advance.** — [MLPerf early stopping](https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc)
- **Single-clock timestamping as the cleaner design.** — [Li et al. 2014](https://www.comp.nus.edu.sg/~lijl/papers/latency-socc14.pdf)

### Inferences (the recommendation)

**Statistic.**
1. For batch i, with server-side time t_i (batch start) and FIFO-implied bounds [L_i, U_i] (ms), define the violation at (θ0, δ) as v_i = max(0, L_i − θ0 − δ·t_i, θ0 + δ·t_i − U_i).
2. Fit (θ̂0, δ̂) = argmin Σ_i v_i subject to |δ| ≤ δ_max. This is a 2-variable LP: Moon et al.'s objective with a hinge on both sides. It equals hard feasibility when the run is clean, and is not dragged by a few violators. A deterministic alternative with the same intent is to maximise the k-th smallest margin.
3. Primary statistic: the violation share q = (1/n)·#{i : v_i > τ} at the fit.
4. Diagnostics to report, not to exclude on:
   - δ̂ in ppm;
   - the detrended slack min_i (U_i − θ̂(t_i)) − max_i (L_i − θ̂(t_i)), which is the old statistic after skew removal;
   - the median of the signed margins.

**Threshold logic.**
- Exclude the run if the one-sided lower 99% Clopper–Pearson bound on the violation share exceeds p_max. That is α = 0.01, matching MLPerf's c = 0.99. Equivalently, use a binomial test of H0: p ≤ p_max.
- Suggested starting values, to be confirmed by the sizing steps:
  - **τ = 2 ms.** This keeps the current tolerance meaning; τ should be at least the physical timestamp error budget.
  - **p_max = 0.5%–1% of batches.**
  - **δ_max = 100 ppm.**
- **Flag for manual review, without auto-excluding, if any of these holds:**
  - **(a)** |δ̂| > 50 ppm;
  - **(b)** per-window refits on fixed 60 s windows give offsets that deviate from the global line by more than τ in any window, which points to a step or slew (Zhang et al.'s reset case, Paxson's adjustments);
  - **(c)** the violators cluster in time, for example all in the first 60 s, as runs 1 and 2 suggest.
- Using fixed 60 s windows keeps the linearity check's per-window behaviour independent of total run length.

**Skew.** Yes, fit it.
- The runs 3 and 4 data imply about 5–30 ppm.
- Over 600 s that is 3–18 ms, so without a skew term the old rule would exclude essentially every 10-minute run.
- Frequency stability over minutes is good, so one linear term is enough. Steps and slews are caught by the windowed check, not absorbed.
- If the logging can be changed, record the server's own request-receipt timestamp, so FIFO is checked on a single clock and the offset problem disappears. Failing that, pin both hosts to a non-slewed clock during runs.

**Sizing on the four existing runs.** Follow the seven steps in section 5:
1. Check that the statistic shows no trend over 30, 60 and 120 s windows.
2. Confirm that the fitted δ reconciles the disjoint half-intervals of runs 3 and 4.
3. Estimate the pooled per-batch violation share and its Clopper–Pearson upper bound, and set p_max at least 3× that bound.
4. Run a block bootstrap to 600 s across δ ∈ [0, 30] ppm to confirm that the false-exclusion rate is flat or falling.
5. Inject synthetic reorders to pick τ and p_max for the target power.
6. Register everything before the 10-minute runs.
7. All four existing runs should pass the new rule. If one doesn't, investigate before registering; don't tune the threshold to make it pass.

**Expected false-exclusion behaviour as run length grows.**
- **Old rule.** It tends to 1: 1 − (1−p)^n for per-batch glitches, plus linear drift growth.
- **New rule, glitch rate at or below p_max.** If the true per-batch glitch rate p_true ≤ p_max, the false-exclusion probability is ≤ α = 1% at every n.
- **New rule, glitch rate below p_max.** If p_true < p_max, it falls roughly as exp(−2n(p_max − p_true)²). Going from 120 s to 600 s (5× n) makes false exclusions rarer, not more frequent.
- **Price: sensitivity is a share, not a single event.** A run with a genuine minority of non-FIFO batches below p_max is not excluded. That tolerance must be stated in the pre-registration, and the simulator-validation claim should be phrased accordingly (for example, "≥ 99% of batches consistent with FIFO within 2 ms").
- **Skew.** Fitting skew removes the linear-in-T drift term. The only residual run-length dependence is in the diagnostic detrended min/max slack, whose extreme-value erosion grows like √(ln n). In the toy simulation it went from −0.57 ms at 60 s to −0.81 ms at 600 s, which is why it is reported but not used to exclude.

### Gaps
- The recommended LP and share rule is a synthesis. No cited source applies exactly this test to FIFO batch-order bounds.
- The concrete p_max, τ and δ_max values need the per-batch data from the four runs (n, residual distribution), which I didn't have.
- I don't know the clock discipline (chrony or ntpd, slew limits) on either host, which decides how likely mid-run slews are.

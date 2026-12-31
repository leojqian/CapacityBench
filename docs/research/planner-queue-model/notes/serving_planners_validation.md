# How ML-serving planners analytically plan batched GPU deployments for latency SLOs, and how to validate an analytic model against a simulator

Method note: primary PDFs were downloaded and text-extracted (pdftotext) for Nexus, BATCH, Clockwork, INFaaS, MArk, Clipper, Shepherd, AlpaServe, DeepBAT, Inoue (arXiv 1912.06322) and Sargent (WSC 2010). Quotes and formulas below come from those texts. Cocktail, Morphling, SMSS, DynamoLLM and Jiagu were covered only through search snippets or not at all (see Gaps). Law's textbook was not reached (the WSC PDF I tried returned 404).

## Q1. Which serving planners model a batch server's tail latency analytically, and with what formula?

### Takeaway
Only a few planners use a real analytic latency model:
- **Nexus** uses a deterministic worst-case rule: latency = 2·ℓ(b) at saturation, and duty cycle + ℓ(b) below saturation.
- **BATCH** uses a CTMC/matrix-exponential model of the batching buffer, with a size-or-timeout trigger and MMPP/MAP arrivals. It gives a full latency CDF, but it has no server-side queueing because each batch gets its own serverless function.
- **Inoue (2019/2021)** gives a closed-form upper bound on mean latency, with queueing, for a work-conserving batcher with linear batch time.
- **MArk** notes that the right model would be an M/D/c queue, says it has no closed form, and falls back to a deterministic constraint.

Clipper and Clockwork do not use queueing models. Clipper uses AIMD feedback (with quantile regression as an alternative), and Clockwork relies on very accurate per-action predictions. AlpaServe uses an M/D/1 analysis only to motivate its design, and plans with a discrete-event simulator.

### Cited Findings
- **Nexus (SOSP'19), batch latency model.** Batch latency is linear: "batch_lat(b) = αb + β" (Eq. 1). — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- **Nexus, the 2× rule (Sec. 4.1).** "the batch execution cost for a given task type cannot exceed half of the task's latency SLO; a task that missed being scheduled with a batch would be executed as part of the next batch, and thus its latency would be twice the batch execution cost." — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- **Nexus, large sessions.** "With a batch size b, the worst case latency for any given request is 2ℓ(b) … batch size B_i [is] the maximum value for b that meets the constraint 2ℓ(b) ≤ L_i". — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- **Nexus, residual (sub-GPU) load.** At rate r_i, the time to collect b inputs is the duty cycle d = b/r_i, and "the worst case latency is d + ℓ(b)", giving the constraint "d + ℓ(b) = b/r_i + ℓ(b) ≤ L_i" (Eq. 2). With several models sharing a GPU, the worst case becomes "the sum of the duty cycle and the batch execution cost for that task type". — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- **Nexus, simulation of drop policies.** Nexus used simulation, not analysis, to evaluate drop policies under "uniform and Poisson arrivals with the mean request rate set to 90% of the optimal throughput". Lazy dropping (Clipper-style) "performs poorly for Poisson distributions when α is small and β is correspondingly high". Its early-drop policy reached "up to 25% higher throughput than lazy drop" when 99% of requests had to meet the SLO. The headline result: a 100-GPU deployment "violates latency SLOs on 0.27% of requests". — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- **BATCH (SC'20), model choice.** BATCH chose "an analytical approach as opposed to simulation or regression" because "analytical models are significantly lightweight, i.e., they do not require extensive repetitions to obtain results within certain confidence intervals as simulation does". — [BATCH](https://par.nsf.gov/servlets/purl/10206149)
- **BATCH, trigger and Poisson case.** A batch is dispatched "as soon as either the maximum number (batch size) of requests is collected or timeout expires", and the timeout starts when the first request arrives. For Poisson arrivals:
  - Batch-size distribution: π(T) = π(0)e^{QT}, which gives π_k(T) = (λT)^k e^{−λT}/k! for k < B−1, with the remaining mass at k = B−1 (Eqs. 5–7).
  - Probability that a request is in a batch of size k+1: ρ_k = (k+1)π_k / Σ(i+1)π_i (Eq. 8).
  - Latency CDF F_R(t) is piecewise (Eq. 9). The minimum latency is S_1 + T. Within (S_k, S_k + T) the wait is assumed uniform on [0, T]. A full batch dispatches after τ = (B−1)/λ (Eq. 10).
  - The model "may lead to model inaccuracies" when T is much larger than S_{k+1} − S_k.
  - MMPP(2) and MAP(2) arrivals are handled by changing the initial vector and τ (Eqs. 11–15).
  - Service time is assumed deterministic per batch size; a cited prior work and BATCH's own measurements support this. — [BATCH](https://par.nsf.gov/servlets/purl/10206149)
- **BATCH, optimisation.** BATCH minimises cost subject to "P_i ≤ SLO" (a percentile latency) by "exhaustive search within a space that is quickly built by the analytical model", and picks a configuration "in less than 10 seconds". — [BATCH](https://par.nsf.gov/servlets/purl/10206149)
- **Inoue, "Queueing Analysis of GPU-Based Inference Servers with Dynamic Batching: A Closed-Form Characterization".**
  - Model: single-server batch-service queue with Poisson arrivals, a work-conserving batcher (takes everything waiting, no timeout), infinite maximum batch size, and deterministic linear batch time τ[b] = αb + τ0. The linear fit had R² ≈ 0.9999 on measured GPU data.
  - Theorem 2 bounds the mean latency: E[W] ≤ min(φ0, φ1), with φ0 = (α+τ0)/(2(1−λα)) · (2 + λα + λτ0 + 2λ²ατ0)/(1+λα) and stability ρ = λα < 1.
  - The bound is "quite good approximation to the exact value of the mean latency", including for finite maximum batch size, and it was compared against an MLPerf-based real server.
  - It is a mean, not a tail. — [Inoue, arXiv 1912.06322](https://arxiv.org/abs/1912.06322)
- **MArk (ATC'19).** Provisioning "can be formulated as a compilation of queueing system, where instances of each type are modeled as an M/D/c queue with deterministic processing time and the predicted request arrival rate. However … this problem has no closed-form solution even without considering request batching". MArk therefore uses heuristics. — [MArk](https://www.usenix.org/system/files/atc19-zhang-chengliang.pdf)
- **MArk, batching rule.** MArk tunes the maximum wait W_batch and maximum batch size N_batch so that "W_batch + T_b ≤ RT_max" and "W_batch + T_b ≤ b/µ*_nb" (batching must beat no batching). It then "treat[s] the target instance as a black box with processing rate µ*". — [MArk](https://www.usenix.org/system/files/atc19-zhang-chengliang.pdf)
- **Clipper (NSDI'17).** Clipper sets the maximum batch size with AIMD: it increases the size additively "until the latency to process a batch exceeds the latency objective", then backs off by 10%. It also tried "quantile regression to estimate the 99th-percentile (P99) latency as a function of batch size". The two "perform nearly identically", but AIMD was kept because it is simpler. Clipper also uses delayed batching (a batch wait timeout). There is no queueing model. — [Clipper](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-crankshaw.pdf)
- **Clockwork (OSDI'20).** Clockwork does not use a queueing model. It predicts each LOAD/INFER action time and packs schedules from those predictions. In isolation, "The 99.99th percentile latency was within 0.03% of the median latency". Predictions use "a rolling 99th percentile measurement" for each model and batch size (1, 2, 4, 8, 16). — [Clockwork](https://www.usenix.org/system/files/osdi20-gujarati.pdf)
- **Shepherd (NSDI'23).** Shepherd uses the same linear batch model, "ℓ_m(B) = α_m·|B| + β_m" (Eq. 1). Its planner (Herd) sizes groups from measured per-GPU goodput, and its online scheduler (Flex) uses preemption. There is no analytic tail model. — [Shepherd](https://www.usenix.org/system/files/nsdi23-zhang-hong.pdf)
- **AlpaServe (OSDI'23).**
  - It analyses an M/D/1 queue, e.g. W_pipeline = D_s + λD_m² / (2(1 − λD_m)), but only to motivate model parallelism.
  - For planning it uses a simulator, because "Existing tools and approximations from queueing theory can only analyze simple cases" with arbitrary arrivals. It therefore uses "a simulator-guided greedy algorithm that calls a simulator to compute SLO attainment".
  - Its simulator is "a continuous-time, discrete-event simulator". — [AlpaServe](https://www.usenix.org/system/files/osdi23-li-zhuohan.pdf)

### Inferences
- Planners split into three families:
  - Deterministic worst-case rules: Nexus (2ℓ(b), d + ℓ(b)) and MArk (W + T_b ≤ RT_max).
  - Stochastic analytic models: BATCH (batching-buffer CTMC, no server queue) and Inoue (mean latency with queueing, no timeout).
  - Profiling plus simulation or feedback: AlpaServe, Clockwork, Clipper and Shepherd.
- No source I found gives a closed-form p95 for a finite pool of c servers with batching up to B, a timeout and batch-size-dependent service. The closest are BATCH (tail, but infinite servers) and Inoue (queueing, but mean only and no timeout). A p95 planner for a fixed replica pool with timeout batching would be new, or would rest on approximations whose fidelity has to be checked against the simulator.
- Modal's `@modal.batched(max_batch_size, wait_ms)` triggers a batch on size or timeout, the same trigger as BATCH, MArk and Clipper's delayed batching. BATCH's Eq. 9 is the closest published template for the batching-delay part of latency. (This is my inference; I did not check Modal docs in this session.)

### Gaps
- Cocktail (NSDI'22), Morphling (SoCC'21), SMSS and DynamoLLM (HPCA'25) were not examined in primary text, so I cannot state their latency models. DynamoLLM is described in its abstract and in search results as relying on "energy-performance profiles", i.e. profiling, not queueing analysis. — [DynamoLLM](https://arxiv.org/abs/2408.00741)
- Jiagu (ATC'24) is a general serverless (non-ML-specific) scheduler that predicts per-server function capacity in advance ("pre-decision scheduling"). I found nothing on batching or tail-latency formulas in it. — [Jiagu](https://arxiv.org/abs/2403.00433)

## Q2. Rules of thumb: worst-case latency ≈ wait + 2·h(B) for a saturated batcher, or queue wait ≈ one batch time. When are they accurate?

### Takeaway
The published rules are:
- 2·h(b) for a saturated replica (Nexus);
- b/r + h(b), or timeout + h(b), for an unsaturated one (Nexus, MArk).

They assume deterministic batch times and arrivals smooth enough that each batch window brings in at most b requests. Nexus's own simulation shows the rule breaks under Poisson arrivals near saturation (at 90% load, lazy dropping did poorly). Its production result was still not zero violations: 0.27%. The rules are accurate when per-replica load stays below B/h(B) with headroom for Poisson spread within one batch window. They are optimistic when per-window arrivals exceed B with non-trivial probability, because the backlog then spills into a third batch.

### Cited Findings
- Nexus derives 2× from a deterministic argument: a request that just missed a batch waits for the batch in flight and is then served in the next one. — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- Below saturation, Nexus replaces 2ℓ(b) with "the sum of the duty cycle and the batch execution cost". Its worked example: Model A batch 8, duty cycle 125 ms, ℓ(8) = 75 ms, worst case 200 ms = SLO. — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- Nexus evaluated these schedules partly in simulation, with "uniform and Poisson arrivals with the mean request rate set to 90% of the optimal throughput". Lazy drop "performs poorly for Poisson distributions when α is small and β is correspondingly high". Nexus's goal was "99% of requests" within SLO, not 100%. — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- MArk's rule, W_batch + T_b ≤ RT_max, is the timeout analogue of the unsaturated rule. It does not account for queueing behind an in-flight batch. MArk adds reactive "SLO tracking" because "not all demand surges are predictable". — [MArk](https://www.usenix.org/system/files/atc19-zhang-chengliang.pdf)
- BATCH caps latency at S_B + τ (or S_k + T), i.e. wait + one batch time. That holds only because every batch gets its own function and nothing queues behind it. — [BATCH](https://par.nsf.gov/servlets/purl/10206149)
- In Inoue's work-conserving batch queue, mean latency grows as 1/(1−λα), so latency is not bounded by any fixed multiple of h(B) as load nears capacity. — [Inoue](https://arxiv.org/abs/1912.06322)
- Deterministic GPU execution supports the deterministic-h assumption: Clockwork measured p99.99 within 0.03% of the median in isolation. AlpaServe says its simulator's fidelity is high "because of the predictability of DNN model execution". — [Clockwork](https://www.usenix.org/system/files/osdi20-gujarati.pdf); [AlpaServe](https://www.usenix.org/system/files/osdi23-li-zhuohan.pdf)

### Inferences
- A combined bound for one replica with timeout W and deterministic h follows from the rules above (my synthesis, not a published formula):
  - latency ≲ max(W, h(B)) + h(B), when the arrivals in any window of length h(B) are ≤ B;
  - this reduces to roughly W + h(b) at low load (Nexus residual, MArk) and 2h(B) at saturation (Nexus).
- The condition can be checked at a chosen quantile: with Poisson arrivals at per-replica rate λ/c, require the p95/p99 of Poisson(λ·h(B)/c) to be ≤ B. If it fails, part of the backlog waits an extra h(B), so the 95th percentile can reach about 3h(B).
- This makes "queue wait ≈ one batch time" accurate at moderate load (mean arrivals per batch window well below B) and optimistic near capacity, which matches Nexus's Poisson-at-90% result and Inoue's 1/(1−ρ) growth.
- Under MMPP-like burstiness, BATCH's MMPP(2) treatment shows the needed correction: per-window counts come from the high-intensity phase, not the mean rate.
- The rules ignore autoscaler and cold-start transients completely. In a simulator with scale-up delay, burst onsets will produce violations the rule cannot predict.

### Gaps
- I found no paper that measures the error of the 2h(B) rule specifically (predicted worst case against a measured or simulated p95) across load levels. Nexus reports end-to-end violation rates, not rule error.

## Q3. How do planners decide the number of replicas, and is that consistent with a threshold autoscaler? How do they count live replicas and handle cold starts?

### Takeaway
Every planner sizes replicas the same way: offered rate ÷ per-replica throughput at the chosen batch size (B/h(B)), plus headroom or burst tolerance.
- Nexus uses ⌊R/T⌋ plus bin-packing of the residual.
- INFaaS keeps saturation throughput ≥ load + slack, with a 1.05 headroom ratio.
- Shepherd computes n_i = rate_i/T_i, plus a burst-tolerance metric.
- MArk uses predicted peak rate ÷ µ*.

This matches a threshold autoscaler that targets utilisation or concurrency below 1. Cold starts are handled by prediction and lead time (MArk), a load-latency term in the cost (INFaaS), or cached idle instances (Jiagu). None of these papers models cold-start delay inside an analytic tail-latency formula.

### Cited Findings
- **Nexus.** "the maximal throughput … T_i … on a single GPU is B_i/ℓ(B_i). The number of GPU nodes we allocate to execute just S_i requests is n = ⌊R_i/T_i⌋." The residual goes to best-fit-decreasing bin packing, with occupancy occ_i = ℓ(b_i)/d_i. Worked example: "the number of GPUs to be allocated for Model A should r_A/160". — [Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
- **INFaaS (ATC'21), capacity constraint.** "Σ Q_ij(N_ij + δ_ij) ≥ L + slack", where Q_ij is "the saturation QPS of variant v_ij". — [INFaaS](https://www.usenix.org/system/files/atc21-romero.pdf)
- **INFaaS, headroom.** Headroom is "the ratio of the combined saturation throughput and the combined load currently served". Scaling triggers when it drops below slack-threshold, tuned over 1.01–1.1 and set to 1.05: "lower thresholds did not scale variants fast enough". — [INFaaS](https://www.usenix.org/system/files/atc21-romero.pdf)
- **INFaaS, cold start in the cost.** Scaling cost is Cost(δ) = C(δ + λ·T_load·max(δ, 0)), where λ is "a tunable parameter for the query load unpredictability". — [INFaaS](https://www.usenix.org/system/files/atc21-romero.pdf)
- **Shepherd (Herd).** "determines the number of GPUs n_i that would be needed to sustain the average load rate_i … empirically measures the maximum goodput T_i each stream i can achieve on a single GPU, and uses it to compute n_i as rate_i/T_i", then maximises burst tolerance bt(i) = GPUs usable at peak ÷ GPUs needed at average. — [Shepherd](https://www.usenix.org/system/files/nsdi23-zhang-hong.pdf)
- **MArk.**
  - Plans capacity on predicted maximum request rate F, with provisioning decisions made τ time units in advance because instances take time to launch. In its setup, decisions are made each minute for the load 5 minutes ahead.
  - Scale-down is sent "after a predefined cool-down period".
  - Lambda (serverless) covers unpredicted surges while new instances launch. — [MArk](https://www.usenix.org/system/files/atc19-zhang-chengliang.pdf)
- **Clockwork.** Treats LOAD (moving weights into GPU memory) as a predicted action; the 99th percentile LOAD over- and under-prediction is 431 µs and 348 µs. — [Clockwork](https://www.usenix.org/system/files/osdi20-gujarati.pdf)
- **BATCH.** Notes that in AWS Lambda cold start is observable, and that its experiments avoid its impact. — [BATCH](https://par.nsf.gov/servlets/purl/10206149)
- **Jiagu.**
  - Keeps idle instances cached so that a load rebound is served by re-routing instead of a cold start ("dual-staged scaling").
  - Reports 57.4–69.3% lower cold-start latency than a model-based baseline. These are the authors' figures from search snippets of the paper. — [Jiagu](https://arxiv.org/abs/2403.00433)

### Inferences
- "Replicas = ceil(rate / (B/h(B)) × headroom)" is the shared core of Nexus, INFaaS, Shepherd and MArk. A threshold autoscaler that adds a replica when per-replica in-flight work exceeds a target reaches the same steady state if its target equals the planner's utilisation (1/headroom). The two differ only in transients, set by scale-up delay and the scaledown window.
- So an analytic planner for a min/buffer/max container autoscaler can use the steady-state replica count. Separately, it must cover burst onsets: either with warm capacity (min plus buffer, as with Jiagu's cached instances or INFaaS's slack) or by accepting violations during cold-start windows.
- None of the planners counts "live replicas" with a scaledown-window keep-alive in its latency model. In those papers, keep-alive is an operations knob (MArk's cool-down) and not part of the latency prediction.

### Gaps
- I found no paper that analytically predicts p95 latency including autoscaler cold-start transients for batched GPU serving. Simulation (AlpaServe-style) is the only approach I saw used.

## Q4. What fidelity criteria are standard for accepting an analytic model as a planner, and what is best practice for validating it against a discrete-event simulator?

### Takeaway
Serving papers report their own ad hoc metrics:
- BATCH: average error of the latency CDF < 9%, and regression MAPE < 2%;
- AlpaServe: SLO-attainment difference < 2 percentage points between simulator and real system;
- Clockwork: absolute over- and under-prediction percentiles;
- DeepBAT: MAPE plus an SLO-violation-count ratio;
- Vidur: < 9% latency error.

None pre-registers an acceptance band or reports false-pass rates near the SLO boundary. The simulation-validation literature (Sargent; Kleijnen; Law, cited via Sargent) supplies the missing discipline:
- fix the required accuracy before building the model;
- validate on data not used to build it, over the intended domain;
- compare against simpler known-correct models (degenerate and extreme-condition tests);
- treat accepting an invalid model ("model user's risk", type II) as the error that must be kept small.

### Cited Findings
- **BATCH.**
  - "the estimation accuracy of the analytical model is consistently high (average error is lower than 9%)" across framework, application, memory, batch size and timeout.
  - Per-panel figures give "Avg. Err." of 4.44%–8.60%.
  - The validation compares predicted latency CDFs with AWS Lambda measurements under MMPP(2) traces, batch sizes 15 and 20, timeouts of 10, 100 and 1000 ms, and two memory sizes.
  - The service-time regression is "validated against configurations that are not used for training. The mean absolute percentage error is always less than 2%." — [BATCH](https://par.nsf.gov/servlets/purl/10206149)
- **DeepBAT (IPDPS'25), same group, critique of BATCH.**
  - "the analytical model in BATCH performs well when the workload patterns are similar to historical data. Otherwise, SLO violations occur even though the cost returned by the analytical model seems to be lower … due to the underestimation of the configurations."
  - DeepBAT measures accuracy with MAPE against "the simulated ground truth" and introduces an "SLO Violation Count Ratio (VCR)".
  - Without fine-tuning, VCRs reached 14.18% and 17.06% on hours 4 and 5. — [DeepBAT](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/ipdps25deepbat.pdf)
- **AlpaServe.** Table 2 compares simulator and real-system SLO attainment for 2 algorithms × 8 SLO scales (0.5x–10x). For example, 1.5x gives 29.7% real vs 30.2% simulated, and 2x gives 79.0% vs 80.6% for AlpaServe. "The error is less than 2% in all cases." — [AlpaServe](https://www.usenix.org/system/files/osdi23-li-zhuohan.pdf)
- **Clockwork.**
  - Prediction error is split into overprediction ("can lead to idle resources") and underprediction ("can cause SLO violations").
  - For INFER, the 99th percentile over- and under-prediction is 144 µs and 55 µs.
  - Completion-time error compounds about 4×, to a p99 of about 1 ms. — [Clockwork](https://www.usenix.org/system/files/osdi20-gujarati.pdf)
- **Vidur (LLM inference simulator).** Claims request-level latency prediction with < 9% error. Two later 2026 arXiv papers report much larger errors on modern vLLM, e.g. a 436% median error. I did not verify their methodology. — [Vidur](https://arxiv.org/abs/2405.05465); [KernelSight-LM](https://arxiv.org/pdf/2606.28565); [Simulate Before You Scale](https://arxiv.org/pdf/2610.14255)
- **Sargent (WSC 2010), definition.** Validation is "substantiation that a computerized model within its domain of applicability possesses a satisfactory range of accuracy consistent with the intended application". "The amount of accuracy required should be specified prior to starting the development of the model or very early in the model development process." — [Sargent 2010](https://www.informs-sim.org/wsc10papers/016.pdf)
- **Sargent, hypothesis tests.** "H0 Model is valid for the acceptable range of accuracy … H1 Model is invalid." A type I error ("rejecting the validity of a valid model") is the model builder's risk α. A type II error ("accepting the validity of an invalid model") is the model user's risk β. "In model validation, the model user's risk is extremely important and must be kept small." With a small sample, "an inaccurate model has a high probability of being accepted". — [Sargent 2010](https://www.informs-sim.org/wsc10papers/016.pdf)
- **Sargent, comparison methods.** Graphs (subjective), confidence intervals, and hypothesis tests (objective). "It is preferable to use confidence intervals or hypothesis tests … because these allow for objective decisions." In practice graphs are most common. — [Sargent 2010](https://www.informs-sim.org/wsc10papers/016.pdf)
- **Sargent, techniques.**
  - "Historical Data Validation": "part of the data is used to build the model and the remaining data are used to determine (test) whether the model behaves as the system does".
  - "Predictive Validation".
  - "Comparison to Other Models": "simple cases of a simulation model are compared to known results of analytic models".
  - "Degenerate Tests" and "Extreme Condition Tests". — [Sargent 2010](https://www.informs-sim.org/wsc10papers/016.pdf)
- **Sargent, recommended procedure (minimum eight steps).** These include:
  1. agreeing on the validation approach and techniques before developing the model;
  2. specifying the required accuracy of the output variables in advance;
  3. testing the underlying assumptions;
  6. comparing model and system behaviour "for at least a few sets of experimental conditions, and preferably for several sets";
  7. documenting;
  8. periodically re-validating.
  — [Sargent 2010](https://www.informs-sim.org/wsc10papers/016.pdf)
- **Kleijnen (EJOR 82(1):145–162, 1995).** Surveys verification and validation of simulation models, with emphasis on statistical techniques. I saw only the abstract. — [Kleijnen 1995](https://econpapers.repec.org/RePEc:eee:ejores:v:82:y:1995:i:1:p:145-162)

### Inferences
- The fidelity metrics in serving papers fall into three types:
  - continuous error (mean or average error of the latency CDF; MAPE);
  - aggregate attainment agreement (difference in SLO attainment);
  - asymmetric over/under-prediction tails (Clockwork).
- Only DeepBAT's VCR and Clockwork's over/under split approach a decision-level metric. None reports a confusion matrix of feasible/infeasible configurations near the SLO boundary.
- For a planner whose output is a pass/fail configuration choice, Sargent's framing maps directly onto the decision:
  - type II error (model user's risk) = **false pass**: the analytic model says feasible, the simulator says infeasible;
  - type I error = **false fail**: feasible configurations rejected, which costs money through over-provisioning.
- A defensible pre-registered acceptance suite, synthesised from the above, would include:
  - (a) a continuous accuracy band, e.g. the median and a high quantile of |log(pred p95 / sim p95)| over held-out configurations, with the threshold fixed before looking;
  - (b) a false-pass rate ceiling, reported separately for configurations within ±10–20% of the SLO, where most errors happen;
  - (c) the false-fail rate, or its cost (how much cheaper the cheapest simulator-feasible configuration is than the cheapest model-feasible one);
  - (d) degenerate and extreme checks against known closed forms: M/D/1 when B = 1; Inoue's mean bound for a work-conserving batcher; BATCH's Eq. 9 when there is no queueing;
  - (e) validation on traffic seeds and tasks disjoint from those used to fit or tune the model (Sargent's historical-data split), over the full intended domain (all tightness levels and profiles);
  - (f) enough configurations that the confidence interval on the false-pass rate is informative, since Sargent warns that small samples accept inaccurate models.
- For error magnitude, the precedents are < 9% (BATCH, Vidur), < 2 percentage points of attainment (AlpaServe) and sub-millisecond p99 action error (Clockwork). These come from systems with deterministic GPU execution. A rule-of-thumb planner (Q2) should be expected to do worse near capacity and under burstiness, which is why the boundary-stratified false-pass rate matters more than a mean error.

### Gaps
- Law's "Simulation Modeling and Analysis" (validation chapter) was not retrieved; the informs-sim WSC 2019 URL returned 404. Its specific recommendations (e.g. results validation with confidence intervals on differences, and the "never absolutely valid" stance) are not quoted here. Sargent cites Law (2007) for the replication and batch-means confidence-interval methods.
- Kleijnen's trace-driven validation regression test (Kleijnen, Bettonvil and Van Groenendaal, Management Science, 1998) is known to exist but was not retrieved or verified in this session.
- I found no systems paper that pre-registers fidelity thresholds or reports feasible/infeasible classification error for a serving planner. This appears to be a real gap in the literature, not a search failure, but the search was limited to about 35 tool calls.
- I did not determine exactly how BATCH's "Avg. Err." on latency CDFs is computed (e.g. the mean relative error across CDF points versus the error at a percentile). The text I read does not define it.

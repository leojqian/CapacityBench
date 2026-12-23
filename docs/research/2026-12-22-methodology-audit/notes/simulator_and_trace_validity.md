# Simulator fidelity and traffic realism: what top venues accept, and where CapacityBench v2 stands

Scope: how simulator papers and simulator-graded benchmarks show their simulators are valid, and how CapacityBench v2 measures up. This builds on `research_notes/CapacityBench publication viability/serving_systems_realism.md` (cited below as "earlier notes") and does not repeat it. That file already covers Vidur, BLIS, ROSS, TokenSimV3, Simthesizer, LEDGE, inference-fleet-sim, the trace inventory and the baselines. Research done 2026-12-22.

Local facts used (all from `cb-v2/docs/thesis.md`, A5, A6 and A9, unless marked otherwise):
- **Calibration.** One trace, 4 configs, CPU sleep containers. Simulated p95 was 10–36% optimistic. The oracle's real p95 margin was 6%, against 15% in the simulator. Each batched call adds about 75–105 ms beyond the 178.6 ms no-op round trip. Modal did not route LIFO. Modal's scale-down took 12–133 s, not a fixed window.
- **Targets.** `embed-small` targets are 28–50 ms.
- **Sensitivity.** At +45 ms, 20 of 24 tasks become infeasible with targets as written. With targets shifted, 13 of 15 oracles change, and Opus's lead over Haiku is no longer detectable.
- **v3 plan.** Task 3 is a 36-config × 2-trace validation (72 replays) with pre-registered acceptance: overall agreement ≥ 0.90 and |median signed p95 error| ≤ 10%. Task 4 adds an Azure Functions 2021 replay scenario. Task 5 adds a robust-grading family of latency offsets.

## Q1. What error bars did accepted serving and serverless simulators report, on which metrics, and how were they received?

### Takeaway
Simulators accepted at OSDI and MLSys report errors in the low single digits. Two kinds of metric are used:
- **Latency metrics:** Vidur's P95 error is at most 3.33% on static workloads and under 5% at 85% load.
- **Aggregate SLO attainment:** AlpaServe and DistServe both stay under 2 percentage points.

But the evidence base is often thin:
- 14–16 SLO-attainment points from one testbed (AlpaServe, DistServe);
- no simulator-level error number at all (Splitwise, ISCA '24);
- a 16–23% end-to-end throughput error in a preprint (Frontier 2025).

The only serverless-autoscaling simulator found with real-platform validation (SimFaaS, against AWS Lambda) validated means only: 12.75% error on cold-start probability, and none on any tail percentile.

CapacityBench's 10–36% p95 optimism falls short on both counts. It is larger than the published errors, and it rests on one trace from one session. It is also measured on the hardest metric, a per-trace nearest-rank p95 at the target boundary.

### Cited Findings
- **DistServe (OSDI 2024)**, Table 2: SLO attainment, real vs simulator, for vLLM and DistServe-Low at 7 request rates (1.0–4.0 req/s). "The error is less than 2% in all cases." The largest gap is 1.8 percentage points (vLLM at 2.0 req/s: 52.8% real vs 51.0% sim). The simulator estimates execution time from a FLOPs and memory-access latency model. The validation covers only 2 of the placements the search explores, because vLLM lacks inter-op parallelism. — [DistServe, arXiv 2401.09670 §4.1, §6.4](https://arxiv.org/html/2401.09670)
- **AlpaServe (OSDI 2023)**, Table 2: SLO attainment for Selective Replication and AlpaServe at 8 SLO scales (0.5×–10×), for example 53.5% real vs 53.2% sim at 1×; "less than 2% in all cases". The simulator is used "for the majority of our experiments", and one section uses only real execution. It is a continuous-time DES, taking under 1 h per 24-h trace. — [AlpaServe, arXiv 2302.11665](https://ar5iv.labs.arxiv.org/html/2302.11665)
- **Vidur (MLSys 2024).** The validated metric is *normalized end-to-end latency*, median and P95. TTFT and TBT are not validated, although Vidur-Search uses them as SLO constraints.
  - Static workloads: P95 error at most 3.33% across 4 models and 3 datasets.
  - Dynamic workloads at 85% of capacity: "<5% error in almost all scenarios".
  - At 95% of capacity: up to 12.65% (LLaMA2-7B).
  - The dynamic workloads use **Poisson arrivals** with real token-length datasets.
  - The paper contains no check that Vidur-Search's config ranking matches real deployments.
  - — [Vidur, arXiv 2405.05465](https://arxiv.org/html/2405.05465v1)
- **Splitwise (ISCA 2024).** The performance model has under 3% MAPE on an 80:20 split. The simulator was "validated end-to-end using production load with over 50K iterations", but **no simulator-level error figure is reported**. Load for cluster sizing comes from Poisson arrivals at varied rates, with token sizes from the Azure 2023 traces. — [Splitwise, arXiv 2311.18677 §V-B](https://arxiv.org/html/2311.18677)
- **LLMServingSim 2.0** (IEEE CAL 2025, arXiv 2511.07229): "reproduces GPU-based LLM serving with 1.9% error". The abstract does not name the metric. — [arXiv 2511.07229](https://arxiv.org/abs/2511.07229). *Conflict:* the earlier notes cite "LLMServingSim 2.0" as arXiv 2602.23036 with 0.95% error. That may be an extended version; it was not re-verified this session.
- **Frontier.** Two different papers share the title.
  - **2025** (arXiv 2508.03148, preprint, "Preliminary Evaluation"). Operator-level: over 94% of attention cases under 10% error, and over 95% of GroupedGEMM cases under 6%. End-to-end PD-disaggregated throughput error is **19.0–23.2%**, on 4 configs, 1 model and 1 node. It reports no latency percentiles, and no end-to-end validation of its headline MoE or AF features. — [arXiv 2508.03148](https://arxiv.org/html/2508.03148v1)
  - **2026** (arXiv 2605.21312): average throughput error below 4%, on a 16-GPU H800 testbed, compared against Vidur, AIConfigurator and LLMServingSim 2.0 (from a search summary, not fetched). — [arXiv 2605.21312](https://arxiv.org/pdf/2605.21312)
- **APEX** (arXiv 2411.17651) makes a *relative* fidelity claim: it "accurately predicts the speedup" of the optimal plan over the baseline, and captures "relative performance differences" between plans. No headline absolute error was found in the abstract or search snippets. With SGLang, TP consistently beat EP, which the authors attribute to EP's implementation. — [APEX](https://arxiv.org/html/2411.17651v2)
- **SimFaaS** (CLOSER 2021): a serverless performance simulator validated against AWS Lambda. Experiments ran over a month, with 28-hour windows and 10 minutes of warm-up. Errors:
  - cold-start probability: 12.75% average error;
  - average instance count: MAPE 3.43%;
  - wasted (idle) capacity: MAPE 0.17%;
  - mean response time and cost: not validated;
  - p95 and p99: **not validated**.
  - — [SimFaaS, arXiv 2102.08904 §5.4](https://ar5iv.labs.arxiv.org/html/2102.08904)
- **Looser precedents.** These are search-summary figures, not fetched:
  - Faro's cluster-utility simulator: 9.6% average error (range 0.77–22.76%). — [Faro, arXiv 2409.19488](https://arxiv.org/pdf/2409.19488)
  - Coral: 5.6% (prefill) and 7.2% (decode). Its argument: matching the per-request latency *distribution* guarantees accuracy at any SLO threshold. — [Coral, arXiv 2605.04357](https://arxiv.org/pdf/2605.04357)
- **How reviewers treat simulator error.** No public OpenReview or MLSys reviews discussing these error bars were found; OSDI, MLSys and ISCA reviews are not public.

### Inferences
- **The precedent closest to CapacityBench's pass/fail grader is SLO-attainment agreement** (AlpaServe, DistServe). CapacityBench's metric is harder in two ways:
  - each verdict is a binary on one trace's nearest-rank p95, at a target the oracle sits just inside, not an attainment percentage averaged over thousands of requests;
  - its tasks sit at the feasibility edge by construction.
  So "within 2 points of attainment" is not directly comparable. The comparable statistic is per-(config, trace) verdict agreement, plus p95 relative error.
- **The bar for a simulator used as ground truth at an ML venue:** median |p95 error| ≤ 10%, ideally ≤ 5% at realistic load, plus verdict agreement ≥ 90% on configs chosen near the boundary. The v3 Task 3 criterion (≥ 0.90 agreement, |median signed error| ≤ 10%) matches that bar. The v1 numbers (−10% to −36%, all optimistic, n = 4) do not.
- **Splitwise and the 2025 Frontier preprint show that venues tolerate thin validation when the simulator is a design tool,** not the measured outcome. For CapacityBench the simulator *is* the label generator, so the tolerance argument does not carry over. Expect reviewers to apply the stricter bar.
- **No accepted simulator validates serverless autoscaling dynamics at p95.** SimFaaS validated only means; scale-down timing, buffer behaviour and routing were never validated against a real platform's tail. CapacityBench's calibration found its two largest discrepancies exactly there (scale-down 12–133 s vs a fixed window; spread routing vs LIFO). This is both the biggest hole and a chance to contribute something new.

### Gaps
- No public reviews were found that show how reviewers weighed these error bars.
- The 2026 Frontier result and the Faro and Coral figures were not fetched directly.
- No APEX absolute-error figure was found.
- inference-fleet-sim's lack of hardware validation is covered in the earlier notes and was not re-checked.

## Q2. How do benchmarks graded in simulation defend "the simulator is the ground truth"? Is ranking preservation accepted, and how is it measured?

### Takeaway
Yes. In embodied AI and robotics, the accepted defence is *predictivity*, not absolute accuracy: show that rankings of policies agree between simulation and reality on paired evaluations. There are three established metrics:
- **SRCC**, the Pearson correlation of paired sim and real scores (Kadian et al.);
- **MMRV** (Mean Maximum Rank Violation), which weights each mis-ordering by the real performance gap (SimplerEnv);
- Pearson r, reported alongside MMRV.

The sample sizes behind these claims are small: 6 checkpoints in SimplerEnv's main table and 9 models in Kadian et al. The headline lesson from Kadian et al. is that a simulator can rank badly while looking good (SRCC 0.18), because agents exploit its quirks.

Agent benchmarks graded in a systems simulator have so far published either at workshops with no sim-to-real evidence (Licence to Scale), or by grading on real hardware (ServerBench). No precedent was found for a sim-graded systems benchmark at a main venue without some real-system rank or verdict check.

### Cited Findings
- **SimplerEnv** ("Evaluating Real-World Robot Manipulation Policies in Simulation", arXiv 2405.05941). The authors argue the simulator need not reproduce real behaviour exactly: its job is to preserve the real-world *ordering* of policies. They introduce MMRV because Spearman ignores the size of gaps, and they note that Pearson is noise-sensitive when policies perform similarly.
  - Table I (Google Robot; 6 checkpoints: 3 RT-1, RT-1-X, RT-2-X, Octo-Base; 3 tasks):

    | Method | MMRV | Pearson r |
    |---|---|---|
    | Validation MSE | 0.375 | 0.308 |
    | SIMPLER-VarAgg | 0.143 | 0.778 |
    | SIMPLER-VisMatch | 0.056 | 0.924 |

  - About 1,500 paired episodes in total.
  - Ablations show system identification lowering MMRV from 0.070–0.100 to 0.031.
  - — [SimplerEnv HTML](https://arxiv.org/html/2405.05941)
- **Kadian et al., "Sim2Real Predictivity"** (arXiv 1912.06321).
  - SRCC is defined as the Pearson correlation over paired (sim, real) scores of n methods.
  - 9 navigation models; 810 runs across sim and real (about 405 real episodes, by derivation).
  - SRCC rose from 0.18 to 0.844 for Success, and from 0.603 to 0.875 for SPL, after tuning the simulator.
  - The low initial SRCC came from agents exploiting the simulator's "sliding" along walls, which produced "better than optimal" paths.
  - Their argument: a simulator with low SRCC cannot guide decisions, because "every change will have to be tested on the physical robot".
  - — [Kadian et al.](https://ar5iv.labs.arxiv.org/html/1912.06321)
- **CybORG** (arXiv 2108.09118) pairs a finite-state simulation with an emulation layer on real VMs. Each action is defined twice, and emulation is used to validate trained agents and refine the simulator.
  - In CAGE the emulation is closed source.
  - A secondary source reports about 1/3 of agents failing to transfer from simulation to emulation in an earlier comparison. This was not verified.
  - — [CybORG](https://ar5iv.labs.arxiv.org/html/2108.09118); [Automated Cyber Defence review](https://arxiv.org/pdf/2303.04926)
- **"Licence to Scale"** (an LLM-agent cloud-autoscaling simulator benchmark) appeared as a poster at the **NeurIPS 2025 Workshop on Scaling Environments for Agents**. The page describes no validation against real Kubernetes. — [NeurIPS virtual page](https://neurips.cc/virtual/2025/124592)
- **ServerBench** (arXiv 2611.06841, Nov 2026) has coding agents build LLM servers. Submissions get "independent verification" and "stateful replay", with metric $-value per GPU-$ and 11 models; 22 of 33 runs gave verified systems. A secondary leaderboard summary says the grading replays held-out seeds on real L40 GPUs. This is a competitor that grades on *real hardware*, not simulation. — [ServerBench abstract](https://arxiv.org/abs/2611.06841); [leaderboard summary](https://theresanaiforthat.com/benchmark/serverbench/)
- **Park** (NeurIPS 2019) has 12 systems environments, some on real systems and some simulated. A reviewer praised the inclusion of "both simulated and real environments. Especially the latter is valuable to ground any research." — [NeurIPS 2019 reviews](https://papers.nips.cc/paper_files/paper/2019/file/f69e505b08403ad2298b9f262659929a-Reviews.html)
- **Architecture simulators.** That literature distinguishes relative accuracy (trends) from absolute accuracy.
  - Relative accuracy survives errors in low-level parameters better than absolute accuracy. — [IBM RC22621, Brooks et al.](https://dominoweb.draco.res.ibm.com/reports/RC22621.pdf)
  - FLASH simulators predicted trends correctly *only if* they modelled the effects that matter, and knowing which effects matter is hard without hardware. — [Gibson et al., FLASH vs (Simulated) FLASH](https://www.eecs.ucf.edu/~heinrich/papers/fvf.pdf)
  - Simulator error was often larger than the gains claimed for new ideas. — [Desikan et al., ISCA 2001](https://www.cs.utexas.edu/~skeckler/pubs/isca01.pdf)
  - Unvalidated absolute error "can produce skewed results"; one gem5 validation cut absolute error from 136% to under 6%. — [PMBS 2019](https://conferences.computer.org/sc19w/2019/pdfs/PMBS2019-2iUtK30cYDgtqlMxNUuYFr/4lUfbXelCLBHveM7oj4G6U/1fWA1dpAPG2IPz2kokIGd8.pdf)
- **NoeVera:** no benchmark or simulator by this name was found.

### Inferences
- **Ranking preservation is an accepted argument, with MMRV, SRCC or Kendall/Spearman as the metrics.** For CapacityBench the analogue is to take the *models' actual answers*, replay them on real Modal, and compare:
  - per-model mean score and pass rate, sim vs real (SRCC / Spearman);
  - MMRV over models;
  - pairwise-claim agreement: does each "model A > model B" claim hold on real?
  - verdict agreement on agent answers, not just on hand-picked configs.

  v3 Task 3 validates *configs chosen by the team*. That is the AlpaServe-style test, and it never checks whether *agent rankings* survive. The Kadian result shows why that matters: agents can exploit simulator quirks, and an oracle-matching agent is by definition exploiting the simulator's exact latency model.
- **The architecture literature gives the honest framing.** A relative-validity argument holds only if the simulator models the effects that drive the comparison. For CapacityBench those effects are the per-call overhead, routing and scale-down, which are exactly what the calibration found missing. So "relative validity" cannot be *assumed*; it must be *measured*.
- **The workshop-level defence remains available:** "the simulator is the environment; we make no claim about real Modal". It got Licence to Scale into a workshop. For NeurIPS E&D main track, expect reviewers to ask for at least a rank-agreement subset.

### Gaps
- No OpenReview record was found of reviewers explicitly accepting or rejecting a sim-graded *agent* benchmark on fidelity grounds.
- SimplerEnv's venue (CoRL 2024) and the CybORG transfer-failure rate were not verified this session.

## Q3. Is a sim-to-real rank-agreement study on real Modal feasible, what size convinces, and what does it cost?

### Takeaway
It is feasible and cheap compared with the $5k of credit; a convincing package costs roughly $150–800. Precedent sizes:
- 6–9 policies for rank agreement (SimplerEnv, Kadian);
- 14–16 SLO-attainment points for verdict agreement (DistServe, AlpaServe).

Three design points decide whether the study convinces:
1. **Include agent answers, not only team-picked configs.** Ranking 10 or more models gives a usable Kendall τ. With v1's 4 models no ranking claim can reach significance at all.
2. **Repeat real runs**, so that simulator bias can be separated from Modal's run-to-run noise.
3. **Fix the latency definition first.** Real per-call overhead (about 75–105 ms plus 179 ms of RTT) exceeds every `embed-small` target (28–50 ms). Without that fix, every real verdict on those tasks is a fail for reasons unrelated to capacity planning.

### Cited Findings
- **Precedent sample sizes:**
  - SimplerEnv: 6 checkpoints × 3 tasks, about 1,500 episodes. — [SimplerEnv](https://arxiv.org/html/2405.05941)
  - Kadian et al.: 9 models, about 405 real episodes. — [Kadian](https://ar5iv.labs.arxiv.org/html/1912.06321)
  - DistServe: 2 systems × 7 rates. — [DistServe](https://arxiv.org/html/2401.09670)
  - AlpaServe: 2 systems × 8 SLO scales. — [AlpaServe](https://ar5iv.labs.arxiv.org/html/2302.11665)
- **Modal list prices** (fetched 2026-12-22, unchanged from the thesis):

  | Resource | Price |
  |---|---|
  | T4 | $0.000150/s |
  | L4 | $0.000206/s |
  | A10 | $0.000275/s |
  | A100-40GB | $0.000608/s |
  | A100-80GB | $0.000747/s |
  | L40S | $0.000553/s |
  | H100 | $0.001192/s |
  | CPU | $0.0000131/core/s |
  | Memory | $0.00000222/GiB/s |

  — [Modal pricing](https://modal.com/pricing)
- **v1 calibration:** 4 configs on CPU sleep containers cost about $0.011 (thesis A6).

### Inferences
- **Statistical power.** These figures were computed this session with the normal approximation and Wilson intervals; they are not from a source.
  - **Kendall τ over k models.** The null SE is √(2(2k+5)/(9k(k−1))), so the 95% critical τ is:

    | Models (k) | Critical τ |
    |---|---|
    | 4 | ≈0.96 |
    | 6 | ≈0.70 |
    | 9 | ≈0.52 |
    | 10 | ≈0.49 |
    | 12 | ≈0.43 |

    With 4 models even a perfect τ = 1 has exact two-sided p = 1/12 ≈ 0.083. **A rank-agreement claim needs at least 9–10 models**, consistent with v3's "≥10 models".
  - **Verdict agreement over n (config, trace) pairs:**

    | Observed | Wilson 95% CI |
    |---|---|
    | 11/12 (v1) | [0.65, 0.99] |
    | 65/72 (90%) | [0.81, 0.95] |
    | 130/144 | [0.84, 0.94] |

    **72 pairs, as in v3 Task 3, cannot tell 90% agreement from 82%.** Around 150 pairs gives about ±5 points.
- **Cost model.** Replay cost ≈ price × duration × mean live containers.
  - Duration is about 570 s: 60 s warm-up + 300 s trace + up to 180 s scale-down + cold start.
  - Mean live containers is 2–6.
  - That gives about $0.17–0.51 per replay on T4, $0.23–0.70 on L4 and $0.69–2.08 on A100-40GB. A 16-container A100 config is about $5.50. These are estimates, not measured.
- **A credible package, by tier.** Each step needs the user's go-ahead under the Modal rules.
  1. **Platform dynamics on CPU sleep containers** (autoscaler, scale-down, routing, buffer, billing).
     - Size: 100–300 configs × 2–3 traces, picked near the p95 and idle boundaries.
     - Cost: about $0.0025 per container-replay at 0.25 cores and 0.5 GiB, so **under $10**.
     - This is where the simulator's biggest unvalidated semantics live, and it is nearly free. Use it to *fit* a scale-down delay distribution and a routing rule, not only to report them.
  2. **v3 Task 3 as planned:** 36 configs × 2 traces = 72 GPU replays, about **$30–110**. Run it at **~150 pairs** (e.g. 6 tasks, or 3 traces) for about $60–220.
  3. **Repeat-run noise:** re-run about 24 pairs 3× each, for about **$15–50**. Without this, a real/sim disagreement on a boundary config cannot be told apart from Modal variance. One real run per pair is the main design hole in v3 Task 3.
  4. **Agent-answer rank study (the SimplerEnv/Kadian analogue).**
     - Design: 12 tasks × ≥10 models × 1 epoch, deduplicated to about 80–120 distinct configs, × 2 held-out traces = **160–240 replays, about $60–450**.
     - Metrics: Spearman and Kendall of per-model sim vs real scores, MMRV, and agreement on every pairwise model claim the paper makes.
     - Real "efficiency" needs a real denominator. Use the real cost of the sim-oracle config, replayed on the same trace, and report real pass rate separately.
  - **Total: about $150–800, under 20% of the $5k.**
- **Hard prerequisites,** or the study measures the wrong thing:
  - (a) **Latency definition.** Either define the SLO latency as in-container (queue plus execution, excluding client↔Modal network), or put the measured `call_overhead_ms` into the simulator *and* regenerate targets (v3 Task 2). As v1 stands, `embed-small` targets (28–50 ms) sit below the measured overhead alone.
  - (b) **Simulate the realized send times.** Record the actual send timestamps of the open-loop client and simulate those, not the intended trace, so client jitter at 100–150 rps is not counted as simulator error. AlpaServe and DistServe compare on the same workload; this makes it exact.
  - (c) **Use measured profiles.** Validate on the measured latency profiles (v3 Task 1), not the synthetic tables. v1's tables are 3–5× slower than the real `bge-small`, so no real-GPU run can validate them.
  - (d) **Pre-register task and config selection,** as v3 does, including the repeat-run rule and how disagreements are attributed.

### Gaps
- Real replay durations and container counts for v3 tasks are not yet known, so the cost figures are order-of-magnitude.
- Whether Modal exposes per-input server-side enqueue and dequeue timestamps, which would allow a network-free latency definition, was not checked. Check Modal's docs via Context7 before Task 3.
- Whether one Modal client can sustain 150 rps open-loop with low send jitter was not checked.

## Q4. Traffic realism: would reviewers demand real-trace-driven tasks, and how do others resample real traces for held-out evaluation?

### Takeaway
Top serving simulators routinely use **synthetic Poisson arrivals** over real request-size distributions: Vidur's dynamic workloads, and Splitwise's cluster sizing. So synthetic arrivals are not disqualifying on their own. But the serverless literature shows Poisson is not typical for function arrivals:
- 40% of Azure apps have an inter-arrival CV above 1;
- only a small fraction have CV ≈ 1.

The accepted middle ground is the AlpaServe, Clockwork and InferLine method: slice real traces into windows, fit a Gamma process per window, then rescale rate and CV. That is cheap, controllable and real-anchored.

Expect E&D reviewers to want at least one real-trace scenario alongside the synthetic ones (inference-fleet-sim's real + synthetic mix, per the earlier notes). Held-out resampling must avoid leakage between seed sets. The v3 plan draws oracle and held-out windows from the same pool by rng, so windows from the same function can land on both sides.

### Cited Findings
- **Serverless in the Wild** (ATC 2020), on the Azure Functions 2019 trace. — [arXiv 2003.03423](https://ar5iv.labs.arxiv.org/html/2003.03423)
  - About 20% of apps have inter-arrival CV 0 (timers).
  - 40% have CV above 1.
  - "Only a small fraction" have CV close to 1, and Poisson arrivals "are not the norm".
  - 45% of apps are invoked once per hour or less, and 81% once per minute or less.
  - Under 20% of apps account for 99.6% of invocations.
  - Policies were evaluated by simulating the first week of the trace, with no train/test split described.
- **AlpaServe** uses the Azure Functions 2019 and 2021 traces (MAF1, MAF2). Following Clockwork and InferLine, it slices each trace into windows, fits a Gamma process (rate and CV) per window, and rescales rate and CV to control load and burstiness. Windows are 60 s for MAF1 and 5.4K s for MAF2. Functions are assigned to models round-robin. For its robustness study it "randomly slice[s] two one-hour traces", one as the assumed process and one as the actual one: a held-out-window design. — [AlpaServe](https://ar5iv.labs.arxiv.org/html/2302.11665)
- **BurstGPT** models arrivals as Gamma with CV = 1/√α; its demo has α = 0.5, so CV ≈ 1.41.
  - α and β drift sharply during working hours.
  - Small changes in α or CV cause sudden failure spikes, while mean latency moves little. That bears directly on p95-type metrics.
  - Suggested benchmarking practice: sample a period and scale timestamps to the target RPS, or regenerate from the Gamma parameters refreshed every 20 minutes.
  - No dataset licence is stated on the arXiv page.
  - — [BurstGPT](https://arxiv.org/html/2401.17644v5)
- **Vidur** dynamic workloads: Poisson arrivals at a rate tied to system throughput. — [Vidur](https://arxiv.org/html/2405.05465v1)
- **Splitwise** samples token sizes from the Azure 2023 traces and varies the Poisson arrival rate for sizing. — [Splitwise](https://arxiv.org/html/2311.18677)
- **AzurePublicDataset licences.** The repo lists CC-BY-4.0 and MIT, in separate LICENSE and LICENSE-CODE files; the data-vs-code mapping is inferred from the file names. Functions 2021 has per-invocation start timestamps and durations in ms, for two weeks from 2021-01-31. Users are asked to cite the SOSP '21 paper for Functions 2021. — [AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)
- **Mooncake** traces are in the repo's `FAST25-release` folder. The README badge shows an Apache licence for the code; the trace licence was not confirmed. — [Mooncake README](https://cdn.jsdelivr.net/gh/kvcache-ai/mooncake@main/README.md)
- **AgentPerfBench** (arXiv 2609.34683) claims synthetic distributional profiles derived from real traces enable "cheap and accurate measurements". The abstract gives no validation numbers. — [arXiv 2609.34683](https://arxiv.org/abs/2609.34683)

### Inferences
- **CapacityBench's three synthetic processes are partly defensible.**
  - Diurnal and burst NHPPs are a reasonable stand-in for drift.
  - `steady` Poisson is the least realistic scenario for serverless, and is the one reviewers will target, citing the "40% CV > 1" finding.
  - The cheapest upgrade with the most credibility is the AlpaServe recipe. Fit Gamma (rate, CV) per window on Azure Functions 2021, then generate tasks whose CV is drawn from the empirical CV distribution, rescaled to the task's rate band. The prompt can describe traffic by (rate, CV, burst share) parameters, which keeps rule 2 (no trace shown).
  - Adding full replay windows (v3 Task 4) on top gives a "real-trace" split. Report synthetic vs replay scores separately.
- **Rate scaling: thin or superpose, don't time-warp.** BurstGPT-style timestamp scaling changes burst *duration* relative to cold start and `scaledown_window`, both fixed in seconds. That alters exactly the trade-off the benchmark tests. Prefer:
  - scaling counts within bins: thinning, or superposing several windows;
  - Gamma regeneration at fixed time scale.

  The v3 plan picks windows already in a rate band, which avoids warping. Note this choice in the paper.
- **Leakage risk in v3 Task 4.** Windows are per function and non-overlapping, but adjacent windows of one function are strongly correlated (diurnal, periodic timers). If oracle, validation and held-out seeds can draw windows of the *same function*, the held-out set is not truly unseen. Fix: partition the pool by function-ID hash into disjoint oracle, validation, held-out and dev pools. This mirrors the seed-disjointness rule (AGENTS.md rule 2, thesis A5 seeds).
- **Pool size risk.** Only about 19% of Azure apps average ≥ 1 invocation per *minute*. Windows averaging 1–200 *rps* for 6 minutes may come from few functions, possibly timer-dominated (CV 0). Before committing:
  - count the distinct functions in the pool;
  - report the pool's CV distribution;
  - exclude pure-timer windows, or label them.
- **Domain mismatch.** No public embedding or reranker endpoint trace exists (earlier notes). Azure Functions arrivals are a proxy for request *timing*. State that explicitly.

### Gaps
- The actual number of Azure Functions 2021 functions with 6-minute windows at ≥ 1 rps was not computed this session.
- BurstGPT's data licence and the Mooncake trace licence were not confirmed.
- No reviewer statement was found that *demands* real traces in a NeurIPS E&D benchmark; the expectation is inferred from precedent.

## Q5. Does an optimistic p95 bias the oracle and the agents equally, since scores are relative to the oracle? What does the literature say about relative vs absolute validity?

### Takeaway
No. The bias is **not common-mode**, for three reasons:
1. **The oracle is the most error-exposed config by construction.** It is the cheapest config that passes in simulation, and selecting the best candidate by a model's own estimate systematically overstates how good that candidate is: the optimizer's curse (Smith & Winkler 2006).
2. **The error is config-dependent,** not a constant factor: −10% for the oracle, −36% for a batch-1 config, in the v1 calibration. The dominant measured cause, about 75–105 ms per call, is *additive*, so it hits low-latency tasks and small batches hardest.
3. **The ratio does not cancel because the bias moves the oracle itself.** v1's own sensitivity run showed this: 13 of 15 feasible oracles changed at +45 ms, and the headline model gap stopped being detectable.

So "efficiency relative to the oracle" rewards agreement with the simulator's exact service model. Agents that leave safety margin are scored as inefficient, although they are the ones that would pass on real Modal.

Relative validity is a legitimate argument in the literature, but only when *measured*: SimplerEnv's MMRV and Kadian's SRCC. The architecture literature warns that it holds only if the simulator models the effects that matter.

### Cited Findings
- **The optimizer's curse:** "even if the estimates are unbiased", the chosen alternative's expected true value is below its estimate. The effect shrinks as the true values of the alternatives separate. A 2007 erratum says the paper's Figure 3 disappointment values were understated; the corrected ones are "substantially larger". — [Smith & Winkler, Management Science 52(3):311–322](https://ideas.repec.org/a/inm/ormnsc/v52y2006i3p311-322.html); [correction](https://jimsmith.host.dartmouth.edu/wp-content/uploads/2022/04/pds_correction.pdf)
- **Simulator exploits.** Agents trained in Habitat exploited wall-sliding to beat the "optimal" path. High simulated performance came with SRCC 0.18. — [Kadian et al.](https://ar5iv.labs.arxiv.org/html/1912.06321)
- **What relative validity requires:**
  - preserving the ordering is the goal, measured by MMRV and Pearson on paired evaluations (SimplerEnv); — [SimplerEnv](https://arxiv.org/html/2405.05941)
  - trends are right only when the simulator models the performance effects that matter (FLASH); — [Gibson et al.](https://www.eecs.ucf.edu/~heinrich/papers/fvf.pdf)
  - relative accuracy survives parameter error better than absolute accuracy (IBM); — [Brooks et al.](https://dominoweb.draco.res.ibm.com/reports/RC22621.pdf)
  - unvalidated absolute error can still skew comparative conclusions (PMBS 2019). — [PMBS 2019](https://conferences.computer.org/sc19w/2019/pdfs/PMBS2019-2iUtK30cYDgtqlMxNUuYFr/4lUfbXelCLBHveM7oj4G6U/1fWA1dpAPG2IPz2kokIGd8.pdf)
- **Near-capacity error amplification.** Vidur's error grows from under 5% at 85% load to 12.65% at 95%. CapacityBench oracles run near their limit by design. — [Vidur](https://arxiv.org/html/2405.05465v1)
- **Local evidence (thesis A6, A9):**
  - the oracle's p95 margin is 15% in the simulator and 6% on real Modal;
  - p95 errors per config: −10%, −22%, −36%, −16%;
  - at +45 ms with shifted targets, 13 of 15 oracles change;
  - the Opus–Haiku CI includes 0 at 45 and 90 ms.

### Inferences
- **What the bias does to scores:**
  - (i) The real pass rate of sim-oracles is plausibly well below their 4-of-5 sim rate. v1 had 1 oracle on real, passing only after subtracting the no-op RTT.
  - (ii) Agents closer to the oracle are *more* exposed to simulator error, not less.
  - (iii) A margin-leaving agent loses efficiency in sim but gains real pass probability.

  So the benchmark could invert real-world competence near the frontier. v2 Task 5 (slack analysis, Spearman(efficiency, slack_ms)) is exactly the right diagnostic. If V1 holds (negative correlation, CI excluding 0), the paper must state that high efficiency means "exploits the stated service model". That is the CapacityBench analogue of Kadian's sliding.
- **The fix is principled, not cosmetic:** grade against a reference that is optimal *across a measured family of service models*. v3 Task 5's robust oracle uses offsets (0, e50, e90) derived from validation gaps. This is the standard robust-optimization response to the optimizer's curse, and it makes the benchmark reward margins that are calibrated, not arbitrary.
  - Report both standard and robust scores, and the Kendall τ between the model rankings they give (v3 R1, threshold 0.8).
  - A flip between them would itself be a publishable finding: agent rankings depend on the service model.
- **The family must be multi-dimensional.** A single additive per-batch offset is not enough: calibration also found routing (spread vs LIFO) and scale-down timing (12–133 s) mismatches. Include in the robust family at least:
  - FIFO/spread routing (thesis: +37% p90 cost change, max +300%, 0 pass/fail flips on 360 configs);
  - a scale-down delay drawn from the fitted distribution.
- **Relative validity still has to be measured.** Even with a robust family, the paper needs the Q3 agent-answer rank study to claim it. Without that study, the claim must stay at "planning against a stated service model" (current thesis A4 wording). That claim is honest and workshop-adequate, but weak for E&D main track.

### Gaps
- No paper was found that formally analyses ratio-to-oracle scores under simulator misspecification for *benchmarks* (as opposed to decision analysis or robotics). The optimizer's-curse application to CapacityBench is an inference, not a cited result.
- The real pass rate of sim-oracles is unknown. v3 Task 3, which includes the oracle per task, will give 3–6 data points; the agent-answer study would give more.

## Q6. Audit summary: where CapacityBench v2 falls short, and the cheapest credible fixes, ranked

### Takeaway
At NeurIPS E&D main track, the methodology is **not yet hole-free** on simulator validity. In order of severity, the holes are:
1. **No agent-ranking sim-to-real check.** The relative-validity claim is unmeasured.
2. **The latency definition is incompatible with real Modal.** Targets sit below the measured per-call overhead.
3. **Autoscaler semantics are unvalidated where the calibration found mismatches:** routing, scale-down and buffer behaviour.
4. **The calibration sample is n = 1 trace, 4 configs, with no repeats.** v3 Task 3 at 72 pairs is better but still underpowered, and still lacks repeats.
5. **The oracle is structurally the most error-exposed answer.**
6. **Traffic is all synthetic, and `steady` is Poisson.**

All six fixes together cost well under $1k of Modal credit. Most are already in the v3 plan, except the agent-answer rank study, repeats, CPU-sleep dynamics fitting and function-disjoint trace pools.

### Cited Findings
- All numbers above. The key anchors:
  - Vidur's P95 error ≤ 3.33% static, under 5% at 85% load. — [Vidur](https://arxiv.org/html/2405.05465v1)
  - DistServe and AlpaServe SLO attainment within 2 points. — [DistServe](https://arxiv.org/html/2401.09670); [AlpaServe](https://ar5iv.labs.arxiv.org/html/2302.11665)
  - SimplerEnv MMRV 0.056 and r 0.924 over 6 policies. — [SimplerEnv](https://arxiv.org/html/2405.05941)
  - Kadian SRCC 0.18 rising to 0.844. — [Kadian](https://ar5iv.labs.arxiv.org/html/1912.06321)
  - Azure inter-arrival CV above 1 for 40% of apps. — [Serverless in the Wild](https://ar5iv.labs.arxiv.org/html/2003.03423)
  - Modal prices. — [Modal pricing](https://modal.com/pricing)

### Inferences
Ranked fixes (estimated cost in brackets):
1. **Latency definition** [$0]. Either define the SLO latency as in-container, or add the measured `call_overhead_ms` and regenerate targets (v3 Task 2). Do this before any validation run; otherwise the real verdicts on low-latency tasks are meaningless.
2. **CPU-sleep platform-dynamics sweep** [< $10].
   - 100–300 boundary configs × 2–3 traces, replayed with realized send times.
   - Fit Modal's scale-down delay distribution, routing rule and buffer "active" rule.
   - Feed them into the simulator, or into the robust family.
   - Report verdict agreement with Wilson CIs.
3. **v3 Task 3, enlarged and with repeats** [$75–270]. About 150 (config, trace) pairs instead of 72, plus 3× repeats on about 24 pairs. Keep the pre-registered acceptance, and add the 90th-percentile |p95 error| to the criteria.
4. **Agent-answer rank study** [$60–450]. Replay ≥ 10 models' answers on 12 tasks × 2 held-out traces. Report:
   - Spearman, Kendall and MMRV of per-model sim vs real scores;
   - real pass rate of sim-oracles vs agents;
   - agreement on each pairwise claim.

   This is the single most persuasive addition: the SimplerEnv/Kadian standard.
5. **Robust grading across a measured, multi-dimensional family** [$0 Modal]. Offsets plus routing plus scale-down. Pre-register the standard-vs-robust Kendall τ (v3 R1).
6. **Traffic** [$0 Modal]:
   - replace `steady` Poisson with, or add, Gamma-renewal traffic at empirical CVs (the AlpaServe recipe);
   - build v3 replay pools *function-disjoint* across seed sets;
   - report pool size and CV distribution;
   - report replay and synthetic scores separately;
   - verify the CC-BY-4.0 attribution (cite SOSP '21).
7. **Wording** [$0]. Until items 3–4 land, keep thesis A4's "planning against a stated service model" claim. Cite SimplerEnv and Kadian as the standard the paper is working toward, and Splitwise and AlpaServe as precedent for SLO-level validation.

Total ≈ $150–750. The v3 plan's own caps ($25 measurement + $100 validation) cover items 1–3 only if item 3 stays at 72 pairs. Raise the validation cap to about $300, and add about $450 for item 4, subject to the user's go-ahead.

### Gaps
- The cost figures assume 2–6 mean containers and about 9.5-minute replays. Real v3 task configs could run larger fleets: 16 A100 containers is about $5.50 per replay.
- How large a robust-family member must be for routing and scale-down depends on the CPU-sweep results, which do not exist yet.

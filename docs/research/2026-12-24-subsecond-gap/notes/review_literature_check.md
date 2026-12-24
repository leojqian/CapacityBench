# Adversarial literature check of the round's recommendations (2026-12-24)

The owner asked for a check that the recommendations are the best approach according to the literature. Three adversarial reviewers, all read-only, each tested one part. Every verdict is "keep the structure, acceptable with changes". S marks what a source states and I marks inference. The texts below are condensed from the reviewers' reports; the numbers and sources are kept.

## 1. Arrival model

**Verdict:** keep it, with changes. Don't make the 20 ms tick the graded default until it has been tested as an artifact.

**Model versus replay versus resampling**
- S: Zakay & Feitelson (ICPE'13, https://research.spec.org/icpe_proceedings/2013/p149.pdf) say models "include only those [features] of which the modeler was aware". They advise modelling only the part to manipulate and resampling the rest. They call multiplying arrival times to change load a "crude manipulation".
- S: TraceSplitter (EuroSys'21, https://microsoft.com/en-us/research/uploads/prod/2021/04/tracesplitter-eurosys21.pdf) on ways to change a trace's rate:
  - timespan scaling "distort[s] temporal patterns" and "may create longer-lasting bursts … deceptive overload";
  - rescaling counts per interval can "eliminate or exaggerate the fine-grained burstiness";
  - random sampling under- or over-represents rare events;
  - a model's efficacy "crucially depends on the quality of the model".
- S: Splitwise (arXiv 2311.18677) and DynamoLLM (arXiv 2408.00741), from the team that released the traces, use Poisson load. DynamoLLM calls its traces "a subset of invocations", so the 2024 trace is very likely sampled.
- I: a rate-matched block bootstrap gives the strongest realism claim. Its parameters: whole windows, or stationary-bootstrap blocks (Politis & Romano 1994) of at least 60–120 s; day-split pools; at most ±10% time-scaling.
- I: it cannot grade, because:
  - it has no data below 10 req/s;
  - rate control is coarse (time-scaling stretches the tick, thinning dilutes the clumps);
  - it imports any artifact;
  - `render()` cannot describe it by parameters (rule 2).
- I: use it as the validation reference.

**The claim that "no standard family can produce the dip" is false as written**
- The claim holds for Cox, MMPP, linear Hawkes, Neyman–Scott, compound Poisson and renewal processes. It does not hold for the MAP family.
- S: MAPs are dense in the marked point processes (Asmussen & Koole 1993).
- S: MAP(2) has a negative lower bound on lag-1 correlation when SCV > 1 (Bodrog et al.; the LINE solver's MAP2CorrelationBounds).
- S: KPC-Toolbox (Casale, Zhang & Smirni, PEVA 2010) picks moments and autocorrelations by their sensitivity in a MAP/M/1 queue. It is built for positive, geometrically decaying autocorrelation.
- I: the proposal is itself a MAP. Poisson input cleared at Poisson ticks (jitter CV 1.0) is a BMAP (Lucantoni 1991), the "stochastic clearing" output process, with IDC(0+) = 1 + 2λP and IDC(∞) = 1. Frame it that way.
- I: a general MAP fitted with KPC or EM adds nothing here, because:
  - with low order it cannot hold both the negative sub-second correlation and the slow positive modulation;
  - EM is dominated by the 35% of gaps under 1 ms;
  - the result is uninterpretable and cannot be rendered in words.

**Is the 20 ms tick an artifact?**
- S: the dataset card says only "TIMESTAMP | Invocation time". Neither DynamoLLM nor Splitwise says where the timestamp is taken.
- S: a sister dataset's "timestamp" turned out to be call end (AzurePublicDataset issue #73).
- S: the Chutes trace (arXiv 2608.13573, github.com/HarvardMadSys/chutes_workload) is one year of unsampled per-request data. It reports positive lag-1 gap autocorrelation for many bursty models, against Azure's −0.12. Its CV is measured per minute.
- I: a pipeline artifact is the more likely explanation: LLM engine step boundaries every 15–30 ms, batched log flushing, or an upstream poller. Because the tick equals the grid's `wait_ms` of 20, an artifact could decide which batching config is optimal.
- Proposed artifact tests:
  - Is P stable across days and rate?
  - Do the code and conversation streams share tick phase (cross pair-correlation at 0–1 ms)?
  - Are requests within a clump token-similar?
  - Does Chutes, per model and per `instance_id`, show the dip, the refractory deficit and the negative lag-1?
  - Does Modal's input plane clump requests inside a container under a Poisson client (about $0.1)?

**Ranking**
1. The proposal, with changes:
   - keep OU as a time change with s = σ²λ̄;
   - reframe the tick as a BMAP;
   - make the sub-second layer a pre-registered switch: tick only if the artifact tests and the Modal probe support it, otherwise Poisson plus OU, with tick as a labelled arm;
   - add a decision-relevant equivalence check, oracle agreement against the bootstrap reference, and choose the simpler model when the two are equal;
   - keep Gamma 0.36 as the stress arm.
2. A rate-matched block bootstrap as the generator from 10 to 87 req/s. Better used as the validation reference.
3. A general MAP or BMAP fitted with EM or KPC.

## 2. Gap model

**Verdict:** acceptable with changes. Keep the persistent keyed draw and the floor bound. Change the upper truncation, handle input uncertainty, and add handler-speed variation.

**Input modelling at n = 9**
- S: Law (WSC16, https://www.informs-sim.org/wsc16papers/012.pdf) says:
  - fitted distributions beat empirical ones when they fit;
  - an empirical distribution cannot exceed [X(1), X(n)], "a problem if n is 'small'";
  - goodness-of-fit tests have low power.
- S: Song, Nelson & Pegden (WSC14) say one point estimate "assumes away the very real uncertainty about the input model". Propagate the uncertainty with a bootstrap or Bayesian posterior.
- S: Barton & Schruben (via Barton, Lam & Song, WSC18) found nominal 90% intervals covered 20% at n = 500 when input error was ignored.
- S: He & Song (WSC24) warn that ignoring input uncertainty in simulation optimization "may lead to a solution with poor system performance".
- S: Chick (OR 2001) samples the parameters and the family from the posterior.
- M, computed on the 9 values:
  - σ_log = 0.068, with a 95% interval of [0.046, 0.131]. Without the 153 ms host it is 0.050.
  - The maximum-likelihood median (the geometric mean) is 134.0 ms, not 131.6.
  - Truncation to [111, 159] removes 1.10% of the mass (0.75% below, 0.34% above).
  - Shapiro–Wilk on the logs gives p = 0.44, so the family is not identifiable.
  - The median of the slowest of K containers' gaps, for K = 2, 4, 8, 16: 137, 141, 145, 148 ms at σ 0.07, and 141, 150, 158, 165 ms at σ 0.131.
- M: with n draws, the expected mass inside [X(1), X(n)] is (n−1)/(n+1) = 80%. A new container exceeds the maximum with probability 1/10. Among 16 new containers, the chance that one does is 64%.
- I: truncating at the observed maximum is not standard, and the cap has no role in the bound. Keep a lower floor only, plus a sanity cap near 1.5× the median.
- I: the 9 values are not exchangeable. They span:
  - 4 GPU types plus CPU probes;
  - two `wait_ms` levels (the 10 → 100 effect of 5–18 ms is confounded with the container);
  - three measurement methods.
  Run the `wait_ms` probe before fixing σ.

**Stragglers and handler speed**
- S: Sinha et al. (arXiv 2208.11035) found slow units in distinct groups, for example 18% of GPUs about 67% slower. DynamicCloudSim uses p = 0.015 at 0.5× speed.
- M: zero stragglers in 9 still allows a rate up to 28% at 95% confidence. About 29 containers are needed to see a 10% slow group with 95% probability.
- I: make a straggler mixture a sensitivity arm (p 0.05–0.10 at +30%). Optionally measure about 20 more containers (≈ $4).
- F, read-only from `region_exp/bge-reranker-v2-m3.json`: the three T4 hosts had `host_vs_median_ratio` 0.94–0.96, 0.96–0.97, and 1.11 at b = 1 falling to 0.90 at b = 16.
- I: so the variation is not one multiplier, and the median table may be about 5% biased. On a T4 at b = 32, ±5–10% of h ≈ 5,283 ms is 260–530 ms, against a 48 ms gap spread. Leaving it out tilts oracles toward T4 and large batches. Add a per-container handler multiplier on its own spawn key as a sensitivity arm.

**Persistent draw, no per-batch noise**
- S: within-unit variance is much smaller than between-unit variance (Sinha et al.; Leitner & Cito). Ginzburg & Freedman call the differences "stable enough to exploit". Kalibera & Jones (ISMM 2013) frame such data as variance components (random effects).
- I: within-container SD ≈ 2.4–5.8 ms and between-container SD ≈ 9 ms, so the intraclass correlation is about 0.7–0.93. Kingman's formula makes per-batch noise negligible (service CV² ≈ 0.0014). Check the within-container p99 and maximum in the probe data, and state the no-drift assumption.

**CRN and the bound**
- S: synchronised inverse-CDF draws keyed by entity are the standard (Glasserman & Yao 1992). The oracle is a sample-path (SAA) problem (Kleywegt, Shapiro & Homem-de-Mello).
- I:
  - the support floor is admissible;
  - a bound on realised draws gains nothing, since the minimum over 4,096 draws is ≈ 111;
  - with a handler multiplier, the bound uses h(b)·m_min + floor;
  - routing to the most-recently-idle container favours fast containers, so compare it against random routing as a diagnostic.

**Ranking**
1. Modified G1:
   - location 134.0 ms;
   - posterior-predictive log-Student-t (ν 8, scale 0.072);
   - lower floor kept and the 159 cap dropped (sanity cap 1.5× median);
   - fit after the `wait_ms` check;
   - sensitivity arms: σ 0.046 and 0.131, a straggler mixture, the handler slope.
2. The proposal as is, plus those arms.
3. Hierarchical Bayesian draws per trace. Better as an analysis tool.

## 3. Validation and grading

**Verdict:** acceptable with changes.

**Validation**
- S: Sargent (WSC 2015) says to fix accuracy in advance, use several conditions, and prefer intervals or tests. Sargent (J. Simulation 2015) gives an interval hypothesis test.
- S: Balci & Sargent say the model user's risk must be kept small.
- S: Robinson & Froese (2004) say conventional tests "are more likely to validate a model if they have low power", and recommend equivalence tests (TOST).
- S: Kleijnen, Cheng & Bettonvil (2001) show that bootstrapping over subruns gives the correct type I error.
- S: Ferson, Oberkampf & Ginzburg (2008) propose u-pooling of PIT values across conditions. MLPerf treats tail percentiles as binomial.
- I:
  - On single-container runs, p95 is monotone in the one gap. The band check then mostly restates the gap-range check, and the ±10% median check fails correct models on slow hosts.
  - With 5 band checks at 0.88 coverage, the chance of a false failure is about 47%, while biased models still pass.
  - Measurement noise is missing from the band.
- Fixes:
  - mechanism checks conditional on the measured gap: TOST or Sargent's interval test, a ±10% margin, block-bootstrap variance;
  - pooled PIT under one family-wise rule with a stated consequence on failure;
  - R ≥ 200 draws;
  - pre-register the expected out-of-range rate for new gaps (n = 9; at σ 0.131, 18% of the mass lies outside [111, 159]).

**The pass rule**
- S: Andradóttir & Kim (2010) and Batur & Kim (2010) frame feasibility determination as two steps, with tolerance and a guarantee on correct decisions. Hunter & Pasupathy (2013) give optimal sample allocation for this. Luedtke & Ahmed (2008) solve a sample problem at a risk level below the target to get feasibility with high probability. Dumouchelle et al. (arXiv 2610.19027) make related points.
- I: the 4-of-5 oracle is an optimistic SAA of P(pass) ≥ 0.8 with N = 5. Keep it for grading, and pre-register a chance-constrained oracle arm (20–50 seeds, a Clopper–Pearson threshold). An agent that matches the oracle expects about P4of5(p), which is ≈ 0.84 at p = 0.85.

**Oracle stability**
- S: Mak, Morton & Wood (1999) solve k sampled problems for a lower bound, evaluate the candidate on a large independent sample, and put a t-interval on the gap. Bayraksan & Morton use about 30 replications.
- I: 3 re-solves are undersized. Instead:
  - a reliability audit: per-config p̂ with Clopper–Pearson over at least 100 stability seeds, P(≥ 4/5), and the expected-score ceiling;
  - 10–20 re-solves reporting the oracle-cost distribution and the alternative-oracle noise floor.

**Benchmark validity**
- S: Bouthillier et al. (MLSys 2021) found that randomising more sources of variation gives better estimates. Agarwal et al. (NeurIPS 2021) and Miller (arXiv 2411.00640) call for intervals. τ-bench introduced pass^k.
- I: add a two-way bootstrap over tasks and alternative held-out sets (stability role) as reported error bars. The frozen held-out score stays official.

**Source caveats from the reviewers:** several sources were checked only at abstract or snippet level. Among them: Batur & Kim, Andradóttir & Kim, Luedtke & Ahmed, Mak–Morton–Wood, Ferson, Robinson & Froese, Chick, Kalibera & Jones, and Biller & Nelson.

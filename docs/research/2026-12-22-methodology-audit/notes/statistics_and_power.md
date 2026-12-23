# Statistics, pre-registration and power: audit of the CapacityBench v2 design

Scope: the v2 confirmatory design in `docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md` (Task 6 `v2_report`, Task 7 V1–V8), the existing estimators in `analysis/report.py` and `analysis/v2_report.py`, and the v1 data. Every number marked "computed" was produced in this session from repo data. The scripts are in `a local scratch folder (not committed)` (`power.py`, `mde.py`, `icc2.py`, `sel.py`, `cov.py`, `base_v2.py`). That directory is temporary, so copy the scripts into the repo if they are to be cited.

Data used:
- v1 per-sample scores for all 6 models: 24 tasks × 3 epochs × 2 modes. Read with `report.read_logs` from `cb-v2/logs` and `cb-v2/logs-extra`. The per-model means reproduce `results/extended/summary.csv` exactly.
- v1 slack rehearsal: `results/v2/slack_v1_rehearsal/slack.csv`.
- A fresh run of 4 baselines on the 96 v2 tasks: `queueing`, `constant`, `local`, and `random` with 3 reps (the plan uses 10). This is not the plan's `search_baselines.csv`, which does not exist yet. It took about 4 min of CPU. It is used only to estimate slot clustering.

**Bottom line for the coordinator.** Five things a skeptical NeurIPS/ICLR reviewer would flag, in order of severity:
1. **The bootstrap clusters on task, but the 96 tasks are 24 slots × 4 replicates.** Computed: task-score ICC within slots is 0.14–0.74, and with ICC ≈ 0.25 a task-level bootstrap covers about 85% at nominal 95%.
2. **V2's prediction ("the CI includes 0") is not a test.** It is guaranteed by low power.
3. **V1 is badly specified.** It pools across models (a Simpson risk), 76% of its slack values are tied at 0, and its sign was seen in the rehearsal before the switch to two-sided. Its power is only enough for |ρ| ≥ 0.23–0.46.
4. **"Best model" selection in V3/V4.** In practice it costs little, because Opus dominates. It is still an avoidable hole: pre-name the model.
5. **5 of 96 v2 oracles pass only 2–3 of 5 held-out traces.** All v1 oracles passed at least 4 of 5. This caps the score on those tasks and shows that the 4-of-5 rule with 5 traces is noisy.

Power for V3, V4 and V5 is not the problem. With v1-like effects they are near-certain to reject. That cuts the other way: V5 is close to an uninformative replication.

---

## 1. Current best practice for LLM/agent eval statistics (clustered tasks, epochs, bounded zero-inflated scores)

### Takeaway
The 2024–2026 consensus has five parts:
- Treat tasks as a sample from a super-population.
- Cluster standard errors on the unit of randomisation.
- Use paired differences.
- Use epochs (resamples) to reduce within-task variance.
- Do a power analysis.

The 2025–2026 follow-ups add two warnings:
- CLT and bootstrap intervals under-cover at small n, which here means 24 slot clusters.
- Hierarchical (multilevel) models or hierarchical bootstraps are preferred when data are nested.

CapacityBench's nesting is slot → replicate task → epoch, and its scores are bounded and zero-inflated. That places it exactly in the regime these papers warn about.

### Cited Findings
- Miller (Anthropic), "Adding Error Bars to Evals":
  - Questions are draws from an unseen super-population.
  - Compute clustered SEs when questions come in related groups. Clustered SEs were up to about 3× the naive SE on real evals.
  - The paired-clustered SE formula is Eq. 8.
  - It recommends the paired SE "wherever practicable".
  — [Miller 2024, arXiv 2411.00640](https://arxiv.org/html/2411.00640v1)
- Miller's sample-size formula is n = (z_{α/2}+z_β)² (ω² + σ_A²/K_A + σ_B²/K_B) / δ², where ω² is the variance of the task-level true difference and σ²/K is the epoch-noise term. The MDE is δ = (z_{α/2}+z_β)·√((ω²+σ_A²/K_A+σ_B²/K_B)/n). In the paper's example, raising K from 1 to 10 cut the MDE from 13.2% to 7.5% at n = 198. — [Miller 2024](https://arxiv.org/html/2411.00640v1)
- Miller does not discuss multiple-comparison corrections. — [Miller 2024](https://arxiv.org/html/2411.00640v1)
- Anthropic's blog version recommends clustering on the unit of randomisation, reporting the cluster count beside the question count, and running a power analysis. It says Inspect computes SEs correctly over its `epochs` parameter. — [Anthropic, "A statistical approach to model evaluations"](https://www.anthropic.com/research/statistical-approach-to-model-evals)
- Bowyer, Aitchison and Ivanova (ICML 2025 spotlight position paper):
  - CLT-based error bars "dramatically underestimate" uncertainty on small benchmarks.
  - "Bootstrap intervals also perform poorly."
  - At N = 100 IID binary items, nominal 95% CLT intervals cover about 92.5%.
  - For clustered questions they recommend a Bayesian beta-binomial clustered model, and say no readily available frequentist method fits; the clustered CLT SE also fails at small N.
  - They do not treat graded or continuous bounded scores.
  — [Bowyer et al. 2025, arXiv 2503.01747](https://arxiv.org/html/2503.01747); [PMLR v267](https://proceedings.mlr.press/v267/bowyer25a.html)
- HiBayES (UK AISI): a hierarchical Bayesian GLM framework for evals with nested data, small samples and stochastic outputs. It is reported to work below 20 data points per evaluation. In a two-LLM comparison it found no meaningful difference where t-tests did. — [AISI blog](https://www.aisi.gov.uk/blog/hibayes-improving-llm-evaluation-with-hierarchical-bayesian-modelling); [arXiv 2505.05602](https://arxiv.org/html/2505.05602v3)
- Luettgau et al. (ICML 2026 workshop), "Why Hierarchical Structure Matters for UQ in Agentic AI Evaluation", compared naive CIs, item bootstrap, cluster bootstrap and hierarchical Bayesian GLMs:
  - Methods that ignore hierarchy give biased estimates and spurious significant differences.
  - Cluster-bootstrap point estimates shift substantially across data regimes.
  - The hierarchical GLM's reasoning-effect estimate was "4x less sensitive to data regime than the cluster bootstrap".
  — [ICML 2026 poster page](https://icml.cc/virtual/2026/74534); [OpenReview](https://openreview.net/forum?id=5zTTxKCV9x)
- A 2025 imprecise-probability critique notes that HiBayES relies on non-informative priors. — [arXiv 2511.00527](https://arxiv.org/pdf/2511.00527)
- METR's time-horizon paper builds its 95% CIs with a three-level hierarchical bootstrap: task families, then tasks, then attempts. This is a direct precedent for slot → task → epoch. — [METR, arXiv 2503.14499](https://arxiv.org/html/2503.14499v1)
- Madaan et al. measured seed variance from 10 identically configured 7B training runs. Seed variance was often smaller than bootstrapped 95% CIs. They urge accounting for variance when comparing models. — [Madaan et al. 2024, arXiv 2406.10229](https://arxiv.org/abs/2406.10229)
- Few-cluster inference in econometrics:
  - The number of clusters alone does not settle reliability; unequal cluster sizes and few "treated" clusters matter.
  - The wild cluster bootstrap can under- or over-reject severely with few treated clusters.
  - They propose a subcluster wild bootstrap.
  — [MacKinnon & Webb, QED WP 1387](https://ageconsearch.umn.edu/record/274713/files/qed_wp_1387.pdf); [Econometrics Journal 2018](https://academic.oup.com/ectj/article-abstract/21/2/114/5078969)

### Inferences
- **What CapacityBench does now** (`report.bootstrap_means`, `_paired`; `v2_report.v1_line`): a percentile bootstrap over **task** means with B = 2000. The p-value is 2·min(share ≤ 0, share ≥ 0), with a floor of 1/2001. The V1 bootstrap clusters on `task_id`. That satisfies Miller's "paired" and "epochs averaged within task" advice, but not his "cluster on the unit of randomisation". In v2 the unit of randomisation for task *design* is the slot combination (scenario × profile × tightness), with 4 replicates each. The fix is in §2.
- **Bounded and zero-inflated scores** (computed). In v1, 47% of all samples score exactly 0 and 25% exactly 1. Per model-mode, P(score = 0) runs from 0.06 (Opus) to 0.94 (Qwen oneshot).
  - Normal-theory intervals at the *task-mean* level, for paired differences over 24+ clusters, behave acceptably in simulation (§2: cluster-t covers 0.94–0.95).
  - Percentile bootstraps at G = 24 under-cover (0.92). This agrees with Bowyer et al.
  - For pass rates, Wilson or Beta intervals are the recommended form.
- **Epochs are a cheap lever for mid-tier models** (computed from v1). The share of task-mean variance that comes from epoch noise (σ²_within / 3 ÷ Var(task mean)) is:

  | Model | loadtest | oneshot |
  |---|---|---|
  | Opus | 0.08 | 0.23 |
  | Sonnet | 0.26 | 0.48 |
  | Haiku | 0.66 | 0.46 |
  | gpt-oss-20b | 0.83 | about 1 |
  | Qwen | 0.77 | 0.38 |

  Epoch ICC for Haiku loadtest is 0.15 and for gpt-oss-20b loadtest 0.07; for Opus loadtest it is 0.80. So for any comparison involving Haiku, gpt-oss or Qwen, going from 3 to 5 epochs cuts the variance materially. For Opus it barely matters. Miller's formula makes the same point: when σ²/K is comparable to ω², raise K.
- **A reviewer-proof primary analysis** would be a pre-specified slot-cluster analysis (§2) with a secondary hierarchical model, either HiBayES or a mixed-effects model with slot, task and epoch levels, reported as a robustness check. Mirroring METR, a three-level hierarchical bootstrap (slot → task → epoch) is the simplest frequentist analogue.

### Gaps
- I did not retrieve Bowyer et al.'s per-N bootstrap coverage numbers; only the N = 100 CLT figure (≈92.5%) is quoted.
- I did not check Epoch AI's methodology notes, or OpenAI's simple-evals statistical guidance.
- No source found treats zero-inflated, continuous, bounded scores in LLM evals specifically. The recommendation to work at the task-mean level with cluster-robust inference is my inference.

---

## 2. Is a task-level bootstrap correct when 96 tasks are 24 slots × 4 replicates? Effective n

### Takeaway
No. Replicates of a slot share scenario, profile, tightness, GPU options and prices. Their scores are correlated:
- Computed task-score ICC within slots on v2 baselines: 0.14–0.74.
- Oracle log-cost ICC: 0.73.

Resample **slots** (24 clusters), not tasks. The effective n for a paired model difference is probably 37–81, not 96. For a single model's mean score it is probably 30–68. A task-level bootstrap at ICC ≈ 0.25 covered about 85% at nominal 95% in simulation. A slot-cluster bootstrap covered about 92%, and a slot-cluster t-interval about 95%.

### Cited Findings
- Clustering is required whenever items are not independently sampled, and the SE should be clustered on the unit of randomisation. — [Miller 2024](https://arxiv.org/html/2411.00640v1); [Anthropic blog](https://www.anthropic.com/research/statistical-approach-to-model-evals)
- Ignoring hierarchy yields spurious significance in agentic evals. — [Luettgau et al., ICML 2026 workshop](https://icml.cc/virtual/2026/74534)
- Few-cluster bootstraps are unreliable in some configurations. — [MacKinnon & Webb](https://ageconsearch.umn.edu/record/274713/files/qed_wp_1387.pdf)
- **Computed (v2 tasks, `icc2.py`).** Clusters are taken from `generation_log.jsonl` as `(slot_index − 200) mod 24`, giving 24 clusters × 4 tasks.
  - Grouping by the task-ID string instead gives one 2-task and one 6-task "slot". At least one replicate's ID carries a different tightness label from its slot-mates, apparently because generation fell through to the next tightness. **The cluster variable must be pre-registered as the slot index, not parsed from the ID.**

  One-way ICC(1) of task scores within slot:

  | Baseline | Mean score | Slot ICC |
  |---|---|---|
  | `constant` | 0.289 | +0.74 |
  | `local` | 0.314 | +0.29 |
  | `queueing` | 0.138 | +0.25 |
  | `random` (3 reps) | 0.169 | +0.14 |
  | Oracle log held-out cost | — | +0.73 |
  | Oracle GPU price rank | — | +0.58 |

  Paired-difference ICCs are lower: local − queueing +0.06 (SD 0.439); local − random +0.24; local − constant +0.12; queueing − constant +0.53.
- **Computed coverage simulation (`cov.py`, 2000 reps, B = 1000).** The population is 192 v1 task-level paired differences between adjacent-ability models, both modes (mean 0.244, SD 0.343, 21% exactly 0). The design is 24 clusters × 4 tasks; each replicate copies its cluster's value with probability p, so ICC ≈ p².

  | Setting | Task-level percentile bootstrap (current code) | Slot-cluster percentile bootstrap | Slot-cluster t (df = 23) |
  |---|---|---|---|
  | p = 0, ICC = 0 | 0.944 | 0.926 | 0.948 |
  | p = 0.25, ICC ≈ 0.06 | 0.914 | 0.922 | 0.942 |
  | p = 0.5, ICC ≈ 0.25 | **0.850** | 0.924 | **0.950** |
  | v1 design, G = 24 × 1 | 0.919 | — | 0.938 (t) |
  | G = 8 (the v1 +90 ms shifted subset size) | 0.888 (percentile) | — | 0.945 (t) |

  Monte Carlo SE is about 0.005.

### Inferences
- **Effective n.** DEFF = 1 + (m − 1)·ICC with m = 4, and n_eff = 96 / DEFF.
  - Paired differences (ICC 0.06–0.53): DEFF 1.18–2.59, n_eff ≈ 81–37.
  - Single-model means (ICC 0.14–0.74): DEFF 1.42–3.22, n_eff ≈ 68–30.
  - The hard floor is 24 (ICC = 1), when replicates add nothing. This is how the paper should state its "96 tasks": **"96 tasks in 24 slot clusters (effective n ≈ 40–80 for paired comparisons)"**, as Miller recommends (report the cluster count beside the item count).
- **Concrete fixes,** in order of preference:
  1. The primary interval for every paired comparison (V3, V4, V5, all pairs) is a slot-cluster t-interval on slot-mean differences (mean over the 4 tasks and 3 epochs in a slot), with df = 23. A slot-cluster BCa bootstrap is an acceptable alternative. The percentile bootstrap at G = 24 under-covers by about 3 points.
  2. V1's bootstrap resamples slots (each slot carries all its answers).
  3. `ranking_stability` and all summary CIs resample slots.
  4. As a secondary analysis, a three-level hierarchical bootstrap (slot → task → epoch, as in METR) or HiBayES / a mixed model with random intercepts for slot and task.
  5. Pre-register that the conclusion holds only if the primary and the hierarchical secondary agree in sign and significance. Otherwise report it as fragile.
- **The p-value construction** 2·min(P(boot ≤ 0), P(boot ≥ 0)) is a bootstrap confidence-inversion p-value, not a null-resampled test. It is acceptable when stated as such. With the cluster-t primary, use the t p-value directly; Holm then applies cleanly.
- **The ICC for LLM scores on v2 is unknown until the run.** The baseline proxies suggest 0.1–0.5. Pre-register that the analysis uses slot clustering whatever the realised ICC, rather than a test for clustering. A data-dependent choice of clustering is itself a forking path.

### Gaps
- LLM-score slot ICC cannot be estimated before the v2 run. v1 has one task per slot, so slot and task variance are confounded.
- The coverage simulation uses an assumed replicate-sharing mechanism and the v1 difference distribution as the population. It shows direction and rough size, not exact v2 coverage.

---

## 3. Power: minimum detectable differences for V5, V3, V4 (and V1)

### Takeaway
At 96 tasks in 24 slots, with 80% power and α = 0.0125 (the Holm worst case for the first-ordered test):
- **V5** (σ_d = 0.385): MDE ≈ **0.15–0.22**, depending on slot ICC (0.05–0.5). The v1 effect was 0.485, so V5 has power ≈ 1.00 and is close to uninformative.
- **V3/V4,** with a conservative σ_d = 0.44: MDE ≈ **0.17–0.25**. If v1-like gaps between frontier models and baselines persist (Opus ≈ 0.9 against the v2 baselines' 0.14–0.31, and 0.53 even for the per-task best of 4 baselines), power is about 1.
- **Close model pairs** such as Opus − Sonnet (σ_d 0.17–0.26): MDE ≈ 0.06–0.15.
- **V1** (pooled Spearman): MDE |ρ| ≈ **0.23–0.46**. The rehearsal ρ was +0.10, so V1 is badly underpowered for effects of that size.
- **V2 as a "CI includes 0" prediction** has a true-gap-0.15 power of only 0.40–0.79. So "including 0" is the expected outcome even if a real gap exists. **It is not evidence of robustness.**

### Cited Findings
- The MDE formula: δ = (z_{α/2}+z_β)·√((ω²+σ_A²/K_A+σ_B²/K_B)/n). — [Miller 2024](https://arxiv.org/html/2411.00640v1)
- Clustered versions replace n with the effective number of clusters. — [Miller 2024, App. C as summarised](https://arxiv.org/html/2411.00640v1)
- **Computed from v1** (`power.py`): paired task-level differences, each task the mean of 3 epochs, n = 24.

  | Comparison | Mean diff | σ_d | corr(A,B) | Share of tasks with diff exactly 0 |
  |---|---|---|---|---|
  | Opus − Haiku, oneshot (V5) | +0.485 | **0.385** | −0.06 | 0.04 |
  | Opus − Sonnet, loadtest | +0.063 | 0.167 | +0.80 | 0.50 |
  | Opus − Sonnet, oneshot | +0.175 | 0.264 | +0.45 | 0.42 |
  | Sonnet − Haiku, oneshot | +0.310 | 0.421 | — | — |

- **Computed from the v2 baseline run:** baseline − baseline difference SDs are 0.40–0.44. The per-task max over the 4 baselines averages 0.532.
- v1 post-hoc shifted result (+45 ms, shifted targets): Opus − Haiku oneshot +0.150 [−0.069, +0.394] on 15 feasible tasks; loadtest −0.009 [−0.174, +0.156]. — `results/sensitivity/paired_shifted.csv`
- V1 rehearsal (computed, `sel.py`):
  - Pooled Spearman over 303 passing answers in 24 tasks: +0.096.
  - Task-cluster bootstrap CI [−0.125, +0.377], SE 0.128.
  - 231 of 303 answers (76%) have `slack_ms` = 0, and 48% have efficiency exactly 1.
  - Per (model, mode), ρ ranges from −0.40 (Qwen loadtest) to +0.45 (Opus oneshot). — `results/v2/slack_v1_rehearsal/spearman.csv`

### Inferences
**Assumptions and arithmetic (`mde.py`).**
- Two-sided test, 80% power.
- n = 96 tasks, n_eff = 96 / (1 + 3ρ_slot).
- t critical values with df = 23 (24 clusters − 1). This is conservative when ρ ≈ 0.
- σ_d is taken from v1, where σ_d already includes epoch noise at K = 3, so no separate σ²/K term is needed. This assumes v2 tasks resemble v1 tasks in difficulty spread.
- Critical values: t₀.₉₇₅,₂₃ = 2.069; t₀.₉₉₃₇₅,₂₃ = 2.710; t₀.₈,₂₃ = 0.858.

**Worked example (V5, ρ_slot = 0.25).** DEFF = 1.75, so n_eff = 54.9. SE = 0.385 / √54.9 = 0.0519. MDE = (2.710 + 0.858) × 0.0519 = **0.185**.

MDE table:

| Case | α | ρ = 0 | ρ = .05 | ρ = .25 | ρ = .5 | ρ = 1 (n_eff = 24) |
|---|---|---|---|---|---|---|
| V5 (σ_d = 0.385) | 0.05 | 0.115 | 0.123 | 0.152 | 0.182 | 0.230 |
| V5 | 0.0125 | 0.140 | 0.150 | 0.185 | 0.221 | 0.280 |
| Opus − Sonnet, loadtest (σ_d = 0.167) | 0.0125 | 0.061 | 0.065 | 0.080 | 0.096 | 0.122 |
| Opus − Sonnet, oneshot (σ_d = 0.264) | 0.0125 | 0.096 | 0.103 | 0.127 | 0.152 | 0.192 |
| Model − baseline, conservative (σ_d = 0.44) | 0.05 | 0.131 | 0.141 | 0.174 | 0.208 | 0.263 |
| Model − baseline, conservative | 0.0125 | 0.160 | 0.172 | 0.212 | 0.253 | 0.320 |

**V5 power** (noncentral t, α = 0.0125, σ_d = 0.385):

| True gap | ρ = 0.05 | ρ = 0.25 | ρ = 0.5 |
|---|---|---|---|
| 0.10 | 0.39 | 0.24 | 0.16 |
| 0.15 | 0.79 | 0.58 | 0.40 |
| 0.20 | 0.97 | 0.86 | 0.69 |
| 0.485 (v1) | 1.00 | 1.00 | 1.00 |

What this means for each hypothesis:
- **V5 is a near-certain replication.** It is worth keeping as a sanity anchor. A reviewer will not credit it as new evidence, because the effect was seen at 24 tasks with CI [0.34, 0.63].
- **V3 and V4 are near-certain to reject if the v1 ordering holds.** Their real informational value is the *size* of the gap and whether a budget-matched search closes it in `loadtest`. Report the CI width; do not frame them as hypothesis tests.
- **V2 is the hole.** "The CI includes 0" is guaranteed by low power: at a true shifted gap of 0.15, the chance of including 0 is 0.21–0.60. The v1 shifted analysis also ran on only 15 (+45 ms) or 8 (+90 ms) feasible tasks. In v2, the feasible subset at +45 ms will likewise be smaller than 96, so power is lower still.

  **Fix.** Make the robustness claim an explicit test:
  - (a) An **interaction test**: gap(Δ = 0) − gap(Δ = 45) on the same feasible tasks, slot-clustered, with the direction predicted (the gap shrinks). Or
  - (b) An **equivalence test (TOST)** with a pre-registered margin, for example |gap| < 0.10, if the claim is "no difference". Or
  - (c) Both.

  Pre-register how infeasible tasks are handled (conditioning on feasibility changes the estimand). Report the feasible-task count.

**V1 power.**
- In v2, about 1840 passing answers are expected: the v1 pass rates of 6 models × 2 modes sum to 6.38 × 72 answers per 24 tasks = 459 per 24 tasks, × 4.
- Assume the SE scales with the effective number of clusters: SE ≈ 0.128·√(24 / n_eff), which is 0.064–0.128 for n_eff = 96–24.
- MDE |ρ| = (2.710 + 0.858) × SE ≈ **0.23–0.46** at α = 0.0125, or 0.19–0.37 at α = 0.05.
- Against a rehearsal |ρ| ≈ 0.10, power is low, and a null V1 is the likely outcome.
- The test is also blunted by heavy ties: 76% of slack values are 0, and slack is censored at 90 ms on a 6-level grid.

  **Fix.** Either make the slack grid finer (for example 0–120 ms in 5 ms steps; CPU only), or replace Spearman with a model of P(slack > 0) against efficiency. Report a within-(model, mode) stratified estimate (§5).
- **More epochs** help the Haiku and open-weight comparisons (epoch noise is 46–100% of their task-mean variance) but not Opus. Moving from 3 to 5 epochs on Haiku would cut V5's σ_d by roughly 10–20%. Not needed for V5 itself.

### Gaps
- The v2 σ_d for V3 and V4 cannot be computed until models run; the 0.44 used here is a conservative proxy from baseline − baseline differences.
- The V1 SE scaling assumes cluster-dominated variance. With about 19 answers per task, the real SE may be somewhat smaller.

---

## 4. Selecting the "best model" before comparing to a baseline (V3, V4)

### Takeaway
Choosing the max-mean model, then testing it against a baseline with an ordinary paired CI, is a post-selection inference error, the "winner's curse". It is easy to fix, and in v1 the bias would have been negligible, because Opus is the best model in 99–100% of bootstrap resamples. Pre-name the model (Opus 5.5 for both V3 and V4) as primary. Optionally, report all 6 models against the baseline with max-T (Dunnett-type) simultaneous intervals, or a Multiple-Comparisons-with-the-Best set. The baseline side has the same issue: "max over random/local/tpe".

### Cited Findings
- Leaderboard winners are the population-best only 0–58% of the time under prompt resampling. Paired-bootstrap Multiple Comparisons with the Best restores at least 95% family-wise coverage and returns a *set* of plausible winners; on calibrated leaderboards those sets contain 8–35 models. — [Jain, "The Leaderboard Lottery", ICML 2026 Hypothesis Testing workshop](https://icml.cc/virtual/2026/80012)
- Valid rank inference needs simultaneous confidence sets for pairwise differences (Mogstad et al. 2024). Romano–Wolf step-down rank sets use a bootstrap of the studentised maximum. — [Rank Confidence Sequences, arXiv 2609.32211](https://arxiv.org/pdf/2609.32211); [Prediction-powered ranking, arXiv 2402.17826](https://arxiv.org/html/2402.17826v2)
- CapacityBench's own H5 already makes the argument: "Choosing 'best vs. worst' after the runs would inflate the difference." — `docs/thesis.md` A7
- **Computed (`sel.py`, v1, 4000 bootstrap draws).**
  - P(the bootstrap-selected best equals the full-sample best, Opus) is 0.99 in loadtest and 1.00 in oneshot.
  - Split-half optimism (select on half A, evaluate the winner on half B) is +0.0034 in loadtest and +0.0036 in oneshot.
  - Mean inter-model correlation of task means is 0.28 (loadtest) and 0.19 (oneshot).
  - The simulated two-sided max-|Z| critical value for 6 comparisons against a common baseline (correlation 0.5) is 2.566 at α = 0.05, against 1.960, and 3.046 at α = 0.0125. Simultaneous intervals are about 31% wider.

### Inferences
- **The magnitude is tiny in v1-like data**, but the *procedure* is what a reviewer judges. V3 also selects on both sides (best model minus best baseline). Two-sided, the baseline-side selection inflates the baseline and biases toward "no gap" or "baseline wins". That is conservative for "LLM > search" and anti-conservative for "search ≥ LLM", the claim most likely to be headlined if `local` or `tpe` competes.
- **Recommended pre-registration text.** V3 primary: Opus 5.5 `loadtest` − `tpe` (the strongest budget-matched searcher by design), or whichever single searcher is named now. V4 primary: Opus 5.5 `oneshot` − `queueing`. Secondary: all 6 models against each searcher, with slot-cluster max-T simultaneous intervals (a bootstrap of the max studentised difference), plus an MCB "plausible-best" set.
- **Naming the model now costs nothing in power.** From v1, Opus is the best model with probability ≈ 1, so the pre-named test and the selected test almost coincide. The selected-max version can stay as a descriptive row.

### Gaps
- I did not retrieve Mogstad et al.'s original paper directly. Its method is cited through the 2026 papers that implement it.

---

## 5. Pre-registration in ML: norms, disclosure of data seen before registration, and the V1 two-sided switch

### Takeaway
ML pre-registration norms come from the NeurIPS 2020–21 pre-registration workshops (protocol reviewed before results) and from adaptations of social-science templates. The key requirement for analyses of *already-seen* data is candid disclosure of what was seen and when.

Switching V1 from "ρ < 0" to two-sided after a rehearsal showed a positive pooled ρ is defensible only if all of these hold:
- the rehearsal numbers and the original wording are printed in the pre-registration;
- the switch is logged as a deviation;
- any positive result is not described as "predicted".

v2 tasks are new draws with disjoint seeds, so the v2 test is genuinely out-of-sample. That is the strongest safeguard, and the paper should say so.

V1 as specified has a separate construct problem, pooling across models, that pre-registration does not cure.

### Cited Findings
- NeurIPS 2020 and 2021 pre-registration workshops: papers are submitted with a protocol and no results, and reviewers judge the experimental design rather than the numbers. — [NeurIPS 2020 workshop](https://neurips.cc/virtual/2020/workshop/16158); [NeurIPS 2021 workshop](https://neurips.cc/virtual/2021/workshop/21885)
- Hofman, Chatzimparmpas, Sharma, Watts and Hullman propose a lightweight pre-registration template for predictive ML. The pitfalls they name are overlooked contextual factors, data-dependent decisions, and unintentional reuse of test data. — [arXiv 2311.18807](https://arxiv.org/abs/2311.18807)
- Pre-registering NLP research. — [arXiv 2103.06944](https://arxiv.org/pdf/2103.06944)
- Van den Akker et al. (Meta-Psychology 2021), pre-registration of secondary data analysis:
  - Prior familiarity with data can shape hypotheses.
  - The template (25 questions) asks authors to state what they already know of the data, so readers can judge whether hypotheses "may have been tainted by the authors' prior knowledge".
  - Cherry-picking the range of analyses remains possible.
  — [Van den Akker et al. 2021](https://open.lnu.se/index.php/metapsychology/article/view/2625); [template vignette](https://cran.r-universe.dev/preregr/doc/form_prereg2D_v1.html)
- Recent systems-eval papers advertise pre-registration (AutoTuneBench, IatroBench). It is a credibility signal, not a contribution in itself. — `docs/research/2026-12-22-paper-viability/report.md` (citing [IatroBench](https://arxiv.org/abs/2604.07709))
- The plan says the rehearsal "tests the pipeline and nothing more; its numbers must not be cited as evidence for V1". In the plan text, V1 is still worded "below 0". — `docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md` Task 5 Step 4, Task 7
- Rehearsal values: pooled ρ = +0.096 [−0.125, +0.377] (computed). Per-model: Opus loadtest/oneshot +0.41/+0.45; Haiku +0.11/+0.05; gpt-oss-20b −0.12/−0.24; Qwen loadtest −0.40, oneshot +0.78 (n = 4). — `results/v2/slack_v1_rehearsal/spearman.csv`

### Inferences
**Is the two-sided switch acceptable?**
- For Type I error, yes. A two-sided test at α is never more liberal than the original one-sided test in the original direction. It cannot "manufacture" confirmation of ρ < 0.
- What it changes is the *claim*. A significant **positive** ρ would be in the direction the team saw in the rehearsal. It must be reported as "consistent with the rehearsal, opposite to the pre-v1 hypothesis", not as a confirmed prediction.
- Required disclosure, as a deviations-table row dated before `frozen-v2`:
  - the original one-sided wording;
  - the rehearsal estimate and CI;
  - who saw it, and when;
  - the reason for the switch.
- The plan's Task 7 text still says "below 0". The pre-registration and the plan must be reconciled before freezing, or reviewers will find two versions.

**V1 has a construct problem (Simpson's paradox).** It pools answers across 6 models and 2 modes, so between-model differences in mean efficiency and mean slack drive the pooled ρ.
- Computed: Opus answers average efficiency 0.960 and slack 7.3 ms; Qwen 0.793 and 14.5 ms.
- A within-(model, mode) rank-normalised correlation gives +0.163 [−0.025, +0.381], against a pooled +0.096.
- **Fix:** pre-register the stratified estimand as primary, with the pooled ρ as secondary: a within-(model, mode) rank correlation, a Spearman partialled on model × mode, or a mixed model with model × mode fixed effects and slot/task random effects. State what result would *disconfirm* the zero-slack mechanism.
- Also pre-register how to handle ties (76% of answers have slack 0) and the 90 ms censoring.

**The near-tautology risk in V1.** The oracle is by definition the cheapest config that passes, so it typically sits at the feasibility boundary. Efficiency = 1 therefore mechanically implies low headroom. A negative ρ is partly built into the metric. A reviewer may call V1 "true by construction". Frame V1 explicitly as a test of how much of this mechanical relationship survives in agent answers.

**V5 and V2 were both seen in v1**, and both are being "re-registered" as replications. That is legitimate if labelled as replications on fresh tasks. It is weak as "new confirmatory evidence".

**What reviewers will check:**
- a timestamped, immutable artefact: a git tag plus an OSF or arXiv-dated copy;
- the hash of `tasks.jsonl`;
- the analysis code at the tag;
- a pre-written deviations table;
- a statement of every look at v2 data before the freeze. The plan's pilot (2 tasks × Haiku) counts; list it.

Push the tag before any v2 model run, and archive the pre-registration externally (OSF), not only in the repo.

### Gaps
- I found no written retrospective on the NeurIPS pre-registration workshops (uptake, reliability of the registered papers).
- I found no ML-specific norm on switching a test's sidedness after a rehearsal. The reasoning above follows general Type-I-error logic and the secondary-data disclosure literature.

---

## 6. Ranking stability, Kendall τ and bootstrap rank CIs

### Takeaway
The planned `ranking_stability` draws k tasks without replacement from the same 96 and reports the share of draws in which *every* model pair keeps its order. It is a descriptive subsampling statistic:
- It is trivially 1 at k = 96.
- It ignores slot clustering, because a draw can contain several replicates of one slot.
- It is all-or-nothing across 15 pairs, so one near-tied pair (for example Opus and Sonnet, with 50% of tasks tied) drives it to near 0.
- It is not an inference about population ranks.

The field standard is simultaneous rank confidence sets (Mogstad et al.; Romano–Wolf step-down), or a bootstrap distribution of ranks plus pairwise-difference CIs. Add those, resampling slots.

### Cited Findings
- Rank inference should come from simultaneous confidence sets on pairwise differences. Romano–Wolf step-down rank sets use a bootstrap of the max studentised pairwise difference; Holm rank sets are an alternative. — [arXiv 2609.32211](https://arxiv.org/pdf/2609.32211); method attributed to Mogstad et al. (2024) in [arXiv 2603.03336](https://arxiv.org/pdf/2603.03336)
- An MCB "set of plausible best models" with family-wise control is the recommended way to report a leaderboard top. — [Jain, ICML 2026 workshop](https://icml.cc/virtual/2026/80012)
- The planned `ranking_stability` definition is in `docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md` Task 6. The implementation samples `k` task IDs without replacement with `default_rng(seed)`. — `analysis/v2_report.py`

### Inferences
**Recommended set:**
- (a) For each mode, a slot-cluster bootstrap distribution of each model's rank, reported as rank intervals.
- (b) Simultaneous (Romano–Wolf or Holm) rank confidence sets over the 15 pairwise differences.
- (c) Kendall τ between rankings on two disjoint halves of the *slots* (12 vs 12), repeated over random splits. This shows how a smaller benchmark would rank, and it answers the "Huang-style stability" point.
- (d) Kendall τ between the Δ = 0 and Δ = +45 ms rankings. This is the robustness headline.
- (e) Keep `ranking_stability` as a descriptive curve, computed over slots (k slots) rather than tasks, and per pair rather than all-pairs, so it is not driven by the closest pair.

With 6 models there are only 15 pairs, so Kendall τ takes coarse values (steps of 2/15 ≈ 0.13). Report the pairwise-order agreement rate rather than τ alone.

### Gaps
- I did not find a published LLM-benchmark paper that uses exactly a "k-task subsample all-pairs order preserved" metric, so I cannot cite a precedent for or against it.

---

## 7. Sensitivity and robustness analyses reviewers will expect (trace seeds, oracle seeds = 5, the ≥4/5 pass rule)

### Takeaway
The weakest robustness point is the grading itself. Pass means ≥4 of 5 held-out traces, and that is a noisy threshold on a per-trace pass probability q. At q = 0.8 a config passes only 74% of the time. In v2, **5 of 96 oracles (5.2%) pass only 2–3 of 5 held-out traces**, against 24 of 24 v1 oracles passing ≥4 of 5. Grading is deterministic given the fixed traces, so paired comparisons are not biased. But "pass" is a coarse estimate of generalisation to the traffic distribution, and scores on near-boundary tasks are close to lotteries.

All of the following are CPU-only, so cheap, and reviewers will expect them:
- re-grade every answer on fresh trace sets (for example 20 or 50 traces);
- recompute oracles with more seeds on a subset;
- vary the pass rule.

### Cited Findings
- **Computed binomial reliability:** P(pass ≥ 4 of 5 | per-trace pass probability q) = q⁵ + 5q⁴(1 − q).

  | q | 0.5 | 0.6 | 0.7 | 0.8 | 0.85 | 0.9 | 0.95 | 0.99 |
  |---|---|---|---|---|---|---|---|---|
  | P(pass) | 0.19 | 0.34 | 0.53 | 0.74 | 0.84 | 0.92 | 0.98 | 0.999 |

- **Computed from `data/v2/tasks.jsonl`:** oracle `heldout_passes` is 5 on 91 tasks, 3 on 4 tasks and 2 on 1 task. The failing tasks are:
  - `steady-embed-small-t0.8-k1-a0` (3)
  - `diurnal-embed-small-t0.8-k1-a9` (2)
  - `diurnal-rerank-large-t0.6-k1-a3` (3)
  - `burst-embed-small-t0.8-k1-a16` (3)
  - `steady-embed-small-t0.8-k2-a2` (3)

  Four of the five are `embed-small`.
- v1 oracle held-out passes: all 24 tasks pass ≥4 of 5 (mean 4.96); 23 pass 5 of 5. — `docs/thesis.md` A8
- AGENTS.md rule 14: held-out traces grade and never decide oracle acceptance; acceptance uses the validation seeds. — `AGENTS.md`
- Seed variance is a distinct source from item-sampling variance and should be reported. — [Madaan et al. 2024](https://arxiv.org/abs/2406.10229)
- Uncertainty in an eval's reference quantities (for METR, human baseline times) widened intervals by about 14% when propagated. — [LessWrong robustness check of METR](https://lesswrong.com/posts/Z5tdetbhe33dZGtk6/robustness-check-of-metr-s-time-horizon-trend)

### Inferences
- **The 5 failing oracles.** On those tasks, the oracle config itself scores 0 under the grader, so the reference is "the cheapest config that passed 4 of 5 validation traces", not "a config that passes held-out". Rule 14 correctly forbids dropping them post hoc.

  **Pre-register a sensitivity analysis that excludes tasks whose oracle fails held-out,** with the primary analysis keeping them. Also report the held-out oracle pass rate (91/96) as the benchmark's noise ceiling.

  Four of the five are `embed-small`. This suggests the tightness or traffic regime for that profile sits close to the feasibility edge, where 5 validation traces cannot separate q = 0.8 from q = 0.95.
- **Trace-resampling sensitivity (CPU only).**
  - Re-grade every v2 answer and baseline on, say, 50 fresh traces from new `derive_seed` labels, and estimate each config's q.
  - Report: (i) the pass-flip rate between the 5-trace and 50-trace verdicts; (ii) model rank agreement (Kendall τ / pairwise agreement); (iii) V3, V4 and V5 recomputed.
  - This directly answers "is 5 held-out traces enough?". It is cheap because the simulator is deterministic.
  - Pre-register it as exploratory, with the 5-trace grade as primary, since that is frozen.
- **Oracle-seed sensitivity.**
  - Re-run the oracle search with 10 or 20 oracle seeds on all 96 tasks, or a slot-stratified subset of 24 if wall time is binding.
  - Report how many oracle configs change, and the shift in oracle held-out cost. Re-score answers against the alternative oracles and report the shift in mean score.
  - The score numerator is the oracle's held-out cost, so oracle choice moves every efficiency.
- **Pass-rule sensitivity.** Recompute headline comparisons under ≥3/5, 5/5, and a continuous "share of traces passed" variant, to show the conclusions do not depend on the threshold.
- **Epoch and seed reporting.** Report epoch-level variance per model, as computed in §1. Reviewers increasingly expect the split between item variance and within-item variance (Miller's ω² against σ²/K).
- **Already planned and good.** The Δ-latency sensitivity (V2) and the dev-trace percentile (`dev_percentile`) are the right robustness families. V2 must become an interaction or equivalence test (§3).

### Gaps
- I did not compute per-answer per-trace pass counts for the v1 LLM answers, so the share of LLM passing answers that sit at exactly 4 of 5 is unknown. This is computable with `grade.evaluate`, and is a good first step of the trace-resampling analysis.
- The oracle-seed sensitivity was not run, so its cost is unknown. Thesis A8 timings suggest about 3 min per task for oracle plus validation (`generation_log.jsonl` `timing_s.oracle` ≈ 170 s for one task), so roughly 1 h on 10 cores for 96 tasks at 2× seeds. This is an extrapolation, not a measurement.

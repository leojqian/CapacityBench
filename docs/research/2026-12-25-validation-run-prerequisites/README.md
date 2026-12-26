# Round 10: validation run prerequisites (2026-12-25)

**Question.** The final review of B1.8a found that the registered validation could not be run as written (the B1.8a addendum, `docs/v2/preregistration.md` section 3.2). Four of its rules needed a sized, pre-registrable replacement before any money is spent:

1. the interim abort and the top-up;
2. the FIFO-consistency run exclusion;
3. the pooled PIT check;
4. the per-GPU non-blocking overhead.

What does the literature say each rule should be, and what offline ($0) checks must size it?

**Verdict.** Each current rule tested the wrong null for its data, and each fix can be sized by simulation at $0. Full argument: [`report.md`](report.md).

- **Interim looks.** A TOST that has not yet passed at an interim k is *pending*, not failed. Stop early only when the 90% interval lies wholly outside the margin (NONEQUIV), and abort a session only when that happens on 2 or more GPUs. Run the top-up as Potvin Method B: α = 0.0294 per side at both looks, total k at most 3× planned. The registered k and cost must then be recomputed.
- **Run exclusion.** Fit a linear clock skew, then exclude a run only when a binomial bound shows that the *share* of FIFO-violating batches exceeds a ceiling. The old min/max rule's exclusion rate rises toward 1 with run length.
- **PIT.** The 54 PIT values are not independent. Size the critical value by simulating the whole pipeline, use a randomised PIT and a block bootstrap of jitter, cross-fit the calibration, and make Anderson–Darling primary.
- **Overhead.** The five per-GPU values are one constant plus noise. Ship one pooled, unclipped constant, and keep per-GPU support in code until an echo probe separates the GPUs.

## Method

One report and four notes, written 2026-12-25. The notes are the raw evidence and are not edited after the round closes:

- [`notes/interim_analysis_tost.md`](notes/interim_analysis_tost.md): futility stopping in group-sequential equivalence designs, internal pilots and two-stage bioequivalence (Potvin B and C, Fuglsang, Xu et al., Glimm et al.), and outcome-blind replacement.
- [`notes/run_exclusion_rules.md`](notes/run_exclusion_rules.md): clock-skew estimation (Moon et al., Paxson), NTP frequency tolerance, MLPerf's binomial early-stopping rule, and run-length-independent exclusion.
- [`notes/pit_ks_dependence.md`](notes/pit_ks_dependence.md): PIT and u-pooling with few, dependent or in-sample-calibrated values (Knüppel, Rossi & Sekhposyan, Bröcker, Talts et al.).
- [`notes/per_gpu_overhead.md`](notes/per_gpu_overhead.md): non-blocking per-request overhead in serving simulators and SLO definitions (Clipper, Clockwork, Vidur, MLPerf).

Figures marked "own calculation" or "[own MC]" come from small Monte Carlo scripts run during the round, kept in `notes/`. Run them from the repository root:

- [`notes/tost.py`](notes/tost.py) (numpy and scipy, about 1 s): the largest sample SD that still passes TOST at k = 3–11, and the TOST pass and NONEQUIV rates of an exact simulator at σ = 0.03–0.10 (19.7% at k = 3 and σ = 0.08; at most 0.0032 NONEQUIV at k = 3).
- [`notes/sim_excl.py`](notes/sim_excl.py) (numpy, about 3 s; argument: the timestamp jitter SD in ms, 0.15 in the notes): the old min/max slack rule against a share-of-violations rule over run length and skew.
- [`notes/size.py`](notes/size.py) (numpy and scipy, about 4 minutes): the stylised KS and AD false-fail table at n = 54 and 27.

```bash
.venv/bin/python -I docs/research/2026-12-25-validation-run-prerequisites/notes/sim_excl.py 0.15
# tost.py and size.py need scipy, which the project venv does not have:
uv run --with numpy --with scipy python -I docs/research/2026-12-25-validation-run-prerequisites/notes/tost.py
uv run --with numpy --with scipy python -I docs/research/2026-12-25-validation-run-prerequisites/notes/size.py
```

A few other "own calculation" figures (t critical values, the 1 − (1 − p)^n arithmetic, the sample SD of the five overheads) are hand arithmetic with no script. No script the notes refer to is missing. The scripts were copied in with their numerical code unchanged. The only edits to the copied notes are the three lines that gave the scripts' former local paths: they now point here.

Note on [`notes/per_gpu_overhead.md`](notes/per_gpu_overhead.md): its reference to `reports/CapacityBench profile measurement design.md` is to a working report kept outside this repository; it is not in this repo.

Each note says which sources were read in full and which only through abstracts, index records or secondary accounts. The preregistration's literature list (B1.8a addendum 2) marks those that were not verified against the primary source.

## Key findings

- **"Not yet passed" is the expected interim state.** With a between-container SD of 0.08, an exact simulator passes TOST only 19.7% of the time at k = 3. The old rule aborted correct sessions about 60% of the time. A NONEQUIV rule fires at most 0.0032 per condition at k = 3 for σ ≤ 0.10.
- **Re-testing after a top-up inflates the false-equivalence rate,** most at small first-stage sizes (Glimm et al.: 6.26% at n₁ = 10). Potvin Method B holds it near 0.05 in its validated range, but every validated design starts at n₁ ≥ 12, above CapacityBench's k. The whole procedure must therefore be simulated at the margin.
- **Clock drift alone would exclude every 10-minute run** under the old rule. The four 120 s runs already show skew of 5–30 ppm, and 5–30 ppm over 600 s is 3–18 ms of drift.
- **Dependence breaks the KS table.** A within-container correlation of 0.5 roughly doubles the KS false-fail rate, and a common correlation of 0.05 raises it to about 26%. A non-randomised PIT doubles AD's size.
- **The per-GPU overheads are differences of single-container medians,** clipped at zero. Their spread is about what container noise in the gap term alone would give, yet it can flip the cheapest GPU.

## What it changed

- [Preregistration](../../v2/preregistration.md), section 3.2, B1.8a addendum 2, with a Deviations row. It registers the sized rules: the Potvin-B interim and top-up rule, the skew-fitted FIFO rule, the PIT design (as redesigned in round 10b), the end-to-end check and the run machinery.
- The code and offline studies that implement and size them (plan `docs/superpowers/plans/2026-12-25-capacitybench-v2-validation-prerequisites.md`):
  - `analysis/two_stage_sim.py` and `data/v2/two_stage_sim.json`;
  - `analysis/fifo_rule_sizing.py` and `data/v2/fifo_rule_sizing.json`;
  - `analysis/pit_null.py` and `data/v2/pit_null.json`;
  - the variant `L10_potvinB` in `data/v2/validation_power.json`;
  - `modal_profiling/validate.py`, `plan.py`, `runner.py` and `abort.py`.
- [Redesign spec](../../v2/redesign-spec.md), R6: a pointer to addendum 2.

## Where the registered design departs from the report

- **Budget.** The report assumed the $40 cap. The owner raised the validation cap to $60 and the project-wide Modal cap to $110 (2026-12-25). The recomputed plan (k = 13/6/5/4/4) costs $37.40, so it would also have fitted under $40, but only with $2.60 to spare for replacements and top-ups.
- **No α was lowered.** The report expected the k = 3 GPUs to need a lower α. At the registered k (now at least 4 on every GPU), the simulated false-PASS rate is at most 0.043 under the $60 cap. Without a cap it reaches about 0.052 on L40S and A100-40GB. α stays at 0.0294, and the excess is disclosed.
- **FIFO power target not met.** No τ on the grid flags 1% reorders with probability 0.9. The registered rule detects 2% reorders over 600 s and 3% over 120 s, and is registered with that detectable rate.
- **PIT.** The report's design (AD primary, critical value from a synthetic null, pass/fail) was replaced after its first sizing run. The synthetic null showed that a small systematic load effect, not dependence, drives the false fails. Round 10b ([`../2026-12-25-pit-nuisance-variance/`](../2026-12-25-pit-nuisance-variance/)) redesigned it: the p95 TOST is the sole pass/fail criterion; the PIT draws the drift into the predictive; a gatekept dispersion test is the registered secondary; AD and KS are report-only. The report's fallback of one load per container became per-load diagnostics with Bonferroni over the 2 loads.
- **Replacement order.** The report asks for replacements in a pre-declared seed order. The registered rule gives a replacement the index planned k + j and runs it at the end of its GPU's plan. "Region" and "schedule_timeout" are added to the listed causes.
- **Overhead.** It is registered from Task 7 of the plan, pending when this round was copied in.

## Open questions

- Whether Potvin Method B holds its level at k = 4–13 is known only from this project's simulation, not from a published validation. That simulation draws the two loads of a container independently.
- The FIFO rule cannot detect a reorder rate of 1% at 600 s, and two of its sizing checks (window trend and bootstrap) cannot fail on the four stored runs, which have no violating batch.
- The echo probe that would decide whether per-GPU overheads separate has not run.

## How it relates to round 9

[Round 9](../2026-12-25-validation-run-length/README.md) chose the paired TOST, the run length and the container replication. This round keeps all of that and replaces the rules around it: the interim abort, the top-up level, the run exclusion, the PIT check and the overhead estimator. It also supersedes round 9's $40 cap and its k values (11/5/5/3/3, sized at α = 0.05).

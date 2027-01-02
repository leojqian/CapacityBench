# Round 10b: PIT calibration check and nuisance variance (2026-12-25)

**Question.** Round 10 asked for an Anderson–Darling PIT check with a critical value from a synthetic null. The first full sizing run of that design (plan Task 5, before any B1.8a data) put the AD critical value at about 4.4 times the textbook value. The cause was a small systematic load effect: on the two stored containers, load 0.8 ran about 1.3% slower than load 0.5. The cross-fitted predictive leaves that drift out, and the inflated critical value hid it. Start-up timings, which the cross-fit falls back on for rare batch sizes, also ran 5–19% slow, by a margin that depends on batch size. Should the PIT check inflate its critical value, model the drift, or drop out? And how should start-up timings be corrected?

**Verdict.** Draw the drift into the predictive, then test only the *spread* of the PIT values. Leave level to the ±10% TOST. Full argument: [`report.md`](report.md).

- The textbook test fails a correct simulator because the predictive omits a real variance component. That is the definition of an under-dispersed forecast, not a sign that the test is too strict.
- Bracketing the nuisance restores validity but destroys power. In a stylised model, the inflated critical value detects a predictive 25% too narrow 2% of the time.
- Even with a proper predictive, omnibus AD rejects a 2% level bias almost always, because the simulated p95 varies only about 2% across replications. That bias is a fifth of the margin the TOST accepts.
- A location-free dispersion statistic, gatekept behind the TOST, does a job the TOST cannot: it checks the trace-to-trace spread that the 4-of-5 pass rule depends on.
- Start-up costs are paid per shape, so one start-up/in-run ratio over-corrects large batches. Use in-run timings first; otherwise an affine or additive correction, chosen by leaving one batch size out.

## Method

One report and three notes, written 2026-12-25. The notes are the raw evidence and are not edited after the round closes:

- [`notes/predictive_calibration_nuisance.md`](notes/predictive_calibration_nuisance.md): what PIT uniformity requires of the predictive, mixed and cross-validated predictive checks (Gelman, Meng & Stern; Bayarri & Castellanos), bracketing and Berger–Boos.
- [`notes/gof_tolerance_equivalence.md`](notes/gof_tolerance_equivalence.md): over-sensitive exact-fit tests, tolerance and equivalence alternatives, and gatekept secondary claims (Sargent et al.; FDA multiple endpoints).
- [`notes/gpu_load_startup_effects.md`](notes/gpu_load_startup_effects.md): power throttling under sustained load, per-shape start-up costs, and how serving simulators calibrate.

The stylised Monte Carlo figures ("own calculation", "[computed]") come from four numpy scripts, kept in `notes/`. Each runs in a few seconds from the repository root with the project venv:

- [`notes/pitsim.py`](notes/pitsim.py): KS rejection of a small level bias against the predictive's log-SD (93% at 1% bias and log-SD 0.02), and the DKW half-width at n = 64.
- [`notes/pit_nuisance_sim.py`](notes/pit_nuisance_sim.py): the stylised model (32 containers × 2 loads, cross-fitted PIT, omitted drift) and the choice of τ = 0.02 that reproduces the synthetic null (19% at s = 1.3%, 96% at 2.6%). The other two scripts import it.
- [`notes/pit_options.py`](notes/pit_options.py): the options table (AD with drift omitted at 2.49 and 10.96, Berger–Boos, AD with a leave-one-out drift at 2.49 and bootstrap critical values, per-load split).
- [`notes/pit_shape.py`](notes/pit_shape.py): the dispersion statistic's critical value (0.358) and its size and power column.

```bash
.venv/bin/python -I docs/research/2026-12-25-pit-nuisance-variance/notes/pitsim.py
.venv/bin/python -I docs/research/2026-12-25-pit-nuisance-variance/notes/pit_nuisance_sim.py
.venv/bin/python -I docs/research/2026-12-25-pit-nuisance-variance/notes/pit_options.py
.venv/bin/python -I docs/research/2026-12-25-pit-nuisance-variance/notes/pit_shape.py
```

The scripts were copied in with their numerical code unchanged, except that `pit_options.py` and `pit_shape.py` now find `pit_nuisance_sim.py` in their own folder instead of a former local path. No script is missing. Re-run on 2026-12-25, they reproduce the report's figures. The only edit to the copied notes is the one line that gave `pitsim.py`'s former local path: it now points here.

## Key findings

- The synthetic null's false fails (20% at 1.3% drift, 92% at 2.6%) are the test working as designed against a predictive that assumes zero drift.
- A leave-one-container-out drift law gives a nearly uniform PIT. With 2 containers the drift SD cannot be estimated: its 95% interval runs from 0.45× to 32× the point estimate.
- In the stylised model the dispersion statistic held its size at 3.6–4.5% under random and systematic drift, ignored level bias, and detected a predictive 25% too narrow 66% of the time.
- The +1.3% at higher load matches documented power throttling (most likely on low-power GPUs such as the 70 W T4). No source gives a per-SKU magnitude, and the runs logged no clock or throttle reasons.

## What it changed

[Preregistration](../../v2/preregistration.md), section 3.2, B1.8a addendum 2, item 3, as revised during plan Task 5:

- the p95 TOST is the sole pass/fail criterion;
- the PIT predictive draws a drift d ~ N(μ̂₋ᵢ, ŝ₋ᵢ²) per draw, from a law estimated leave-one-container-out on in-run per-phase median handler times;
- the registered secondary is the gatekept dispersion test T, whose failure narrows the claim and never vetoes;
- AD, KS, the u-pooled area, mean(u) − 0.5 and the phase drift are report-only diagnostics;
- start-up timings are corrected per container by an additive or affine fit, chosen by leave-one-size-out error.

The real-simulator study (`analysis/pit_null.py`, `data/v2/pit_null.json`) replaced the stylised numbers.

## Where the registered design departs from the report

- **Critical value.** The report asks for the largest bootstrap 95th percentile at three points around the estimated drift, from at least 2,000 studies. The registered value is the largest over five fixed drift arms, (μ, s) ∈ {(0, 0), (0, 0.013), (0.013, 0), (0.013, 0.013), (0, 0.026)}, at 1,000 studies each. A smaller gatekept subset uses a df-scaled value.
- **Drift law.** It is pooled across GPUs, because per-GPU leave-one-out has only 3–12 other containers. It is estimated as a plain mean and SD, without subtracting measurement variance.
- **Power statement.** The report proposes power at predictive spread ×0.75 and ×1.33. The registered study perturbs the jitter SD (×0.75, ×1.25), the service table (±10%) and the gap (±20%). Neither T nor AD detects the jitter perturbations, because jitter is a small part of the p95 spread. The report's 66% figure is therefore not reproduced for that alternative.
- **Start-up.** With exactly 2 shared batch sizes the additive form is used, since the affine form cannot be scored by leaving one out. Per-size partial pooling is not implemented.
- **Sensitivity.** The oracle and pass-decision sensitivity at handler time × (1 + μ̂) is future work, not registered.

## Open questions

- Is the drift spread GPU-specific? The registered law pools GPUs, and only the B1.8a runs can tell.
- The constant inflation factor of the df-scaled critical value is checked only at the full design (df 54).
- A confirmatory full-pipeline bootstrap at the estimated drift remains future work.

## How it relates to round 10

[Round 10](../2026-12-25-validation-run-prerequisites/README.md) recommended AD as the primary PIT statistic, pass/fail against a synthetic-null critical value. This round overturns that: the PIT no longer decides, and its registered secondary tests spread, not uniformity. Round 10's structural fixes stay: the randomised PIT, distinct seeds per run, the block bootstrap of jitter, cross-fitting, and never averaging a container's two values.

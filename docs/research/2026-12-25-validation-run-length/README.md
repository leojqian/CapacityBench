# Round 9: validation run length (2026-12-25)

**Question.** The 120 s validation runs on T4 and L4 failed B1.8's mechanism TOST in all 4 conditions, and the old point rule aborted the session. Was that a verdict on the simulator or on the test? How long, and on how many hosts, must a live run be before a simulator's p95 can be confirmed against the measured p95, and which test should decide?

**Verdict.** The failure was mostly the choice of statistic. An unpaired 120 s p95 is dominated by arrival-sampling noise, so the registered test had essentially no power. Validate with a **paired, trace-driven log ratio**: the simulator replays each run's own arrivals, and r = ln(p95_sim / p95_meas). Decide by **TOST** at a ±10% margin, with a 60 s warm-up excluded on both sides. Run about **10 measured minutes** per load, and replicate across **containers**, because one run validates one host. Sargent's interval procedure makes validity the null, so it is used as a risk-curve display, not as the decision rule. Calibrate service times in steady state, not at start-up. Full argument: [`report.md`](report.md).

## Method

One report and one notes file, written 2026-12-25, with two toy simulations. The notes are the raw evidence and are not edited after the round closes:

- [`notes/validation_power_run_length.md`](notes/validation_power_run_length.md): five questions, each with cited findings, inferences and gaps:
  1. sample size and power in simulation validation;
  2. the variance of a sample p95 under autocorrelation;
  3. replications against one long run, and between-host variance;
  4. TOST against Sargent's procedure;
  5. warm-up and steady-state calibration on GPUs.
- [`notes/q.py`](notes/q.py): the variability of a sample p95 of M/M/1 and M/D/1 sojourn times against run length.
- [`notes/paired.py`](notes/paired.py): a trace-driven (paired) against an unpaired comparison of a lognormal-service system with a deterministic model.

Both scripts need only numpy and sit in `notes/`. Run them from that folder with `python -I q.py` and `python -I paired.py` (about 15 s and 6 s). Their output reproduces the "own simulation" figures in the report.

## Key findings

- **The unpaired interval was honest.** A toy M/D/1 queue at ρ = 0.5–0.7 with 600 requests gives 90% half-widths of 19–34% on p95, which brackets the measured ±15–30%. FQUEST (WSC 2023) needed 200,000 observations for an 8.2% relative CI on an M/M/1 0.95-quantile.
- **Pairing removes the shared noise.** In the toy model it cuts the SD of the log p95 ratio about 5× (0.141 to 0.029 at ρ = 0.5; 0.254 to 0.039 at ρ = 0.7). On the real 120 s runs it cut the 90% half-width to 4.4–9.0%, and one T4 condition passed TOST.
- **TOST, not Sargent, decides.** Sargent, Goldsman & Yaacoub (2015) make validity the null, so noisy data favour acceptance. TOST makes non-equivalence the null (Lakens 2017), and it is a confidence interval judged against a practical margin, as Law (2019) asks.
- **Power multiplies across conditions.** At 80% power per condition, an exact simulator passes all four only 41% of the time, so each condition must be sized near 95%.
- **Ten measured minutes per run** take the worst condition to about 98% power at zero bias. They give 60 ten-second blocks, above FQUEST's 32-batch threshold, and match MLPerf Inference's 600 s minimum for its Server scenario.
- **Host variance needs replicated containers.** Between-host variance is large on GPUs: Sinha et al. report 8% average, and Maricq et al. (OSDI 2018) treat 10% CV as expected. The report plans 8–10 containers per condition for a claim about Modal in general.
- **Steady-state calibration.** The L4 offset pointed to a start-up calibration about 14–20 ms per batch slower than in-run. More data would only measure a calibration bias more precisely.

## What it changed

- [Preregistration](../../v2/preregistration.md), section 3.2, Amendment B1.8a. It registers:
  - the profile check, the paired in-run mechanism check (TOST over k hosts), the end-to-end check and the kept PIT family;
  - the 60 s warm-up;
  - L = 10 min and k per GPU from `data/v2/validation_power.json` for all 5 GPUs × 2 loads;
  - a one-stage internal-pilot top-up capped at $40.

  A Deviations row records it.
- [Redesign spec](../../v2/redesign-spec.md), R6: a pointer to B1.8a.
- The code that implements and sizes it: `modal_profiling/validate.py` and `analysis/validation_power.py` (plan `docs/superpowers/plans/2026-12-25-capacitybench-v2-validation-redesign.md`).

## Where the registered design departs from the report

- **Power target.** It is family-wise: 0.80 over the 10 conditions, so each condition is sized at 0.80^(1/10) ≈ 0.978. This follows the report's product rule.
- **Containers.** k is sized by an exact t-based power calculation, not fixed at 8–10. The between-host SD it uses is a proxy (the sweep's handler-level spread), and B1.8a says so. So k comes out at 3–11 per GPU.
- **Margin.** It stays [log 0.90, log 1.10], as in the plan, not the report's log-symmetric [1/1.1, 1.1].
- **Run length.** It is 10 measured minutes at both loads. The report suggested 15 at 80% load.
- **Order.** The load order is fixed, not randomised.
- **Calibration.** The report asks for calibration on a segment disjoint from the scored one. B1.8a instead calibrates in-run on the scored window, reads that as trace-driven validation, and reports the end-to-end check as the non-circular check.

## Later evidence (after the round)

Corrected 2026-12-25 after the final review: an earlier version of this paragraph gave L4 figures (+11.1% to +2.6%, +17.5% to +5.5%) that the committed code does not reproduce. The figures below come from `modal_profiling.validate.mechanism_check` on the four us-west seed-7 runs in `data/measured/bge-reranker-v2-m3.json`, as `sim p95 / measured p95 − 1` for T4 load 0.5, T4 0.8, L4 0.5 and L4 0.8:

| Calibration and window | T4 0.5 | T4 0.8 | L4 0.5 | L4 0.8 |
|---|---|---|---|---|
| Start-up, whole run (`calibration="startup"`; registered B1.8) | +8.5% | −5.0% | +11.1% | +17.5% |
| In-run, whole run (`calibration="inrun", warmup_s=0`) | +7.3% | −5.9% | +1.7% | +6.2% |
| In-run, after the 60 s warm-up (`calibration="inrun", warmup_s=60`; the B1.8a setting) | +11.0% | −4.2% | +2.2% | +11.2% |

In-run calibration removes most of the L4 offset at load 0.5 but not at load 0.8, and changes T4 little. The paired reading under the B1.8a setting (`paired_log_ratio`, 60 s warm-up, 6 blocks) still puts L4 at load 0.8 at log ratio +0.105, a ratio of 1.110 (90% interval +5.4% to +15.5%). Calibration explains part of the L4 offset, not all of it. These are diagnostics on seen data, not validation.

Reproduce from the repository root:

```bash
python -c "import json; from modal_profiling import validate as V
d = json.load(open('data/measured/bge-reranker-v2-m3.json'))
for g in ('T4', 'L4'):
    for e in d['gpus'][g]['validation']:
        if 'batches' in e:
            print(g, e['load'], [round(100 * V.mechanism_check(e, calibration=c, warmup_s=w)['rel_error'], 1)
                                 for c, w in (('startup', 0.0), ('inrun', 0.0), ('inrun', 60.0))])"
```

## Open questions

- What is the between-host SD of r itself? Only the planned runs can measure it. The internal-pilot rule re-estimates it.
- The in-run calibration covers only b ≤ 9, and the sweep tables run slow at small batches (12–19 ms per batch). Neither is corrected yet.
- Is 60 s of warm-up enough? Clocks and temperature can still be moving. The report suggests extending the warm-up when `nvidia-smi` shows drift.

## How it relates to round 8

[Round 8](../2026-12-24-subsecond-gap/README.md) registered B1.8: conditional mechanism checks by TOST or a Sargent interval test, plus pooled PIT. This round shows that the B1.8 mechanism test, unpaired at 120 s, had no power, and it replaces the Sargent option with TOST as the decision rule. The PIT family and the consequence of failure are unchanged.

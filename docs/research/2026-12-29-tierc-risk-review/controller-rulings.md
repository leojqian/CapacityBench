# Tier (c) — controller rulings closing the four registration gaps (2026-12-29)

Owner decision (2026-12-29): "close gaps and run" — register the gaps at $0, then build the tier (c) code and run option A
(k = 12 on T4, L4, A10; 6 on L40S, A100-40GB; ~$67), after the exact `--dry-run` cost is shown. Cap rises from $150 to
$180 when the tier (c) code lands.

Sources: design rev 3.1 (`docs/superpowers/plans/2026-12-28-capacitybench-v2-profile-rebuild.md`, D5 tier (c), D6),
the independent risk review (to be copied into the repo as `docs/research/2026-12-29-tierc-risk-review.md`),
Addendum 4 and the 2026-12-29 Deviations rows in `docs/v2/preregistration.md`.

## G1. Honest operating characteristics (registered as expectation, not a rule)
- Option A, P(all 10 conditions pass): 0.64 with no day-to-day drift, 0.42 at 1% service-time drift, 0.17 at 2%
  (reviewer's Monte Carlo, bias drawn from the LOCO standard errors). Treating the LOCO point estimates as the true
  bias: 0.85. The design's 0.99 / 0.92 / 0.55 assumed a known bias and the smaller host-calibrated SDs.
- Misses are expected to be mostly "inconclusive", not "fail" (P(any fail) ≤ 0.03 unless drift ≥ 2%).
- Elasticity: at load 0.8, simulated p95 moves ~2.8–3.9× service time on T4/L4/A10 (A100 1.2×, L40S 1.5×), so ±10% on
  p95 is about ±2.6–3.5% on the table.

## G2. What "inconclusive" means for claims
- A condition's absolute-fidelity claim is "established" only on outcome3 = pass. Inconclusive and fail are both
  "not established" for every headline and label (inconclusive is reported as such, never as a failure of the
  mechanism).
- Claims are per GPU (both loads must pass). The design's claim consequences (D5) apply to "not established".
- Headline for downstream scoring: primary over all tasks; secondary excluding tasks whose oracle GPU is not
  established. Report-only sensitivity: a not-established GPU's table rescaled by log r / elasticity.

## G3. Containers on the same physical GPU
- Every tier (c) container records its nvidia-smi GPU UUID (already in the B1.8a record path — verify).
- **Primary unit: the physical GPU.** Containers of one GPU type sharing a UUID are averaged (mean log r) first;
  k = number of distinct UUIDs; k < 3 → not_testable. Planned counts still count containers; no top-up for repeats
  (cost control). The container-level TOST (as in B1.8a) is reported as a sensitivity, with k_eff per GPU.
- Disclose: L40S calibration had 3 of 4 containers on one GPU; L40S may end not testable.

## G4. Diagnostics so a miss can be attributed (report-only, never decide)
- Checks 1, 2 and 2b of the rebuild (D2/Revision 3.1) recomputed on the fresh data at W = 20.
- Per container: the start-up h(16) calibration against the calibration run's distribution (drift), the full-batch
  share, the late-start delay of batches that fill before W, and the re-arm extra on the busy and idle paths at W = 20.
- No drift sentinel and no day selection (they would bias toward passing).

## Registered notes
- Validation p95 (540–2950 ms) sits far above the graded rerank-std targets (200–500 ms); load-0.8 conditions are the
  least representative of graded T4/L4/A10 tasks.
- Load order counterbalanced per GPU (D5); at least 2 sessions; us-west; run window like the calibration run's
  (04:00–12:40 UTC) where possible; the launching machine must not sleep; A100-80GB hosts are wrong_gpu exclusions.
- Rates use the rebuilt table (`data/v2/profiles_rebuilt.json`, ruling R7): load × 16 / (h′(16) + g_common).
- Seeds: `derive_seed(f"validate:r3:{gpu}:{load}", "run", idx)`.
- Tier (c) analysis replays with `end_to_end_check(accounting="v2b", max_batch=16, wait_ms=20, rearm_ms=V2_REARM_MS,
  nonblocking_ms=profile nb)` on the rebuilt table; the B = 4, W = 20 phase on A100/L40S is report-only (fill-start
  delay, D1).

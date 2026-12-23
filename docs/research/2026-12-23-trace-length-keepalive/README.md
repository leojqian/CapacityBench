# Round 5: do longer traces make scale-down matter? (2026-12-23)

**Question.** Five rounds of generator tuning left 90 of 96 oracles on `scaledown_window_s` = 10. Will 600 s traces and a higher per-profile rate cap (1200 rps) make scale-down choices matter, and what is the best fix?

**Verdict.** Horizon alone is insufficient. The main cause is that targets are calibrated from reference configs that meet the first burst cold, so the p95 target tolerates cold restarts and the idle budget punishes keep-alive. Warm start and designed gap bands come first in the ranked fix list. Full argument: [`report.md`](report.md).

## Method

Four research passes on 2026-12-23, one note each in [`notes/`](notes/): [`keepalive_policy.md`](notes/keepalive_policy.md) (keep-alive theory and serverless policies), [`evaluation_methodology.md`](notes/evaluation_methodology.md) (warm-up, horizon and simulation methodology), [`production_traces.md`](notes/production_traces.md) (gap and burst statistics computed from public LLM and serverless traces) and [`trivial_baselines.md`](notes/trivial_baselines.md) (how benchmarks defeat template baselines). The report compares four alternatives and the diversity rule against the literature and the repository's tuning evidence.

## Key findings

- **Numbers corrected.** 90 of 96 round-5 oracles use the 10 s window (93.75%), but 0.735 is the score of `template_probe` (an 8-call search), not a fixed config. The single fixed template scores 0.324.
- **Cold starts are priced into the targets.** Five tuning rounds shortened gaps without moving the off-10 share (0.073, 0.0625, 0.0625, within about +-0.05 to 0.1 draw noise).
- **A 600 s horizon halves the cold share but leaves a narrow window.** Warm pools and keep-alive are near-substitutes unless the gap mix separates them.
- **Lifting the rate cap mainly serves `max_containers`, not keep-alive.** Real high-rate streams have no gaps of 12 s or more; real gap-rich streams are low-rate.
- **Ranked fixes.** (1) Warm-start the first burst and calibrate p95 and idle targets from a warm reference; (2) draw gaps from designed bands; (3) keep the 600 s horizon; (4) tie traffic shape to rate; (5) fit-check the generator against public traces. Reject shorter cold starts and first-burst exclusion; per-window attainment is a v3 secondary only.
- **Open tests are listed** (A/B/C arms on the same dev seeds, oracle wall time at 1200 rps x 600 s), because the literature cannot settle them.

## What it changed

- The generator probe arms in [`capacitybench/generate_v2.py`](../../../capacitybench/generate_v2.py): arm B warm-starts the first burst and uses a warm reference, with gap bands.
- The scoring design: it fed [round 6](../2026-12-23-normalised-scoring/README.md), which keeps the template gate but turns it into a pre-registered rule family.

## Contradictions with earlier rounds

- The owner's ruling (a 600 s horizon, a 1200 rps cap and longer bursts), taken after tuning round 5 and aimed at the [redesign spec](../../v2/redesign-spec.md)'s diversity gate, assumed that longer traces would move oracles off the 10 s window. This round shows a 600 s horizon alone would not fix the scale-down concentration. The ruling stays as a supporting change, not the fix.
- Corrects the framing in the tuning discussion that 0.735 was a constant-answer score.

## Open questions

- No simulator result yet measures any arm: the `devx2` probe was empty when the report was written, and arm B was uncommitted and untested.
- Whether a new constant (a long window on every burst task) appears under arms B and C.
- Whether the oracle's window choice survives Modal-like semantics (spread routing, early scale-down).

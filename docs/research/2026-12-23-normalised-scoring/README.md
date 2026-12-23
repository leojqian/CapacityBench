# Round 6: normalised scoring, net wins and the shortcut gate (2026-12-23)

**Question.** Can the pre-registration add a template-normalised score, a beats-template metric and a no-LLM shortcut gate without spending new alpha, and which published design should each follow?

**Verdict.** Yes. The normalised score is V3 on a rescaled axis, so it spends no alpha. The net-win test is a new estimand and belongs in a second family gated behind V3-V5, which keeps the family-wise error at 0.05. The gate is a design check on a pre-committed family of shortcut rules, with a disclosure path written before the next draw. Full argument and the paste-ready clauses: [`report.md`](report.md).

## Method

Three research passes on 2026-12-23, one note each in [`notes/`](notes/): [`normalisation_definitions.md`](notes/normalisation_definitions.md) (normalisation schemes in the literature), [`baseline_families.md`](notes/baseline_families.md) (how benchmarks define and gate on baseline families) and [`confirmatory_statistics.md`](notes/confirmatory_statistics.md) (exact tests, tie handling and gatekeeping). The report compares published options, picks one per design choice and drafts the amendment.

## Key findings

- **Normalised score.** G = sum(agent - reference) / sum(1 - reference), a ratio of sums, never a mean of per-task ratios, and values below the reference are kept. Every reference is deterministic, so G has the same exact p-value as V3 or V4 and an interval rescaled by n/D.
- **Net win rate.** NW = P(agent > reference) - P(agent < reference), counted per epoch with exact ties and always printed with its win/tie/loss split. The exact 48-cell sign-flip test runs on it in a second family (W3, W4) that opens only if V3, V4 and V5 all reject.
- **Gate.** It is computed on the maximum, over a pre-committed shortcut family, of each member's set-level mean score, and recomputed with a selection-aware interval on the scored set. No published benchmark uses a whole-set gate of this kind; the nearest precedents filter per item.
- **The disclosure path is the likely one.** `template_probe` scored 0.735 against the 0.60 limit after five tuning rounds, so the failure rules must be fixed before the next draw.

## What it changed

- [`docs/v2/preregistration.md`](../../v2/preregistration.md) section 3.1, Amendment C: clauses N0-N2 (references and normalised score), W1-W2 (net wins and the gated Family 2) and F1-F5 (the shortcut-family gate).
- [`docs/v2/redesign-spec.md`](../../v2/redesign-spec.md) R5: the `template_probe` <= 0.60 line is replaced by the family-maximum gate Gamma, with its disclosure path.

## Contradictions with earlier rounds

- Reworks the acceptance line that [round 3](../2026-12-23-redteam/README.md) produced (one `template_probe` threshold) into a family maximum, and adopts the framing of [round 5](../2026-12-23-trace-length-keepalive/README.md) that the template is an anchor to report, not an adversary to tune out.

## Open questions

- The report flags an unread 2026 paper on normalised primal integrals (arXiv 2608.18288) to check before freezing N1.
- The tie convention behind the probability-of-improvement equivalence is unverified.
- Whether a parallel or graphical gate would stay valid alongside Holm in Family 1.
- At the time of writing the preregistration text lagged the redesign spec on the Holm family and cluster count.

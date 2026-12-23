# Round 3: red-team of the v2 task set (2026-12-23)

**Question.** Before the `frozen-v2` tag, can a trivial, non-LLM strategy or a mechanical effect undermine the registered v2 results? What breaks that the earlier audit ([round 2](../2026-12-22-methodology-audit/report.md)) did not list?

**Verdict.** Two blockers, four should-fix, four to disclose and two nits. The v2 task set is close to one template, and a cheap probe rule beats every registered comparator. Full text: [`redteam_v2.md`](redteam_v2.md).

## Method

One read-only pass against `main` at 9599695: no model calls, no deploys. Every number comes from a script run in that session. The four scripts are kept beside the report: [`probe.py`](probe.py) (the 8-probe template rule), [`fixed.py`](fixed.py) (fixed-config answers), [`probe2.py`](probe2.py) (template-family ceiling) and [`v2mech.py`](v2mech.py) (V2's mechanical interaction). Items already on the earlier audit's list were not repeated.

## Key findings

- **B1 (blocker).** An 8-probe search over {L4, A100} x `min_containers` {0, 1, 2, 4}, with the other knobs at the v1 modal values, scores 0.869 on the 96 v2 tasks (pass 0.885). It beats both registered comparators (`plan_probe` 0.524, `queueing_v2` 0.486) and the "ceiling reference" `dev_exhaustive` (0.768). Of 96 oracles, `max_containers` is 4 in all of them, and the decision space collapses to GPU x `min_containers`.
- **B2 (blocker for V2's reading).** V2's interaction is mechanically positive for any pair where one answer is more efficient than the other, with no LLM involved (+0.451 for oracle vs bumped oracle; the registered v1 LLM estimate is +0.324). It does not test "latency scale".
- **S1.** Provider and infrastructure errors (quota, invalid model string) score 0 as model failures, and nothing retries them.
- **S2 to S4.** Log generation settings are never checked against `models_v2.txt`; adding secondary models changes the registered secondary results; reasoning effort is not matched across providers.
- **D1 to D4.** Disclosures: ties inflate the dev-trace-position metric; the prompt misdescribes the oracle; some construct claims cannot be supported as worded; V6 is ill-conditioned near the ceiling.

## What it changed

- The v2 task redesign: [`docs/v2/redesign-spec.md`](../../v2/redesign-spec.md) cites this report as its background evidence and names B1, B2, D1-D4, N1 and N2. Its plan is [`2026-12-23-capacitybench-v2-redesign.md`](../../superpowers/plans/2026-12-23-capacitybench-v2-redesign.md).
- `template_probe` became the reference no-LLM baseline and the acceptance gate (spec R5), later reworked in [round 6](../2026-12-23-normalised-scoring/README.md).

## Open questions

- The redesign targets the template collapse by changing the generator. Whether scale-down choices can be made to matter is [round 5](../2026-12-23-trace-length-keepalive/README.md).
- The S-items on provider errors and generation settings overlap the [re-audit](../2026-12-23-methodology-reaudit/README.md), which re-checks them.

# Tier (c) downstream reporting (round 13, 2026-12-29)

**Question.** Before any tier (c) result exists, how should the per-GPU validation claims enter the v2 scoring report: which subset the pre-registered secondary uses, how primary and secondary are presented when they disagree, whether the rescale sensitivity re-solves the oracle, and how "inconclusive" differs from "fail"?

**Method.** One focused literature check (full text opened where cited): ICH E9(R1), CONSORT 2010, Montgomery, Nyhan & Torres 2018, Lakens 2017, Vidur (arXiv 2405.05465), MLPerf rules. Sources read only as abstracts or bibliographic records are marked in [notes.md](notes.md).

**Findings.**
- The headline stays the primary all-task analysis; the secondary and sensitivity sit beside it, labelled (ICH E9(R1) A.5.3, A.6; CONSORT item 18).
- Exclude by the oracle's GPU (a task property), never by the agent's chosen GPU: conditioning on a post-treatment choice biases comparisons in any direction (Montgomery, Nyhan & Torres 2018).
- A claim that differs between primary and a variant is reported as not robust; the headline is not swapped.
- The rescale stays report-only and is never refit on the validation data (circularity). No source was found on recomputing a normalised-score reference; reporting both a fixed-oracle and a re-solved-oracle variant is an inference.
- Inconclusive (neither equivalent nor different) is "undetermined", not a failure (Lakens 2017).

**Verdict.** Adopted in `docs/tasks/02-tierc-reporting.md` and registered as preregistration Addendum 6.

**Open questions.** None for the registration; the scored v2b task set must exist before the reporting code can run on real data.

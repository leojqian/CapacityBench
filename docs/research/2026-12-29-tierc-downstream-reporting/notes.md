# Tier (c) downstream reporting: literature check (2026-12-29)

Opened and read (full text or PDF text extracted): ICH E9(R1) PDF; CONSORT 2010 explanation (PMC2844940); Montgomery, Nyhan & Torres 2018 PDF; Vidur arXiv 2405.05465 PDF; Lakens 2017 (PMC5502906); MLPerf inference_rules.adoc.
NOT opened in full (citation confirmed via bibliographic records only): Rosenbaum 1984 (JRSS A 147(5):656-666, doi 10.2307/2981697); Smith & Winkler 2006 (Mgmt Sci 52(3):311-322; abstract/erratum only); HELM (abstract/search summary only); arXiv 2402.01781 (abstract only). Treat these as unverified in detail.

## Q1. Primary vs secondary/sensitivity; pre- vs post-treatment subsets
Facts (ICH E9(R1), Step 4, 2019):
- Sensitivity analysis targets the SAME estimand as the main estimator and probes its assumptions; "one or more analyses, focused on the same estimand, should be pre-specified" (A.5.2.1). Altering several aspects at once makes attribution hard; use a structured, one-assumption-at-a-time design (A.5.2.2).
- "Interpretation of trial results should focus on the main estimator ... providing that the corresponding estimate is verified to be robust through the sensitivity analysis" (A.5.3). Supplementary analyses "generally play a lesser role".
- Report main, sensitivity and supplementary analyses, "specifying whether each analysis was pre-specified, introduced while blinded, or performed post hoc" (A.6).
- A.5.3: the per-protocol set (excludes subjects by post-randomisation events) "might be subject to severe bias" and "may not compare similar subjects on different treatments"; plan both FAS and PPS and discuss differences explicitly; consistent results raise confidence.
- CONSORT 2010 Item 18: report other analyses "distinguishing pre-specified from exploratory"; Item 13b: report post-randomisation exclusions with reasons.
Inference: ICH has no rule for "main and sensitivity disagree" beyond: the primary stays primary, but its credibility is conditioned on robustness, so disagreement must be reported prominently and the conclusion qualified, not swapped silently.
Recommendation: Primary (all tasks) governs headline. Secondary excluding not-established-GPU tasks = a pre-treatment-defined subset only if defined by the ORACLE's GPU (a task property fixed before any agent acts). Report both side by side; if they disagree on model ORDER or on whether a pre-registered claim holds, state the claim as "not robust" (like thesis A9 post-hoc latency sensitivity), do not pick the favourable one.

## Q2. Simulator invalid for some conditions: exclude, flag, or recalibrate?
Facts:
- Vidur (arXiv 2405.05465 sec 7.2): reports error <9% overall, <5% at 85% of capacity, and states that near capacity "the latency numbers become hard to reconcile"; it does not drop those regimes, it flags the regime and states the validity region. No recalibrate-then-rescore step appears in the text I extracted.
- MLPerf inference rules: valid closed-division results must be equivalent to the reference; non-conforming goes to Open or is removed after failed audit (Sec 2.8, 6.1-6.3). That is a category split plus flagging, not recalibration of the reference.
- HELM (abstract level only): explicit about incomplete coverage ("make explicit all the major scenarios and metrics that are missing"); reports coverage fractions.
Inference: norm = keep all conditions in the headline, label the validated region, flag the rest. Recalibrating a grader on validation data and then re-scoring the same data is circular; keep the recalibrated run as report-only (as pre-registered) and, if ever promoted, validate the recalibration on data not used to fit the rescale factor.
Recommendation: keep rescale sensitivity report-only; label tasks and GPUs "established / not established / inconclusive" in the table.

## Q3. Filtering on the agent's chosen GPU = post-treatment selection?
Facts:
- Montgomery, Nyhan & Torres 2018 (AJPS 62(3):760-775): dropping cases or subsetting on post-treatment criteria "can bias estimates of causal effects"; the bias "can be in any direction, ... of any size, and there is often no way to provide finite bounds". Recommend avoiding it; 14.7% of surveyed studies dropped cases by post-treatment criteria.
- Rosenbaum 1984 (unverified detail): adjusting for a variable affected by treatment can bias; sensitivity to assumptions should be examined.
- ICH E9(R1) A.5.3 on per-protocol exclusions (above).
Inference: here the "treatment" is the agent/model; the agent's GPU choice is an outcome of the treatment. Dropping tasks where the agent chose a not-established GPU removes more tasks from agents that favour that GPU, so agents are compared on different task subsets (and likely easier ones for those agents). That is post-treatment selection. Excluding by the ORACLE's GPU depends only on the task, so it is the same subset for every agent: no selection bias, only a change of estimand (generalisation to the validated-GPU task population).
Recommendation: secondary excludes by oracle GPU only. For agent-choice exposure, do NOT filter; instead report, per agent, the share of tasks where its chosen config uses a not-established GPU, and show primary score split by that indicator as a descriptive (flagged post-hoc/exploratory) table, with no between-agent inference from it.

## Q4. Should the sensitivity recompute the oracle under the perturbed model?
Facts:
- Score = pass x min(1, oracle cost / agent cost); the reference is defined as the cheapest passing config under the grader. Vidur Fig 1b ("configuration stability") shows the optimal config under one workload is up to 2x overhead under another, i.e. the optimum moves when the model's inputs change.
- Optimizer's curse (Smith & Winkler 2006, abstract level): a configuration chosen as best under one model looks worse under another even with unbiased estimates; selection is the cause.
- Benchmark ranking sensitivity papers (arXiv 2402.01781; CODS/BankerToolBench analyses via search snippets only) vary the scoring and report rank correlations (Kendall tau) and max rank shift, not a recomputed gold standard; none address a regret reference specifically. I found no source on recomputing a normalised-score reference; this part is inference.
Inference: if the perturbation is meant to answer "if the true GPU latency differed, would scores/ordering change?", the ground truth is a different world, whose oracle would also differ; fixed-oracle re-grading mixes two changes (agent cost/pass changes, and an oracle that is no longer optimal, possibly even failing). ICH A.5.2.2 asks for one assumption changed at a time.
Recommendation: report BOTH, labelled: (S1) re-grade fixed configs with the ORIGINAL oracle cost as denominator (isolates agent pass/cost change), and (S2) re-run the oracle search under the rescaled tables and re-grade (the coherent counterfactual world). Primary conclusion = ordering stable under both; report Kendall tau and max rank shift vs primary. If cost is limited, S2 is the one to prefer and S1 is cheap to add.

## Inconclusive vs fail (TOST)
Lakens 2017: four outcomes; "undetermined" = neither different from zero nor equivalent; non-significance does not show absence ("might simply have lacked the statistical power"). Recommendation: three labels per GPU: established (TOST passes), not established (TOST fails but CI excludes ±10% bound region, i.e. shown different), inconclusive (neither; low power). Fail only when the 90% CI lies outside the equivalence bounds; treat inconclusive as not established for secondary exclusion (pre-registered rule) but never describe it as "invalid". Report CI and n.

## Overall recommendation
1. Headline = primary all-tasks score; secondary and sensitivity are reported beside it in one table, each labelled pre-registered vs post hoc (ICH A.6, CONSORT 18).
2. Secondary drops by ORACLE GPU only; never by the agent's chosen GPU (post-treatment selection). Give per-agent exposure share descriptively.
3. If primary and secondary/sensitivities disagree on ordering or on a pre-registered claim, report the claim as "not robust" and state both; do not swap the headline.
4. Rescale sensitivity stays report-only; run both fixed-oracle and re-searched-oracle variants and report tau and rank shifts; do not promote or refit on the same validation data.
5. GPU status labels: established / not established (CI outside bounds) / inconclusive (undetermined); inconclusive is excluded from the secondary but described as unresolved, not failed.

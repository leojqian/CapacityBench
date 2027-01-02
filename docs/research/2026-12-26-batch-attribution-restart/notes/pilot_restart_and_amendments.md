# Declaring collected data a pilot, amending a preregistration, and restarting without compromising the confirmatory TOST

Method note: ~17 tool calls. Items marked UNVERIFIED were not read in the primary source this session (only secondary snippets, or not found). Several primary PDFs were read locally (EMA BE guideline Rev.1, FDA 2019 adaptive-design guidance, ICH E9), so quotes from those are exact.

## 1. Preregistration amendment practice and what an addendum must contain

### Takeaway
Deviations after seeing data do not void a preregistration, but they must be disclosed with what changed, why, when, and what effect it has on interpretation. The literature does not offer one mandated addendum format. Willroth and Atherton's deviation template (type, original plan, reason, timing, impact on interpretation) is the most concrete one. Nosek et al. add that the key facts to declare are what was and was not known in advance.

### Cited Findings
- Nosek et al. 2018 (PNAS 115(11):2600-2606): "Deviations from data collection and analysis plans are common"; changes can be "transparently report[ed]... and why" even after observation, but "There is certainly increased risk of bias with deviations from analysis plans after observing the data." The article says transparency is the point: it makes clear which is prediction and which is postdiction. — [PMC5856500](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856500)
- Same paper: "pure" preregistration requires that no one has observed the data; once data are observed, authors should report "what was and was not known in advance," otherwise there is no basis to assess credibility. Sequential preregistration is "difficult," and if an earlier stage reveals outcome information "the preregistration is compromised." (paraphrased from the fetched summary; confirm exact wording in the paper.) — [PMC5856500](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856500)
- Willroth & Atherton 2024, "Best Laid Plans: A Guide to Reporting Preregistration Deviations", Advances in Methods and Practices in Psychological Science (Feb 2024): offers a standardized template built partly on a survey of 34 journal editors. Per the APS Observer summary, the template asks for the type of deviation, its reason and timing, the original plan, a description, and the impact on interpretation; a separate table lists steps taken that were not preregistered. Examples include changed sample size. The Observer article does not show a dedicated "what was observed before the change" field. Full text and OSF materials not read. — [SAGE](https://journals.sagepub.com/doi/10.1177/25152459231213802); [APS Observer](http://www.psychologicalscience.org/publications/observer/methods-preregistration-deviations.html)
- Claesen, Gomes, Tuerlinckx & Vanpaemel 2021, Royal Society Open Science 8(10):211037: in 27 preregistered studies, only 2 had no deviations; 9 disclosed none of their deviations; most common areas were sample size, exclusion criteria, and analysis. They recommend disclosing deviations (and redundant criteria) directly in the main text, explaining them, and running a sensitivity analysis comparing planned and reported analyses. — [PMC8548785](https://pmc.ncbi.nlm.nih.gov/articles/PMC8548785)
- Lakens (online textbook, ch. 13): for each deviation specify "when, where, and why" it occurred and evaluate its effect on test severity and validity; "Some deviations have no impact on the test severity, while others decrease the severity substantially"; a deviating test is still more severe than a non-preregistered one. Lists five legitimate reasons: unforeseen events, errors in the preregistration, missing information, violated untested assumptions, falsified auxiliary hypotheses. — [Lakens ch. 13](https://lakens.github.io/statistical_inferences/13-prereg.html)
- OSF/COS: an OSF registration "update" is for "events outside your control or... unexpected anomalies"; updates need approval by all admin contributors; documents cannot be attached to an update. OSF's older guidance gives an alternative: create a new registration, link the original, withdraw the old one. COS advises preserving the original, linking to it from the new one, and stating what changed and why. A "Transparent Changes" document is the recommended place for deviations. Quotes are from search-engine summaries, not the pages. — [OSF help, Updating Registrations](https://help.osf.io/hc/en-us/sections/4414482864279-Updating-Registrations) (direct fetch returned 404 this session); [COS: plan not prison](https://www.cos.io/blog/preregistration-plan-not-prison)
- Secondary-data preregistration template (van den Akker et al. 2021, Meta-Psychology): when data already exist, the registration should state prior knowledge of the data, since it may bias the plan. — [Meta-Psychology](https://open.lnu.se/index.php/metapsychology/article/view/2625); template [PMC link via search](https://pmc.ncbi.nlm.nih.gov/articles/PMC6706998) (page not opened)
- ICH E9 (1998), analogous clinical rule: SAP should be finalised before breaking the blind; if blind review suggests changes to principal features, "these should be documented in a protocol amendment"; "Only results from analyses envisaged in the protocol (including amendments) can be regarded as confirmatory"; keep formal records of when the plan was finalised and when the blind was broken. — [ICH E9 (EMA copy)](https://www.ema.europa.eu/en/documents/scientific-guideline/ich-e-9-statistical-principles-clinical-trials-step-5_en.pdf)

### Inferences
- Addendum checklist consistent with all sources: (1) date/time stamp and hash/commit of the original registration and of the addendum; (2) explicit statement that it was written after seeing pilot data, with what exactly was seen (counts per GPU, usable ratios and their range, which exclusion rules fired and how often); (3) each change, old rule, new rule, reason, and why the reason is independent of the ratio values; (4) the pilot's status (excluded from confirmatory inference); (5) the confirmatory estimand, margin, alpha spending, stage structure and planned n, unchanged; (6) sensitivity analyses; (7) explicit list of what is now exploratory.
- Because the pilot ratios (within 4% of 1, margin 10%) were seen, the "blinded to outcome" defence is unavailable. The addendum should say so plainly and argue the changes are motivated by measurement validity (attribution defect, duplicate executions), ideally with evidence that is not outcome-based (e.g. attribution error rate against exact ground truth).
- OSF "update" is probably the wrong vehicle (meant for outside events); a new, linked registration or a dated addendum file in the repo plus a new OSF registration that cites the original is closer to COS advice. UNVERIFIED which route a given venue prefers.

### Gaps
- Not retrieved: Chambers/Registered Reports Stage 1 deviation policy, AsPredicted amendment policy, full Willroth & Atherton text, SPIRIT 2013/2025 text, OSF "Transparent Changes" template itself.

## 2. Clinical-trial practice: amendments after data seen; internal vs external pilots; pooling

### Takeaway
Pilot data may be pooled only if the pilot was planned as an internal pilot (or, for external pilots, the methods are unchanged); once a substantial protocol change occurs, pilot data should not be carried into the confirmatory dataset. Excluding the pilot is the standard way to keep the confirmatory analysis uncontaminated, but it protects type I error only if the design change itself was not chosen based on confirmatory-relevant results.

### Cited Findings
- Internal pilot: part of the trial, data contribute to the final analysis; external pilot: a rehearsal whose data are not part of the main outcome dataset (definitions as summarised in a secondary source); the internal/external choice should be pre-specified to avoid deciding after the fact whether to include data. — [search summary of Charlesworth et al. 2013](https://link.springer.com/doi/10.1186/1471-2288-13-78) (page returned 503; PMC mirror [PMC3702517](https://pmc.ncbi.nlm.nih.gov/articles/PMC3702517) not opened)
- Charlesworth et al. 2013, BMC Med Res Methodol 13:78, acceptance checklist: Decision A unequivocal acceptance (only minor details differ; pilot data carried forward); Decision B conditional; Decision C non-acceptance "when a first pilot identifies the need for a substantial change that the pilot did not assess... Data from the pilot cannot be carried forward." For explanatory trials where internal validity is paramount there is little room for method variation between pilot and main trial. — [Springer](https://link.springer.com/doi/10.1186/1471-2288-13-78)
- Thabane et al. 2010, BMC Med Res Methodol 10:1: pilot sample "may be included in the main study" but this "should be planned beforehand, described clearly in the protocol"; combining acceptable "provided the sampling frame and methodologies are the same"; pilots should focus on feasibility; it is "dangerous to use pilot studies to estimate treatment effects." — [PMC2824145](https://pmc.ncbi.nlm.nih.gov/articles/PMC2824145)
- Eldridge et al. 2016 CONSORT extension for pilot/feasibility trials (BMJ 355:i5239): applies to randomised pilots of a future definitive trial; explicitly does not apply to internal pilots built into a main trial. — [PubMed 27777223](https://pubmed.ncbi.nlm.nih.gov/27777223/)
- Wittes & Brittain 1990 (Stat Med 9:65-71): introduced internal pilots (re-estimate nuisance parameter from the first part, recompute sample size). Later literature says the naive unadjusted test can inflate type I error. — [citation listing](https://zendy.io/title/10.1002/sim.4780090113); [Internal pilot studies I: type I error of the naive t-test](https://cris.huji.ac.il/en/publications/internal-pilot-studies-i-type-i-error-rate-of-the-naive-t-test/) (abstract-level only)
- FDA 2019 adaptive designs guidance, section VI.H: revisions after comparative interim looks "can create difficulty in controlling the Type I error probability and in interpreting the trial results"; sponsors "strongly discouraged" from unplanned changes without meeting FDA. Section VI.I: "Well-motivated design changes based on only information external to the trial do not affect the validity of statistical inference," but it is "very challenging" to show this unless the sponsor was blinded to comparative results. Nuisance-parameter re-estimation from pooled (non-comparative) data is treated as low-risk. — [FDA guidance PDF](https://www.fda.gov/media/78495/download) (text extracted locally)
- ICH E9: changes during recruitment "should be made without breaking the blind and should always be described by a protocol amendment which should cover any statistical consequences, such as sample size adjustments." — [ICH E9](https://www.ema.europa.eu/en/documents/scientific-guideline/ich-e-9-statistical-principles-clinical-trials-step-5_en.pdf)
- Kieser & Friede: blinded sample-size recalculation is widely regarded as type-I-error-safe in most scenarios, but no formal proof was given and small-sample counterexamples exist. — [search summary](https://arxiv.org/html/2602.03218v1) (secondary; original not read)

### Inferences
- The planned restart maps to the "external pilot, substantial change, Decision C" case: measurement method and exclusion rules change, so pilot data are not pooled. That is the textbook-consistent choice, and also the cleaner one, since the pilot's usable subset was selected by rules now being dropped.
- The remaining type I error risk is not from pooling but from design changes chosen with outcome information in view. FDA/ICH logic ("external information" changes are acceptable, outcome-driven ones are not) suggests framing the change as driven by measurement-validity evidence, and showing the new rules were not tuned to make ratios look equivalent (they were within 4% of 1 under the old rules, so the changes cannot plausibly be "fishing" to reach equivalence, which helps the argument but should be stated, not assumed).
- Because TOST is an intersection-union test, the main inflation risk would be choosing a favourable measurement; fixing attribution to exact per-request attribution is a defensible, outcome-independent choice.

### Gaps
- SPIRIT 2013/2025, Birkett & Day 1994, Lancaster, Dodd & Williamson 2004: not retrieved or read. Full Charlesworth text not read (only abstract-level snippets and the Springer page summary).

## 3. Equivalence / bioequivalence: Potvin two-stage, restart and alpha

### Takeaway
Fresh confirmatory data in a re-run, correctly planned two-stage design carry their own full alpha budget (the guarantee is per experiment, conditional on a pre-specified algorithm); the pilot should not contribute to the test or to the stage-1 look. The EMA requires the two-stage plan and adjusted alphas to be pre-specified in the protocol, so the addendum should restate them unchanged.

### Cited Findings
- EMA BE guideline Rev.1 (CPMP/EWP/QWP/1401/98 Rev.1/Corr, 2010), section "Two-stage design": acceptable; "appropriate steps must be taken to preserve the overall type I error"; stopping criteria "clearly defined prior to the study"; stage 1 is an interim analysis, both analyses at adjusted significance (e.g. 94.12% CIs for both); "The plan to use a two-stage approach must be pre-specified in the protocol along with the adjusted significance levels"; stage term in the ANOVA when combining. Pilot studies appear only for synopses ("Full study reports for pilot studies should be available upon request") and endogenous-drug dose-sensitivity; no text on pooling pilot data was found. — [EMA guideline PDF](https://ema.europa.eu/en/documents/scientific-guideline/guideline-investigation-bioequivalence-rev1_en.pdf) (text extracted locally)
- Potvin et al. 2008 (Pharm Stat 7:245-262), Method B: test at alpha 0.0294 at stage 1 regardless of power, then if not BE and n2 is computed from stage-1 variance, test pooled data at 0.0294; no stage 3. Simulated for 2x2 crossover. Original paper not opened; description is from FDA example and secondary sources. — [FDA CVM GFI 224 supplement](https://www.hhs.gov/guidance/sites/default/files/hhs-guidance-documents/FDA/CVM-GFI--224-%28Supplement-to-VICH-GL52%29-Supplemental-Examples-For-Illustrating-Statistical-Concepts-Described-in-the-VICH-In-Vivo-Bioequivalence-Draft-Guidance-GL52.pdf); [Schütz BEBAC slides, Method B TIE about 0.0465 at CV 20%, n1=12 (slide-level)](https://bebac.at/lectures/Moscow2016-2.pdf)
- Method B's validity was shown in simulation (not analytically) and for specific designs/ratios; a later parallel-design adaptation reported good control; Montague et al. 2012 favoured "method D" at T/R 0.90. Maurer, Jones & Chen 2018 give an analytically controlled alternative. — [PMC4012040](https://pmc.ncbi.nlm.nih.gov/articles/PMC4012040) and [PMC7359142](https://pmc.ncbi.nlm.nih.gov/articles/PMC7359142) (search summaries; not opened)

### Inferences
- A restart with new data is a new run of the same pre-specified algorithm, so alpha is not "reset" as a cheat: it is simply spent once on the only data that count. The pilot, if excluded from every look, spends none.
- Important caveat: Potvin's simulations assume a fixed stage-1 n1 chosen independently of the data. If n1 (the planned counts 13, 6, 5, 4, 4) were re-chosen from the pilot, the type I error properties are those of "n1 chosen from outside information", which is fine only if it does not depend on the ratio outcomes. Keeping the preregistered counts avoids the question.
- The Method B guarantee is derived for a 2x2 crossover with an ANOVA-based CI; this study's estimator (ratio of p95 latencies with 5 GPU types) is not covered. UNVERIFIED how the project's own validation of its Method B implementation was done; check it was re-simulated for the actual estimator, with the new exclusion rules (fewer exclusions changes effective n and variance).

### Gaps
- Original Potvin 2008 not read; no source found that addresses restarting a BE study after a design change. The EMA guideline has no text on this; the two-stage section is the only relevant one.

## 4. Pilot variance and re-planning sample size

### Takeaway
Pilot variances are noisy and typically underestimate the variance relevant to the final analysis; the safe choices are either to keep the preregistered counts (and let Method B's own stage-1 CV re-estimation adjust stage 2) or, if re-planning, to use an upper confidence limit of the variance.

### Cited Findings
- Browne 1995 suggests replacing the unknown variance with an upper confidence limit (coverage 80% or 90%) from the pilot; rule-of-thumb pilot size of 30 per parameter. — [Whitehead et al. 2016, Stat Methods Med Res](https://journals.sagepub.com/doi/full/10.1177/0962280215588241) (secondary description; Browne original not read). Another source says Browne's approach is valid but can give very large estimates. — [Whitehead et al. 2016 / BMC 2013-104](https://link.springer.com/article/10.1186/1471-2288-13-104)
- Julious 2005: minimum 12 per group as a rule of thumb for pilots. Same secondary source; original not read.
- Thabane 2010: using pilot results "can potentially mislead sample size or power calculations"; suggests sample-size tables across plausible variance values. — [PMC2824145](https://pmc.ncbi.nlm.nih.gov/articles/PMC2824145)
- FDA 2019: estimating nuisance parameters from pooled, non-comparative data minimally affects type I error (blinded re-estimation); re-estimation using treatment-assignment information is the riskier kind. — [FDA guidance](https://www.fda.gov/media/78495/download)

### Inferences
- Recommendation: keep the preregistered planned counts for the restart. They were fixed before data, so they are outcome-independent; changing them from pilot data is a further data-dependent design choice that needs justification. If the pilot suggests the old plan is badly under- or over-powered, state that as a disclosed sensitivity note but do not change the confirmatory plan, or change it only upward via an upper-confidence-limit variance and say so in the addendum before restarting.
- Pilot variance here is itself suspect: the pilot used a defective attribution method and heavy exclusions, so its variance is not a valid estimate for the new measurement. That is a further reason not to re-plan from it.
- The fact that ratios were within 4% of 1 gives a strong prior of equivalence, so there is little power pressure to enlarge n.

### Gaps
- Kieser & Wassmer 1996, Julious 2005, Browne 1995 primary texts not read. No Browne/Julious guidance on variance from a flawed measurement found.

## 5. Seeds and independence between pilot and confirmatory samples

### Takeaway
No authoritative guidance was found. Statistically, confirmatory data should be independent of data used to choose the design, so fresh seeds (fresh arrival schedules) are the conservative recommendation; reusing seeds is defensible only as a disclosed paired comparison.

### Cited Findings
- A preprint reports that shared seeds did not inflate its confirmatory estimate in its case, but the pilot suite had been chosen by a statistic that later regressed to the mean; it concludes confirmatory claims should rest on independent seeds, with any shared seeds disclosed and sensitivity-tested. Weak evidence (single preprint, search summary only). — [arXiv 2612.15554](https://arxiv.org/pdf/2612.15554)
- Paired seeds reduce variance in comparisons across alternatives when outcomes correlate, and reuse across analyses couples Monte Carlo error. — [arXiv 2512.24145](https://arxiv.org/pdf/2512.24145)
- Identical seeds do not guarantee identical runs across environments. — [arXiv nlin/0001057](https://arxiv.org/pdf/nlin/0001057)

### Inferences
- If arrival schedules are seeded, schedules seen in the pilot may have had their idiosyncrasies (and any seed-dependent exclusions) visible to the team; using new seeds removes any seed-selection pathway. Recommend new seeds generated deterministically from a registered rule (e.g. hash of a new label) and recorded in the addendum before the restart.
- If the design requires paired comparison of simulator vs measurement under the same schedule, that pairing is within the new data; pilot-seed reuse is unnecessary.

### Gaps
- No peer-reviewed or regulatory guidance on seed reuse between pilot and confirmatory stages was found.

## Concrete recommendations (synthesis, mark as inference)
1. Write the addendum before any new data: state it follows the pilot, what was seen, each change with reason, and an outcome-independent justification for each; timestamp and commit hash.
2. Keep alpha (0.0294 per look), margin, estimand, stage rule and planned counts unchanged; counts not re-planned from pilot.
3. Pilot data excluded from every confirmatory look; report the pilot separately and in full, including excluded containers, as an exploratory/descriptive appendix.
4. New seeds, fixed by registered rule before restart.
5. Add sensitivity analysis: (a) confirmatory result vs (b) result including pilot usable ratios, clearly labelled non-confirmatory; list the change in rules as the cost.
6. Re-run the type I error simulation of the Method B implementation under the new exclusion pattern if feasible; otherwise disclose that the Potvin guarantee was derived for a different estimator.
7. Prefer linking a new OSF registration to the original over an in-place "update" (OSF updates are scoped to outside events/anomalies).

# Exclusion rules, selection bias and duplicate executions in simulator validation

Method note: PDFs were downloaded and read as text (Sargent 2015, ICH E9 and E9(R1), Georges 2007, Hoefler & Belli 2015, Leitner & Cito, Uta 2020, Kalibera & Jones 2013, SeBS). Items I could not read are listed under Gaps. Exact quotes below are from those texts or from fetched web pages.

## 1. Simulation-validation literature: is excluding real-system runs that violate model assumptions legitimate?

### Takeaway
The V&V literature frames validity as relative to a stated domain of applicability and its experimental conditions. It does not, in the sources I could read, bless dropping real-system runs after the fact because they depart from the model. Restricting the claim to a pre-declared domain is legitimate, but then the claim must say so. Silent exclusion inside a claimed domain is selection on the outcome.

### Cited Findings
- Sargent defines validation as "substantiation that a computerized model within its domain of applicability possesses a satisfactory range of accuracy consistent with the intended application of the model." — [Sargent, "An Introductory Tutorial on Verification and Validation of Simulation Models", WSC 2015](https://www.informs-sim.org/wsc15papers/182.pdf)
- Sargent: "Numerous sets of experimental conditions are usually required to define the domain of a model's intended applicability... A model may be valid for one set of experimental conditions and invalid in another. A model is considered valid for a set of experimental conditions if the model's accuracy is within its acceptable range of accuracy." So validity is claimed per condition set; the condition set is declared up front. — [Sargent 2015](https://www.informs-sim.org/wsc15papers/182.pdf)
- Sargent's documentation guidance: summary documentation should include separate evaluation tables for data validity, conceptual validity, verification and operational validity, and the detailed documentation should include "specifics on tests used, evaluations made, data, results". — [Sargent 2015](https://www.informs-sim.org/wsc15papers/182.pdf)
- Kleijnen's 1995 paper (EJOR 82(1):145-162, DOI 10.1016/0377-2217(94)00016-6) concentrates on statistical V&V techniques. I only saw a third-party summary of it, not the text. — [EconPapers record](https://econpapers.repec.org/RePEc:eee:ejores:v:82:y:1995:i:1:p:145-162); [Tilburg repository](https://research.tilburguniversity.edu/en/publications/verification-and-validation-of-simulation-models/)
- Oberkampf and Roy (Cambridge UP, 2010) define a validation metric as an objective measure of the gap between simulation and experiment, independent of the analyst's preferences. Roy and Oberkampf's entry says the metric should give one value for a given set of simulations and data. — [Roy & Oberkampf encyclopedia entry](https://www.aoe.vt.edu/content/dam/aoe_vt_edu/people/faculty/cjroy/publications-books/EACM.Validation.submission.pdf) (secondhand, via search summary; not read in full)

### Inferences
- A run-level exclusion that is a function of how the real system behaved (FIFO violated) is a function of the thing being validated. A condition-level exclusion (for example "validated only for GPU types and rates where FIFO holds") is a domain restriction and fits Sargent's framing. Your fix (keep the runs, let reordering count against the simulator) is the stricter option and needs no domain caveat.
- If FIFO violation is itself regime-dependent (3 of 6 containers on slower GPUs), the honest statement is that the simulator's queue model is wrong in that regime. That is a finding about the model, not nuisance to filter out.
- Sargent's "acceptable range of accuracy" is set by intended use. Your TOST margin of 10% on the log p95 ratio plays that role. Write the margin and the domain down before data, then report every container's result.

### Gaps
- I did not obtain primary text from Balci, Law (Simulation Modeling and Analysis), Robinson, the Oberkampf & Roy book chapters, or ASME V&V 10/20. I found no passage in those sources on excluding real-system observations that violate model assumptions. This is not evidence that they are silent.
- Kleijnen 1995 is paywalled; I read only a summary.

## 2. Clinical-trial analogues: per-protocol vs intention-to-treat for equivalence

### Takeaway
The regulatory guidance is to run both analyses and require agreement in equivalence and non-inferiority trials, with exclusion rules fixed before unblinding. The textbook direction is: ITT dilutes differences and so tends toward equivalence; the per-protocol set can be biased "severely" in either direction. For your case the direction is clear and opposite to the dilution story: your excluded runs would have shown larger sim-vs-measured gaps, so excluding them favours the simulator.

### Cited Findings
- ICH E9 s5.2.3: "in an equivalence or non-inferiority trial use of the full analysis set is generally not conservative and its role should be considered very carefully." — [ICH E9 Statistical Principles for Clinical Trials](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9 s5.2.2: the per-protocol set "may maximise the opportunity for a new treatment to show additional efficacy"; "the corresponding test of the hypothesis and estimate of the treatment effect may or may not be conservative depending on the trial; the bias, which may be severe, arises from the fact that adherence to the study protocol may be related to treatment and outcome." — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9 s5.2.2: reasons for excluding subjects "should be fully defined and documented before breaking the blind", and the problems leading to exclusion "should be fully identified and summarised", including assessing "the pattern of such problems among the treatment groups with respect to frequency and time to occurrence." — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9 s5.2.3: "In confirmatory trials it is usually appropriate to plan to conduct both an analysis of the full analysis set and a per protocol analysis... When the full analysis set and the per protocol set lead to essentially the same conclusions, confidence in the trial results is increased, bearing in mind, however, that the need to exclude a substantial proportion of subjects from the per protocol analysis throws some doubt on the overall validity of the trial." — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9 s5.3 on outliers: "Any outlier procedure set out in the protocol or the statistical analysis plan should be such as not to favour any treatment group a priori. ... If no procedure for dealing with outliers was foreseen... one analysis with the actual values and at least one other analysis eliminating or reducing the outlier effect should be performed and differences between their results discussed." — [ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf)
- ICH E9(R1): analysis of the per protocol set "may not be possible to construct a relevant estimand" for, because it "may not compare similar subjects on different treatments"; the addendum asks whether protocol deviations can be handled "in a way that is less biased and more interpretable than naive analysis of the per protocol set." The treatment-policy strategy uses the variable value "regardless of whether or not the intercurrent event occurs." — [ICH E9(R1)](https://database.ich.org/sites/default/files/E9-R1_Step4_Guideline_2019_1203.pdf)
- ICH E9(R1) on equivalence: "Responses in both treatment groups can appear more similar following discontinuation of randomised treatment or use of another medication for reasons that are unrelated to the similarity of the initially randomised treatments." — [ICH E9(R1)](https://database.ich.org/sites/default/files/E9-R1_Step4_Guideline_2019_1203.pdf)
- CONSORT non-inferiority/equivalence extension (Piaggio et al., JAMA 2012;308(24):2594-2604, PMID 23268518): a later review summarises it as treating ITT and per-protocol as equally important because both "can be biased", and found both were presented in under half of reports. I did not read the extension itself. — [Quality of reporting... update and extension, PMC3554513](https://pmc.ncbi.nlm.nih.gov/articles/PMC3554513); [citation record](https://read.qxmd.com/read/23268518/reporting-of-noninferiority-and-equivalence-randomized-trials-extension-of-the-consort-2010-statement)
- Empirical caveat: a systematic review of antibiotic non-inferiority trials found ITT was more conservative than PP in most trials, contradicting the textbook rule of thumb. — [PMC8054385](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8054385/)

### Inferences
- Mapping: the "treatment" contrast is simulated vs measured; "non-compliance" is the platform departing from the model. In a trial, non-compliance dilutes the contrast toward zero, so ITT favours equivalence and PP is the conservative check. Here, departures from FIFO or extra executions inflate the discrepancy, so including them (ITT-like, treatment-policy) is the conservative choice and excluding them (PP-like) is anti-conservative. The usual clinical rule of thumb does not transfer; the logic of "which direction does the exclusion push the test" does. State the direction explicitly in the write-up.
- E9 requires the exclusion criteria to be defined in advance and the exclusions summarised by arm. Your FIFO rule was preregistered (good) but its mis-sizing (3 of 6 versus about 1% expected) is exactly the E9 warning that a large excluded share "throws some doubt on the overall validity".
- Recommended analysis structure, borrowing E9: primary = all containers (full set, with exact batch attribution); secondary = reduced set (FIFO-clean containers, or duplicates dropped); require both to pass the TOST. Report the excluded share per GPU type. If the two disagree, say so; do not choose afterwards.
- The planned change from FIFO exclusion to full-set analysis is a deviation from a preregistered rule. Log it as a dated amendment with the reason (rule mis-sized; batch-ID attribution now available), made before the new run's data are seen.

### Gaps
- Piaggio 2012 full text and the 2006 original were not read; the ITT/PP wording is from a secondary summary. The EMA non-inferiority guideline was not retrieved.

## 3. Benchmarking methodology on outlier and run exclusion

### Takeaway
The benchmarking papers allow discarding data only for identified perturbing events, with a stated rule, and require reporting what was removed. Hoefler and Belli prefer robust statistics over removal. None endorses excluding runs because they disagree with the model being tested.

### Cited Findings
- Georges, Buytaert and Eeckhout (OOPSLA 2007): outliers "need to be examined closely, and if the outliers are a result of a perturbing event, they should be discarded"; they "advocate discarding outliers and applying statistically rigorous data analysis to the remaining measurements." The perturbing events they name are external system events unrelated to what is being measured. — [Georges et al., OOPSLA 2007](https://dri.es/files/oopsla07-georges.pdf)
- Hoefler and Belli (SC'15): "We suggest to avoid removal of outliers and instead use robust measures such as percentiles. However, if outliers must be removed... we recommend using Tukey's method [1.5 IQR fences]... In any case, one should report the number of removed outliers for each experiment." They also note there is no rigorous mathematical definition of an outlier. — [Hoefler & Belli, SC'15](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf)
- Leitner and Cito (cloud IaaS variability): transient faults (instances not starting, tooling timeouts) led them to "simply cancel the benchmarking run and discard the resulting measurements". The discarded runs failed for causes external to what was being measured and were reported in the method. — [Leitner & Cito, arXiv 1411.2429](https://arxiv.org/pdf/1411.2429)
- Kalibera and Jones (ISMM 2013) discard an unstable warm-up prefix found by inspecting run-sequence plots, then check independence of the rest. This is a pre-measurement-window rule, not outcome-based exclusion. — [Kalibera & Jones, ISMM 2013](https://kar.kent.ac.uk/id/document/3127886) (from extracted text; one passage read)
- Uta et al. (NSDI 2020) is a survey and experiment study of cloud-experiment practice that advocates reporting repetitions and confidence intervals. I did not extract an exclusion rule from it. — [Uta et al., NSDI 2020](https://www.usenix.org/system/files/nsdi20-paper-uta.pdf)

### Inferences
- The accepted pattern: (1) define the exclusion by an independent cause (platform fault, warm-up) or by a stated statistical fence, before looking at results; (2) report counts per experiment; (3) show results with and without. A rule defined by "the real system's queue discipline differed from the simulator's" is not independent of the validation target.
- Phantom executions fit the "perturbing event" case better than FIFO violations do: they come from the platform's delivery layer and inflate record counts without changing what the simulator should predict for the client's requests. This only holds if attribution is exact (see question 4).

### Gaps
- Mytkowicz et al. ASPLOS 2009 (measurement bias) was not retrieved. Kalibera & Jones: I did not search the full text for an outlier policy beyond the warm-up passage.

## 4. At-least-once delivery and duplicate executions in serverless platforms

### Takeaway
Modal documents restart on the same input after preemption and recommends idempotent code, but I found no Modal statement of at-least-once guarantees, duplicate-record behaviour, or ordering of inputs. Your 1-4 phantom records per 5,000-15,000 requests (only above about 10 req/s) are consistent with re-execution, but no document I read confirms the mechanism. Serverless benchmarking papers do not give a standard treatment, so cite your own preregistered rule plus the clinical/benchmarking exclusion norms.

### Cited Findings
- Modal preemption guide: "If a preemption event interrupts a running Function, Modal will gracefully terminate the Function and restart it on the same input." and "Ensure preemptible operations are safely retryable (ie. idempotent)." Nonpreemptible mode is not supported for GPU Functions. The page does not say whether a preempted run's output or records can be duplicated. — [Modal, Preemption](https://modal.com/docs/guide/preemption)
- Modal retries guide: "Modal will reschedule the container and any work it was currently assigned" after a container crash; deployed apps retry crashes indefinitely; with `Function.map` "each input is retried independently." The page does not use the words at-least-once or duplicate. — [Modal, Failures and retries](https://modal.com/docs/guide/retries)
- Modal dynamic batching guide: waits for "the lesser of a fixed time or a fixed number of requests"; outputs must be a list the same length as the input lists. It does not document ordering within a batch, retries for batched functions, or duplicates. — [Modal, Dynamic batching](https://modal.com/docs/guide/dynamic-batching)
- AWS Lambda: for direct invocation, "Your function's code might have run completely, partially, or not at all. If you retry, ensure that your function's code can handle the same event multiple times"; async invocations are retried twice by default; stream event-source mappings retry the whole batch. — [AWS Lambda, retry behavior](https://docs.aws.amazon.com/lambda/latest/dg/invocation-retries.html)
- SeBS (Copik et al., Middleware 2021): a text search of the paper for duplicate, retry, at-least-once found nothing. Its outlier mention is that it keeps the first 200 correctly generated samples and does not skip outliers. — [SeBS, arXiv 2012.14132](https://arxiv.org/pdf/2012.14132) (extracted-text search; not a full read)

### Inferences
- Treat phantom executions as a measurement artifact, not as load, if the planned batch-ID attribution shows the extra records are re-executions of inputs the client sent once: the client sees one response per request, and the simulator models client-visible requests. The exception is capacity: a re-execution that occupies a GPU slot consumes real service time. If batch-ID data show the duplicate rides in the same batch (extra slot), it has little effect at 1 per 5,000+ requests; if it triggers a whole extra batch, quantify the added busy time. A sensitivity run that injects duplicates into the simulator at the observed rate would show whether it matters at all (likely negligible at this rate; this is my estimate, not a sourced figure).
- "Drop exactly while reporting" is the right shape: rule defined mechanically (record's request ID already seen, or count exceeds client sends), counts reported per container and rate, and the TOST re-run with duplicates kept as a sensitivity check (E9 5.3 style: with and without).
- Non-FIFO dispatch: no Modal document I read specifies input ordering, so FIFO is an unverified assumption of your model. Recording batch IDs and letting reordering show up in latency is the right way to test it.

### Gaps
- No Modal documentation found on at-least-once input delivery, duplicate-record behaviour, or non-FIFO dispatch. Modal status or support pages and the `modal.batched` reference were not checked; asking Modal directly may be the only way to confirm the mechanism.
- Not retrieved: Wang et al. ATC 2018, Shahrad et al. ATC 2020, Eismann et al. on serverless benchmarking methodology, Azure Functions retry docs. Claims about how those papers treat duplicates are therefore unverified.

## Recommended rules (summary)
1. Primary analysis set: all containers, exact batch attribution, FIFO reordering left in measured latency. Drop the FIFO exclusion (as planned).
2. Phantom executions: drop by mechanical ID rule, report counts per container, and run the TOST also with them retained and with simulated duplicates as sensitivity. Pass requires both.
3. Log the change from the preregistered rules as a dated amendment made before the new data are inspected; keep the original rule's results (3 of 6 excluded) in the report.
4. Report per GPU type the share of runs with out-of-order batches; if substantial, state a domain restriction explicitly instead of excluding silently.
5. State in the write-up that exclusion direction here is anti-conservative (departures inflate the gap), contrary to the ITT-dilution intuition.

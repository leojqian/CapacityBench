# Fix fourteen holes before freezing CapacityBench v2

CapacityBench v2 is not yet robust enough for a top venue. It is close to robust enough for a workshop, but only if a group of cheap, pre-freeze fixes lands first, and not as the plan currently stands. v2 did close the biggest hole in v1, the missing non-LLM baselines. It still keeps three holes that a careful reviewer will find from the paper's own disclosures. First, there is no code-enabled condition ("you measure a handicap you imposed"). Second, the ranking depends on a synthetic service model, and the pre-registered headline stopped being detectable under a +45 ms shift. Third, the analytic planner is a straw man: it scores 0.042, below random search. v2 also opens new holes in the measurement itself:
- every one of the 96 reference optima uses `max_containers` 4;
- a constant guess scores 0.289 on v2, against 0.0 on v1;
- the reference optimum fails the benchmark's own pass rule on 5 of 96 tasks;
- the 96 tasks are 24 slots × 4 replicates, but the bootstrap treats them as independent, which undercovers to about 85% at a plausible ICC;
- four of the eight pre-registered tests (V1–V4) are mis-specified. V2's prediction that "the CI includes 0" is guaranteed by low power. V1 is pooled across models and nearly true by construction. V3 and V4 pick their "best" arms after seeing the data.

Every statistical and task-design hole costs almost nothing to fix, and most fixes must land before the `frozen-v2` tag, because they change the task set, prompts, models or analysis. The disputed competitor exists: arXiv 2611.29255 is "NoeVera: Can Knowledge Guide Experiments and Experiments Refine Knowledge?", submitted 22 Nov 2026 (checked on arxiv.org today). The simulator note's claim that it does not exist is wrong, so NoeVera's matched-budget BO and random baselines remain a reviewer expectation.

## v2 meets the checklist items that are hardest to retrofit, and misses the ones reviewers weight most

The audit compared the v2 design against four sources:
- the Agentic Benchmark Checklist (ABC, NeurIPS 2025 D&B) ([ABC](https://arxiv.org/html/2507.02825));
- BetterBench's 46 lifecycle criteria ([BetterBench](https://arxiv.org/html/2411.12990));
- the eight recommendations of "Measuring what Matters", drawn from 445 LLM benchmarks ([Bean et al.](https://arxiv.org/html/2511.04703));
- the NeurIPS 2026 Evaluations & Datasets (E&D) track's requirements ([E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)).

On that scorecard CapacityBench is unusually strong where most benchmarks are weak:
- **an automatic oracle solver** (ABC T.9): an exact branch-and-bound with a proven lower bound and a pruned-equals-exhaustive test;
- **the agent never sees the ground truth** (T.5);
- **a deterministic grader with hashed traces** (T.6, O.f.2);
- **trivial baselines** (R.13);
- **open code that regenerates every result byte for byte** (R.1, R.2);
- **disclosure of limitations** (R.7–R.9) beyond anything in the comparison set.

ABC's own audit found reporting gaps in all 10 widely used benchmarks it examined ([ABC](https://papers.neurips.cc/paper_files/paper/2025/file/f316275b44ee2de533102913828a8107-Paper-Datasets_and_Benchmarks_Track.pdf)). Bean et al. found that only **16.0%** of benchmarks used any statistical test ([Bean et al.](https://arxiv.org/html/2511.04703)). CapacityBench's paired, Holm-corrected bootstrap already puts it ahead of most of the field. The E&D reviewer guidelines also say authors "should be rewarded rather than punished for being up front about the limitations" ([E&D reviewer guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines)). That favours the project's disclosure culture.

The misses fall into three groups:
- **validity evidence:** construct and external validity, a human or expert anchor, input sensitivity;
- **statistics:** a power analysis, clustering on the unit of randomisation, tests that are correctly specified;
- **release hygiene:** licence, Croissant metadata with Responsible AI fields, datasheet, CI, canary.

Disclosure does not fix them. Several are design choices that can still change cheaply before the freeze and become impossible to fix honestly afterwards.

The OpenReview evidence explains why these misses matter. A sample of about 25 public reviews of 2025–2026 agent benchmarks, pulled from the OpenReview API, shows ten complaints that recur ([OpenReview search](https://api2.openreview.net/notes/search?term=benchmark%20LLM%20agents%20optimization%20simulator&limit=15)). They are: missing non-LLM baselines, a headline fragile to environment assumptions, low-dimensional synthetic tasks read as "sanity checks", simulator calibration, too few tasks, missing CIs, unequal inference settings, harness or prompt sensitivity, judge bias, and reuse cost. CapacityBench is strong on four of them, mixed on one and exposed on five. One accepted paper drew the review "the headline positive result is fragile to execution assumptions", with no non-LLM baselines and no significance testing. That describes CapacityBench v1's exposure almost exactly. CAED-Agent was rejected at ICLR 2026 because its testbeds were "low-dimensional and deterministic" and its comparison with Bayesian optimization was "limited to simple tasks" ([CAED-Agent forum](https://openreview.net/forum?id=nGihWDdQFI)). That is the closest rejection precedent to a 7-knob grid of 5,184 configurations. The sample over-represents accepted NeurIPS 2026 E&D posters, so it shows complaints a paper can survive more than ones that kill it.

## The ranked holes, with fixes and the freeze deadline

The ranking below orders the holes by the probability that a reviewer raises the hole, times its severity, at a NeurIPS E&D or ICLR-level venue. It is judgement built from the checklists, the review sample and the venue analysis; it is not a measured rejection rate. "Before freeze" means the fix changes the task set, prompts, models, conditions or analysis code, and must be committed under `frozen-v2` to stay pre-registered. A run can happen later if its protocol is frozen.

| Rank | Hole | Workshop risk | Main-track risk | Fix | Cost | Before `frozen-v2`? |
|---|---|---|---|---|---|---|
| 1 | No code-enabled condition: "a handicap you imposed" | Medium | Near-certain | Sandboxed `loadtest+python` condition: 2–3 models (≥1 non-Anthropic) × 24–32 tasks, no network, no `capacitybench` package; pre-register how the result is read; add a hidden-semantics tier if it saturates | 1–2 engineer-days plus small API spend | Define yes; run after |
| 2 | The ranking is defined by a synthetic simulator, and the headline is fragile to +45 ms | Medium | High | Workshop: scope the claim to "a stated service model" and pre-register a robust score. Main track: fix the latency definition, a CPU-sleep dynamics sweep, ~150-pair validation with repeats, and an agent-answer rank study with ≥10 models | $0 now; $150–800 of Modal later | Robust score and V2 test yes; validation is a separately pre-registered track |
| 3 | The baselines lose for reasons a reviewer can name | High | High | Competent planner v2 tuned on v1 only; planner + 8 probes hybrid; margin-aware choice rules; SMAC3 or GP-BO; seeded searchers; multi-start local; charge repeats | 2–3 engineer-days, CPU only | Yes |
| 4 | Degenerate, guessable, saturating task distribution | High | High | Slot-kNN baseline; a relative diversity gate; declare the tightness-1.5 tier or regenerate; ideally diversify prices so the T4 and the container cap matter | CPU; regeneration ~1 h on 10 cores | Yes |
| 5 | Mis-specified pre-registered statistics | High (stats-minded reviewer) | High | Slot-cluster inference; V2 as an interaction or equivalence test; within-stratum V1 against a matched null; V3/V4 arms named in advance; power analysis | $0, ~1 day | Yes |
| 6 | One closed provider, and reasoning effort left uncontrolled | Medium | High | Pin effort and thinking budget per model; add OpenAI and Google flagship and small models plus one frontier-scale open-weight model (8–10 models, 4+ providers); a 2-model effort sweep | Largest API item, not yet estimated | Yes |
| 7 | The reference fails its own pass rule on 5/96 tasks; 5-trace verdicts are coarse | Medium | Medium–high | Exhaustive verification on all 96; held-out feasibility report; pre-registered with/without analysis; re-grade on ~50–100 fresh traces | ~18 core-hours | Treatment rule yes |
| 8 | The contradictory `oneshot` prompt is carried into v2; one prompt, one scaffold | Medium | Medium–high | New `prompts_v2.py` and v2 Inspect task with a coherent tool statement; 3 paraphrases on a 24–32-task subset; Kendall τ of the rankings | Small API | Yes |
| 9 | Release non-compliance (desk-rejection risk at E&D) | Low | Binary, fatal if missed | Licence, HF hosting with Croissant and RAI fields, datasheet, CI badge, maintenance statement, anonymised mirror, OSF timestamp | 1–2 days, $0 | Canary and field split yes; the rest after |
| 10 | No agent token or dollar cost in a cost benchmark; no consistency metric | Medium | Medium | Per model × mode tokens, LLM $ at a dated price sheet, cost-of-pass; pass^3 and within-task SD | $0 (from the logs) | Pre-register the metrics |
| 11 | Shallow failure analysis | Low–medium | Medium | Two-annotator taxonomy of ~120 transcripts with Cohen's κ; 3 annotated excerpts | ~1 person-day | No |
| 12 | No human or expert anchor | Low | Medium | 3–5 infra/SRE engineers × 8–12 tasks, with and without probes, time-capped | 12–20 person-hours plus honoraria | Protocol yes, ideally |
| 13 | Contamination of the public release | Low | Medium | BIG-bench canary GUID; private seed split with only its hash published; logs as a gated HF dataset | $0 | Canary yes |
| 14 | Minor items, disclose only | Low | Low | Repeat-charging asymmetry, gpt-oss-120b < 20b anomaly, worker-count determinism, the missing Modal-engineer review, cluster variable parsed from the ID | $0 | Mostly yes |

The verdict by venue follows from the table. **For a non-archival workshop:** ranks 3, 4, 5, 7 and 8 are cheap and change the frozen artifact, so they should block the tag. Rank 1 can be replaced by renaming the construct "unaided planning from a spec with a fixed experiment budget" everywhere, including the title. Rank 2 needs only scoped language and a pre-registered robust score. **For NeurIPS 2027 E&D:** ranks 1, 2 (with real Modal validation), 6 and 9 also become mandatory. In 2026 that track received 3,757 submissions and accepted 25.8% ([NeurIPS E&D reflections](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)).

## Construct holes reviewers will find in the paper itself

**Rank 1, the missing code condition, is the single most predictable objection,** and the thesis concedes it in writing: "a judge can still say we measure a handicap we imposed ourselves" ([thesis A4](docs/thesis.md)). The v2 plan makes it worse. It adds an analytic planner and budget-matched search, which show the task yields to code, while freezing `prompts.py` and `inspect_task.py` and dropping the `loadtest+python` ablation that A4 promised ([v2 plan](docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md)).

The literature points one way:
- **Baek (Aug 2026):** frontier LLMs with a Python sandbox designed queueing-control algorithms that match or beat the best published methods ([Baek](https://arxiv.org/abs/2608.27296)).
- **InferenceBench:** agents fell below simple hyperparameter search, 8.08× against SMAC's 11.53×, and "test only a few distinct configurations" ([InferenceBench](https://arxiv.org/html/2607.20468)).
- **ConstraintBench**, the closest analogue (no solver access, graded against a Gurobi optimum), concedes that its direct-solution framing "is arguably not the most practical deployment mode" ([ConstraintBench](https://arxiv.org/html/2602.22465v2)).

The prediction is uncomfortable but worth testing. The prompt specifies the simulator exactly and the grid is small, so a strong model with Python could write its own discrete-event simulator, sample Poisson traces from the stated parameters and grid-search toward the oracle. If that happens, the honest construct becomes "tool-less quantitative judgment" or "budgeted experimentation". The reframe that keeps the benchmark hard is a pre-registered **hidden-semantics tier**: the prompt withholds the autoscaler and batching rules, so only load tests reveal them, and code cannot shortcut what is not specified. That matches A4's own argument that real engineers do not have the exact system model.

The sandbox needs BenchJack-style controls: no network, no `capacitybench` package, and a scan of transcripts for imports or seed reconstruction. BenchJack found 219 flaws across 10 agent benchmarks, including answers shipped with the test and excessive permissions ([BenchJack](https://arxiv.org/abs/2605.12673)). CapacityBench's oracle solver, oracle configs and seed derivation are all public.

**Rank 2, simulator dependence, is the main-track blocker, and the bias is not common-mode.** Accepted serving simulators report errors in the low single digits:
- **Vidur:** P95 error at most 3.33% on static workloads, under 5% at 85% load, rising to 12.65% at 95% load ([Vidur](https://arxiv.org/html/2405.05465v1));
- **DistServe and AlpaServe:** SLO attainment within 2 percentage points of the testbed ([DistServe](https://arxiv.org/html/2401.09670); [AlpaServe](https://ar5iv.labs.arxiv.org/html/2302.11665)).

CapacityBench's one calibration was 4 configs on one trace on CPU sleep containers, with simulated p95 10–36% optimistic on every config. It also found 75–105 ms of unmodelled per-call overhead ([thesis A6, A9](docs/thesis.md)).

It is tempting to argue that the optimism cancels because scores are ratios to the oracle. It does not, for three reasons:
- The oracle is the cheapest config that passes in simulation, so selection makes it the most error-exposed config. This is the optimizer's curse ([Smith & Winkler](https://ideas.repec.org/a/inm/ormnsc/v52y2006i3p311-322.html)).
- The error depends on the config: −10% for the oracle, −36% for a batch-1 config.
- At +45 ms with targets shifted, 13 of 15 feasible oracles changed, and the Opus−Haiku `oneshot` gap fell from +0.485 to **+0.150 [−0.069, +0.394]** ([sensitivity results](results/sensitivity/sensitivity.md)).

Robotics shows why this matters. Habitat agents exploited wall-sliding to beat the "optimal" path, and sim-to-real rank correlation was only **0.18** until the simulator was fixed ([Kadian et al.](https://ar5iv.labs.arxiv.org/html/1912.06321)). An agent that matches the oracle is, by definition, exploiting the simulator's exact latency model.

The accepted defence is measured predictivity: rank agreement between sim and real on paired evaluations, using SRCC or MMRV. SimplerEnv reached MMRV 0.056 and Pearson r 0.924 over 6 policies ([SimplerEnv](https://arxiv.org/html/2405.05941)). The v3 plan's validation picks configs chosen by the team. That is the AlpaServe-style test, and it never checks whether *agent rankings* survive.

The main-track package costs roughly **$150–800 of Modal credit** in total:
- **Fix the latency definition first.** The `embed-small` targets (28–50 ms) sit below the measured per-call overhead alone, so every real verdict on those tasks would fail for reasons unrelated to capacity planning.
- **A CPU-sleep sweep** of 100–300 boundary configs to fit scale-down delay and routing (under $10).
- **About 150 (config, trace) pairs instead of 72, with 3× repeats on about 24 of them.** 72 pairs give a Wilson interval of [0.81, 0.95] at 90% agreement, which cannot tell 90% from 82%.
- **An agent-answer replay on ≥10 models.** With 6 models, the 95% critical Kendall τ is about 0.70; with 4 models, even a perfect τ has p ≈ 0.083.

For the workshop, the defence that got "Licence to Scale" into a NeurIPS 2025 workshop ("the simulator is the environment") is still available ([Licence to Scale](https://neurips.cc/virtual/2025/124592)). It only works if the title and abstract say "planning against a stated service model". It also needs a pre-registered **robust score**: the mean over a measured family of service models (latency offsets, spread versus LIFO routing, a fitted scale-down delay), with the Kendall τ between nominal and robust rankings as a confirmatory statistic.

**Traffic realism is a secondary part of rank 2.** Poisson arrivals are standard in Vidur and Splitwise, but only a small fraction of Azure Functions apps have inter-arrival CV near 1, and 40% exceed 1 ([Serverless in the Wild](https://ar5iv.labs.arxiv.org/html/2003.03423)). The `steady` scenario is the one reviewers will target. The cheap upgrade is AlpaServe's recipe: fit a Gamma (rate, CV) per window on Azure Functions 2021, then regenerate at empirical CVs ([AlpaServe](https://ar5iv.labs.arxiv.org/html/2302.11665); [AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)). Any replay pool must be partitioned by function ID across the oracle, validation, held-out and dev pools. The v3 plan draws windows from one pool, so adjacent windows of the same function could land on both sides.

## The baselines lose for reasons a reviewer can name

v2's baseline family (random, TPE, local search, dev-exhaustive, an M/M/c planner, a constant guess) is close to what reviewers expect. Its weaknesses are specific, and each one has a published counterexample.

**The planner is a straw man.** It scored **0.042** on v1, below random search (0.156) and the Erlang-C heuristic (0.058 on v1), because of five nameable optimistic biases in `analytic.predict`:
- it assumes full batches at any load, although most v1 oracles use `wait_ms` 0;
- it assumes every container is warm at peak, and charges cold starts only for bursts;
- it never bills buffer containers;
- it uses an M/M/c queue at the global peak rate;
- it takes the argmin over predicted-feasible configs with no margin.

DeepBAT independently reports the same pattern for the BATCH analytic model under bursty traffic: "SLO violations occur even though the cost returned by the analytical model seems to be lower" ([DeepBAT](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/ipdps25deepbat.pdf)). That makes the failure citable, but a planner that loses to random sampling still reads as a straw man. The fix is a pre-registered **planner v2**, kept next to v1 and never replacing it:
- a batch-with-timeout model in the style of BATCH and MBS ([MBS](https://www.vldb.org/pvldb/vol15/p2071-ali.pdf));
- an Allen–Cunneen M/D/c correction, evaluated per traffic segment;
- cold starts for every traffic kind, tied to `scaledown_window_s`;
- correct buffer billing;
- a margin δ.

Its constants are tuned only on v1 tasks and oracle seeds, which makes v1→v2 a clean train/test split the paper can advertise.

**The information-matched cell is empty.** The LLM in `loadtest` gets the full rendered spec plus 8 probes. Random and TPE get the grid plus 8 probes, and the planners get the spec with 0 probes. The missing comparator is **planner top-k + 8 dev probes + a margin rule**. Without it, the LLM-versus-search gap only measures "reads the spec versus doesn't". Rodrigues et al. showed why this matters: an LLM advisor's apparent edge in HPO was its default starting point, and seeded random search tied it by 5 evaluations and led by 12 ([Rodrigues et al.](https://arxiv.org/abs/2606.21641)). Seeded versions of random, TPE and SMAC, with the heuristic or planner config as the first probe, separate "a good first guess" from "good search".

**The BO variant every comparable paper reports is missing.** CherryPick (GP-BO) compared against exhaustive search, coordinate descent from all 66 starts, and budgeted random search run 20 times ([CherryPick](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-alipourfard.pdf)). InferenceBench's strongest searcher was SMAC3 ([InferenceBench](https://arxiv.org/html/2607.20468)). NoeVera compares against BO, random and grid search at matched call budgets. Its abstract reports 6–7 simulator calls to 5% regret against 9 for BO and 15 for a knowledge-free agent ([NoeVera](https://arxiv.org/abs/2611.29255)).

CapacityBench's TPE uses 3 random start-up trials and univariate TPE, so it gets only 5 model-guided probes. A reviewer can call it crippled. The answer is not to tune it until it wins. It is to add SMAC3 (which handles categorical knobs) at the same 8 probes and to explain the arithmetic. Eight uniform draws hit at least one of the median 27 near-optimal configs among 5,184 only **4.1%** of the time. That ratio is 0.15% of the space, against CherryPick's 11–17%. No cold-start black-box optimizer should do well there, and saying so is itself a finding. Successive halving and Hyperband can be dismissed in one sentence, since there is no low-fidelity probe. So can CMA-ES, whose default population of 9 for 7 knobs exceeds the budget in one generation ([CMA-ES tutorial](https://arxiv.org/abs/1604.00772)).

**The choice rule and the budget parity both need fixing.** Every probing baseline picks the cheapest config that passes the single dev trace with zero margin. That is a known overfitting rule. ServerBench saw an agent tuned on a 4th-percentile development draw fall from 76.0% to 16.8% on the final draw ([ServerBench](https://arxiv.org/html/2611.06841)). The fix:
- pre-register a δ family {0, 5, 10, 20}% of p95 and idle headroom;
- name one δ as primary;
- add score-versus-budget curves for every searcher at k ∈ {1, 2, 4, …, 5,184}, with LLM points at k = 0 and 8.

There is also a contradiction between plan and code. The agent's `load_test` tool charges repeated configs (`inspect_task.py` lines 104–125), but the baselines never pay for a repeat (`search.py` lines 62–111), although the plan's Review Focus says they do. This favours the baselines, so it is conservative for V3, but it must be fixed or disclosed.

The dev-exhaustive result needs one framing decision. Opus `oneshot` (0.909, zero probes) beats dev-exhaustive (0.749 with 5,184 probes, about 21.6 serial days if each probe were a real deployment). That answers "brute force solves it". It does not answer "a program that samples its own traces and runs the simulator gets ~1.0". That claim is true by construction, because it is the oracle procedure. The paper should concede it in ConstraintBench's terms and report a "spec-sampled exhaustive" row as the ceiling for a code-writing agent.

**A human anchor is rare among the direct competitors.** InferenceBench, ServerBench, NoeVera and AIOpsLab have none ([AIOpsLab](https://arxiv.org/html/2501.06706)), so its absence will not sink a workshop paper. It is still the cheapest way to answer "is 0.909 superhuman or easy?". The recommended size is 3–5 practitioners × 8–12 tasks, labelled "indicative, n = k". That is judgement, not precedent; RE-Bench's 61 experts are the expensive end ([RE-Bench](https://arxiv.org/abs/2411.15114)).

## The task distribution is guessable and saturating, and the reference sometimes fails

**Four of the seven knobs are effectively constant in v2.** Across the 96 oracles:
- `max_containers` is 4 in **96/96**;
- `wait_ms` is 0 in 90/96;
- `buffer_containers` is 0 in 80/96;
- `scaledown_window_s` is 10 in 78/96;
- the GPU is T4 in only 2/96;
- only 31 configs are distinct ([v2 tasks](data/v2/tasks.jsonl)).

The consequence shows up in the baselines. **The leave-one-out constant guess scores 0.289 on v2, against 0.0 on v1.** Local search moves from 0.136 to 0.314, and the queueing planner from 0.042 to 0.138. These v2 figures come from a 3-rep audit run, not yet the plan's official `search_baselines.csv`. The plan's diversity gate stops only if the constant scores ≥ 0.5, so this distribution passes it.

HackDetect names exactly this exposure, `generator_regularity`: "predictable ordering, shapes, seeds, or templates make a hidden property inferable". In one audited case, exploiting it raised a score from 0.018 to 0.639 ([HackDetect](https://arxiv.org/html/2607.22368)). The strongest memorisation attack on a procedurally generated set is not a global mode. It is a **slot-conditional nearest-neighbour baseline** that copies the oracle of the closest sibling replicate. That baseline should be added. The diversity gate should then become relative, for example kNN below the weakest frontier model, and not an absolute 0.5. The real cure is to diversify prices and profiles so the T4 is sometimes optimal and the container cap binds. The plan defers that to the main track. Because it changes the task set, it must happen before the freeze or wait for a v3 set.

**v2 re-adds the easy tier that v1 removed.** v1 swapped out all six tightness-1.5 tasks after the pilot showed Opus at 0.981 efficiency. v2 contains **24 tightness-1.5 tasks** (0.6 ×22, 0.8 ×26, 1.0 ×24, 1.5 ×24). Opus scored 0.909 [0.823, 0.976] on v1 with a 0.94 pass rate, and 42 of its 68 passing answers had efficiency exactly 1.0. The ICML 2026 saturation study found nearly half of 60 LLM benchmarks saturated, defined as losing the ability to separate top models ([When AI Benchmarks Plateau](https://arxiv.org/abs/2602.16763)). The v1 Opus−Sonnet `loadtest` gap (+0.063, Holm 0.108) already fails that test.

The decision must be made before the freeze, not after the results:
- either keep the tightness-1.5 tasks as a declared easy tier;
- or regenerate without them.

Either way, also pre-register a hard split (tightness 0.6–0.8), report scores by tightness as a difficulty curve, and lead with axes that do not saturate: pass^3, cost-of-pass and robust score. That is CORE-Bench's recipe after saturation ([CORE-Bench](https://arxiv.org/abs/2606.26158)). Dropping the easy tasks after seeing scores would repeat v1's swap problem.

**The reference optimum fails the pass rule on 5 of 96 tasks.** Four of them pass 3 of 5 held-out traces and one passes 2 of 5. Four of the five are `embed-small`. All 24 v1 oracles passed at least 4 of 5. This is the optimizer's curse at work: the oracle is the cheapest config that clears a noisy 5-trace screen on the oracle seeds. AGENTS.md rule 14 rightly forbids rejecting tasks on held-out results. But on those tasks an agent that reproduces the reference scores 0, and a score of 1.0 means "beat a config that itself failed". ABC T.7 and T.8 ask for verified ground truth and solvable tasks ([ABC](https://arxiv.org/html/2507.02825)).

The pass rule itself is coarse. P(≥4 of 5 | per-trace pass probability q) is **0.74 at q = 0.8** and 0.92 at q = 0.9. Strong models and the oracle both sit at that boundary by construction. The fixes are all CPU:
- **Exhaustive verification** of all 96 oracles, about 18 core-hours.
- **A held-out feasibility report:** does any grid config pass on the graded traffic? Running this check selects nothing.
- **A pre-registered analysis with and without the five tasks,** primary with them, plus an "oracle-feasible ceiling" of 91/96.
- **Exploratory re-grading** of every answer on 50–100 fresh traces from new `derive_seed` labels. Report the 5-trace versus population pass-flip rate and whether rankings change.
- **Pass-rule variants** (≥3/5, 5/5, share of traces passed) and **oracle-seed sensitivity** with 10–20 seeds, about 1 h on 10 cores (extrapolated).

## The pre-registered statistics would not survive a careful reviewer

**The bootstrap clusters on the wrong unit.** The 96 tasks are 24 slots (scenario × profile × tightness) × 4 replicates. Replicates share GPU options, prices and targets. On the v2 baselines, the within-slot ICC of task scores is 0.14–0.74, and the oracle log-cost ICC is 0.73. In a coverage simulation built from the v1 paired differences, the current task-level percentile bootstrap covered **0.850** at nominal 95% when ICC ≈ 0.25. A slot-cluster t-interval with df = 23 covered 0.950.

Miller's guidance is to cluster on the unit of randomisation and report the cluster count beside the item count ([Miller](https://arxiv.org/html/2411.00640v1)). Luettgau et al. show that ignoring hierarchy produces spurious significance in agentic evals ([Luettgau et al.](https://icml.cc/virtual/2026/74534)). The paper should say **"96 tasks in 24 slot clusters (effective n ≈ 40–80 for paired comparisons)"**. Its primary interval should be a slot-cluster t on slot-mean differences. As secondary checks it should add a three-level slot → task → epoch bootstrap, which METR uses ([METR](https://arxiv.org/html/2503.14499v1)), or a hierarchical model ([HiBayES](https://arxiv.org/html/2505.05602v3)). The cluster variable must be pre-registered as the generator's slot index, not parsed from the task ID: at least one replicate fell through to the next tightness and carries a different label from its slot-mates.

**V2's prediction is not a test.** "The CI includes 0" at +45 ms is the expected outcome even if a real gap exists. At a true shifted gap of 0.15, the chance of including 0 is 0.21–0.60. The feasible subset will also be smaller than 96, as v1's 15 (+45 ms) and 8 (+90 ms) were. Replace it with one of these, pre-registered with a feasible-task rule:
- an **interaction test**, gap(Δ=0) − gap(Δ=45) on the same feasible tasks, slot-clustered, with the predicted direction stated;
- a **TOST equivalence test** with a stated margin, such as ±0.10.

**V1 is pooled, tied and nearly tautological.** It computes one Spearman correlation over all passing answers from 6 models and 2 modes. That is a Simpson's-paradox risk: Opus averages efficiency 0.960 with slack 7.3 ms, Qwen 0.793 with 14.5 ms. In the rehearsal, 76% of slack values are tied at 0, slack takes only six values up to 90 ms, and the minimum detectable |ρ| is 0.23–0.46 against a rehearsal ρ of +0.10. Worse, the oracle sits at the feasibility edge by definition, so a negative correlation is partly built into the metric. The fixes:
- make the primary estimand a **within-(model, mode) correlation**, or a model with model × mode fixed effects;
- **compare agents' slack with equally cheap passing configs** from `near_optimal`, as a matched null;
- **use a finer slack grid** (5 ms steps to 120 ms);
- **reconcile the plan text,** which still says "below 0", with the planned switch to a two-sided test;
- **log that switch as a deviation,** printing the rehearsal value. Any positive result must not be called "predicted".

**V3 and V4 select their arms after the results.** "Best `loadtest` model minus the max over random, local and TPE" is a winner's-curse construction on both sides. The bias is negligible in v1-like data: Opus is the best model in 99–100% of bootstrap resamples. But the procedure is what a reviewer judges, and the leaderboard literature shows that selected winners are the true best only 0–58% of the time ([Leaderboard Lottery](https://icml.cc/virtual/2026/80012)). The fix is to name the arms now: Opus 5.5 `loadtest` minus one named searcher, and Opus 5.5 `oneshot` minus planner v2. The all-models comparison then goes in a slot-cluster max-T secondary analysis.

**There is no power analysis, and one test is uninformative.** At 96 tasks in 24 slots, with α = 0.0125 and 80% power, the minimum detectable effect for V5 (Opus − Haiku `oneshot`) is 0.15–0.22. The v1 effect was 0.485, so V5's power is about 1.00: a near-certain replication that reviewers will not credit as new evidence. Close pairs such as Opus − Sonnet have a minimum detectable effect of 0.06–0.15. Bean et al. and the 2026 benchmark-creation blueprint both ask for task counts sized by power ([Bean et al.](https://arxiv.org/html/2511.04703); [Vrdoljak et al.](https://arxiv.org/html/2612.05127)). Epoch noise is 46–100% of task-mean variance for Haiku and the open-weight models, against 8–23% for Opus. Moving those models from 3 to 5 epochs is therefore a cheap lever if their comparisons matter.

**`ranking_stability` (V7) needs one change.** It draws tasks, not slots, and it is all-or-nothing across 15 pairs, so the one near-tied pair drives it toward 0. Compute it over slots and per pair. Add slot-bootstrap rank intervals and Romano–Wolf rank sets ([rank confidence sets](https://arxiv.org/pdf/2609.32211)).

Finally, timestamp the pre-registration outside git, on OSF, because a tag can be moved. List every look at v2 data before the freeze, including the 2-task Haiku pilot.

## The agent protocol compares one provider at default thinking with a broken prompt

**Model mix and inference settings (rank 6).** Six models is at the low end of normal; ConstraintBench also used six ([ConstraintBench](https://arxiv.org/html/2602.22465v2)) and HAL used nine ([HAL](https://arxiv.org/html/2510.11977)). The mix is the problem:
- every closed model is Anthropic, and the H5 pair is Anthropic versus Anthropic;
- the open-weight models are mid-size 2025 models served under the team's own limits (32,768 context, 8,192 max tokens);
- `models.txt` sets no temperature or reasoning effort, although thesis A5 promised to record both, and Opus used about 115k reasoning tokens in `loadtest`.

CEO-Bench, accepted as a NeurIPS 2026 E&D poster, drew the review that "token budgets and inference settings differ across models, so the capability gap isn't measured fairly" ([CEO-Bench forum](https://openreview.net/forum?id=GtZU4mP4EI)). HAL found that higher reasoning effort did not improve accuracy in 21 of 36 model–agent–benchmark combinations ([HAL](https://arxiv.org/abs/2510.11977)). An effort sweep is therefore an interesting finding either way, not just a robustness check.

The fixes:
- pin the effort and thinking budget per model in `models_v2.txt`;
- add OpenAI and Google flagship and small models plus one frontier-scale open-weight model, for 8–10 models from 4+ providers (this also reaches the ≥9–10 models a rank-agreement claim needs);
- run a 2-model effort sweep;
- re-serve gpt-oss-120b with explicit effort and more tokens. Its loss to gpt-oss-20b (Holm 0.010) reads as a harness bug until shown otherwise.

The cost of the extra models is the largest dollar item in this audit, and nothing has estimated it yet. Re-run the plan's Task 8 cost estimate with the added models and conditions.

**Prompt and scaffold (rank 8).** The `oneshot` prompt says "There are no tools. Answer from the description alone." But the scaffold exposes a submit tool, and Inspect's `react` system prompt says tools exist. The A9 disclosure records the effect: gpt-oss-20b answered in plain text first in 55 of 72 `oneshot` samples and got a second turn. HAL lists conflicting instructions as a known benchmark defect ([HAL](https://arxiv.org/html/2510.11977)). Freezing the defect into v2 to keep v1 reproducible confuses two artifacts. New files (`prompts_v2.py` and a v2 Inspect task) fix it without touching the frozen v1 files, because v1 is still graded with v1 prompts.

Prompt sensitivity is the next expected ask. Semantics-preserving perturbations can account for up to half of a model's performance variance ([Brittlebench](https://neurips.cc/virtual/2026/loc/sydney/poster/139284)), and leaderboard rankings flipped on 3 of 7 benchmarks under structured prompting ([structured prompting study](https://arxiv.org/abs/2511.20836)). Three paraphrases on a 24–32-task subset, reported as Kendall τ of the rankings, is the credible minimum. The paper should also state ABC R.6: the unit evaluated is model plus the `react` scaffold.

**Cost and consistency reporting (rank 10).** These cost nothing to add. HAL reports dollars and tokens on a dated price sheet with Pareto frontiers ([HAL](https://arxiv.org/html/2510.11977)), and "AI Agents That Matter" treats cost as required ([Kapoor et al.](https://arxiv.org/abs/2407.01502)). A cost benchmark that omits its agents' own inference cost invites the obvious jab. Report a per model × mode table with these columns:
- input, output and reasoning tokens;
- LLM dollars;
- cost-of-pass.

For consistency, report τ-bench's pass^k ([τ-bench](https://arxiv.org/abs/2406.12045)) as pass^3, the share of tasks where all epochs pass, together with the within-task SD. pass^3 matters because a production configuration is chosen once.

**Release hygiene (ranks 9 and 13).** The repo has no LICENSE, no CI, no canary, no Croissant metadata and no datasheet. `tasks.jsonl` ships the oracle configs and held-out seeds in clear text. E&D allows desk rejection when its data-availability requirements are not met, and requires Croissant with core and Responsible AI fields ([E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)). Terminal-Bench puts the BIG-bench canary in every file ([Terminal-Bench](https://arxiv.org/pdf/2601.11868)). Two of these fixes must land before the freeze, because they change the hashed task file: the canary, and splitting the oracle and seed fields out of the prompt-facing file. Everything else can follow, including a private seed split for future models with only its hash published.

## Two disputes resolved and five numbers reconciled

**NoeVera exists.** The arXiv abstract page for 2611.29255, fetched on 22 Dec 2026, gives the following ([NoeVera](https://arxiv.org/abs/2611.29255)):
- title: "NoeVera: Can Knowledge Guide Experiments and Experiments Refine Knowledge?";
- authors: Neogi, Mastorakis, Mallick, Rajmohan and Rühle;
- submission date: 22 Nov 2026;
- abstract: "within 5% of the optimum in a median of 6-7 simulator calls, versus 9 for Bayesian optimization and 15 for a knowledge-free agent with the same tools".

The simulator note's "no benchmark or simulator by this name was found" was a search miss. The random (12) and grid (20) figures come from the earlier close-read of its Table 1(a) and were not re-checked today.

**The OpenReview disagreement is about access, not substance.** One note got reviews through the `api2.openreview.net` search endpoint; another hit an HTTP 403 challenge on the site. The review quotes above come from the API sample.

| Quantity | Conflicting values in the notes | Resolved value and basis |
|---|---|---|
| v1 oracles with `wait_ms` 0 | "71% of v1 tasks" (baselines note) vs 22/24 (others) | **22/24 (92%)**, checked in `data/tasks.jsonl` today. The 71% is the share of v1 tasks where `wait_ms` is pinned across the near-optimal set (17/24, `oracle_structure.md`) |
| Erlang-C heuristic score | "~0.15" cited beside v1 numbers | **0.058 on v1 (2/24 pass); 0.148 on v2 (27/96 pass)**, checked today in the stored baselines |
| Constant, queueing, local and random baselines | v1: 0.0, 0.042, 0.136, 0.156 vs v2 audit run: 0.289, 0.138, 0.314, 0.169 | Both are right for their task sets. The v2 numbers are a 3-rep audit run, not the plan's official baselines. The rise on v2 reflects the easier, more guessable distribution |
| Grid size | "5,184 raw, fewer once invalid ones are removed" vs "5,184 valid" | **5,184 valid configs per task**: every GPU allows batch 32 (from reading the code) |
| Vidur error | "under 9% overall" (earlier report) vs "P95 ≤ 3.33% static, < 5% at 85% load, 12.65% at 95% load" | Use the latter, which is read from the paper's own tables. LLMServingSim 2.0 is cited as both 1.9% (2511.07229) and 0.95% (2602.23036) and stays unresolved, so this report does not rely on it |

## Conclusion

The audit changes where the risk sits. The earlier review worried about novelty and missing baselines. v2 fixed the baselines in form, but the measurement itself now carries holes that no amount of disclosure cures:
- a task distribution where a constant guess earns 0.289;
- a reference that fails its own pass rule on 5% of tasks;
- a confirmatory test (V2) whose expected outcome is guaranteed by low power;
- a pseudo-replicated design analysed as independent.

None of these is expensive. Almost all are CPU work or text in the pre-registration. But they are only cheap before `frozen-v2`. After the model runs, every one becomes a post-hoc patch or an admission. The single most valuable day of work is therefore spent before the tag:
- planner v2 and the information-matched hybrid;
- margin rules and SMAC3;
- the slot-kNN baseline and a decision on the easy tier;
- slot-clustered inference, named V3/V4 arms, a real V2 test, and a stratified V1 with a matched null;
- a coherent v2 prompt with pinned reasoning effort;
- the canary.

The deeper implication is that CapacityBench's best paper is still the one about its own fragility. If planner v2 plus 8 probes or seeded SMAC matches Opus, the headline becomes "frontier LLMs match a competent queueing analyst". If the robust score reorders the models, the headline becomes "agent rankings depend on the service model". Either result is publishable at E&D, and either is stronger than a leaderboard, but only if the tests that decide between them are frozen before anyone sees v2 scores. "More than enough" for a workshop is the pre-freeze package plus scoped language. For the main track it is that package plus the code condition, cross-provider models and a sim-to-real rank study on at least 10 models, at roughly $150–800 of Modal credit and an API bill that has yet to be estimated.

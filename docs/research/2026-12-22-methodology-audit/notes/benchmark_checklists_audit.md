# CapacityBench v2 audited against published benchmark checklists and reviewer criteria

Scope: an item-by-item audit of the v2 workshop methodology (`docs/thesis.md` A5–A9, `docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md`, and the v2 data in `data/v2/tasks.jsonl`). It builds on `docs/research/2026-12-22-paper-viability/report.md` and does not repeat its novelty or venue analysis. Date of audit: 2026-12-22.

**New facts measured for this audit, from `data/v2/tasks.jsonl` (96 tasks, run locally on 2026-12-22):**
- **In 5 of 96 v2 tasks the reference optimum fails the benchmark's own pass rule on the held-out traces**: 4 tasks pass 3 of 5 and 1 task passes 2 of 5 (`oracle.heldout_passes`). Matching the oracle exactly therefore scores 0 on 5.2% of tasks.
- Knob concentration across the 96 oracles:
  - `max_containers` is 4 in **96/96**;
  - `wait_ms` is 0 in 90/96;
  - `buffer_containers` is 0 in 80/96;
  - `scaledown_window_s` is 10 in 78/96;
  - the GPU is T4 in **2/96** (L4 62, A100 32).
  - Only 31 configs are distinct.
- The tightness mix is 0.6 ×22, 0.8 ×26, 1.0 ×24 and **1.5 ×24**. v2 re-includes the tightness-1.5 slots that v1 swapped out at G2 because Opus found them too easy (thesis A8, G2 pilot).
- Stored baselines on v2: heuristic passes 27/96 (mean score 0.148); naive passes 1/96 (0.003); over-provision 0/96.
- On v1 (`results/v2/oracle_structure_v1/oracle_structure.md`), the GPU is pinned in 24/24 tasks, but `max_containers` in only 2/24 and `scaledown_window_s` in 6/24. The near-optimal set has a median of 27 configs, and the T4 appears in no near-optimal set (0/24).
- The repo `the repository` has **no LICENSE file and no `.github/workflows` CI**. No file in it mentions a canary string, Croissant metadata or a datasheet. `docs/v2/preregistration.md` does not exist yet, and `results/v2/search_baselines.csv` has not been produced yet.
- **The agent's `load_test` tool charges repeated configs** (`capacitybench/inspect_task.py` lines 104–125 increment the call counter on every valid call). The baselines never pay for a repeat: random draws distinct configs, local search skips any config already seen, and TPE caches repeats for free (`capacitybench/search.py` lines 62–111). The plan's Review Focus item 2 says repeats are "charged like the tool charges it", so the code contradicts the plan. The asymmetry favours the baselines, which makes it conservative for V3, but it must be disclosed.
- The `oneshot` prompt still says "There are no tools. Answer from the description alone." (`capacitybench/prompts.py` line 102). `prompts.py` is a frozen v1 file, so the contradiction disclosed in A9 carries into v2.

---

## Q1. What do the main checklists require, and does CapacityBench v2 satisfy each item?

### Takeaway
v2 is unusually strong on the items that are hardest to retrofit: an oracle solver, isolation of the ground truth, determinism, open code, trivial baselines and disclosed limitations. It fails or only partly meets the items reviewers now weight most:
- construct validity and external validity;
- non-AI expert or human baselines;
- power analysis and a correctly specified statistical test for each claim;
- input sensitivity;
- held-out and contamination protection for a public release;
- release metadata (licence, Croissant with Responsible AI fields, datasheet, maintenance).

Two new problems are internal: the reference optimum fails its own pass rule on 5 of 96 tasks, and every v2 oracle uses `max_containers` 4.

### Cited Findings

**The frameworks**
- **ABC, the Agentic Benchmark Checklist** (Zhu et al.; NeurIPS 2025 Datasets & Benchmarks). It has three parts: task validity (T.1–T.10), outcome validity (O.a–O.i) and benchmark reporting (R.1–R.13). It names "provide an automatic oracle solver" (T.9), statistical significance (R.10), non-AI baselines (R.12) and trivial-agent baselines (R.13). It has no item on simulators or on how many tasks are needed. — [ABC arXiv HTML](https://arxiv.org/html/2507.02825); [NeurIPS 2025 D&B PDF](https://papers.neurips.cc/paper_files/paper/2025/file/f316275b44ee2de533102913828a8107-Paper-Datasets_and_Benchmarks_Track.pdf)
- ABC's audit of 10 widely used benchmarks found outcome-validity issues in 7, task-validity issues in 7 and reporting gaps in all 10. — [web summary of the ABC paper](https://papers.neurips.cc/paper_files/paper/2025/file/f316275b44ee2de533102913828a8107-Paper-Datasets_and_Benchmarks_Track.pdf)
- **BetterBench** (Reuel et al., 2024) has 46 criteria across the lifecycle, listed in its appendix J. — [BetterBench](https://arxiv.org/html/2411.12990)
  - **Design (14):** capability definition; how the capability maps to the task; real-world usefulness; use cases and personas; domain experts; domain literature; score interpretation; informed metric choice; floors and ceilings; **human performance level**; random performance level; **input sensitivity**; validated automatic evaluation; differences from related benchmarks.
  - **Implementation (10):** evaluation code; a replication script; accessible data or environment; API models; local models; a **globally unique identifier or encrypted evaluation instances**; a **"training_on_test_set" task**; warnings about sensitive content; release requirements; **build status**.
  - **Documentation (16 visible):** requirements file; quick-start; in-line comments; code documentation; task categories and rationale; normative assumptions; limitations; construction process; a **persistent identifier**; **Croissant metadata**; data sources; preprocessing; annotation; representativeness; standardized documentation; metric documentation.
  - **Maintenance:** code usability checked within the last year; a feedback channel; a contact person.
- **BetterBench statistics:** 14 of 24 benchmarks reported no repeated evaluations or uncertainty, 17 of 24 had no easy replication script, and only 3 of 24 had a build badge. — [BetterBench](https://arxiv.org/html/2411.12990)
- **"Measuring what Matters"** (Bean et al., Nov 2025) reviewed 445 LLM benchmarks and made 8 recommendations: (1) define the phenomenon; (2) measure the phenomenon and only the phenomenon; (3) construct a representative dataset; (4) acknowledge the limits of reusing datasets; (5) prepare for contamination; (6) use statistical methods to compare models; (7) conduct an error analysis; (8) justify construct validity. — [Bean et al.](https://arxiv.org/html/2511.04703)
  - Only 16.0% of the benchmarks used statistical tests or uncertainty estimates; 32.4% had human baselines; 35.2% compared with similar benchmarks; 53.4% justified construct validity.
  - 27.0% used convenience sampling in some form.
  - 47.5% generated synthetic examples. The authors warn that this "risks non-representative sampling". — [Bean et al.](https://arxiv.org/html/2511.04703)
- **NeurIPS 2026 Paper Checklist** (16 items, mandatory; papers without it are desk-rejected). The items are claims, limitations, theory, reproducibility, open access, experimental settings, statistical significance (the source of variability must be stated, and 2σ is preferred when normality is not verified), compute, ethics, broader impacts, safeguards, licences for existing assets, documentation of new assets, crowdsourcing, IRB and LLM-usage declaration. "Answering 'no' or 'n/a' is not grounds for rejection." — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)
- **NeurIPS 2026 E&D track requirements:**
  - Authors must "clearly articulate the evaluative role their contribution plays… what claims it supports, under what assumptions, and what limitations apply".
  - Code is "required at submission when the primary contribution is a reusable executable artifact", which covers a benchmark suite, environment or data generator.
  - Croissant with both core and Responsible AI fields is required.
  - Non-compliance with the availability rules "justifies the desk rejection of the paper". — [E&D CFP 2026](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- **E&D reviewer guidelines:**
  - Reviewers score Quality, Clarity, Significance and Originality.
  - "authors should be rewarded rather than punished for being up front about the limitations of their work".
  - Novelty objections must be backed by references. — [E&D reviewer guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines); [extended guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsExtendedReviewerGuidelines)
- **2026 successors:**
  - **"How to Create a Benchmark: Best Practices in the Agentic Era"** (Vrdoljak et al., Toptal AI / ExpertCrowd, arXiv 2612.05127, 4 Dec 2026) merges BetterBench, Measuring what Matters, Miller, ABC, HAL, BenchJack and Anthropic's guidance into a five-stage blueprint:
    1. Tasks: domain experts, a "frontier band" filter with a multi-family LLM panel, oracle solvability, metrics that resist hacking.
    2. Environments: "run BenchJack security audits and 4-point control calibration".
    3. Grading: "test graders with alternative and adversarial control submissions".
    4. Statistics: "Power-size task counts", and report "Pareto cost and latency, pass^k, Holm-corrected paired tests".
    5. Reporting: "trivial and human baselines", "rotating holdouts". — [2612.05127](https://arxiv.org/html/2612.05127)
  - **BenchJack / Agent-Eval Checklist** (Wang et al., incl. Dawn Song, May 2026) defines eight flaw patterns: isolation failure; answers shipped with the test; remote code execution into the evaluator; LLM-judge prompt injection; weak string matching; evaluation-logic gaps; trusting untrusted output; excessive permissions. It turns them into a 30-question checklist and found 219 flaws across 10 benchmarks. — [BenchJack](https://arxiv.org/abs/2605.12673)
  - **Protocol validity / HackDetect** (Shao et al., Jul 2026) lists the exposure categories, including **`generator_regularity`** ("Predictable ordering, shapes, seeds, or templates make a hidden property inferable") and **`held_out_readable`**. Its design control is: "Generation mechanism requires hidden or varied parameters." It measured score inflation of 0.45–1.00 in paired comparisons. — [2607.22368](https://arxiv.org/html/2607.22368)
- **Statistics guidance:**
  - Miller treats eval items as draws from a super-population and recommends clustered standard errors, paired differences and power planning. — [Miller 2411.00640](https://arxiv.org/abs/2411.00640)
  - Bowyer, Aitchison and Ivanova argue against CLT-based intervals with fewer than a few hundred datapoints. — [2503.01747](https://arxiv.org/abs/2503.01747)

**Audit table.** Evidence paths are relative to `` unless noted. In the Status column, "Partly" means the item is met in part or by argument only.

| # | Checklist item (source) | Status | Evidence | Concrete fix |
|---|---|---|---|---|
| 1 | T.5: isolate the agent from the ground truth (ABC) | **Yes** | The agent never sees seeds, traces or the oracle (AGENTS.md rule 2). `load_test` simulates only `dev_seed`, and `test_probe_only_uses_dev_trace` pins the same for the baselines (plan, Task 1). | None for the no-code modes. For any future code-enabled condition, sandbox the agent with no network and no `capacitybench` package (see row 22). |
| 2 | T.6: a reproducible environment, frozen at release (ABC) | **Yes** | Exact numpy pin; a sha256 per trace, and the grader refuses on a mismatch; `frozen-v1` tag; a fresh-clone rerun reproduced the CSVs byte for byte (thesis A8). | Repeat the byte-identical-across-worker-counts check on the v2 generation. v1 checked it only at the old ranges (A9 disclosures). |
| 3 | T.7: verify that the ground truth is correct (ABC) | **Partly** | Pruned equals exhaustive on a reduced grid; the lower bound has 0 violations in 1,178 passing configs (A6, A8). **But in 5 of 96 v2 tasks the reference optimum fails ≥ 4/5 on held-out** (measured above). | Run the exhaustive search on all 96 v2 tasks. At about 25 ms per simulation that is roughly 5,184 × 5 × 25 ms ≈ 11 core-minutes a task, or about 18 core-hours in total. Then pre-register how the 5 tasks are handled: report the scores with and without them, and add an "oracle-feasible ceiling" (91/96). |
| 4 | T.8: verify the task setup and that every task is solvable (ABC) | **Partly** | Acceptance requires an oracle passing ≥ 4/5 validation seeds (A5). On the graded traffic, 5 tasks have no evidence that a passing grid config exists. Known defect: the `oneshot` prompt says "There are no tools" while a submit tool exists, and Inspect's `react` gave gpt-oss-20b a second turn in 55 of 72 samples (A9). | Check feasibility on the held-out traces: does any grid config pass ≥ 4/5? Report it (doing this does not select tasks on held-out results). Fix the prompt contradiction in a new `frozen-v2` `prompts.py` instead of keeping the v1 defect. |
| 5 | T.9: provide an automatic oracle solver (ABC) | **Yes** | An exact branch-and-bound with a proven lower bound and a tie-break test (A6). | Foreground it. Rename it "reference optimum", as the plan's Task 9 already says. |
| 6 | T.10: inspect outliers in pilot runs (ABC) | **Partly** | The v1 pilot found the path bug (A8). v2 plans only a 2-task Haiku dry run (plan, Task 7 step 3). | Pilot 1 epoch × 6 models × about 12 v2 tasks, and read the transcripts for degenerate behaviour before the freeze. |
| 7 | O.b.3 / O.h.2: prevent success by guessing (ABC) | **Partly** | An off-grid answer scores 0; random passes 3% (v1). **But** knob concentration (96/96 `max_containers` 4, 90/96 `wait_ms` 0, 80/96 buffer 0, 78/96 scaledown 10) means 4 of the 7 knobs can be guessed. The leave-one-out constant guess is a *global* mode. | Add a **slot-conditional nearest-neighbour baseline**: copy the oracle of the sibling replicate in the same scenario × profile × tightness cell whose traffic parameters are closest. This is the strongest memorisation attack on a procedurally generated set, the `generator_regularity` exposure in HackDetect. The diversity gate's threshold should be relative (constant or kNN below the weakest frontier model's score), not an absolute 0.5. |
| 8 | O.g.3: the state space is complex enough that trivial changes don't pass (ABC) | **Partly / at risk** | The effective decision space is the GPU (2 of 3 used), batch, `min_containers`, and buffer in a few tasks. The `max_containers` cap binds in only 2–3 of 24 v1 tasks. | Redesign before the main track: diversify prices and profiles so the T4 is sometimes optimal, and make the cap bind (for example, price per container start, or bursts above one container's capacity). Report the pinned-knob shares from `oracle_structure` on v2 as a primary table. |
| 9 | O.h.1: make the parser's format assumptions explicit (ABC) | **Yes / partly** | The grid is published, and off-grid answers are never rounded. Invalid answers include a misspelled `scaleddown_window_s` and off-grid batch 8 (A9). | Report a validity-conditional score next to the main score, so that instruction-following failures are not read as planning failures (Bean rec. 2). |
| 10 | O.f.2: deterministic, repeatable results (ABC) | **Yes** for the grader; **partly** for the agents | The grader is deterministic. Models ran at provider default temperature and reasoning effort (A9: "`models.txt` sets no temperature or reasoning effort"). | Pin the model snapshot IDs and the decoding settings in `models_v2.txt`, and report pass^k and the variance across epochs, as 2612.05127 Stage 4 asks. |
| 11 | R.1 / R.2: open-source the data and the harness (ABC); evaluation code and a replication script (BetterBench) | **Yes** | The repo is public, `run_all.sh` and `report.py` reproduce the results (AGENTS.md §8). | Add an anonymised mirror for double-blind review. |
| 12 | R.3: measures against contamination (ABC); a GUID or encrypted instances, and a training_on_test_set task (BetterBench); prepare for contamination (Bean rec. 5) | **No** | `tasks.jsonl` ships the oracle config and the held-out seeds in clear text, and any trace can be rebuilt from the public code. There is no canary string. | Add a canary GUID. Keep a **private held-out split**, for example a v2b of 48 tasks generated with an unpublished seed and graded on request. Use the generator for "rotating holdouts" (2612.05127). Separate the oracle and seed fields from the prompt-facing file. |
| 13 | R.4: plans for consistent updates (ABC); maintenance criteria (BetterBench) | **No** | No maintenance plan, feedback channel, contact person or CI badge; no `.github/workflows`. | Add CI that runs `pytest` plus `generate --check`, a CONTRIBUTING/contact section, versioned releases and a retirement or rotation policy. |
| 14 | R.5: articulate construct validity (ABC); define the phenomenon and justify construct validity (Bean recs. 1 and 8) | **Partly** | A4 defines the construct as "planning against a stated service model" and narrows the realism claim (A4 answer 4; A9). No evidence links the score to real-world provisioning outcomes. | See Q3: a human/expert baseline, an expanded free-form probe, a correlation with real-Modal outcomes on a config subset, and a robust-score variant. |
| 15 | R.6: say whether models or scaffolds are evaluated (ABC) | **Partly** | One scaffold (Inspect `react`) and one prompt per mode. Open-weight models are limited by our serving config (32,768 context, 8,192 max tokens), and context failures score as invalid (A8, A9). | State "model + Inspect react scaffold" explicitly. Add one scaffold variant, or at least serve the open-weight models at their native context. |
| 16 | R.7–R.9: mitigate unavoidable limitations and show their impact quantitatively (ABC) | **Yes / partly** | The A9 disclosures are exceptional: the +45/90 ms sensitivity, the calibration verdicts, knob concentration and the H6 bias. | Keep this. Move the sensitivity result from post hoc to pre-registered (V2 is still "exploratory"). |
| 17 | R.10: statistical significance (ABC); use statistical methods (Bean rec. 6); power-size task counts (2612.05127); error-bar conventions (NeurIPS checklist Q7) | **Partly** | Paired bootstrap over tasks with Holm (A7, plan Task 7). **No power analysis**: 96 = 4 × 24 was chosen for convenience. The bootstrap treats the 96 tasks as independent although they come from 24 design cells (4 replicates each). | Add a power analysis from the v1 variances for each confirmatory V. Use a **two-level cluster bootstrap** (resample slots, then tasks within a slot) and report BCa or percentile intervals, following Bowyer et al. at n < a few hundred. See Q2 for the test-specific holes in V1–V5. |
| 18 | R.11: guidelines for interpreting results (ABC); interpretation of the score and floors and ceilings (BetterBench) | **Partly** | The ladder naive < random < heuristic < oracle (A9). The ceiling is distorted: the score is capped at 1, the cost landscape is flat near the optimum, and the true ceiling is 91/96 because of the failing oracles. | Publish the ceiling (91/96), the floor (constant, kNN, random) and a reading guide that keeps pass rate and efficiency separate. |
| 19 | R.12: non-AI baselines (ABC); human performance level (BetterBench); human baselines (2612.05127) | **Partly** | Non-AI: random, local search, TPE, dev-exhaustive, an M/M/c planner and a constant guess (plan Tasks 1–2). **No human or expert SRE baseline.** The M/M/c planner is weak by construction (0.042 on v1). | Recruit 3–5 infra/SRE engineers to do 12 tasks with and without a calculator. Add a *strong* analytic baseline (row 20). |
| 20 | R.13: trivial-agent baselines (ABC); random performance level (BetterBench) | **Yes** | naive, over-provision, random, constant. | Add the slot-kNN baseline (row 7). Report naive and over-provision as filtered by construction (A9 already does). |
| 21 | Input sensitivity (BetterBench design 12; Bean rec. 3: "variations that test known LLM sensitivities") | **No** | One prompt wording. In the free-form probe, a second sample with independently written prompt code moved Opus from 4/6 to 6/6 and Haiku from 4/5 to 2/4 (A9). | Run 2–3 paraphrased prompts (unit changes, knob order, terse vs verbose semantics) on a subset, and report the variance in model rankings. |
| 22 | BenchJack V2 "answers shipped with the test" and V8 "excessive permissions"; HackDetect `held_out_readable` | **Yes** for the current modes; **No** for any code-enabled mode | No tools beyond `load_test` and submit. But the oracle solver, the oracle configs and the seed derivation are all public. | For `loadtest+python`: no network, no `capacitybench` package in the sandbox, and a scan of transcripts for imports or seed reconstruction. Run a BenchJack-style self-audit and report it. |
| 23 | Validated automatic evaluation (BetterBench design 13) | **Partly** | The grader is validated against queueing theory (M/D/1, Erlang C). The grader's *fidelity to Modal* rests on one trace: p95 was 10–36% optimistic (A6). | See Q3 row on external validation (30–50 real configs, AlpaServe-style verdict agreement). |
| 24 | Domain experts involved and domain literature integrated (BetterBench design 5–6) | **Partly** | Domain literature: yes (A2, A3). Experts: A8 planned "a 15-minute review of the semantics paragraph by a Modal engineer at the event". No record says it happened. | Get a written review of the semantics and targets from 2–3 serving engineers, and report their disagreements. |
| 25 | Cost reporting: Pareto cost and latency (2612.05127 Stage 4); jointly optimize cost (Kapoor et al.) | **No** | A cost benchmark that does not report the agents' own inference cost. Opus used about 115k reasoning tokens in `loadtest` (A9). | Report $ per sample and score against eval cost per model. Compare the planning cost with the cloud dollars saved against the heuristic. |
| 26 | Licence (BetterBench documentation; NeurIPS checklist Q12–Q13) | **No** | No LICENSE file in the repo. The licence of the measured `bge-small` model and of the Modal price data is not stated. | Add MIT or Apache-2.0 for code and CC-BY-4.0 for data. Cite the `BAAI/bge-small-en-v1.5` licence and the date of the Modal pricing source. |
| 27 | Croissant with RAI fields; hosting on an approved platform (E&D CFP; BetterBench documentation 10) | **No** | Not present. | Host `data/v2/` on Hugging Face with a Croissant file including the RAI fields, and validate it with the Croissant checker before submitting. |
| 28 | Datasheet / standardized documentation (BetterBench documentation 15) | **Partly** | The thesis is detailed but not in a standard format. | Write a datasheet / evaluation card (claims, assumptions, limits, intended use). E&D asks for exactly this framing. |
| 29 | Pre-registration (not a checklist item; 2612.05127 mentions pre-registered policies only in §4.4 and §7.1) | **Yes / partly** | The `frozen-v1` tag and H1–H6; v2 plans V1–V8 (plan Task 7). | Timestamp it outside git (OSF or AsPredicted), because a tag can be moved. Include the deviations table. |
| 30 | Compute resources (NeurIPS checklist Q8) | **Partly** | v1 has Modal spend and timings (A8). v2 generation and baseline compute are not yet recorded. | Record CPU-hours for generation, baselines and exhaustive verification, and API/GPU spend for the runs. |

### Inferences
- The project already satisfies the ABC items reviewers find hardest to retrofit (T.5, T.6, T.9, R.1, R.2, R.7, R.13). The remaining "No" items fall into three groups:
  - **release hygiene** (licence, Croissant, CI, canary, maintenance): cheap, but desk-rejection-relevant at E&D;
  - **validity evidence** (human baseline, external validation, input sensitivity): expensive;
  - **statistics** (power analysis, clustering, test specification): cheap to fix now, and fatal if left until after the run.
- No checklist sets a minimum task count. Both 2612.05127 and Bean rec. 6 ask for power-based sizing, so "96" needs a power justification rather than a round number.

### Gaps
- BetterBench's full maintenance list (J.4) and the last documentation items were cut off in the fetched HTML. Only the 3 maintenance items of its minimum checklist were confirmed.
- ABC's checklist wording comes from figures. The item texts above are the paper's descriptions, not verbatim figure text.
- The E&D 2026 reviewer form (the per-contribution-type rubric) was not retrievable. Only the general guidelines were.
- The 2027 E&D CFP has not been published (checked 2026-12-22). Requirements may change; the 2026 track added mandatory RAI fields, which shows they do change year to year.

---

## Q2. Task and outcome validity: can an agent pass without doing the task? Is the oracle verifiably correct? Is held-out generalisation measured correctly?

### Takeaway
Exploiting the grader is not realistic in the current no-code modes. The real outcome-validity holes are statistical and structural:
1. Pass/fail rests on 5 held-out traces, and the reference optimum fails the pass rule on 5 of 96 tasks.
2. The answer space is degenerate: 4 of 7 knobs are near-constant.
3. Several pre-registered tests are mis-specified:
   - "best model vs best baseline" is selected after the results;
   - a null "prediction" is stated as "CI includes 0";
   - V1's pooled correlation is confounded and close to tautological.

### Cited Findings
- **Generator regularity is a recognised shortcut class.** In one audited case, exploiting a generator that "emitted variables in topological order" raised a score from 0.018 to 0.639. The recommended control is "Generation mechanism requires hidden or varied parameters." — [HackDetect 2607.22368](https://arxiv.org/html/2607.22368)
- Most audited benchmarks were hackable to near-perfect scores, and BenchJack found 219 flaws across 10 benchmarks. Its "evaluation logic gaps" class (V6) covers scorers that "can be triggered through easier properties without performing the task". — [BenchJack](https://arxiv.org/abs/2605.12673)
- ABC T.7 and T.8 ask for verified ground truth and solvable tasks. O.g.3 asks that trivial changes are unlikely to pass. — [ABC](https://arxiv.org/html/2507.02825)
- 2612.05127 asks benchmark builders to "test graders with alternative and adversarial control submissions" and to run "4-point control calibration". — [2612.05127](https://arxiv.org/html/2612.05127)
- Paired comparisons and clustered errors (Miller), and no CLT intervals below a few hundred points (Bowyer et al.). — [Miller](https://arxiv.org/abs/2411.00640); [Bowyer et al.](https://arxiv.org/abs/2503.01747)
- ServerBench's held-out example (from the earlier report): one Opus run, tuned on a development draw near the 4th percentile of difficulty, fell from 76.0% to 16.8% on the final draw. Single-draw held-out verdicts can be dominated by draw luck. — [ServerBench §4.4](https://arxiv.org/html/2611.06841), as cited in `docs/research/2026-12-22-paper-viability/report.md`

**Local evidence** (paths as above):
- **The oracle fails the pass rule on held-out in 5 of 96 v2 tasks** (`data/v2/tasks.jsonl`). In v1, all 24 passed ≥ 4/5, and 4 passed exactly 4 (A9).
- Pass = ≥ 4 of 5 held-out traces (A5). The oracle is the cheapest config passing ≥ 4/5 *oracle* seeds (A5). Choosing the cheapest config that clears a noisy 5-trace screen selects for configs whose true pass probability is overestimated (the optimizer's curse). The 5 failing oracles are what that predicts.
- **Plan V3 and V4** compare "the best `loadtest` model" with "the best budget-matched search baseline (the max over `random`, `local` and `tpe`)", and "the best `oneshot` model" with `queueing`. "Best" is defined on the same data the test runs on (plan Task 7).
- **Plan V2** is labelled "Exploratory", yet "the prediction is that the CI includes 0, a confirmatory replication". A CI that includes 0 is not evidence of no effect (plan Task 7).
- **Plan V1** is a Spearman over "all valid passing LLM answers", pooled across models and tasks. `slack_ms` takes only 6 values (0, 15, 30, 45, 60, 90), and efficiency has a point mass at 1.0 (42 of Opus's 68 passing v1 answers; A9). Both variables are heavily tied.
- The M/M/c planner assumes full batches and puts cold start only into bursts (plan Task 2, `predict`). It scores 0.042 on v1 (caller's brief).
- Budget parity: the agent pays for repeated configs and the baselines never do (`inspect_task.py`, `search.py`; see the top of this file).
- The baselines' `choose` takes the cheapest config that passes on the single dev trace, with no robustness margin (plan Task 1). Agents know they are graded on 4/5 held-out traces.

### Inferences
**Can an agent pass without doing the task?**
- **Not by exploiting the grader.** There is no LLM judge, no execution of agent code, off-grid answers score 0, and parsing is strict. BenchJack V1–V8 do not apply to the no-code modes.
- **Partly by memorising the distribution.** Four knobs have a near-universal oracle value. Within each of the 24 cells, 3 sibling replicates exist, so "the oracle of the nearest sibling" is a strong lookup.
  - No agent sees other tasks, so this is not an exploit at evaluation time.
  - It is, however, the right trivial baseline for O.g.3, and it is exactly the HackDetect `generator_regularity` concern once `tasks.jsonl` (with oracles) is public and can enter training data.
  - The current constant guess takes a global mode, not a per-cell or nearest-neighbour value, so it understates how guessable the tasks are.

**Is the oracle verifiably correct?**
- Yes as an optimiser over the grid on the oracle seeds (pruned = exhaustive, bound proven).
- It is not verified as a *valid reference on the graded traffic* in 5 of 96 tasks. This is not a bug: the oracle is never selected on held-out traces, by design (A5). It still breaks the score's interpretation on those tasks. An agent that reproduces the reference exactly scores 0 there, and a 1.0 means "beat or tied a config that itself failed".

**Is held-out generalisation measured correctly?**
- The protocol is right: seeds are disjoint, held-out traces never select tasks, and validation seeds are used for acceptance.
- The measurement is coarse. Five traces with a ≥ 4 threshold give a near-boundary config with true per-trace pass probability 0.8 only about a 74% chance of passing. Strong models and the oracle both sit at that boundary by construction (H1: median efficiency 1.000).
- So part of the pass-rate signal for top models is trace-draw luck. The fix costs only CPU: grade every answer also on, say, 100 fresh traces from the same generator, under a pre-registered "population pass probability ≥ 0.8" rule. Report how often the 5-trace verdict agrees with it, and whether rankings change.

**Pre-registration statistics (fix before the freeze):**
- **V3 and V4: name the comparison in advance or correct for the selection.** Fix Opus 5.5 as the model, and fix the baseline (for example `tpe`). Alternatively, bootstrap the max statistic by re-selecting the best model and baseline inside each resample.
- **V2: replace "CI includes 0" with an equivalence test** (TOST with a pre-specified margin, e.g. ±0.10), or drop the word "confirmatory".
- **V1 is nearly definitional.** In this simulator, cheaper configs (fewer warm containers, bigger batches, longer waits) have less latency headroom almost by construction: the cost–latency frontier *is* the SLO trade-off. A negative pooled Spearman would therefore be expected even for a random set of passing configs.
  - Make it a test about agents: compare the agents' slack with the slack of *equally cheap* passing configs (a matched null from `near_optimal`).
  - Or test the ranking claim directly: pre-register a **robust score** (the mean score over Δ ∈ {0, 15, 30, 45} ms with targets shifted) and test whether the model ranking under the robust score differs from the nominal ranking.
  - The earlier report's item 9 (a robust-oracle variant) is not in the v2 plan, so the paper's proposed headline is supported only by a correlation.
  - Use within-task (stratified or task-fixed-effect) correlations, not pooled ones, to avoid Simpson's paradox across tasks and models.
- **Holm across V1, V3, V4 and V5 is fine**, but V5 (an H5 replication on new draws from the same generator, models and prompt) is close to certain to replicate, and carries little information.

**Baseline strength:**
- A planner that ignores the stated batching rule is a strawman, so V4 ("best oneshot model vs queueing") would overstate the models' advantage.
- Add a **stronger analytic baseline**: bulk-service queueing that uses the documented `wait_ms` rule, with the shortlist re-ranked by 8 dev-trace probes. Tune its one or two constants (safety factor, utilisation cap) on the **v1 tasks as a training split** and test it on v2. That split is a free, clean train/test design the paper can advertise.
- Add a margin-aware variant of each search baseline ("cheapest dev-passing config with p95 ≤ (1 − m) × target"). Without one, the baselines overfit the dev trace by design.

**Re-included easy tasks:** 24 of the 96 v2 tasks are tightness-1.5 slots, the ones v1 swapped out because Opus scored 0.981 efficiency on the pilot. This compresses differences between top models, and it makes V5 on v2 not comparable with H5 on v1 (a different difficulty mix). Report results by tightness, and pre-register a "hard split" (0.6–0.8).

### Gaps
- The constant and queueing baselines' v2 scores, and `results/v2/search_baselines.csv`, are not produced yet, so the diversity gate's outcome is unknown.
- I did not compute the slot-kNN baseline's score. Its strength is an inference from knob concentration, not a measurement.

---

## Q3. Construct validity: does the score measure "capacity-planning skill"? What validity evidence do reviewers expect?

### Takeaway
As written, the score measures **"choosing a cheap config that passes against a stated synthetic service model, without code, from a long spec"**. Three gaps stand between that and "capacity-planning skill":
- no human/expert anchor;
- no evidence that it correlates with real deployment outcomes;
- the score's design rewards zero-margin answers, and the pre-registered top-model ranking does not survive a 45 ms service-model shift (v1, post hoc).

Bean et al. and BetterBench both ask for real-world relevance, human baselines and representative sampling. CapacityBench has the definition and the error analysis, but not the external evidence.

### Cited Findings
- **Bean rec. 8** asks authors to "explain real-world relevance, connect tasks and metrics to the definition, compare with similar benchmarks". Rec. 2 asks them to control for unrelated abilities such as instruction-following. Rec. 3 warns that synthetic data risks non-representative sampling. Only 32.4% of the 445 benchmarks had human baselines, and fewer than 10% used complete real-world tasks. — [Bean et al.](https://arxiv.org/html/2511.04703)
- BetterBench design criteria include "Description of how knowing about the tested concept is helpful in the real world", "Involvement of domain experts" and "Includes human performance level". — [BetterBench](https://arxiv.org/html/2411.12990)
- 2612.05127 Stage 1 asks for tasks grounded "in real industrial value" with domain experts, and a "frontier band" difficulty filter. — [2612.05127](https://arxiv.org/html/2612.05127)
- E&D wants the "evaluative role… what claims it supports, under what assumptions". — [E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- From the earlier report, accepted serving simulators report single-digit error: Vidur under 9%, BLIS a 6.7% median, and AlpaServe within 2% on SLO attainment. — as cited in `docs/research/2026-12-22-paper-viability/report.md` ([Vidur](https://arxiv.org/html/2405.05465v1); [AlpaServe](https://arxiv.org/pdf/2302.11665))
- From the earlier report, Baek (Aug 2026): LLMs with a Python sandbox designed queueing-control algorithms that match or beat published methods. — [Baek](https://arxiv.org/abs/2608.27296), as cited in the earlier report

**Local evidence:**
- A4 claims "Capacity-planning judgment" plus experimental design in `loadtest`. It does not measure real noise, and its own evaluation box says "a judge can still say we measure a handicap we imposed ourselves".
- Both latency tables are synthetic: real `bge-small` was 3–5× faster than the table (A5, A9). The calibration covers one trace, with p95 10–36% optimistic (A6).
- Post hoc: at +45 ms, 20 of 24 tasks are infeasible as written. With the targets shifted, Opus − Haiku goes from +0.485 to +0.150 [−0.069, +0.394] in `oneshot` (A9).
- The free-form probe (the ecological bridge to how models write Modal apps) has 6 tasks and one sample (A9). The v2 plan does not expand it.
- `loadtest+python` was never run and is not in the v2 plan (A4, A8 "Not a handicap we imposed: Pending").
- The invalid rate conflates instruction-following with planning: gpt-oss-20b had 31% invalid in `oneshot`, gpt-oss-120b 24 of 72 (A9).

### Inferences
**What reviewers will expect as validity evidence, in order of value for cost:**
1. **A human/expert baseline.** 3–5 practising SRE or ML-infra engineers on about 12 tasks, with and without a calculator, timed. It anchors the scale ("Opus matches or beats engineers given the same spec"), and it answers "a maths quiz, not skill". Cost: a few hundred dollars of honoraria.
2. **Convergent validity against real outcomes.** On 30–50 real Modal configs spanning the pass/fail boundary, report AlpaServe-style verdict agreement and rank correlation of cost. This is the main-track item from the earlier report. For the workshop paper, at least state it as future work, and do not claim "capacity-planning skill" without the qualifier "against a stated service model".
3. **A code-enabled condition** (`loadtest+python`, sandboxed per row 22). Without it, the construct must be named "unaided planning from a spec with a fixed experiment budget" everywhere, title included.
4. **An expanded free-form probe** (96 tasks × 6 models × 3 samples, scored by the two independent extractors). It is the only evidence that agents mis-set these knobs in the wild (A2). It is cheap: API only, CPU grading.
5. **Discriminant validity.** Show that the score is not just "long-context arithmetic": correlate per-model scores with a generic reasoning benchmark, and run an ablation that strips the semantics paragraph.
6. **Metric construct validity.** `min(1, oracle/agent)` with a pass gate rewards answers with zero slack under the stated model, while real engineers keep headroom. Report a robustness-weighted score next to it, and say which construct each score measures. This is also the strongest candidate for a genuinely new contribution (earlier report).

**Difficulty calibration and headroom:**
- v1 Opus `oneshot` scored 0.909. v2 re-adds 24 easy tasks, so the top model will likely sit at or above 0.9 again.
- 2612.05127's frontier-band filter would reject this distribution. Pre-register a "hard" split, or generate tighter and more knob-diverse tasks, so the top model has headroom (for example, top-model pass rate ≤ 0.7 on the hard split).

**Model coverage as a construct issue:**
- 3 of 6 models are Anthropic, and the open-weight models are 20–120B served under our own limits. There is no OpenAI or Google frontier API model.
- A reviewer can attribute the "frontier vs open-weight" gap to serving config and scaffold rather than skill. Add at least 2 non-Anthropic frontier models.

### Gaps
- I found no published validity study tying any simulator-graded agent benchmark's scores to real-world deployment outcomes. Whether reviewers require one at workshop level is a judgement call.
- I did not find the human-baseline cost norms for infra benchmarks.

---

## Q4. Documentation and release expectations

### Takeaway
At NeurIPS E&D, missing or inaccessible code or data, or missing Croissant metadata, is a desk-rejection risk. v2 has none of the release metadata yet: no licence, no Croissant/RAI, no datasheet, no CI, no canary. All of it is cheap and should be done before any submission.

### Cited Findings
- E&D 2026:
  - data on Dataverse, Kaggle, Hugging Face, OpenML or a bespoke site, accessible "without a personal request";
  - Croissant core and RAI fields, with the Croissant file included in OpenReview;
  - code required at submission for a benchmark, environment or generator;
  - non-compliance "justifies the desk rejection";
  - everything public by camera-ready. — [E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- Mandatory RAI metadata in Croissant was new in 2026. It documents "provenance, intended uses, limitations, and potential biases". The track received 3,757 submissions and accepted 970 (25.8%). — [NeurIPS E&D reflections](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)
- NeurIPS checklist Q12 (licences of existing assets, with version, URL and licence name) and Q13 (documentation of new assets) are part of a mandatory checklist. — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)
- BetterBench documentation and maintenance criteria: requirements file, quick-start, a persistent identifier, Croissant, a licence, a feedback channel, a contact person, build status. — [BetterBench](https://arxiv.org/html/2411.12990)
- 2612.05127 Stage 5: "rotating holdouts" and lifecycle reporting. — [2612.05127](https://arxiv.org/html/2612.05127)

### Inferences
**Checklist for the v2 release:**
1. `LICENSE`: Apache-2.0 or MIT for code, CC-BY-4.0 for data.
2. Hugging Face dataset holding `data/v2/tasks.jsonl` (prompt-facing fields only), profiles, generation logs and the generator version, with a Croissant file including the RAI fields.
3. A canary GUID in every task file and in the README.
4. A private held-out split, plus a documented procedure for regenerating fresh tasks (rotating holdouts).
5. A datasheet / evaluation card: claims, assumptions, limitations, intended and non-intended uses.
6. GitHub Actions CI running `pytest` and `generate --check`, with a status badge.
7. A maintenance statement: contact, issue tracker, version policy, retirement rule.
8. An anonymised mirror for double-blind review.
9. Licences and versions of reused assets: `BAAI/bge-small-en-v1.5`, Modal list prices with their access date, Inspect AI, optuna.
10. Pre-registration timestamped outside git (OSF), linked from the paper.

The raw eval logs already ship with the repo (A9), which is a strength. Scan them for PII and keys again before uploading them to Hugging Face.

### Gaps
- The E&D licensing rules were not on the CFP page. The licence requirement here comes from the NeurIPS paper checklist and BetterBench.
- 2027 requirements are not published yet.

---

## Q5. What were recently accepted or rejected benchmark papers criticised for, especially simulator-based or synthetic-task ones?

### Takeaway
I could not retrieve OpenReview review text: the OpenReview API and site returned a challenge page (HTTP 403) for automated access on 2026-12-22. The criticisms below therefore come from the checklists' own audits of published benchmarks and from 2026 audit papers, not from individual reviews. The recurring criticisms that apply to CapacityBench:
- shortcuts and reward hacking;
- unverified simulators ("easy mode");
- convenience or synthetic sampling;
- no uncertainty estimates;
- no human baseline;
- saturation.

### Cited Findings
- ABC: issues in task setup or reward design can cause "under- or overestimation of agents' performance by up to 100% in relative terms". Examples are too few tests in SWE-bench Verified and empty responses counted as success in TAU-bench. — [ABC](https://arxiv.org/abs/2507.02825), as cited in the earlier notes (`docs/research/2026-12-22-paper-viability/notes/experimental_design_and_rigor.md`)
- BenchJack synthesised exploits that reach "near-perfect scores on most of the benchmarks without solving a single task" across 10 popular agent benchmarks. — [BenchJack](https://arxiv.org/abs/2605.12673)
- HackDetect found exposures or reward hacking in 67.0% of Frontier Science traces and 66.7% of AutoLab tasks, with score inflation of 0.45–1.00. — [2607.22368](https://arxiv.org/abs/2607.22368)
- The τ-bench audit (arXiv 2610.16067) showed that a grading bug inflated success from 65.5% to 94.3% and reordered the top of the ranking. Its framing: "the language of the apparatus is a configuration parameter of the measurement". — as cited in `docs/research/2026-12-22-paper-viability/report.md` ([2610.16067](https://arxiv.org/html/2610.16067))
- A web summary of 2026 simulator work says LLM-driven simulators can create an "easy mode", and that simulated traces can inflate performance while not reflecting real interactions. That summary came from search results; I did not read the underlying survey, so treat it as weak evidence. — search results pointing to [Sim-to-Real Gap of Foundation Model Agents, 2606.07017](https://arxiv.org/pdf/2606.07017) and [AgentRobustBench, 2605.11928](https://arxiv.org/pdf/2605.11928)
- Concurrent ICLR 2027 submissions in the infra space found on OpenReview (reviews not readable):
  - **CloudGym** (102 cases, 19 AWS services, live AWS, semantic oracles; top model Opus 5.5 at 34.3%) grades coordination correctness, not cost. — [CloudGym arXiv 2612.19067](https://arxiv.org/abs/2612.19067); OpenReview forum `UQiulanGmL`
  - **OR-License** ("Evaluating LLM Agents as Real-World Operations Research Practitioners"). Title only. — OpenReview forum `dQkcRU0Fpo`
- BetterBench: most benchmarks "do not report statistical significance of their results nor allow for their results to be easily replicated". — [BetterBench](https://arxiv.org/abs/2411.12990)
- Bean et al.: 27.0% used convenience sampling, and 47.5% generated synthetic examples, which risks non-representative sampling. — [Bean et al.](https://arxiv.org/html/2511.04703)

### Inferences
**The likely reviewer objections specific to a simulator-graded, procedurally generated benchmark:**
1. "The ranking reflects agreement with your simulator." CapacityBench has its own evidence for this objection (the A9 +45 ms result).
2. "The task distribution is degenerate or memorisable." 96/96 `max_containers` 4, and 2/96 T4.
3. "The reference is not a valid reference." 5/96 failing oracles.
4. "Weak baselines inflate the model advantage." The M/M/c planner scores 0.042.
5. "96 tasks are 24 tasks four times." Pseudo-replication.
6. "No human anchor."
7. "A handicap you imposed." No code condition.
8. "Saturated at the top." Opus about 0.9, with easy tasks re-added.

CapacityBench's disclosure culture is rewarded by the E&D guideline ("rewarded rather than punished for being up front about the limitations"). Disclosure does not cure objections 2–5, which are design choices that can still be changed before the v2 freeze.

### Gaps
- No OpenReview review text was obtained (403 challenge). A browser-authenticated pass over ICLR 2027 reviews of CloudGym, OR-License and similar benchmark submissions would replace the inferences above with cited criticisms.

---

## Q6. Ranked holes most likely to get the paper rejected, and the fix for each

### Takeaway
Ranked by (probability a reviewer raises it) × (severity) × (whether it can still be fixed before the v2 freeze). Items 2–6 are cheap CPU or document work and should block the `frozen-v2` tag. Item 1 is the main-track blocker, and needs scoping language for the workshop.

### Cited Findings
Evidence for each hole appears in Q1–Q5 with its sources. This section only ranks them.

### Inferences
1. **External validity: the score is defined by a synthetic simulator the paper itself says is not Modal.** Synthetic latency tables; one calibration trace with p95 10–36% optimistic; the pre-registered top ranking undetectable at +45 ms (A6, A9).
   - *Workshop fix:* name the construct "planning against a stated service model" in the title and abstract, and pre-register the robustness analysis (V2 as TOST, plus a robust score).
   - *Main-track fix:* measured profiles and 30–50 real-config verdict agreement.
   - Checklists: ABC R.5 and R.8–R.9; Bean rec. 8; BetterBench design 3 and 13.
2. **A degenerate, memorisable answer space, and pseudo-replicated tasks.** `max_containers` 4 in 96/96; `wait_ms` 0 in 90/96; buffer 0 in 80/96; T4 in 2/96; 31 distinct configs; 96 = 24 cells × 4.
   - *Fix:* add the slot-kNN baseline; make the diversity gate relative to the weakest frontier model; cluster the bootstrap by slot; and, ideally, diversify prices and profiles before the freeze so the T4 and the `max_containers` cap matter.
   - Checklists: ABC O.g.3 and O.b.3; HackDetect `generator_regularity`; Bean rec. 3.
3. **The reference optimum fails its own pass rule on 5 of 96 tasks, and 5-trace verdicts are coarse near the boundary.**
   - *Fix:* exhaustive verification on all 96; held-out feasibility reporting; a pre-registered treatment of the 5 tasks; population-pass-rate grading on about 100 extra traces as a robustness check.
   - Checklists: ABC T.7 and T.8.
4. **Mis-specified confirmatory tests and no power analysis.** V3 and V4 select "best" after the results; V2 "predicts" a null with "CI includes 0"; V1 is pooled, confounded and nearly tautological; there is no power calculation.
   - *Fix:* name the model and baseline in advance, or bootstrap the max; TOST for V2; within-task V1 against a matched null from `near_optimal`; a power analysis from the v1 variances.
   - Checklists: ABC R.10; Bean rec. 6; 2612.05127 Stage 4.
5. **Weak and incomplete baselines.**
   - The M/M/c planner (0.042 on v1) ignores the batching rule.
   - The search baselines have no robustness margin.
   - There is no human/expert baseline and no code-enabled condition.
   - *Fix:* a strong analytic-plus-probes baseline tuned on v1 and tested on v2; margin-aware search; 3–5 engineers on 12 tasks; a sandboxed `loadtest+python` condition, or the construct renamed to "unaided".
   - Checklists: ABC R.12; BetterBench design 10; 2612.05127 Stage 5.
6. **A known prompt defect carried into v2,** and invalid answers conflated with planning. The `oneshot` prompt says "There are no tools" while `react` exposes submit (A9; `prompts.py` line 102, a frozen file).
   - *Fix:* correct `prompts.py` under `frozen-v2` with a disclosed deviation from v1, and report a validity-conditional score.
   - Checklists: ABC T.8; Bean rec. 2.
7. **Ceiling and saturation.** v2 re-adds the 24 tightness-1.5 slots that v1 removed as too easy, Opus scored 0.909 on v1, and the score is capped at 1 on a flat landscape.
   - *Fix:* pre-register a hard split, report by tightness, and publish the oracle-feasible ceiling (91/96).
   - Checklists: BetterBench design 9; 2612.05127 frontier band.
8. **Release non-compliance** (desk-rejection risk at E&D): no licence, Croissant/RAI, datasheet, CI, maintenance plan or canary, and the held-out seeds and oracles are public.
   - *Fix:* the Q4 list.
   - Checklists: E&D CFP; BetterBench implementation 6–7 and documentation 9–10; ABC R.3–R.4.
9. **Model and scaffold coverage.** 3 Anthropic models plus 3 small open-weight models served under our limits (32k context, 8k tokens), provider-default decoding, one scaffold.
   - *Fix:* add ≥ 2 non-Anthropic frontier API models; pin snapshots and decoding settings; serve the open-weight models at native context; report pass^k.
   - Checklists: ABC R.6; 2612.05127 Stage 4.
10. **No input-sensitivity analysis.** The probe's second sample with different prompt code moved Opus from 4/6 to 6/6 (A9).
    - *Fix:* 2–3 prompt paraphrases on a subset.
    - Checklists: BetterBench design 12; Bean rec. 3.
11. **No agent-cost reporting in a cost benchmark.**
    - *Fix:* $ per sample, and a score-vs-eval-cost Pareto plot.
    - Checklists: 2612.05127 Stage 4; Kapoor et al. ("AI Agents That Matter", [2407.01502](https://arxiv.org/abs/2407.01502), as cited in the earlier notes).
12. **Minor, disclose only:**
    - The budget asymmetry: the tool charges repeats and the baselines never do. It is conservative for V3, but it contradicts the plan's Review Focus wording.
    - Pre-registration kept only as a git tag (move it to OSF).
    - Determinism across worker counts not re-run on the final generation.
    - The free-form probe not expanded (n = 6, one sample).
    - The A8 "Modal engineer review" with no record that it happened.

### Gaps
- Ranking by rejection likelihood is my judgement from the checklists and the earlier report's venue analysis. It is not based on OpenReview review data, which was blocked.
- Hole 2's severity depends on the slot-kNN and constant baseline scores on v2, which have not been computed.

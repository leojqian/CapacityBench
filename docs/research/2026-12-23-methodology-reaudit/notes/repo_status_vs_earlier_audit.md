# CapacityBench v2: repo status against the earlier audit's 14 holes, plus new holes

Scope: an internal document-and-code review of the `cb-v2` checkout (local) (main @ 9599695, up to date with origin/main; no `frozen-v2` tag yet, `git tag -l` shows only `frozen-v1`) and the `cb-v2-deepseek` worktree (local) (branch v2-deepseek @ 8fde505, PR #4). Paths below are relative to the `cb-v2` checkout (local) unless they start with `cb-v2-deepseek/`. The earlier audit is `docs/research/2026-12-22-methodology-audit/report.md` ("audit"). Everything here was read or run in this session, except the pilot facts the coordinator supplied, which I checked against the pilot logs. There was one external check: the Qwen generation_config on the Hugging Face Hub. No files in either repo were modified.

## Q1. Status of each hole in the earlier audit

### Takeaway
Amendment A closed or mostly closed the cheap pre-freeze items it targeted:
- rank 3: baselines (planner v2, the information-matched `plan_probe`, GP-BO, a warm-started TPE, the δ family, repeat charging);
- rank 5: statistics (slot-cluster t, an interaction-form V2, named V3/V4 arms, a power table, V1 made exploratory);
- rank 7: reference verification and fresh-trace regrade;
- rank 8: a coherent v2 prompt and 3 paraphrases;
- the construct rename.

The project chose the workshop path, so ranks 1, 2, 6, 9, 11 and 12 stay open by design and are scoped in prereg §10. Rank 4 (guessable distribution) is only disclosed: the sibling replicate's oracle config alone scores 0.621, above every competitor baseline. Rank 13 (canary) is weaker than recommended: the canary is a custom string, only in a README, and absent from `tasks.jsonl`.

### Cited Findings

**Status table (F = fixed, P = partly fixed, O = open, S = open but scoped or disclosed as a limitation, N = new problem introduced while fixing it)**

| Rank | Hole (audit) | Status | What the repo now does (evidence) |
|---|---|---|---|
| 1 | No code-enabled condition | S | No `loadtest+python` condition and no hidden-semantics tier. The construct is renamed to "unaided planning against a stated service model with a fixed experiment budget" ([docs/v2/preregistration.md:9](docs/v2/preregistration.md)), and the missing condition is listed as scope ([preregistration.md:271](docs/v2/preregistration.md)). This is the audit's workshop fallback. It remains a near-certain main-track objection. |
| 2 | Ranking depends on a synthetic simulator; fragile to +45 ms | P | V2 is now a pre-registered interaction test, gap(0) − gap(45) with shifted targets, one-sided, predicted > 0 ([preregistration.md:51,56-64](docs/v2/preregistration.md); `interaction_v2` at [analysis/v2_report.py:316-330](analysis/v2_report.py)). A TOST at ±0.10 is secondary ([v2_report.py:297-313](analysis/v2_report.py)). Scoped language is in place ([preregistration.md:9,273](docs/v2/preregistration.md)). Not adopted: the audit's pre-registered **robust score** (a mean over a family of service models, with Kendall τ between the nominal and robust rankings), the latency-definition fix for the `embed-small` targets, and any real-Modal validation. No file computes a robust score: grep for "robust score" finds only `robust_regrade`, which re-samples traffic, not service models. |
| 3 | Baselines lose for nameable reasons | F/P | Fixed: planner v2 (`queueing_v2`, margin 1.1, tuned on v1 only; [preregistration.md:104-108](docs/v2/preregistration.md)); the information-matched hybrid `plan_probe` ([capacitybench/search.py:239-257](capacitybench/search.py)); GP-BO (`gpbo_search`, search.py:191); seeded or warm-started TPE (`tpe_warm`); random-restart local search (`local_rs`); the margin family δ ∈ {0, .05, .10, .20} with δ* = 0 primary ([search.py:50-65,260](capacitybench/search.py)). Repeat charging: TPE repeats now consume a probe ([search.py:172](capacitybench/search.py)), and the other searchers never repeat by construction ([search.py:81,121](capacitybench/search.py)), which matches the agent tool's charging ([capacitybench/inspect_task.py:114-116](capacitybench/inspect_task.py)). Not adopted: SMAC3, score-versus-budget curves over k ∈ {1…5184}, and a "spec-sampled exhaustive" ceiling row (grep finds neither). |
| 4 | Degenerate, guessable, saturating task distribution | S | Unchanged task set (sha256 `4fa4b7c8…`, verified with `shasum` this session). Added: a leave-slot-out `constant` (0.289) and a slot-kNN-style `sibling` reference (0.621) ([preregistration.md:241-253](docs/v2/preregistration.md)). The diversity gate is still the absolute "constant ≥ 0.5" rule, not the relative gate recommended ([preregistration.md:253](docs/v2/preregistration.md)). Prices and profiles were not diversified: `max_containers` = 4 in 96/96 oracles, and T4 is near-optimal on 2/96 ([preregistration.md:261-265,275](docs/v2/preregistration.md)). The tightness-1.5 tier is kept. Tier means and a hard split (0.6 + 0.8) are pre-registered secondary metrics ([preregistration.md:128-129](docs/v2/preregistration.md)), but the 1.5 tier is not explicitly declared an "easy tier". |
| 5 | Mis-specified pre-registered statistics | F (mostly) | Fixed: slot-cluster t over cluster means, df = G − 1 ([preregistration.md:28](docs/v2/preregistration.md); [v2_report.py:260-272](analysis/v2_report.py)), with the cluster read from `generation_log.jsonl` and never from the ID ([capacitybench/slots.py:14-23](capacitybench/slots.py)); V2 rewritten as an interaction test; V3/V4 arms named in advance ([preregistration.md:52-53,72](docs/v2/preregistration.md)); V1 moved to exploratory, within-(model, mode), with fixed strata ([preregistration.md:116-121](docs/v2/preregistration.md)); a power table ([preregistration.md:76-98](docs/v2/preregistration.md)); Holm across V2–V5 applied in code ([v2_report.py:622-646](analysis/v2_report.py)). Still open: the finer 5-ms slack grid (the grid is still 0/15/30/45/60/90; [analysis/slack.py:26](analysis/slack.py)); the matched near-optimal null for V1; `ranking_stability` still draws **tasks**, all-or-nothing across every pair ([v2_report.py:69-93](analysis/v2_report.py)), though it is demoted to "descriptive" ([preregistration.md:124](docs/v2/preregistration.md)); extra epochs for the noisy models (still 3); and no OSF or out-of-git timestamp (grep "OSF" finds nothing). |
| 6 | One closed provider; effort uncontrolled | P | Effort and temperature are now explicit on every line ([models_v2.txt:8-38](models_v2.txt)). Still all-Anthropic for closed models ([preregistration.md:272](docs/v2/preregistration.md)). One larger open-weight model is added on PR #4: DeepSeek-V4.1-Flash-1214 ([cb-v2-deepseek/models_v2.txt](../cb-v2-deepseek/models_v2.txt), last line). No effort sweep. gpt-oss-120b was not re-served with more tokens or effort: it is still 8192 tokens, medium effort, vLLM 0.34.0 ([models_v2.txt:38](models_v2.txt); [modal_serving/vllm_app_big.py:14,62](modal_serving/vllm_app_big.py)), so the v1 120b < 20b anomaly can recur. New problems in these flags are under Q2 (the Qwen flags are wrong for the served checkpoint; the Anthropic temperature is not sent). |
| 7 | Reference fails its own pass rule on 5/96; coarse 5-trace verdicts | F/P | Exhaustive verification: 96/96 oracles reproduced, but under the same evaluator (`oracle._evaluate_config`) and on `oracle_cost_usd`, not `heldout_cost_usd`. This is disclosed ([preregistration.md:254](docs/v2/preregistration.md)). The 5 weak oracles are kept in the primary analysis, with a without-weak-oracle sensitivity that runs the same Holm block on 91 tasks ([preregistration.md:74](docs/v2/preregistration.md); [v2_report.py:1081-1103](analysis/v2_report.py)). Fresh-trace regrade on 50 traces, with 3/5, 4/5 and 5/5 rule variants ([analysis/robust_regrade.py:1-22,44](analysis/robust_regrade.py)). Not done: a held-out feasibility report (does any grid config pass on the graded traffic?) and the oracle-seed sensitivity with 10–20 seeds. |
| 8 | Contradictory oneshot prompt; one prompt, one scaffold | F | New `prompts_v2.py` states the tools truthfully in both modes ([capacitybench/prompts_v2.py:32-57,94-107](capacitybench/prompts_v2.py)). A new `inspect_task_v2.py` replaces the react system prompt ([capacitybench/inspect_task_v2.py:56-60](capacitybench/inspect_task_v2.py)). Three hand-written paraphrases run on a fixed 24-task subset (one per cluster), reported as Kendall τ ([preregistration.md:137-162](docs/v2/preregistration.md)). The harness change versus v1 is disclosed ([preregistration.md:276](docs/v2/preregistration.md)). |
| 9 | Release non-compliance (licence, Croissant, datasheet, CI) | O | No LICENSE file (`ls LICENSE*` matches nothing). No `.github/` directory, so no CI. No Croissant metadata or datasheet found. |
| 10 | No agent token/dollar cost; no consistency metric | P | `tokens.csv` per model × mode ([v2_report.py:469-519](analysis/v2_report.py); [preregistration.md:131](docs/v2/preregistration.md)). pass^3 is implemented as the unbiased estimator ([v2_report.py:429-432](analysis/v2_report.py)). Dollars only appear if `--prices` is supplied, and no dated price sheet is committed or named. Grep finds no cost-of-pass anywhere. |
| 11 | Shallow failure analysis | O | No annotation protocol in the prereg or the code. |
| 12 | No human or expert anchor | O | Not mentioned in the prereg. |
| 13 | Contamination of the public release | P/N | The canary string `CAPACITYBENCH CANARY GUID 5476ab47-…` is only in [data/v2/README.md](data/v2/README.md). `grep -c CANARY data/v2/tasks.jsonl` → 0. It is not the BIG-bench canary GUID that filtering pipelines look for. `tasks.jsonl` still carries `oracle`, `heldout_seeds`, `validation_seeds`, `oracle_seeds` and `baselines` in clear: keys checked with Python this session. The prompt-facing fields were not split out, and there is no private seed split. |
| 14 | Minor items | P | Repeat-charging asymmetry fixed (see rank 3). Cluster variable fixed (see rank 5). The 120b < 20b anomaly is not addressed (see rank 6). The Modal-engineer review is not mentioned. |

**Additional details for the partly fixed items**
- The V2 feasible subset conditions on +45 ms feasibility judged on the **oracle seeds** only ([preregistration.md:58](docs/v2/preregistration.md); [analysis/sensitivity.py:453-455](analysis/sensitivity.py)). The re-solved +45 ms oracles get no validation-seed acceptance check. The weak-oracle sensitivity uses the frozen tasks' `heldout_passes` ([v2_report.py:1081](analysis/v2_report.py)), not the +45 ms oracles' held-out passes. So V2 may include tasks whose +45 ms reference fails its own pass rule, and no rule handles that.
- The prereg states the V3/V4 power under a "conservative proxy" σ_d of 0.44, taken from baseline − baseline differences ([preregistration.md:92](docs/v2/preregistration.md)). The power is near 1 against the effect sizes seen ([preregistration.md:97](docs/v2/preregistration.md)), so V3–V5 read as near-certain rejections. The prereg says this itself for V5 ([preregistration.md:70](docs/v2/preregistration.md)).
- The V3/V4 arms were chosen after the v2 baseline table had been computed and seen ([preregistration.md:16,236-251](docs/v2/preregistration.md)). The chosen arms are the strongest non-reference baselines in each information condition (`plan_probe` 0.524; `queueing_v2` 0.486). That choice makes the LLM-beats-baseline prediction harder, not easier, so the selection is conservative. δ = 0.10 scored higher for `plan_probe` on v2 and was disclosed as "seen and not used" ([preregistration.md:108](docs/v2/preregistration.md)).

### Inferences
- For a non-archival workshop, the audit's blocking set (ranks 3, 4, 5, 7, 8) is largely met. The exception is rank 4, where the remedy was disclosure, not a change to the distribution. A reviewer can still say that copying a sibling replicate's answer (0.621) beats every honest competitor, including `plan_probe` (0.524). Copying the sibling gives a slot-level prior, not a capability.
- The workshop-path choice leaves ranks 1, 2 (no robust score), 6, 9, 11 and 12 exactly where the audit said they become mandatory for NeurIPS E&D.

### Gaps
- I did not re-run the test suite or the baselines. Every status above comes from reading the code and docs, plus `shasum` and a Python key listing.
- I did not check whether `verify_oracles.py` ran on the committed `results/v2/oracle_verification.csv` at the current commit.

## Q2. New methodological holes in the current v2 design

### Takeaway
The most consequential new problems are in the model protocol, not the statistics:
- **(a)** The Qwen flags in `models_v2.txt` are justified as Qwen's "thinking-mode" sampling and as v1's defaults. The served checkpoint is the non-thinking Qwen3-30B-A3B-Instruct-2507-FP8, whose generation_config is temperature 0.7, top_p 0.8, top_k 20. So the v2 flags change Qwen's sampling from v1 while claiming to preserve it.
- **(b)** Serving budgets now differ across the open-weight models: DeepSeek gets a 65,536 context and 16,000 output tokens, the others 32,768 and 8,192. Context-length failures score 0, and v1 already had two.
- **(c)** `run_all.sh` plus "the later log wins" let a re-run silently replace a successful mode's draw.
- **(d)** PR #4's prereg text is stale on the pilot: it still says no LLM, and no open-weight model, has run on v2.
- **(e)** The serving configs are not on the frozen-file list.

### Cited Findings

**A. Adding a 7th model after a pilot (forking paths)**
- The timeline checks out from the logs and commits:
  - The Claude pilot logs were created 2026-12-23 07:52:40–07:54:08 UTC (Opus, Sonnet and Haiku; 2 tasks; both modes; code revision b2936c0).
  - The DeepSeek commit `e9b337d` is 03:21:41 −0500 = 08:21:41 UTC.
  - The open-weight pilot logs (gpt-oss-20b, gpt-oss-120b, qwen3-30b-a3b) were created 08:24:29–08:25:16 UTC, at revision 9599695.
  - All 12 pilot logs have status `success`, 2 samples each, 0 sample errors, variant 0 and `tasks_path=data/v2/tasks.jsonl`. I read them this session with `inspect_ai.log.read_eval_log` on `logs-v2-pilot/`.
  - So "DeepSeek chosen before any open-weight v2 output" agrees with the commit order.
- **The serving fix `8fde505` (DeepSeek `--max-model-len` 65536, "ends the container when vLLM exits") is timestamped 08:26:35 UTC.** That is after the open-weight pilot logs were created. It is a serving change, not a model choice, but the ruling's wording ("no v2 score informed the choice") does not cover it ([cb-v2-deepseek/docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md:33](../cb-v2-deepseek/docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md)).
- **Confirmatory V3–V5 use only Opus and Haiku** ([v2_report.py:660-661,695-726](analysis/v2_report.py)), so adding a model cannot move them. The ruling's claim on this point is correct.
- **The secondary inferences for the existing models change with the model count:**
  - The max-T critical value is the (1−α) quantile of the max |t*| over all models ([v2_report.py:341-367](analysis/v2_report.py)), so adding DeepSeek widens every other model's simultaneous interval against `plan_probe` and `queueing_v2`.
  - The within-mode all-pairs Holm family grows.
  - Rank intervals, split-half τ, `ranking_stability` and V6 all depend on the model set.
- **The Deviations row miscounts the Holm family.** It says the family "grows from 15 to 21 pairs per mode" ([cb-v2-deepseek/docs/v2/preregistration.md, Deviations row 3](../cb-v2-deepseek/docs/v2/preregistration.md)). In the code, `report.paired_diffs` drops the H5 pair from the "pairs" family (`if {x, y} == {ma, mb}: continue`, [analysis/report.py:347](analysis/report.py)), and `clustered_paired` re-applies Holm only to the "pairs" rows ([v2_report.py:816-820](analysis/v2_report.py)). So the family goes from 14 to 20 per mode, and the H5 pair has no multiplicity adjustment in `paired_diffs.csv`. Prereg §6.1 also says "All model pairs within a mode … Holm-adjusted" ([preregistration.md:122](docs/v2/preregistration.md)), which overstates what the code does.
- **DeepSeek is unpiloted.** Prereg §10 requires the pilot to confirm that each flag is honoured ([preregistration.md:277](docs/v2/preregistration.md)). The deepseek line's effort claim ("`--reasoning-effort high` … the recipe maps to effort 50, the same as the chat template's default"; [cb-v2-deepseek/models_v2.txt](../cb-v2-deepseek/models_v2.txt), comment block) has no source in the repo, and no pilot log can confirm it yet.

**B. DeepSeek serving config**
- **Context length is inconsistent inside PR #4.** The code says `--max-model-len 65536` ([cb-v2-deepseek/modal_serving/vllm_app_deepseek.py:80](../cb-v2-deepseek/modal_serving/vllm_app_deepseek.py)); the README says `--max-model-len 32768` ([cb-v2-deepseek/modal_serving/README.md:79](../cb-v2-deepseek/modal_serving/README.md)).
- **Budgets are unequal across the open-weight models:**
  - DeepSeek: context 65,536 and `--max-tokens 16000`;
  - gpt-oss-20b, gpt-oss-120b, Qwen: context 32,768 ([modal_serving/vllm_app.py:76](modal_serving/vllm_app.py); [modal_serving/vllm_app_big.py:62](modal_serving/vllm_app_big.py)) and `--max-tokens 8192` ([models_v2.txt:35-38](models_v2.txt)).
  - A context overflow is an errored sample scored 0 ([analysis/report.py:52-63,66-80](analysis/report.py)). In v1, two Qwen `loadtest` samples failed this way at 32,768 ([docs/thesis.md:488](docs/thesis.md)).
  - So the open-weight comparisons (secondary) confound model ability with the serving budget, and the confound favours DeepSeek.
- **The vLLM version differs:** DeepSeek runs on 0.35.0 ([vllm_app_deepseek.py:20](../cb-v2-deepseek/modal_serving/vllm_app_deepseek.py)), the others on 0.34.0 ([vllm_app.py:14](modal_serving/vllm_app.py); [vllm_app_big.py:14](modal_serving/vllm_app_big.py)).
- **Precisions differ across models:** the Qwen checkpoint is FP8 (`Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`, [vllm_app.py:29](modal_serving/vllm_app.py)); gpt-oss ships MXFP4 weights; the DeepSeek docstring says the "fp8_1214 variant" ([vllm_app_deepseek.py:10](../cb-v2-deepseek/modal_serving/vllm_app_deepseek.py)), but no quantisation flag is passed, so it serves whatever the pinned revision ships. None of this is in the prereg limitations.
- **The serving code is not frozen.** AGENTS.md rule 10's v2 list names `models_v2.txt`, `scripts/run_all.sh` and the analysis files, but nothing under `modal_serving/` ([AGENTS.md:104-109](AGENTS.md)). vLLM version, context length, parsers, revisions and `--gpu-memory-utilization` can all change after the tag without breaking the freeze, even though they decide how often open-weight samples error.
- **Possible operational risk (not verified):** the DeepSeek class sets `timeout=60*MINUTES` with `max_containers=1` ([vllm_app_deepseek.py:61-70](../cb-v2-deepseek/modal_serving/vllm_app_deepseek.py)). I did not check against Modal docs whether `timeout` bounds the web-server container's lifetime or each request. If it is the lifetime, a run longer than an hour would see restarts. Any in-flight requests that fail after Inspect's retries would then score 0.

**C. Open-weight sampling nondeterminism and reproducibility**
- No model line sets `--seed` ([models_v2.txt:33-38](models_v2.txt)), and `run_all.sh` passes none ([scripts/run_all.sh:30-33](scripts/run_all.sh)).
- vLLM batching makes even seeded outputs nondeterministic across batch compositions, and three models run on different vLLM builds or GPU counts.
- The prereg does not say that the LLM samples are not reproducible and that the logs are the record of the run. Only the grading is deterministic.

**D. The Qwen flags rest on a wrong premise (new, high-value finding)**
- `models_v2.txt` justifies `--temperature 0.6 --top-p 0.95` as "Qwen's published sampling for its thinking mode, which is also the model's generation_config default that vLLM applied in v1". It also says the thinking mode "stays the chat template's default (on)" ([models_v2.txt:27-31](models_v2.txt)).
- The served repo is `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` ([modal_serving/vllm_app.py:29](modal_serving/vllm_app.py)). Its model card says it "supports only non-thinking mode and does not generate `<think></think>` blocks". Its `generation_config.json` is `"temperature": 0.7, "top_k": 20, "top_p": 0.8` ([HF generation_config](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8/blob/main/generation_config.json); [HF model card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8)). Both were read through the HF Hub this session.
- **What follows:**
  - v1 Qwen, with no flags, ran at the generation_config values (0.7 / 0.8 / top_k 20), assuming vLLM applied them as the comment itself states.
  - v2 Qwen runs at 0.6 / 0.95.
  - So v2 changes Qwen's sampling from v1, against the file's stated aim of keeping v1's behaviour ([models_v2.txt:8-11](models_v2.txt)) and against prereg §10's "believed to be the provider defaults that v1 ran with" ([preregistration.md:277](docs/v2/preregistration.md)).
  - The pilot confirmed only that the flags reach the server: the pilot logs record temp 0.6. It did not confirm that the values equal v1's.
  - The "no reasoning blocks in v1" observation is explained by the model being non-thinking, not by a missing reasoning parser.
  - The Inspect model name `qwen3-30b-a3b` hides "Instruct-2507-FP8". A paper that says "Qwen3-30B-A3B" with thinking-mode sampling would be misreporting the model.

**E. The Anthropic temperature deviation**
- Pilot finding, recorded on PR #4: Inspect omits `temperature` for Anthropic models when thinking is on, and the API default of 1.0 applies ([cb-v2-deepseek/docs/v2/preregistration.md Deviations row 2](../cb-v2-deepseek/docs/v2/preregistration.md)).
- The Claude pilot logs nonetheless record `temperature=1.0` in the plan's generate config. I read them this session. So the logs misstate what was sent, and anyone auditing from the logs would not see the deviation without the Deviations note.
- The value is the same, so this is a provenance issue, not a validity one.

**F. Missing data, errored samples and re-runs (analyst degrees of freedom)**
- **Errored and unscored samples score 0 with no retry** ([preregistration.md:168](docs/v2/preregistration.md); [analysis/report.py:66-80](analysis/report.py)). With `--no-fail-on-error` ([scripts/run_all.sh:33](scripts/run_all.sh)), infrastructure errors that survive Inspect's HTTP retries count as model failures. Examples are a Modal container restart, a context overflow, or a parser failure in vLLM's tool or reasoning parsers. These are concentrated in the self-served models. The prereg has no rule separating infrastructure errors from model errors, and no cap on the error rate that would trigger a re-run.
- **The later log wins:**
  - Records are keyed by (model, mode, task, epoch). Logs are sorted by `eval.created`, and later ones overwrite earlier ones ([analysis/_logs.py:77-87](analysis/_logs.py)).
  - `run_all.sh` always runs **both** modes for a model ([scripts/run_all.sh:28-33](scripts/run_all.sh)), and the plan says to "Rerun any failed model alone with `MODELS_FILTER`" ([docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md:683](docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md)).
  - So re-running a model whose `loadtest` failed also re-runs its successful `oneshot`, and the new draw silently replaces the first.
  - The prereg permits re-running only incomplete logs ([preregistration.md:169](docs/v2/preregistration.md)), but nothing enforces that.
  - `merge_log_dirs` refuses duplicates only *across* directories ([v2_report.py:994-1011](analysis/v2_report.py)).
  - That leaves a forking path: re-run until satisfied, with the earlier draws hidden.
- **`run_all.sh`'s `|| return 1`** ([scripts/run_all.sh:33](scripts/run_all.sh)) means a failed `oneshot` prevents `loadtest` from launching for that model.
- **Incomplete runs are paired over the tasks present, never zero-filled** ([preregistration.md:28](docs/v2/preregistration.md); [v2_report.py:292-294](analysis/v2_report.py)). This sits uneasily with "V3, V4 and V5 run on all 96 tasks" ([preregistration.md:36](docs/v2/preregistration.md)), and no minimum-coverage rule says when a partial run is acceptable.
- **A missing V2 input blocks all four verdicts.** If `--sens-pertask` is omitted or `sensitivity.py` fails its δ = 0 reproduction ([sensitivity.py:463-469](analysis/sensitivity.py)), V2 has no input, and `confirmatory_block` issues no verdict for V3–V5 either ([v2_report.py:629-641](analysis/v2_report.py)). The flag is optional in code ([v2_report.py:1022-1025](analysis/v2_report.py)), and the prereg admits this ([preregistration.md:188-193](docs/v2/preregistration.md)). It is a safety valve, but also an exit that avoids issuing verdicts.
- **A task missing from the generation log silently becomes its own cluster** ([capacitybench/slots.py:26-27](capacitybench/slots.py); [v2_report.py:252-256](analysis/v2_report.py)). There is no assertion that the clustering is 96 tasks in 24 clusters, only the printed header count ([v2_report.py:1088](analysis/v2_report.py)).

**G. Do the 96 tasks give enough clusters?**
- The primary tests use G = 24 slot clusters (df 23) ([preregistration.md:27-28](docs/v2/preregistration.md)). That is adequate for a cluster t, but several pre-registered analyses run on far fewer:
  - **V2** uses only the feasible subset. The power table assumes 15 clusters ([preregistration.md:93,96](docs/v2/preregistration.md)), but there is no minimum-cluster rule or contingency if, say, fewer than 8 slots stay feasible.
  - **Tier means** use 6–7 clusters per tier ([preregistration.md:128](docs/v2/preregistration.md)).
  - **The max-T and rank intervals** are cluster bootstraps on 24 clusters ([v2_report.py:341-367,382-396](analysis/v2_report.py)). Replicates with zero SE are set to t* = 0 (`np.where(np.isfinite(tstar), tstar, 0.0)`, [v2_report.py:360](analysis/v2_report.py)), which slightly lowers the critical value, an anti-conservative tilt.
- Within each slot the 4 replicates are strongly correlated: the sibling's oracle config scores 0.621 ([preregistration.md:278](docs/v2/preregistration.md)). The effective n is about 40–80, as the prereg states.

**H. Do the loadtest probes leak information?**
- `load_test` returns `p95_ms`, `served_frac`, `idle_usd`, `cost_usd`, `targets_met` and `calls_remaining` on the dev seed only ([capacitybench/inspect_task.py:116-126](capacitybench/inspect_task.py)). Invalid configs return a validation message and cost nothing (lines 112-113).
- `render` shows no task ID, seed, oracle or baseline ([capacitybench/prompts_v2.py:76-91](capacitybench/prompts_v2.py)). The Sample `id` is the task ID, but it is not in `input` ([inspect_task_v2.py:42-53](capacitybench/inspect_task_v2.py)).
- No leak found. One small asymmetry: the prompt does not say that a repeated config costs a probe ([prompts_v2.py:41-57](capacitybench/prompts_v2.py)), but the tool charges it ([inspect_task.py:114-116](capacitybench/inspect_task.py)). Because the dev trace is deterministic, a repeat is pure waste for the agent, while the baselines never repeat.

**I. Are the baselines tuned on held-out data?**
- The searchers read only the dev trace ([search.py:1-3,26-29](capacitybench/search.py)). Held-out traces are used only to grade the final choice (`grade_config`, search.py:272-273).
- `PLANNER_MARGIN` and `DELTA_STAR` were tuned on the v1 tasks ([preregistration.md:104-107](docs/v2/preregistration.md)).
- `constant` and `sibling` read other tasks' oracle configs by design, are labelled references, and are in no hypothesis ([preregistration.md:102](docs/v2/preregistration.md)).
- The v2 baseline results *were* seen before the V3/V4 arms were named, but the choice is conservative (see Q1). No held-out tuning found.

**J. Contamination, the canary and the public repo**
- Task files, seeds and oracles are public ([preregistration.md:274](docs/v2/preregistration.md)).
- Every evaluated model has frozen weights or a dated snapshot that predates the v2 task file. DeepSeek is pinned to revision `1589ebaa…`, "main at 2026-12-23" ([vllm_app_deepseek.py:31](../cb-v2-deepseek/modal_serving/vllm_app_deepseek.py)), and its name suggests a 12-14 checkpoint. So training contamination is implausible for this run. The risk is to future models.
- Agents have no tools or filesystem beyond `load_test` and `submit`, so the public oracles cannot leak at run time.
- The canary is weak (see the rank 13 row).

**K. Data seen before registration**
- **The prereg header is false on main after the pilot, and still false on PR #4:**
  - The prereg still opens "Written before any v2 model result exists: no LLM has been run on any v2 task" ([preregistration.md:3](docs/v2/preregistration.md)) and says "No v2 model output exists" ([preregistration.md:216](docs/v2/preregistration.md)). The PR #4 diff leaves both lines unchanged.
  - PR #4 rewrites §9's last paragraph to say the pilot was Claude-only and that "No open-weight model has been run on any v2 task" ([cb-v2-deepseek/docs/v2/preregistration.md:267](../cb-v2-deepseek/docs/v2/preregistration.md)). The open-weight pilot logs dated 08:24 UTC show this is no longer true, and no Deviations row covers the open-weight pilot.
- **The pilot tasks are in the scored set.** The 2 pilot tasks, `steady-embed-small-t0.8-k0-a0` and `steady-rerank-large-t0.8-k0-a11`, are the first two in the file (`--limit 2`). They are also clusters s0 and s1 of the prompt-variant subset ([preregistration.md:144-145](docs/v2/preregistration.md)), so pilot outputs on 2 of the 96 scored tasks, and 2 of the 24 variant tasks, were visible to the team. The effect is negligible, but it must be disclosed.

**L. Ambiguities that leave the analyst room to choose**
- **The prompt-variant per-(model, mode) differences and Kendall τ have no registered command.** §6.2 names functions (`paired_diff_dict`, `cluster_t_ci`, `kendall_tau`) but §8 only gives `v2_report` runs per variant ([preregistration.md:160-161,207-212](docs/v2/preregistration.md)). How the model ordering is formed (mean score? with ties?) and which pairs enter are left to the analyst.
- **`robust_regrade.py` has no command in §8.** The log directories, `--n` and `--workers` are unregistered. The default `--n` is 50 per the docstring, which the prereg states ([preregistration.md:163](docs/v2/preregistration.md)).
- **Dollars depend on an unnamed, undated `--prices` sheet** ([preregistration.md:131](docs/v2/preregistration.md)).
- **`ranking_stability` "at k = 24"** means 24 tasks drawn from 96, not 24 clusters ([v2_report.py:69-93](analysis/v2_report.py)). The prereg wording sits next to "24 clusters" and reads ambiguously ([preregistration.md:124](docs/v2/preregistration.md)).
- **The weak-oracle verdict comparison** ("a verdict that differs … is reported as sensitive") has no rule for which verdict is headlined ([preregistration.md:74](docs/v2/preregistration.md)). The primary rule implies the all-96 verdict, but this is not stated.
- **`H6` in `paired_diffs`** picks the "best" model post hoc ([report.py:360](analysis/report.py)), but it only fires if a `baseline:heuristic` row exists. The v2 CSV has no `heuristic` baseline (baselines in `results/v2/search_baselines.csv`: constant, dev_exhaustive, gpbo, local, local_rs, plan_probe, queueing, queueing_v2, random, sibling, tpe, tpe_warm), so it does not run. Harmless, but dead post-hoc logic sits in a frozen analysis file.

### Inferences
- **The Qwen finding (D) is the item most likely to embarrass in review.** It is a factual misdescription of a model in a frozen file. It changes v1→v2 comparability for Qwen and weakens the "explicit, verified generation settings" story. Fix it before the tag: either set 0.7 / 0.8 / top_k 20, or keep 0.6 / 0.95 and say it is a deliberate change. Either way, rename the model in the docs to Qwen3-30B-A3B-Instruct-2507-FP8 (non-thinking).
- **Serving budget parity (B) is the main confound in the secondary open-weight comparisons.** Either give all open-weight models the same `--max-model-len` and `--max-tokens`, or pre-register that the open-weight ranking is "per serving config". Freezing `modal_serving/*.py` under rule 10 closes the post-tag drift.
- **The re-run forking path (F) needs a code-level guard.** One option is to make `v2_report` refuse a second success log for the same (model, mode) unless it is listed in a Deviations allowlist. A cheaper one is a registered rule that only failed modes are re-run, by `MODE` filter, with every superseded log kept and reported.
- **PR #4 must also amend line 3, line 216 and §9 for the open-weight pilot**, and should pilot DeepSeek (2 tasks × 1 epoch × 2 modes) before the tag. §10 makes that pilot a condition.

### Gaps
- I did not verify the DeepSeek-V4.1-Flash-1214 recipe claims (the effort-50 mapping, the `deepseek_v41` parsers, engram offload, MXFP8 vs FP8) against vLLM or model-card sources. Treat the comment-block claims as unverified.
- Not verified: whether Modal's `timeout` applies per request or per container for `@modal.web_server`.
- I did not open pilot transcripts to check scores. Only metadata, status and error counts were read.

## Q3. Places where the prereg and the code (or plan) disagree

### Takeaway
The core analysis path is consistent with its description. One exception: the H5 pair is excluded from the "all pairs" Holm family, contrary to the prereg wording. Several surrounding docs are stale against the hardened code: the workshop plan's run, pilot and report commands; PR #4's Holm count and DeepSeek context length; and the "no LLM has run" header.

### Cited Findings
- **The Holm family is not "all model pairs".** Prereg §6.1 says all pairs within a mode are Holm-adjusted ([preregistration.md:122](docs/v2/preregistration.md)). The code excludes the H5 pair ([report.py:347](analysis/report.py); [v2_report.py:816-820](analysis/v2_report.py)). PR #4's "15 to 21" should read "14 to 20".
- **The workshop plan's main-run command omits `TASK_FILE`:** `TASKS=data/v2/tasks.jsonl MODELS_FILE=models_v2.txt EPOCHS=3 LOG_DIR=logs-v2 bash scripts/run_all.sh` ([workshop plan:683](docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md)). `run_all.sh` would default to the v1 harness `capacitybench/inspect_task.py` ([scripts/run_all.sh:18](scripts/run_all.sh)). The prereg command includes `TASK_FILE` ([preregistration.md:21-22](docs/v2/preregistration.md)), and `v2_report` would refuse v1-harness logs ([preregistration.md:170](docs/v2/preregistration.md); [v2_report.py:930-991](analysis/v2_report.py)). The guard catches the mistake, but only after the spend.
- **The workshop plan's pilot commands are stale.** The pilot omits `TASK_FILE`, and its report command omits the now-required `--slots` ([workshop plan:656-657](docs/superpowers/plans/2026-12-22-capacitybench-v2-workshop.md); `--slots` is `required=True` at [v2_report.py:1021](analysis/v2_report.py)). The pilot actually ran used the v2 harness: the pilot logs record `tasks_path=data/v2/tasks.jsonl` and pass the v2 gate.
- **PR #4's DeepSeek README and code disagree on context length:** 32768 vs 65536 ([cb-v2-deepseek/modal_serving/README.md:79](../cb-v2-deepseek/modal_serving/README.md) vs [vllm_app_deepseek.py:80](../cb-v2-deepseek/modal_serving/vllm_app_deepseek.py)).
- **`models_v2.txt` disagrees with the served Qwen model** (Q2-D).
- **The prereg header and §9 disagree with the pilot** ([preregistration.md:3,216](docs/v2/preregistration.md); the PR #4 §9 text versus the open-weight pilot logs).
- **The tier metadata is parsed from the task ID** (`_tightness(t.task_id)`, [inspect_task_v2.py:49](capacitybench/inspect_task_v2.py)), so 2 tasks are mis-tiered relative to their slot. The prereg discloses this ([preregistration.md:128](docs/v2/preregistration.md)). Both tasks stay inside the hard split (0.6 + 0.8), so the hard split is unaffected.
- **Consistent, checked:**
  - V2's one-sided p and its "never significant against prediction" property ([v2_report.py:322](analysis/v2_report.py); [preregistration.md:45](docs/v2/preregistration.md));
  - Holm never runs over fewer than four ([v2_report.py:629-636](analysis/v2_report.py));
  - the δ = 0 reproduction stop ([sensitivity.py:463-469](analysis/sensitivity.py));
  - variant and `tasks_path` log refusal ([v2_report.py:930-991](analysis/v2_report.py));
  - `filter_baseline_delta` (v2_report.py:522);
  - fresh-trace seeds from `derive_seed(task_id, "robust", i)` with `pass_rate ≥ 0.8` ([robust_regrade.py:44-48](analysis/robust_regrade.py)).

### Inferences
- None of the inconsistencies changes a confirmatory computation. They matter because the paper's claim is "every number is produced by the registered command". Stale plan commands and miscounted families in the Deviations table are the kind of thing a reproducibility reviewer flags.

### Gaps
- I did not execute the registered §8 commands, so the exit behaviour is inferred from the code.

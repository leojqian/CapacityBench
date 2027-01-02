# 13: elicitation arms: budget curve, cost reporting, a code-execution arm and an effort sweep

**Who:** Leo and Claude (decided 2027-01-02). **Cost of this spec:** $0. It builds the harnesses and analysis scripts, runs the non-LLM baselines on CPU, and registers the arms. No model is called. **Cost of the arms, when the scored-run spec runs them:** about $45–100 for the budget curve and the code-execution arm, plus the owner's approved $100–300 for the effort sweep (see "Money"). **Size:** about a day, plus the CPU baseline sweep.

## The problem

The soundness and publishability review ranked "elicitation" as a likely reviewer objection (objection 3): the v2 study runs one scaffold (Inspect `react`) at one fixed budget (8 load tests). Common practice in recent agent benchmarks (MLE-bench, RE-Bench, Cybench, PaperBench, Terminal-Bench 2.0, HAL, METR, UK AISI July 2026, OpenAI's May 2026 playbook) is a shared main scaffold, plus:

- a budget curve on a log-spaced grid of 3–5 points, with a score still rising at the largest budget reported as a lower bound;
- cost per sample, cost per pass and a score–dollar Pareto table;
- one stronger scaffold on 1–2 models and a subset;
- stated and, where affordable, varied reasoning effort.

Prompt-paraphrase sensitivity is already registered (preregistration section 6.2, variants 1 and 2).

**Owner decisions (2027-01-02), verbatim from the approval of the plan:** include the budget curve and cost reporting; the code-execution arm uses a **"Docker sandbox (Recommended)"**; the reasoning-effort sweep is **"Yes, include it (Recommended)"**: Opus 5.5 and `openai/gpt-6.3-astra`, each at low and high.

**Every arm here is exploratory.** None enters V2–V5, the registered model family, any Holm family, V6, V7 or the ranking. None changes the scored set, the grader, the oracle, the registered models, the registered run command or any file frozen under AGENTS.md rule 10. They are registered (one Deviations row, one thesis A9 paragraph) before any arm runs.

## The arms

All model arms use the preregistration's 24-task prompt-variant subset, `v2_report.subset_ids_v2()` on `data/v2/generation_log.jsonl` (section 6.2 lists the 24 IDs), 3 epochs, variant 0, and each model's registered line of `models_v2.txt` unless stated. Each arm writes to its own log directory, never `logs-v2`.

### 1. Budget curve

- **Harness.** `capacitybench/inspect_task_v2_budget.py` builds the registered task by calling `inspect_task_v2.capacitybench` (imported, not copied) and changes only `message_limit`:
  - `loadtest`: `message_limit = 2 * budget + 14`. At B = 8 this is 30, the registered value, so at B = 8 the task is the registered task. The registered harness hard-codes 30, which B = 16 cannot fit: 16 load tests plus the system, user and submit messages need 36 messages, and the 14 spare messages allow 7 text-only turns.
  - `oneshot`: unchanged (6). The budget does not apply to `oneshot`.
  - `budget` must be at least 1 in `loadtest`.
  - The `@task` function is named `capacitybench`, so logs carry `eval.task == "capacitybench"` and the existing loaders read them. `eval.task_file` is `capacitybench/inspect_task_v2_budget.py`, so `v2_report` refuses these logs by harness (section 7), as it should.
- **Budgets.** B ∈ {1, 2, 4, 16} run in `logs-v2-budget-B<B>`. B = 8 is the main run (`logs-v2`, registered harness). `oneshot` from the main run is shown as B = 0 with a caveat: it has no `load_test` tool and a different prompt, so it is not a point on the same curve.
- **Models.** The H5 pair: Opus 5.5 on the 24-task subset, and Haiku 5.5 on all 129 tasks (which include the subset). Both in `loadtest` only.
- **Baselines.** Every search baseline at B ∈ {1, 2, 4, 16} on all 129 tasks, CPU only, written to `results/v2/budget_curve/search_B<B>.csv` in the schema and row order of `results/v2/search_baselines.csv`.
  - **Budget-dependent, re-run at each B:** `random`, `tpe`, `tpe_warm`, `local_rs` and `gpbo` (10 reps each), and `local`, `plan_probe`, `template_probe` and `template_probe_long` (rep 0). Each uses `budget` probes, at every δ in `search.DELTAS`.
  - **Budget-independent, copied from the B = 8 CSV:** `dev_exhaustive` probes the whole grid (11,520 configs) whatever B is. `queueing`, `queueing_v2`, `constant`, `sibling`, `fixed_template` and `reference_rule` make no probe. Their rows would be identical at every B.
  - **Ruling (coordinator, 2027-01-02):** `python -m capacitybench.search --budget B` re-runs every method, and 92% of its work is `dev_exhaustive`'s full grid, which does not depend on B: about 3 h per budget on 4 workers on the shared machine. Instead, a new driver `analysis/budget_sweep.py` re-runs only the budget-dependent methods. It imports `search.py`'s searchers, `choose`, `grade_config`, `DELTAS` and `STOCHASTIC` (`search.py` is frozen and unchanged) and uses `search.run_task`'s reps, seeds and δ rows. Probes and grades are deterministic per config, so it caches them per task across searchers, reps and budgets. `tests/test_budget_sweep.py` pins that at B = 8 the driver reproduces `search_baselines.csv` byte for byte on two tasks, one of them a `rerank-std` task with a gap model. The command: `python analysis/budget_sweep.py --tasks data/v2/tasks.jsonl --budgets 1 2 4 16 --workers 4 --out-dir results/v2/budget_curve`.
  B = 8 is the frozen `results/v2/search_baselines.csv`, which is not rewritten. `template_probe` truncates to 8 probes, so its B = 16 row equals its B = 8 row by construction; baselines that never probe are flat.
- **Analysis.** `analysis/budget_curve.py` (below): mean score against log₂B per series with slot-cluster t intervals, and a flag per series.

### 2. Cost reporting (no model spend)

`analysis/cost_report.py` (below), run on the main run's logs and on every arm's logs: tokens and dollars spent over all logs, dollars per scored sample and per pass, a score–dollar Pareto table within each task set, and a table of every limit. `v2_report` is frozen and keeps its `tokens.csv`; this is a new script.

### 3. Code-execution arm ("strong elicitation, system-to-system")

- **Harness.** `capacitybench/inspect_task_v2_python.py` builds the registered task (imported) and replaces only its solver, sandbox, message limit and the tool text of its two prompts:
  - tools: `load_test` (the registered `inspect_task_v2.load_test_v2`, `loadtest` only), Inspect's `python(timeout=60)`, and `submit` as registered;
  - system prompt: the registered `prompts_v2.assistant_prompt(mode)` with its one tool sentence replaced by one that also names the python tool, so the prompt states the tools truthfully. The replacement refuses to run if the registered sentence is not found;
  - user message: each sample's registered input (`prompts_v2.render`) with its tools paragraph, for that mode and variant, replaced by exact match with one that lists `python` too (`oneshot` no longer says "exactly one tool ... nothing to run"; `loadtest` says three tools, and that python does not use the `load_test` budget). It refuses to run if the paragraph is not found exactly once. The rest of the message is unchanged (review finding 1 on PR #22);
  - sandbox: `("docker", "capacitybench/sandbox/compose.yaml")`. The image is `python:3.12-bookworm` with `numpy==2.4.6` and `scipy==1.18.1`, no network (`network_mode: none`), 1 CPU and 2 GB. **Nothing from the repo is copied in:** no simulator, grader, task file, seed or trace (AGENTS.md rule 2). The agent gets a calculator, not the grader;
  - `message_limit` = the registered limit + 2 × `python_calls`, with `python_calls = 16` by default: 62 in `loadtest` and 38 in `oneshot`. Inspect does not count python calls separately; the message limit is the only cap. The `load_test` budget stays 8.
- **Runs.** Opus 5.5 and Haiku 5.5, both modes, 24-task subset, 3 epochs, in `logs-v2-python`.
- **Hardening (spec 13b, after PR #22; not a design change, so no new Deviations row).** `compose.yaml` also sets `pids_limit: 256`, `cap_drop: [ALL]`, `read_only: true` with a 256 MB tmpfs at `/tmp`, and `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` = 1 (the process cap counts threads; one thread matches `cpus: 1.0`); the Dockerfile sets `WORKDIR /tmp`. One visible change for the agent: the root filesystem is read-only, so files can be written only in the working directory, `/tmp`, which the python tool text in the user message now says. What the live tests check (`tests/test_inspect_task_v2_python.py`; `test_sandbox_is_hardened` checks the keys): numpy and scipy run with no network; a relative-path write then read works; `multiprocessing.Pool(4)` with a BLAS call in each worker finishes under the cap; the fork bomb `[os.fork() for _ in range(300)]` fails inside the container with BlockingIOError and the sandbox recovers once the bomb's process group is killed (on an idle host the orphaned tree drained by itself in about 5 s; far slower on a loaded one); no capabilities remain; the host is unaffected. **Effect on admission, tested:** a self-sustaining bomb (the parent exits, detached children fork forever) fills that sample's process cap for the rest of the sample. Every later python() call in the sample then returns the fork failure as an ordinary tool result. Inspect records no sample error, the sample is scored, and the container is torn down afterwards. So a bomb costs only that sample's later tool calls: it is the model's own outcome, not an infrastructure error, and cannot count against the 2% cap. Concurrent sandboxes keep working (a manual two-container check; each container has its own 256-process cap and 1 CPU).
- **Docker.** The owner starts Docker Desktop once before this arm runs; it is the only step that needs them. The unit tests do not need Docker. The one live test skips when the daemon is down.
- **Label.** It compares systems (model plus scaffold), not models. It is reported next to the same models' `logs-v2` results, never merged with them.

### 4. Reasoning-effort sweep

- The registered harness, with the model's registered line except `--reasoning-effort`: Opus 5.5 at `low` and `high` (registered: `medium`), and `openai/gpt-6.3-astra` at `low` and `high` (its line: `medium`). Both modes, 24-task subset, 3 epochs, in `logs-v2-effort-low` and `logs-v2-effort-high`.
- **The model lines are spec 14's.** Section 7 of the preregistration makes every analysis refuse a log whose generate config differs from its model's line in the models file, so each effort level needs a secondary line. `docs/tasks/14-secondary-models.md` (branch `task-14-secondary-models`) adds them; this spec does not edit `models_v2.txt`.
- **A constraint for spec 14:** `v2_report.load_models_file` keys lines by model string, so two lines for one model in one file collapse to the last one, and `v2_report.generate_config_refusal` would then refuse the other effort level. Spec 14 decides how the lines are stored. This spec's two scripts match a log against every line for its model across every `--models-file` given, so either layout works for them.

## Money

Basis: per-sample cost at `data/v2/prices.json` from the committed logs, computed this session with `v2_report.load_token_rows`: Opus 5.5 $0.078 (`loadtest`) and $0.080 (`oneshot`) in v1 at medium effort, $0.075 and $0.100 in the v2 pilot at high effort; Haiku 5.5 $0.004–0.006 in v1, $0.008–0.022 in the v2 pilot.

| Arm | Samples | Estimate |
| --- | --- | --- |
| Budget curve, Opus (4 budgets × 24 tasks × 3 epochs) | 288 | $23–35 |
| Budget curve, Haiku (4 budgets × 129 × 3) | 1,548 | $9–34 |
| Code execution, Opus (2 modes × 24 × 3) | 144 | $12–23 |
| Code execution, Haiku | 144 | $1–4 |
| Effort sweep, Opus (2 levels × 2 modes × 24 × 3) | 288 | $15–45 |
| Effort sweep, gpt-6.3-astra | 288 | no dated OpenAI price in the repo |

- The upper ends allow up to 2× the tokens for B = 16 and the python arm.
- Items 1 and 3 total about **$45–100**. The effort sweep is within the owner's approved **$100–300**. The scored-run spec states the exact figure, with a dated OpenAI price sheet, before it runs.
- No Modal spend: every arm model is an API model.

## What may change

New files:
- `docs/tasks/13-elicitation-arms.md` (this file)
- `capacitybench/inspect_task_v2_budget.py`, `capacitybench/inspect_task_v2_python.py`, `capacitybench/sandbox/compose.yaml`, `capacitybench/sandbox/Dockerfile`
- `analysis/budget_curve.py`, `analysis/cost_report.py`, `analysis/budget_sweep.py`
- `tests/test_inspect_task_v2_budget.py`, `tests/test_inspect_task_v2_python.py`, `tests/test_budget_curve.py`, `tests/test_cost_report.py`, `tests/test_budget_sweep.py`
- `results/v2/budget_curve/search_B{1,2,4,16}.csv` and `results/v2/budget_curve/baselines/` (the baseline-only curve)

Edited:
- `docs/v2/preregistration.md`: one Deviations row appended at the end of the table, labelled "spec 13 row (a)". No earlier row is edited.
- `docs/thesis.md`: one A9 paragraph registering the arms.

Unchanged: every file in AGENTS.md rule 10's v1 and v2 lists, including `models_v2.txt`, `data/v2/prices.json`, `results/v2/search_baselines.csv`, `capacitybench/inspect_task_v2.py`, `capacitybench/prompts_v2.py`, `capacitybench/search.py`, `analysis/v2_report.py` and `scripts/run_all.sh`.

## The two scripts

### `analysis/budget_curve.py`

```
python analysis/budget_curve.py --tasks data/v2/tasks.jsonl --slots data/v2/generation_log.jsonl \
  [--subset] [--model-logs B=DIR ...] [--baselines B=CSV ...] [--models-file FILE ...] --out DIR
```

- **Model series.** One per (model, mode) with B ≥ 1 in `loadtest`, and B = 0 from `oneshot` records only. Records come from `analysis/_logs.load_samples` per directory.
- **Log checks, refusing by file name:** `task_args.budget` must equal the directory's B for `loadtest` logs; `variant` must be 0; the harness must be `capacitybench/inspect_task_v2_budget.py`, or, for B ∈ {0, 8}, also `capacitybench/inspect_task_v2.py`; the generate config must match a line for the model in a `--models-file` (default `models_v2.txt`), by `v2_report.expected_generate_config`.
- **Admission.** `v2_report.admission_rows` with 3 epochs: a (model, mode, B) without full coverage, or above the 2% infrastructure-error cap, is excluded and listed. For B ∈ {0, 8} on v2 task content (the main run's `logs-v2`) it runs on `v2_report.admission_task_ids` (the full scored set), exactly as `v2_report` admits variant-0 logs, and only then are scores restricted to the analysed tasks; other budgets, which no `v2_report` analysis reads, are admitted on the analysed tasks (review finding 2 on PR #22).
- **Duplicate logs.** In each budget directory, a (model, mode) with more than one successful log is refused by `v2_report.duplicate_log_refusals` unless all but one are named with `--allow-extra-log FILE` (as in `v2_report`); otherwise the later log would silently replace the earlier one (review finding 3 on PR #22).
- **Baseline series.** One per baseline name. Rows go through `v2_report.filter_baseline_delta(rows, search.DELTA_STAR)` and reps are averaged within each task, as `v2_report` does.
- **Tasks.** All of `--tasks`, or with `--subset` the 24 of `v2_report.subset_ids_v2(--slots)`. Clusters come from `v2_report.v2_cluster_map`.
- **Per point:** n tasks, n clusters, mean score and the slot-cluster t interval (`v2_report.cluster_t_ci`). At B = 8 this is exactly `v2_report`'s per-series mean and interval on the same tasks.
- **Flag per series,** comparing its largest B with the next smaller B ≥ 1:
  - `still rising at max B (lower bound)` if the mean at the largest B is higher;
  - `not rising at max B` otherwise.

  The paired difference and its slot-cluster t interval are reported with the flag. The flag is descriptive, with no test and no threshold.
- Writes `budget_curve.csv`, `budget_flags.csv`, `excluded.csv` and `budget_curve.md`.

### `analysis/cost_report.py`

```
python analysis/cost_report.py --logs LABEL=DIR ... [--prices FILE ...] [--models-file FILE ...] \
  [--gpu-cost FILE] [--allow-extra-log FILE ...] --out DIR
```

- **Two bases, labelled in every output** (round-2 review finding 1 on PR #22):
  - *spend: all logs.* Tokens and dollars summed over every sample of every log in the arm, whatever the log's status and whether a rerun replaced the sample (`v2_report.token_rows` applied to one log at a time, so nothing is deduplicated). Samples an interrupted log never wrote are not counted;
  - *score: kept samples.* `analysis/_logs.samples_from_logs` over the successful logs, the latest log per (model, mode, task, epoch), as `v2_report` keeps them.
- **Per (arm label, model, mode):** the task set (below); scored samples, mean score, pass rate and passes (score basis); logs, sample runs, input, output, reasoning, cache-read and cache-write tokens and dollars in total (spend basis); dollars per scored sample (spend ÷ scored samples) and per pass (spend ÷ passing scored samples, empty when nothing passed). A (model, mode) with only unfinished logs has spend and no score.
- **Tokens and dollars** come from `v2_report.token_rows`, one log at a time. Prices are merged from every `--prices` file (default `data/v2/prices.json`), refusing a model priced in two files.
- **Open-weight models.** `--gpu-cost`, optional, is a JSON object `{label: {model: {mode: {"gpu_hours": h, "usd": d}}}}`, with the GPU time read from the Modal bill. It supplies those models' dollars and GPU-hours. A (model, mode) with neither a price nor a GPU cost has empty dollar columns and is listed as unpriced.
- **Task set** per row: the number of scored tasks and the first 8 hex digits of the sha256 of the sorted task ids, one per line.
- **Pareto table:** every priced point with a score, with x = dollars per scored sample and y = mean score, computed within each task set only, so a 24-task subset arm and a 129-task arm are never compared. A point is on its task set's frontier if no other point of the same task set has at least its score at no more cost, with one of the two strictly better. The table and the markdown print the task set (round-2 review finding 2 on PR #22).
- **Limits table:** per log, the harness file, mode, budget, `message_limit` (from the log's `eval.config`), and `max_tokens` and `reasoning_effort` (from the log's generate config). Each row also gives the models-file line it matched.
- **Log checks:** the generate-config check of `budget_curve.py`, so a log that matches no line is refused by name; and, per arm label, the duplicate-log refusal of `budget_curve.py` with the same `--allow-extra-log FILE` option (the scores would otherwise keep only the later log silently; the spend counts both either way). The generate-config check covers every log, finished or not. No admission: the report describes what was spent, including errored samples.
- Writes `cost.csv`, `pareto.csv`, `limits.csv` and `cost_report.md`.

## Steps

1. Write this spec.
2. Harnesses and their tests, with the tests written first. Check the Inspect API with Context7 (`/ukgovernmentbeis/inspect_ai`) first. Checked this session: Inspect 0.3.295, `python(timeout, user, sandbox)`, `task_with(task, ...)`, and the docker sandbox's generic compose (`python:3.12-bookworm`, `network_mode: none`).
3. `analysis/budget_curve.py` and `analysis/cost_report.py`, with fixture tests.
4. The baseline sweep (`analysis/budget_sweep.py`, item 1, with at most 4 workers, because the machine is shared). Commit the CSVs.
5. Run `budget_curve.py` on the baselines only, on all 129 tasks, into `results/v2/budget_curve/baselines/`, and commit the output.
6. Append the Deviations row and the thesis A9 paragraph. Both are registered before any arm runs.
7. Full suite, then every AC. Push, open a PR into `v2-integrate`, and run `/code-review`. Do not merge.

**Not in this spec:** running any model arm (the scored-run spec does that, after `frozen-v2.2`), the models-file lines (spec 14), and a dated OpenAI price sheet (the scored-run spec).

The arm commands for the scored-run spec use `$SUBSET_IDS` (the 24 IDs, comma-separated) and `$FLAGS` (the model's flags from its line):

```bash
# budget curve, B in 1 2 4 16 (Haiku: drop --sample-id to run all 129 tasks)
inspect eval capacitybench/inspect_task_v2_budget.py -T mode=loadtest -T budget=$B -T tasks_path=data/v2/tasks.jsonl \
  --sample-id $SUBSET_IDS --model $MODEL $FLAGS --epochs 3 --log-dir logs-v2-budget-B$B --no-fail-on-error --retry-on-error=3
# code execution, both modes (Docker running)
inspect eval capacitybench/inspect_task_v2_python.py -T mode=$MODE -T tasks_path=data/v2/tasks.jsonl \
  --sample-id $SUBSET_IDS --model $MODEL $FLAGS --epochs 3 --log-dir logs-v2-python --no-fail-on-error --retry-on-error=3
# effort sweep, LEVEL in low high, with the level's line from spec 14
inspect eval capacitybench/inspect_task_v2.py -T mode=$MODE -T tasks_path=data/v2/tasks.jsonl \
  --sample-id $SUBSET_IDS --model $MODEL $FLAGS --epochs 3 --log-dir logs-v2-effort-$LEVEL --no-fail-on-error --retry-on-error=3
```

Before any arm's full run, a 2-task pilot per harness and model (1 epoch, into `logs-v2-arm-pilot`) checks that no sample stops at the message limit and, for the python arm, that the sandbox starts.

## Acceptance criteria

Run in bash, from the worktree root. `PY` is the project venv's Python. Define:

```bash
PT() { env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$PY" -m pytest -q -o addopts="" -p no:cacheprovider "$@"; }
RUN() { env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$@"; }
```

`OWN` is `origin/v2-integrate...HEAD` (three dots).

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-1 | The budget harness differs from the registered task only in `message_limit` (2B + 14 in `loadtest`, equal at B = 8; `oneshot` unchanged). A scripted mock model makes 16 load tests at B = 16 without hitting the limit, where the registered harness would hit 30. B = 0 is refused in `loadtest` | `PT tests/test_inspect_task_v2_budget.py` | at least 5 passed, 0 failed |
| AC-2 | The python harness differs from the registered task only in solver, sandbox, `message_limit` and the tool text of its prompts. Its tools are `load_test`, `python` and `submit` (`python` and `submit` in `oneshot`). Its system prompt differs only in the tool sentence, and each user message only in its tools paragraph, which names python, in both modes and every variant. The compose file has no network, no volumes and 1 CPU, and the Dockerfile pins numpy and scipy. The live Docker test skips when the daemon is down | `PT tests/test_inspect_task_v2_python.py` | at least 4 passed, 0 failed (with Docker off, the live test is 1 skipped) |
| AC-3 | `budget_curve.py`: cluster intervals, both flags, the B = 0 and B = 8 harness rules, budget, variant and generate-config refusals, admission, the subset, full-set admission for B ∈ {0, 8}, and duplicate-log refusal, on fixtures. One test drives a real mock-model log through the loader | `PT tests/test_budget_curve.py` | at least 6 passed, 0 failed |
| AC-4 | `cost_report.py`: spend over all logs (a rerun allowed with `--allow-extra-log` doubles it; an unfinished log counts) separate from the score over kept samples, dollars per scored sample and per pass, the Pareto frontier within each task set (a subset row and a full-set row never dominate each other), the limits table, refusal of conflicting prices, unmatched configs and duplicate logs, and GPU cost, on fixtures | `PT tests/test_cost_report.py` | at least 5 passed, 0 failed |
| AC-5 | Both harness files each define exactly one task, `capacitybench` | `RUN $(dirname $PY)/inspect list tasks capacitybench/inspect_task_v2_budget.py capacitybench/inspect_task_v2_python.py` | `capacitybench/inspect_task_v2_budget.py@capacitybench` and `capacitybench/inspect_task_v2_python.py@capacitybench` |
| AC-6 | The four baseline CSVs cover the 129 tasks and the same baselines as the B = 8 CSV | see below | four lines `B=<b> 129 True` |
| AC-6b | The sweep driver reproduces `search_baselines.csv` byte for byte at B = 8 (two tasks), and its method lists match `search.py` and the B = 8 CSV | `PT tests/test_budget_sweep.py` | 2 passed |
| AC-7 | At B = 8 the curve reproduces `v2_report`'s baseline summary on the frozen CSV (mean and interval) | see below | `True` |
| AC-8 | The committed baseline-only curve is what the script writes | see below | no output, exit 0 |
| AC-9 | Only this spec's files changed; no frozen file changed | `git diff --name-only OWN` | only the paths under "What may change" |
| AC-10 | One Deviations row appended, none edited | `git diff OWN -- docs/v2/preregistration.md \| grep -c '^+\| '`; then the same with `'^-\| '` | `1`, then `0` |
| AC-11 | No model arm ran: no arm log directory exists | `ls -d logs-v2-budget-* logs-v2-python logs-v2-effort-* logs-v2-arm-pilot 2>/dev/null \| wc -l` | `0` |
| AC-12 | No local path in the diff (this spec excluded: it holds the pattern) | `git diff OWN -- . ':!docs/tasks/13-elicitation-arms.md' \| grep -cE '/Users/\|/private/tmp\|/home/'` | `0` |
| AC-13 | Full suite green | `PT` | 0 failed |
| AC-14 (before the python arm runs; not a merge gate) | With Docker running, the live test runs the python tool in the sandbox | `PT tests/test_inspect_task_v2_python.py -k live` | 1 passed |

AC-6:

```bash
for B in 1 2 4 16; do RUN $PY -c "
import csv,sys
r=list(csv.DictReader(open('results/v2/budget_curve/search_B$B.csv')));b8=list(csv.DictReader(open('results/v2/search_baselines.csv')))
print('B=$B', len({x['task_id'] for x in r}), {x['baseline'] for x in r}=={x['baseline'] for x in b8})"; done
```

AC-7:

```bash
RUN $PY -c "
import csv,sys,math;sys.path.insert(0,'analysis');import v2_report as v,budget_curve as bc
from capacitybench import search,inspect_task as it
ids=[t.task_id for t in it.load_tasks('data/v2/tasks.jsonl')];_,cl,_=v.v2_cluster_map('data/v2/generation_log.jsonl',ids,'data/v2/tasks.jsonl')
rows=v.filter_baseline_delta(list(csv.DictReader(open('results/v2/search_baselines.csv'))),search.DELTA_STAR)
ref={s['baseline']:(s['mean_score'],s['ci_lo'],s['ci_hi']) for s in v.baseline_summary(rows,cl)}
pts=bc.baseline_points({8:'results/v2/search_baselines.csv'},ids,cl)
print(all(all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip((p['mean_score'],p['ci_lo'],p['ci_hi']),ref[p['series'][9:]])) for p in pts) and len(pts)==len(ref))"
```

AC-8:

```bash
RUN $PY analysis/budget_curve.py --tasks data/v2/tasks.jsonl --slots data/v2/generation_log.jsonl \
  --baselines 1=results/v2/budget_curve/search_B1.csv 2=results/v2/budget_curve/search_B2.csv \
  4=results/v2/budget_curve/search_B4.csv 8=results/v2/search_baselines.csv 16=results/v2/budget_curve/search_B16.csv \
  --out results/v2/budget_curve/baselines && git status --porcelain results/v2/budget_curve/baselines
```

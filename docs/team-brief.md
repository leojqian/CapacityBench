# Team brief: 15:15 to 17:45, 2026-12-05

For teammates and their agents. Read in this order:
1. `AGENTS.md` §6 (the rules);
2. this file;
3. only your own task's section in the plan.

Where this file and `AGENTS.md` §4 differ, this file wins: it describes how we work for the rest of the event.

**Roles:**
- The **core owner** is the teammate running the implementation session. They own the pilot, the freeze, the full run and the submission.
- Decide between you who takes **Workstream A** and who takes **Workstream B**.

## 1. Status at 15:15

**Built, tested and reviewed** on branch `impl/capacitybench`:
- Tasks 1–7: schema, traffic, simulator, grader, oracle, generator, the Inspect task with both modes, the run script, `analysis/report.py`, the GPU measurement, and vLLM serving of two open-weight models on Modal.
- Independent reviews approved both the simulator and the oracle (thesis A8).

**Data:**
- Generation is final: `data/tasks.jsonl` holds 24 accepted tasks, and `data/reserve.jsonl` holds 8 reserves. `generate --check` found 0 problems, and all 360 trace hashes match. The suite has 114 passing tests.
- In 14 of the 24 tasks, the oracle's fleet scales to 2–4 containers at peak.
- Baselines on the held-out traces:
  - naive and over-provision pass 0 of 24 tasks;
  - the heuristic passes 21% (mean score 0.118);
  - random passes 5% (mean score 0.027).

**`models.txt`:**
- `claude-opus-5-5` and `claude-haiku-5-5`, the H5 pair;
- `gpt-oss-20b` and `qwen3-30b-a3b`, each served on its own H100 on Modal.

**Next, done by the core owner:**
1. the G2 pilot, running since 15:13;
2. the freeze (tag `frozen-v1`, at 15:45 and no later than 16:20);
3. the full run.

**Not started:**
- the free-form probe (Task 9);
- the README;
- the video;
- the stretch analysis (Task 10).

**Expected to be cut:** the Modal calibration (Task 9). This is the default under the thesis A8 G3 rule. Don't start it unless the core owner says so.

## 2. Where things are

- **Code:** `origin/impl/capacitybench`. Nothing is on `main` yet, so ignore "pull `main`" in `AGENTS.md` §4.
- **Newest docs:** `origin/docs/capacitybench-plan`. The code branch copies them; if the two differ, the docs branch is newer.
- **Your work:** a branch from `origin/impl/capacitybench`, in your own clone or worktree, named `task-<N>-<slug>`.
  - Push your branch and tell your human, who tells the core owner. The implementation session merges it.
  - If you already made a branch from the docs-only commit, rebase it onto `origin/impl/capacitybench`.

```bash
git clone https://github.com/leojqian/dridteam.git cb && cd cb
git checkout -b task-9-probe origin/impl/capacitybench     # or task-8-readme, task-10-analysis
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q                                         # must be green before you start
```

- **Secrets:** get `.env` from the core owner. It holds `ANTHROPIC_API_KEY`, plus `CBGPTOSS_BASE_URL`, `CBGPTOSS_API_KEY`, `CBQWEN_BASE_URL` and `CBQWEN_API_KEY` for the open-weight endpoints (see `modal_serving/README.md`). Never commit it.

## 3. Who does what

| Who | Work | Deadline |
|---|---|---|
| Core owner and implementation session | Pilot, freeze, full run, `analysis/report.py`, Modal teardown, thesis A9, merge to `main`, submission | Submit by 17:45 |
| Workstream A | Free-form probe (Task 9), then the stretch analysis (Task 10) | Probe numbers to the core owner by 17:00 |
| Workstream B | README, video script, fresh-clone check, README results table | README final by 17:30 |
| Everyone | Record the video | 17:30–17:40 |

### Workstream A: free-form probe (Task 9, required)

**Goal:** check whether models misconfigure a real Modal app when they get no menu of options. This is the evidence for thesis A2.

**Read first:**
- thesis A6, "Free-form probe", whose extraction rules are fixed in advance;
- plan Task 9, "Free-form probe";
- the current Inspect model API, via Context7 (`/ukgovernmentbeis/inspect_ai`).

**Files:**
- `probe/freeform.py`;
- `tests/test_probe.py`;
- outputs `results/probe_raw.jsonl`, `results/probe.csv` and `results/probe.md`.

**Steps:**
1. **Choose 6 tasks before seeing any output:** one per scenario × profile, all at tightness 0.8. Write their IDs at the top of `results/probe.md`.
2. **Prompt:** use the plan Task 9 text.
   - Build the GPU table and traffic description with `prompts._gpu_table(task)` and `prompts._traffic(task)`, and add the three targets.
   - Never show the grid.
   - Don't edit `prompts.py`; it is frozen.
3. **Models:** call each model in `models.txt` once per task through Inspect's model API (`inspect_ai.model.get_model(...)`), so the same model strings and `.env` variables work.
   - That is 6 tasks × 4 models = 24 calls.
   - Save every raw response to `results/probe_raw.jsonl`.
4. **Extract** the knobs with regexes, following the A6 rules:
   - a knob left unset takes Modal's default: min 0, buffer 0, scaledown 60 s, batch 1 (with wait 0);
   - an unset `max_containers` is simulated at 64;
   - settings the simulator doesn't model, such as `@modal.concurrent`, go in an "unsupported" column;
   - a GPU not on the task's menu is recorded as "off-menu" and excluded.

   A rule A6 doesn't cover: a batch size above the GPU's latency table (32) makes `schema.interp_latency` raise. Record it as "off-table", exclude it, and write it up as a `Ruling:`.
5. **Score:**
   - `schema.Config` accepts any integers. Grid checks live only in `ConfigSpace.validate_config`, which you skip, so off-grid values are allowed.
   - Run `grade.evaluate(task, config, task.heldout_seeds)`, then `sim.meets(task, r)` on each trace.
   - Pass = every target met on at least 4 of the 5 traces.
   - Cost ratio = the answer's mean held-out cost ÷ `task.oracle.heldout_cost_usd`.
6. **Tests:** write each test first and watch it fail.
   - A hand-written Modal snippet gives the expected knobs, with defaults filled in.
   - A snippet with `@modal.concurrent` lands in "unsupported".
   - Text with no Modal app gives "no config".
7. **Output:**
   - `results/probe.csv`: task, model, knobs, unsupported, off-menu or off-table, pass, cost ratio.
   - `results/probe.md`: pass rate and median cost ratio per model, labelled "probe, not a benchmark result".

**Limits:**
- Call the API models at any time.
- Call the open-weight endpoints with at most 2 concurrent requests while the full run is going, or wait until it ends.
- One sample per task and model; no retry loops.

**Done when:** tests are green, the branch is pushed, the results files are committed, and the numbers have reached the core owner by 17:00.

### Workstream B: README, video, fresh-clone check (Task 8)

1. **README draft, now** (branch `task-8-readme`). Use plain language; `docs/explainer.md` has wording you can reuse. Cover:
   - the claim, in one paragraph;
   - what an agent sees and what it answers;
   - install;
   - the one-command rerun, `bash scripts/run_all.sh && python analysis/report.py logs/`;
   - grader CLI usage: `python -m capacitybench.grade --tasks data/tasks.jsonl --answers answers.jsonl --out results.jsonl`;
   - how to add a model to `models.txt`;
   - the grader-trust evidence from thesis A8;
   - placeholders for the `frozen-v1` sha and the results table;
   - the limitations from thesis A9.
2. **Video script** (`docs/video_script.md`), 2–3 minutes, in the order given in plan Task 8.
   - Numbers for the grader-trust slide, from thesis A8:
     - Erlang C probability of waiting, 0.598 against 0.596;
     - M/D/1, 302 against 300 ms;
     - pruned oracle equals exhaustive search;
     - 0 lower-bound violations in 1,178 passing configs.
   - Pick the example burst task from the pilot or full-run logs once the core owner shares them.
3. **After the freeze:** run the fresh-clone check in plan Task 8 against tag `frozen-v1`. Use `pip install -e '.[dev]'` so pytest is installed. Every oracle answer must score 1.0 on tasks with `heldout_passes ≥ 4`. Send pass or fail to the core owner.
4. **16:45–17:30:** fill in the README's results table from `results/summary.csv` once the core owner shares it, and push the final README by 17:30.

### Whoever is free: stretch analysis (Task 10)

- **Per-setting loss attribution** (`analysis/attribution.py`): for each failing or inefficient answer, set one knob at a time to the oracle's value, re-grade on the held-out seeds, and record which knob recovers the most.
- **Search pattern** (`analysis/search_pattern.py`): the share of consecutive `load_test` calls that change exactly one knob.
- Build both on the pilot logs (ask the core owner for them), and run them on the full-run logs at about 17:00.

## 4. Rules for the rest of the event

These come on top of `AGENTS.md` §6.

1. **Never edit frozen files:**
   - `capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py`;
   - `data/tasks.jsonl` and `data/profiles.json`;
   - `pyproject.toml` and `models.txt`.

   If you need a package that isn't installed, ask; don't add it.
2. **Don't edit** `docs/thesis.md`, the plan, `AGENTS.md`, `docs/explainer.md` or this brief. Send findings and numbers to the core owner; the docs session writes them in.
3. **Never run `scripts/modal_teardown.sh`, and never stop a Modal app.** The script stops every CapacityBench app, including the vLLM endpoints the full run is using. Only the core owner runs it, after the run.
4. **Deploy nothing to Modal** without the core owner's OK. All optional Modal work stops once total spend passes $120 (thesis A8).
5. **Never push to `main` or `impl/capacitybench`, and never merge into them.** Push only your own branch.
6. **If the plan is wrong for your task,** make the smallest fix consistent with the thesis, write `Ruling: <what> — <why>` in the commit message, and tell your human.
7. **Report only what you ran.** Never call a test or a number passed or measured unless you ran it.

## 5. Timeline

| Time | Core owner | Workstream A | Workstream B |
|---|---|---|---|
| 15:15–15:45 | G2 pilot | Probe code and tests | README draft |
| 15:45–16:20 | Freeze, push, launch the full run. Epochs: 3, or 2 if launched after 16:00, or 1 if after 16:20 | Probe on the API models | Video script; fresh-clone check once `frozen-v1` exists |
| 16:20–17:00 | Watch the full run | Probe on the open-weight models; numbers by 17:00; then stretch | README polish |
| 17:00–17:30 | `analysis/report.py`, thesis A9 | Stretch analysis on the full logs | README results table |
| 17:30–17:40 | Video | Video | Video |
| 17:40–17:45 | Merge to `main`, submit | | |

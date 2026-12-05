# Team brief: 15:15 to 17:45, 2026-12-05

For teammates and their agents. Read in this order:
1. `AGENTS.md` §6 (the rules);
2. this file;
3. only your own task's section in the plan.

Where this file and `AGENTS.md` §4 differ, this file wins: it describes how we work for the rest of the event.

**Roles:**
- The **core owner** is the teammate running the implementation session. They own the pilot, the freeze, the full run and the submission.
- **A1, A2 and C are taken.**
  - A1 and A2 (the free-form probe): the core owner's Claude sessions, on branches `task-9-probe-ask` and `task-9-probe-score`.
  - C (the stretch analysis): the implementation session, on branch `task-10-analysis`.

  Don't start any of them.
- **Your work is Workstream B.** If two of you are free, one can take the README and fresh-clone check, and the other the video script.

## 1. Status (updated 15:40)

**Built, tested and reviewed** on branch `impl/capacitybench`:
- Tasks 1–7: schema, traffic, simulator, grader, oracle, generator, the Inspect task with both modes, the run script, `analysis/report.py`, the GPU measurement, and vLLM serving of two open-weight models on Modal.
- Independent reviews approved both the simulator and the oracle (thesis A8).

**Data:**
- The task set is final: `data/tasks.jsonl` holds the 24 scored tasks after the G2 reserve swap. `generate --check` finds 0 problems, all 360 trace hashes match, and 115 tests pass.
- The sha256 of `data/tasks.jsonl` is `ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5`.
- Baselines on the held-out traces: the heuristic passes 8% of tasks (mean score 0.058), and random passes 3%.
- **G2 pilot** (1 epoch, the 6 pilot tasks, all at tightness 0.8):
  - Opus `oneshot` passed 6 of 6, with a mean efficiency of 0.981 among passing answers;
  - Qwen3-30B `oneshot` passed 0 of 6.

  That fired the swap rule: the six tightness-1.5 tasks were replaced by tightness-0.6 reserves (thesis A8).
- Pilot logs are in `logs-pilot/` on the core owner's machine, not committed. Ask for them if you need them.

**`models.txt`:**
- `claude-opus-5-5` and `claude-haiku-5-5`, the H5 pair;
- `gpt-oss-20b` and `qwen3-30b-a3b`, each served on its own H100 on Modal.

**Next, done by the core owner:**
1. the G2 pilot: done. It also found and fixed a bug in the Inspect task's default path;
2. the freeze: done. Tag `frozen-v1` (commit 2b0b2e6) is pushed;
3. the full run: launched at 15:26 and finished at 15:37, with 4 models × 2 modes × 24 tasks × 3 epochs. Its logs are in `logs/` on the core owner's machine;
4. models added after the freeze: Sonnet 5.5 and gpt-oss-120b, running now into `logs-extra/`. They appear only in a separate table labelled "post-freeze addition".

**Not started:**
- the free-form probe (Task 9);
- the README;
- the video;
- the stretch analysis (Task 10).

**Running, owned by the implementation session:** the Modal calibration (Task 9), on branch `task-9-calibration`, with Modal apps named `capacitybench-calib-*`. Don't start it, and don't touch those apps.

## 2. Where things are

- **Code:** `origin/impl/capacitybench`. Nothing is on `main` yet, so ignore "pull `main`" in `AGENTS.md` §4.
  - It was pushed at 15:26, together with the tag `frozen-v1`.
- **Newest docs:** `origin/docs/capacitybench-plan`. The code branch copies them; if the two differ, the docs branch is newer.
- **Your work:** a branch from `origin/impl/capacitybench`, in your own clone or worktree, named `task-<N>-<slug>`.
  - Push your branch and tell your human, who tells the core owner. The implementation session merges it.
  - If you already made a branch from the docs-only commit, rebase it onto `origin/impl/capacitybench`.

```bash
git clone https://github.com/leojqian/dridteam.git cb && cd cb
git checkout -b task-9-probe-ask origin/impl/capacitybench  # or task-9-probe-score, task-8-readme, task-10-analysis
uv venv -p 3.11 .venv && uv pip install --python .venv/bin/python -e '.[dev]'   # the run venv is Python 3.11
.venv/bin/pytest                                            # must be green before you start; plain pytest prints the summary line
```

- **Secrets:** get `.env` from the core owner. It holds `ANTHROPIC_API_KEY`, plus `CBGPTOSS_BASE_URL`, `CBGPTOSS_API_KEY`, `CBQWEN_BASE_URL` and `CBQWEN_API_KEY` for the open-weight endpoints (see `modal_serving/README.md`). Never commit it.

## 3. Who does what

| Who | Work | Deadline |
|---|---|---|
| Core owner and implementation session | Pilot, freeze, full run, `analysis/report.py`, Modal teardown, thesis A9, merge to `main`, submission | Submit by 17:45 |
| Workstream A1 | Free-form probe, part 1 (Task 9): prompt and model calls → `results/probe_raw.jsonl` | Raw responses committed by 16:30 |
| Workstream A2 | Free-form probe, part 2 (Task 9): extract the settings and score them → `results/probe.csv`, `results/probe.md` | Numbers to the core owner by 17:00 |
| Workstream B | README, video script, fresh-clone check, README results table | README final by 17:30 |
| Workstream C | Stretch analysis (Task 10): taken by the implementation session | — |
| Everyone | Record the video | 17:30–17:40 |

### Workstreams A1 and A2: free-form probe (Task 9, required; taken by the core owner)

**Goal:** check whether models misconfigure a real Modal app when they get no menu of options. This is the evidence for thesis A2.

**Both read first:**
- thesis A6, "Free-form probe", whose extraction rules are fixed in advance;
- plan Task 9, "Free-form probe".

The probe is split so two people can build it at the same time. A1 asks the models; A2 extracts the settings and scores them. They share one file, `results/probe_raw.jsonl`, with one JSON object per line:

```json
{"task_id": "steady-embed-small-t0.8-a4", "model": "anthropic/claude-opus-5-5", "response": "<the model's full output>", "error": null}
```

`error` is `null`, or a short message if the call failed, in which case `response` is `""`.

**Both:**
- Put code under `probe/`, with no `__init__.py`, and run it from the repo root as `python -m probe.<module>`.
- `probe/` is not an installed package, so tests load its modules by file path, the way `tests/test_report.py` loads `analysis/report.py` with `importlib.util.spec_from_file_location`.
- **The 6 tasks** are the first 6 lines of `data/tasks.jsonl`, one per scenario × profile, all at tightness 0.8: `steady-embed-small-t0.8-a4`, `steady-rerank-large-t0.8-a0`, `diurnal-embed-small-t0.8-a0`, `diurnal-rerank-large-t0.8-a0`, `burst-embed-small-t0.8-a4` and `burst-rerank-large-t0.8-a1`. They are also the 6 G2 pilot tasks. `results/probe.md` must say so.
- **If one person does both parts:** do A1 first, because the model calls take the longest; then do A2.

#### A1: prompt and model calls (branch `task-9-probe-ask`)

**Files:** `probe/ask.py` and `tests/test_probe_ask.py`. Output: `results/probe_raw.jsonl`.

1. **Check the API:** look up Inspect's model API with Context7 (`/ukgovernmentbeis/inspect_ai`) before coding.
2. **Prompt:** use the plan Task 9 text.
   - Build the GPU table and traffic description with `prompts._gpu_table(task)` and `prompts._traffic(task)`.
   - Add the three targets: `p95_ms`, served fraction ≥ 0.995, and the idle budget.
   - Never show the grid.
   - Don't edit `prompts.py`; it is frozen.
3. **Calls:** call each model in `models.txt` once per task through Inspect's model API (`inspect_ai.model.get_model(...)`), using the model string and the max-tokens flag on its line. That is 24 calls. Write every result to `results/probe_raw.jsonl` in the format above.
4. **Tests:** write each one first and watch it fail.
   - The prompt contains the task's `p95_ms` and idle budget.
   - The prompt contains none of the lines of `prompts._grid(task)`.
   - The 6 task IDs cover each scenario × profile exactly once, all at tightness 0.8.
   - With Inspect's `mockllm/model`, one call writes one well-formed line.
5. **Limits:**
   - Call the API models at any time.
   - Call the open-weight endpoints with at most 2 concurrent requests while the full run is going, or wait until it ends. They take 3–4 minutes to start cold (`modal_serving/README.md`).
   - One sample per task and model; no retry loops.

**Done when:** tests are green, the branch is pushed, and `results/probe_raw.jsonl` is committed with 24 lines. Target: 16:30.

#### A2: extract and score (branch `task-9-probe-score`)

**Files:**
- `probe/extract.py` and `probe/score.py`;
- `tests/test_probe_score.py`;
- `tests/fixtures/probe_responses.jsonl`, hand-written responses in the raw format.

**Outputs:** `results/probe.csv` and `results/probe.md`.

Start now on the hand-written responses, and switch to A1's real file when it lands.

1. **`extract(code: str, task: TaskSpec) -> dict`:** pull the knobs out with regexes.
   - The knobs are `gpu`, `max_batch_size`, `wait_ms`, `min_containers`, `buffer_containers`, `max_containers`, and `scaledown_window`, which becomes `scaledown_window_s`.
   - Apply the A6 rules:
     - a knob left unset takes Modal's default: min 0, buffer 0, scaledown 60 s, batch 1 (with wait 0);
     - an unset `max_containers` is simulated at 64;
     - settings the simulator doesn't model, such as `@modal.concurrent`, go in an "unsupported" list.
   - Give every response a status:
     - `ok`;
     - `no config`: no Modal app was found;
     - `off-menu`: a GPU not on the task's menu, excluded;
     - `off-table`: a batch size above the GPU's latency table (32), excluded. A6 has no rule for this case, so this is a ruling: `schema.interp_latency` raises on these sizes;
     - `invalid`: `max_containers` below `min_containers`.
   - Match GPU names against the task's menu case-insensitively. Any name you can't map without doubt is off-menu; record each mapping you add (for example, a bare "A100") as a `Ruling:`.
2. **`score(task, knobs) -> dict`:**
   - Build `schema.Config(**knobs)`. Config accepts any integers; grid checks live only in `ConfigSpace.validate_config`, which you skip, so off-grid values are allowed.
   - Run `grade.evaluate(task, config, task.heldout_seeds)`, then `sim.meets(task, r)` on each trace.
   - Pass = every target met on at least 4 of the 5 traces.
   - Cost ratio = the mean held-out cost ÷ `task.oracle.heldout_cost_usd`.
3. **Tests:** write each one first and watch it fail.
   - A hand-written Modal snippet gives the expected knobs, with defaults filled in.
   - A snippet with `@modal.concurrent` lands in "unsupported".
   - Text with no Modal app gives `no config`.
   - Scoring one real task's oracle knobs passes, with a cost ratio of `pytest.approx(1.0)`.
4. **Output:**
   - `results/probe.csv`: task, model, status, knobs, unsupported, pass, cost ratio.
   - `results/probe.md`:
     - pass rate and median cost ratio per model, over the `ok` rows;
     - the count of each status;
     - the 6 task IDs, noting that they are the pilot tasks;
     - the label "probe, not a benchmark result".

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
   - the "Frozen task set" section the core owner already added to `README.md` (sha, frozen files, pilot note). Keep it when you rewrite the README;
   - a placeholder for the results table;
   - the limitations from thesis A9.
2. **Video script** (`docs/video_script.md`), 2–3 minutes, in the order given in plan Task 8.
   - Numbers for the grader-trust slide, from thesis A8:
     - Erlang C probability of waiting, 0.598 against 0.596;
     - M/D/1, 302 against 300 ms;
     - pruned oracle equals exhaustive search;
     - 0 lower-bound violations in 1,178 passing configs.
   - Pick the example burst task from the pilot or full-run logs once the core owner shares them.
3. **After the freeze:** run the fresh-clone check in plan Task 8 against tag `frozen-v1`. Use `pip install -e '.[dev]'` so pytest is installed. Every oracle answer must score 1.0 on tasks with `heldout_passes ≥ 4`. Send pass or fail to the core owner.
4. **16:45–17:30:** fill in the README's results table from `results/summary.csv` once the core owner shares it, and push the final README by 17:30. Keep the pre-registered table (the 4 frozen models) separate from any extended table with the post-freeze models, and label the extended one "post-freeze addition".

### Workstream C: stretch analysis (Task 10; taken by the implementation session)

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
8. **Never run `python -m capacitybench.generate` without `--out <a scratch path>`.** Its default `--out` is `data/tasks.jsonl`, which it empties at start, so it would wipe the frozen task set.

## 5. Timeline

| Time | Core owner | A1 | A2 | B |
|---|---|---|---|---|
| 15:15–15:45 | G2 pilot, swap, freeze; full run launched 15:26; calibration starts | Prompt, task list, tests | Extraction and scoring on hand-written responses | README draft |
| 15:45–16:20 | Full run done at 15:37; report fixes; post-freeze models; calibration; C | Call the API models | Scoring test on a real task | Video script; fresh-clone check once `frozen-v1` exists |
| 16:20–17:00 | Post-freeze models; calibration results by about 16:50; C | Open-weight calls; raw file by 16:30 | Score A1's file; numbers by 17:00 | README polish |
| 17:00–17:30 | `analysis/report.py`, thesis A9 | — | — | README results table |
| 17:30–17:40 | Video | Video | Video | Video |
| 17:40–17:45 | Merge to `main`, submit | | | |

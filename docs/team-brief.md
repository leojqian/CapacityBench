# Team brief: 15:15 to 17:45, 2026-12-05

For teammates and their agents. Read in this order:
1. `AGENTS.md` §6 (the rules);
2. this file;
3. only your own task's section in the plan.

Where this file and `AGENTS.md` §4 differ, this file wins: it describes how we work for the rest of the event.

**Roles:**
- The **core owner** is the teammate running the implementation session. They own the pilot, the freeze, the full run and the submission.
- **A1, A2 and C are done** (the free-form probe and the stretch analysis), and merged into `impl/capacitybench`. Don't start any of them.
- **Your work is Workstream B.** If two of you are free, one can take the README and fresh-clone check, and the other the video script.

## 1. Status (updated 16:00)

**Done.** Everything below is on `impl/capacitybench`, and the numbers are in thesis A9.
- **Benchmark:** 24 frozen tasks, tag `frozen-v1` (commit 2b0b2e6). The sha256 of `data/tasks.jsonl` is `ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5`.
- **Full run:** 4 models × 2 modes × 24 tasks × 3 epochs, finished at 15:37. The report is in `results/summary.csv`, `results/paired_diffs.csv` and `results/report_output.txt`, with two figures in `results/fig_*.png`.
- **Mean score, `oneshot` / `loadtest`:**

  | Model | `oneshot` | `loadtest` |
  |---|---|---|
  | Opus | 0.909 | 0.891 |
  | Haiku | 0.424 | 0.627 |
  | gpt-oss-20b | 0.120 | 0.474 |
  | Qwen3-30B | 0.023 | 0.318 |

  95% CIs are in A9.
- **Hypotheses:**
  - H5 is supported in both modes: Opus vs Haiku separate.
  - H1, H2 and H3 are not supported.
  - H4 is supported in 5 of 8 model × mode cells.
  - H6: Opus beats the heuristic, but the heuristic passes only 2 of 24 tasks, so that is a low bar.
- **Post-freeze addition:** Sonnet 5.5 scored 0.734 / 0.828. It goes in a separate table only. gpt-oss-120b is in if it is serving by about 16:15, otherwise dropped.
- **Free-form probe** (`results/probe.md`):
  - Opus passed 4 of 6, Haiku 4 of 5.
  - gpt-oss-20b passed 0 of 2 and Qwen3-30B 0 of 4, at 12–21× the oracle's cost.
  - A second probe build on `origin/task-9-probe-score` (07aeeef, scored on hand-written replies) is not used. Leave it; don't merge it.
- **Calibration on real Modal** (`results/calibration.md`; one trace, one run):
  - 11 of 12 per-target verdicts matched, but the one config near the p95 limit disagreed on p95.
  - Simulated p95 was 10–36% lower than real.
  - Say "a consistency check", never "validated against Modal".
- **Loss attribution and search pattern** (`results/attribution.md`, `results/search_pattern.md`).

**Left:**
- final Modal spend, after teardown;
- the README;
- the video script;
- the fresh-clone check;
- merge to `main` and submit by 17:45.

## 2. Where things are

- **Code:** `origin/impl/capacitybench`. Nothing is on `main` yet, so ignore "pull `main`" in `AGENTS.md` §4.
  - It was pushed at 15:26, together with the tag `frozen-v1`.
- **Newest docs:** `origin/docs/capacitybench-plan`. The code branch copies them; if the two differ, the docs branch is newer.
- **Your work:** a branch from `origin/impl/capacitybench`, in your own clone or worktree, named `task-<N>-<slug>`.
  - Push your branch and tell your human, who tells the core owner. The implementation session merges it.
  - If you already made a branch from the docs-only commit, rebase it onto `origin/impl/capacitybench`.

```bash
git clone https://github.com/leojqian/dridteam.git cb && cd cb
git checkout -b task-8-readme origin/impl/capacitybench
uv venv -p 3.11 .venv && uv pip install --python .venv/bin/python -e '.[dev]'   # the run venv is Python 3.11
.venv/bin/pytest                                            # must be green before you start; plain pytest prints the summary line
```

- **Secrets:** get `.env` from the core owner. It holds `ANTHROPIC_API_KEY`, plus `CBGPTOSS_BASE_URL`, `CBGPTOSS_API_KEY`, `CBQWEN_BASE_URL` and `CBQWEN_API_KEY` for the open-weight endpoints (see `modal_serving/README.md`). Never commit it.

## 3. Who does what

| Who | Work | Deadline |
|---|---|---|
| Core owner and implementation session | Pilot, freeze, full run, `analysis/report.py`, Modal teardown, thesis A9, merge to `main`, submission | Submit by 17:45 |
| Workstreams A1 and A2 | Free-form probe (Task 9): done and merged | — |
| Workstream B | README, video script, fresh-clone check, README results table | README final by 17:30 |
| Workstream C | Stretch analysis (Task 10): done and merged | — |
| Everyone | Record the video | 17:30–17:40 |

### Workstreams A1 and A2: free-form probe (Task 9): done

The probe is merged into `impl/capacitybench`, and its results are in `results/probe.md` and thesis A9. Its extraction rules are in thesis A6.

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
4. **Now, done by 17:30:** fill in the README's results table from `results/summary.csv` (on `origin/impl/capacitybench`) or from thesis A9. Copy numbers exactly. Use the A9 wording for the hypothesis verdicts and the calibration ("one trace, one run", "a consistency check"). In `loadtest`, two Holm-adjusted pairs are 0.062, not ≤ 0.0025: Haiku vs gpt-oss-20b and gpt-oss-20b vs Qwen3-30B. and push the final README by 17:30. Keep the pre-registered table (the 4 frozen models) separate from any extended table with the post-freeze models, and label the extended one "post-freeze addition".

### Workstream C: stretch analysis (Task 10): done

The results are in `results/attribution.md` and `results/search_pattern.md`, and in thesis A9.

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

| Time | Core owner and implementation session | B |
|---|---|---|
| 16:00–16:20 | gpt-oss-120b in or dropped (16:15); extended table to `results/extended/` | README with results; video script |
| 16:20–17:00 | Modal teardown and spend; review the README | Fresh-clone check against `frozen-v1`; push the README branch |
| 17:00–17:30 | Thesis A9 final numbers (spend, 120b) | README final by 17:30 |
| 17:30–17:40 | Video | Video |
| 17:40–17:45 | Merge to `main`, submit | |

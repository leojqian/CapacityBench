# Team brief: 15:15 to 17:45, 2026-12-05

For teammates and their agents. Read in this order:
1. `AGENTS.md` §6 (the rules);
2. this file;
3. only your own task's section in the plan.

Where this file and `AGENTS.md` §4 differ, this file wins: it describes how we work for the rest of the event.

**Roles:**
- The **core owner** is the teammate running the implementation session. They own the pilot, the freeze, the full run and the submission.
- **A1, A2 and C are done** (the free-form probe and the stretch analysis), and merged into `impl/capacitybench`. Don't start any of them.
- **Workstream B (README, video script, fresh-clone check) moved to the implementation session at 16:08.** Don't write a second README. Your work now is the short list in section 3: the Modal-engineer review, then reviewing the README draft, then the video.

## 0. Now (16:40)

- **The repo is public and was renamed to https://github.com/leojqian/CapacityBench** (the old `leojqian/dridteam` URL redirects). `main` equals `impl/capacitybench` (b4786b7). Never commit `.env`, keys or tokens: anything pushed is visible to everyone.
- **Video:** the script is `docs/video_script.md` on `main` (1:46; the limit is 2:00). Record at 17:30.
- **Modal:** every CapacityBench app is already stopped. Don't run `scripts/modal_teardown.sh` or anything else on Modal.
- **Dashboard (optional):** all result files are pushed on `origin/impl/capacitybench` and `main`. Get them with `git fetch origin && git checkout origin/main -- results/`. Build on your own branch, and send it to the core owner to merge before 17:30.
  - Main table: `results/summary.csv`; model pairs: `results/paired_diffs.csv`.
  - Sonnet 5.5 and gpt-oss-120b: `results/extended/summary.csv`. Label them "added after the freeze" and keep them in a separate table.
  - Slowdown test: `results/sensitivity/sensitivity_shifted.csv` and `paired_shifted.csv`. Label it "post hoc". The Opus–Haiku gap there is "no longer detectable", not "Haiku wins".
  - Probe, loss attribution, search pattern, calibration: `results/probe.csv`, `attribution_summary.csv`, `search_pattern.csv`, `calibration_numbers.json`. Call the calibration "a consistency check", never "validated".
- **Rerun:** `bash scripts/reproduce.sh` reproduces the results from a fresh clone (the core owner ran it in 47 s).

## 1. Status (updated 16:10)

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
- **Post-freeze addition:** Sonnet 5.5 scored 0.734 / 0.828. It goes in a separate table only. gpt-oss-120b made the cutoff, and its run started at 16:05.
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

- **Code:** `origin/main`, which now equals `origin/impl/capacitybench`. The tag `frozen-v1` was pushed at 15:26.
- **Newest docs:** `origin/docs/capacitybench-plan`. The code branch copies them; if the two differ, the docs branch is newer.
- **Your work:** a branch from `origin/main`, in your own clone or worktree, named `task-<N>-<slug>`.
  - Push your branch and tell your human, who tells the core owner. The implementation session merges it.
  - If you already made a branch from the docs-only commit, rebase it onto `origin/main`.

```bash
git clone https://github.com/leojqian/CapacityBench.git cb && cd cb   # clones main
git checkout -b task-11-dashboard                           # your own branch, from main
uv venv -p 3.11 .venv && uv pip install --python .venv/bin/python -e '.[dev]'   # the run venv is Python 3.11
.venv/bin/pytest                                            # must be green before you start; plain pytest prints the summary line
```

- **Secrets:** get `.env` from the core owner. It holds `ANTHROPIC_API_KEY`, plus `CBGPTOSS_BASE_URL`, `CBGPTOSS_API_KEY`, `CBQWEN_BASE_URL` and `CBQWEN_API_KEY` for the open-weight endpoints (see `modal_serving/README.md`). Never commit it.

## 3. Who does what

| Who | Work | Deadline |
|---|---|---|
| Core owner and implementation session | Pilot, freeze, full run, `analysis/report.py`, Modal teardown, thesis A9, merge to `main`, submission | Submit by 17:45 |
| Workstreams A1 and A2 | Free-form probe (Task 9): done and merged | — |
| Workstream B | README, video script, fresh-clone check: now done by the implementation session, on branch `task-8-readme` | README draft 17:05 |
| Teammates | 1. Ask a Modal engineer at the event to read thesis A5 "Simulator semantics" (15 minutes; see section 3b). 2. After 17:05, read the README draft on `task-8-readme` and send fixes to the core owner. 3. Record the video at 17:30. | 17:30 |
| Workstream C | Stretch analysis (Task 10): done and merged | — |
| Everyone | Record the video | 17:30–17:40 |

### Workstreams A1 and A2: free-form probe (Task 9): done

The probe is merged into `impl/capacitybench`, and its results are in `results/probe.md` and thesis A9. Its extraction rules are in thesis A6.

### Workstream B: README, video, fresh-clone check (Task 8): moved

The implementation session writes the README and `docs/video_script.md` on branch `task-8-readme`, with a draft at 17:05, and runs the fresh-clone check at 16:50. Don't start a second README. After 17:05, edit on that branch or send changes to the core owner.

### 3b. Modal-engineer review (teammates, now)

Thesis A8 lists this as the open check for "experts would agree on the tasks", which is one of the judging criteria.
1. Find a Modal engineer at the event, and show them thesis A5 "Simulator semantics" (the queue and batching, autoscaler, buffer and billing rules), about one screen.
2. Ask:
   - Does each rule match how Modal behaves?
   - Which rule is furthest off?
3. Write down their answers as said, with their role, not their name, and the time.
4. Send them to the core owner by 17:00. Report only what they said. Our own calibration already found three gaps, so it's fine if they name the same ones: Modal does not route to the most recently idle container, its scale-down timing is not a fixed window, and it keeps buffer containers up through gaps between requests.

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

| Time | Core owner and implementation session | Teammates |
|---|---|---|
| 16:10–16:50 | gpt-oss-120b run; sensitivity analysis; README and video script; fresh-clone check (16:50) | Modal-engineer review |
| 16:50–17:10 | Extended table to `results/extended/`; README draft at 17:05; docs synced into impl at about 17:10 | Send the review notes by 17:00; read the README draft |
| 17:10–17:30 | Modal teardown and spend; thesis A9 final numbers | README fixes to the core owner |
| 17:30–17:40 | Video | Video |
| 17:40–17:45 | Merge to `main`, submit | |

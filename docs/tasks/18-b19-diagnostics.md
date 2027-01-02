# 18: run the registered B1.9 diagnostics on the scored set, and finish two robustness-arm re-solves

**Who:** Claude, for Leo (spec 18 of CapacityBench v2). **Cost:** CPU only, no API or Modal spend. **Branch:** `task-18-b19-diagnostics`, from `v2-integrate` at 105aaaf; PR into `v2-integrate`.

## The problem

- The preregistration registers report-only diagnostics in its "B1.9 Report-only diagnostics" block: "all on `"stability"` seeds; none rejects a task or changes a score". They are:
  - the reliability audit (per-config pass probability with Clopper-Pearson intervals over at least 100 stability seeds, P(at least 4 of 5), and the expected-score ceiling);
  - 10 oracle re-solves (the oracle-cost distribution and the alternative-oracle noise floor);
  - a chance-constrained oracle arm (30 stability seeds, CP 95% lower bound ≥ 0.8);
  - seed-set bootstrap intervals on scores.
- `capacitybench/set_diagnostics.py` implements all four (`reliability_audit`, `resolve_spread`, `chance_constrained_oracle`, `score_intervals`). None of them had been run on the committed 129-task scored set. `results/v2/scored_set_diagnostics.json` holds only the R5 gates.
- The v2 soundness review lists running them as a fix that changes no frozen file (its fixes table, group (a)). The same table asks for the oracle re-solves of two robustness arms, `latall-x1.05` and `shift45`. Those two were skipped because of machine load, so the review reports them as proxy rows only.

## What to build

1. **`analysis/b19_diagnostics.py`** (new). Each B1.9 item calls the registered function at its registered setting:

   | Item | Call | Unit |
   |---|---|---|
   | `audit` | `reliability_audit(task, m=100)` | task |
   | `resolves` | the body of `resolve_spread(task, n=10)`, split by re-solve j (`resolve_one`); `assemble_resolve` puts the rows back together | (task, j) |
   | `cc` | `chance_constrained_oracle(task, n=30, p_min=0.8)` | task |
   | `intervals` | `score_intervals`: each task's score-matrix row is computed with the function itself, and the two-way bootstrap (2000 replicates, seed 0) with the same code over the assembled matrix (`bootstrap_mean`) | task |

   Plus two robustness-arm re-solves (report-only; neither is a registered arm label):
   - `arm-shift45`: `sensitivity._solve_one((task, 45, shift=True, validate=True))`. This is `analysis/sensitivity.py --shift-target` at +45 ms, the registered V2 latency arm's re-solve.
   - `arm-latall-x1.05`: every GPU's latency table × 1.05 (robustness_arms' latency construction, on every GPU). It is re-solved by `robustness_arms.solve_arm`'s method: sensitivity's solver at delta 0, with the validation check.

   A task is kept when its re-solved oracle passes at least 4 of 5 validation seeds. On the kept tasks, the registered baseline configs (`results/v2/search_baselines.csv` through `v2_report.filter_baseline_delta`), held fixed, are re-graded by the grader (`sensitivity._regrade_group`) against the re-solved oracle.
2. **Checkpointing.** One JSON line per unit goes to `results/v2/b19/raw/<item>.jsonl`, appended as each unit finishes. A rerun skips finished units. At the end of each run, the file is rewritten in task-file order; if it is over 1 MB it is stored gzipped with mtime 0 (the audit: 4.4 MB, 108 KB compressed), and a rerun resumes from the compressed file. Records hold no wall time, so the same inputs give the same bytes.
3. **`summarize`** writes, from the raw files only:
   - per-task CSVs (`audit.csv`, `resolves.csv`, `cc.csv`, `latall-x1.05.csv`, `shift45.csv`) and `intervals.csv`;
   - `summary.json` and `summary.md`.

   An item that has not run is absent and is never filled in. For the arms, the summary reports:
   - kept, infeasible and weak counts;
   - re-solved oracles the same as the frozen oracle, or changed;
   - GPU moves;
   - baseline means on the kept tasks against the registered means on all tasks;
   - Kendall τ-a over the 14 competitor baselines (all but `constant` and `sibling`) and over all 16;
   - the largest rank shift;
   - the `template_probe` − `queueing_v2` and `plan_probe` − `queueing_v2` gaps, with a 48-cell cluster t interval (`--slots data/v2/generation_log.jsonl`).
4. **Tests.** `tests/test_b19_diagnostics.py`, on the `tiny_task_with_oracle` fixture (see AC-1).
5. **Records.**
   - A report-only paragraph in thesis A9, labelled not confirmatory.
   - One appended Deviations row in `docs/v2/preregistration.md`, "spec 18 row (a)". It says the diagnostics were run late, when, and that they change no score or task.

## Rulings

- **Intervals run on baselines.** `score_intervals` scores "answers", and no v2b model output exists. So it runs on the registered search baselines and on the frozen oracle config as an answer. The model-answer intervals are left to the scored run, with the same function.
- **The `latall-x1.05` arm.** It is not one of the registered arms, which scale only L40S and/or A100 by 0.9 or 1.1. It is the soundness review's extra arm, built as the registered latency arms are built, and re-solved by the registered method.
- **Both arms are re-solved on every task.** The review's restricted re-solves kept every other task's frozen oracle under a monotone-slowdown assumption. This spec re-solves all 129 tasks, so it needs no such assumption.
- **Splitting the re-solves.** The 10 re-solves are split by j only for checkpointing. `assemble_resolve` equals `resolve_spread` exactly (AC-1).

## Constraints

- No change to any rule-10 frozen file (AGENTS.md section 6). The Deviations table of `docs/v2/preregistration.md` is append-only, as registered.
- At most 6 worker processes, `nice -n 10`, one item at a time. Order: the arm re-solves and the audit (ceiling) first, then `cc`, `intervals` and `resolves`, committing as items finish.
- Fail-fast runs only inside `oracle.solve` and the chance-constrained scan (rule 5). Held-out seeds only grade (rule 14): arms keep a task by its validation seeds, and the B1.9 items simulate only stability seeds (plus the oracle seeds the audit reads for the registered pass rule).

## Acceptance criteria

Run from the worktree root, with `PY` set to the project venv's Python and:

```bash
PT() { env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$PY" -m pytest -q -o addopts="" -p no:cacheprovider "$@"; }
```

| ID | Check | Command | Expected |
|---|---|---|---|
| AC-1 | The new tests pass. They cover: the split re-solves equal `resolve_spread`; the split bootstrap equals `score_intervals`; `latall` scales only the tables; both arms use sensitivity's solver and the grader; units are deterministic; the summaries' counts, means and τ are right on hand-made records; and the CLI resumes after `--limit` to the same bytes as a one-shot run | `PT tests/test_b19_diagnostics.py` | `9 passed` |
| AC-2 | The B1.9 functions still draw only stability seeds (rule 14) | `PT tests/test_set_diagnostics.py -k "stability_seeds or reliability_audit_math or chance_constrained or resolve_spread"` | `4 passed` |
| AC-3 | The registered settings are used | `PYTHONPATH=$PWD $PY -c "import sys;sys.path.insert(0,'analysis');import b19_diagnostics as b;print(b.AUDIT_M,b.RESOLVES_N,b.CC_N,b.CC_P,b.BOOT_N,b.BOOT_SEED)"` | `100 10 30 0.8 2000 0` |
| AC-4 | Every unit ran on the 129 scored tasks | `for f in audit cc intervals arm-shift45 arm-latall-x1.05 resolves; do printf "$f "; r=results/v2/b19/raw/$f.jsonl; if [ -f $r ]; then wc -l < $r; else gzip -dc $r.gz \| wc -l; fi; done` (a finished file over 1 MB is stored as `.jsonl.gz`) | 129 for each item, 1290 for `resolves` |
| AC-5 | The summaries reproduce from the raw records | `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY analysis/b19_diagnostics.py summarize --slots data/v2/generation_log.jsonl && git status --porcelain results/v2/b19` | no output from `git status` |
| AC-6 | No rule-10 frozen file changed | `git diff --name-only origin/v2-integrate...HEAD -- data/v2/tasks.jsonl data/v2/generation_log.jsonl models_v2.txt results/v2/search_baselines.csv capacitybench analysis/v2_report.py analysis/sensitivity.py analysis/robust_regrade.py analysis/calibrate_v1.py analysis/variant_compare.py analysis/report.py analysis/_logs.py analysis/slack.py analysis/profile_settings.py analysis/robustness_arms.py analysis/scored_set_gate.py scripts/run_all.sh modal_serving data/v2/*.json data/measured results/v2/*.json results/v2/tuning docs/tasks/02-tierc-reporting.md docs/tasks/10-frozen-v2.md requirements-lock.txt pyproject.toml` | no output |
| AC-7 | The preregistration changed only by one appended Deviations row | `git diff origin/v2-integrate...HEAD -- docs/v2/preregistration.md \| grep -c '^[-+][^-+]'` and `git diff origin/v2-integrate...HEAD -- docs/v2/preregistration.md \| grep '^+' \| grep -c 'spec 18 row (a)'` | `1` and `1` |
| AC-8 | Thesis A9 records the results as report-only and not confirmatory | `grep -c 'B1.9 report-only diagnostics (spec 18' docs/thesis.md` | `1` |
| AC-9 | No absolute local path in the committed change | `git diff origin/v2-integrate...HEAD \| grep -c '/User[s]/'` (the bracket keeps this line from matching itself) | `0` |
| AC-10 | The full suite is green | `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts= -p no:cacheprovider` | all pass (skips allowed) |

AC-7's first count assumes that other specs' rows, appended on `v2-integrate` in the meantime, arrive through a rebase, so the diff against `origin/v2-integrate` holds only this row.

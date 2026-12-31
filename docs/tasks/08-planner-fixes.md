# 08: fix the planner's cold-start condition (F2)

**Who:** Leo and Claude (decided 2026-12-31). **Cost:** $0: CPU only, no Modal, no LLM. **Size:** a few hours.

Spec 07's check showed that the `queueing_v2` planner scores very low on rerank-std. Its review (`task-07-review`, B1/B4) traced most of that to flaws in `analytic.predict_v2` that predate the gap. This spec fixes one of them, the cold-start condition (F2). The others go to spec 09, after a literature round, because their fixes need a proper batch-service queue model:
- one container carrying the load at large batch (F1);
- the batch-size-1 group;
- the idle-spend prediction.

A first draft of this spec also fixed F1, with a request-level queue. Its independent review showed that model overstates waiting 3–7× wherever bigger batches are cheap, so F1 was dropped from this spec.

## The flaw

`predict_v2` adds the cold start to the p95 only when `min_containers + buffer_containers < n`. In the simulator, a buffer container counts only while at least one request is outstanding: `sim.autoscale` adds `buffer` only `if outstanding` (AGENTS.md rule 4). So between bursts the pool falls to `min_containers`, and the buffer keeps nothing warm. Example: `devg2-burst-t0.8-k3-a4` (min 0, buffer 1, n = 1) is predicted at 121.6 ms but simulates at 1.7–7.3 s, because each burst waits through an 8.6 s cold start.

## The fix, frozen here

This is the whole change to `capacitybench/analytic.py`, at line 264 of the base (6c39f4b):

```diff
-    if mean > 0 and c.min_containers + c.buffer_containers < n:
+    if mean > 0 and c.min_containers < n:  # spec 08 F2: buffer containers count only while a request is outstanding (AGENTS.md rule 4)
```

- After the change, `analytic.py` has sha256 `0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811`. Before, it is `c3e69cc2…e3b4`.
- No other change to `analytic.py`, ever, under this spec. If the check below fails, the fix stays out; any other version needs a new spec.
- The v1 planner `predict` has the same condition (line 38). It stays unchanged: v1's results are final, and it is not a v2 comparator.
- **Known direction of error.** The fix adds a cold term to some burst-kind configs whose base traffic keeps the pool warm. The spec 08 review measured this at 23 of 138 changed configs: "steady" tasks drawn as burst kind, at 7.9–25.6 rps base. A faithful alternative, comparing the pre-burst live count with n, is left to spec 09.

## Adoption: a fidelity check, fixed before it runs

The fix is adopted only if its predictions move toward the simulator's. Scores never decide it.

- **Config sample**, fixed and deterministic. For each task, take the first 20 configs of the feasible head of the base `analytic.ranked_v2(task, 1.1)`: by predicted cost, then grid rank. The tasks are:
  - the 23 dev8 rerank-std and 22 dev8 rerank-deep tasks, from `results/v2/tuning/dev8/tasks.jsonl`;
  - spec 07's 41 devg2 gap tasks, from `results/v2/planner_gap_check/tasks_gap.jsonl`.

  The script asserts these counts: 45 + 41 tasks.
- **Traces:** 5 fresh analysis-only seeds per task, `schema.derive_seed(task_id, "f2check", i)` for i in 0..4. Simulate with `grade.evaluate`: full simulation, `trace_seed = seed`.
- **Changed set:** the sampled configs whose predicted p95 differs between base and fix.
- **Adopt F2 if both of these hold:**
  1. at least half of the changed set fails the p95 target on at least 4 of 5 traces, so the configs F2 newly rejects are mostly real failures;
  2. over the changed set, the median of |log(simulated median p95 ÷ predicted p95)| is lower with the fix than without.

  Otherwise F2 stays out, and the Deviations row says so.
- **Edge cases, decided now:**
  - **Small changed set.** If the changed set has fewer than 20 configs, the decision is `reject`: too few to show the fix moves predictions toward the simulator's.
  - **Infinite values.** An infinite simulated p95 (drops) counts as +inf in both criteria; `np.median` handles it, and a tie in criterion 2 is not "lower".
  - **Base and fix are both finite.** The sample's base predictions are finite by construction, and F2 adds only a finite cold term.
- **Criterion 1 cannot really reject.** The threshold was set knowing the review's 115 of 138 (83%). Criterion 2 is the real test. It isn't direction-free either: F2 only raises predictions, and the base underpredicts. So it passes unless the cold term overshoots by more than the base undershot. The row says both things.
- **Same code apart from the one line.** Run the check, and the diagnostics, on two checkouts that differ only by the frozen diff:
  - "before": 6c39f4b;
  - "after": the commit that applies the diff to 6c39f4b.

  Run them before any merge of specs 03/07 or `v2-integrate` into this branch. `f2_check.json` records both commits and the sha256 of `capacitybench/{analytic,sim,grade,search}.py` in each. The two sets must differ only in `analytic.py`.
- **Cost.** The oracle re-simulated on the `f2check` traces for 86 tasks dominates. Expect under an hour at 10 workers. A `--limit N` smoke run writes to `results/v2/planner_fixes/smoke/`.
- **Exposure, disclosed in the row.** These parties have already seen results on these tasks:
  - The spec's author saw spec 07's numbers and its review's per-task failure analysis.
  - The spec 08 review computed post-fix scores on devg2, dev8 and v1 validation seeds, plus the 115-of-138 figure on two seeds.

  The traces here are fresh. Namespace `devg3` stays unseen; it is reserved for the gap check's re-run after spec 09.

## Why it matters, and what else moves

- The planner is the confirmatory comparator for V4. F2 also changes `analytic.ranked_v2`, which `search.plan_probe_search` walks (`capacitybench/search.py:246`). So `plan_probe` changes too. That baseline is a candidate for B*, the V3 comparator (preregistration line 71).
- **Two tuned values were set on the unfixed planner, and both stay as they are:** `PLANNER_MARGIN` = 1.1 and `DELTA_STAR` = 0.0 (preregistration line 701). Re-tuning either is the owner's decision. The diagnostics show how far the fix moves their basis.
- No scored task has been drawn, so this is a dated, disclosed amendment made before any data exist, like spec 03's finding 3.
- Spec 07's provisional V1 decision stays provisional. The gap check re-runs once, after spec 09, on `devg3`.

## Diagnostics (reported, never decisive)

`analysis/planner_f2_check.py` writes `results/v2/planner_fixes/f2_check.json` and `.md`, covering:
1. the fidelity check above, with its decision;
2. `queueing_v2` and `plan_probe` on the 24 v1 tasks, before and after, graded as `analysis/calibrate_v1.py` grades them.
   - Cover the whole `calibrate_v1.MARGINS` sweep, with `plan_probe` at δ* = 0.0, so the owner can see how the fix moves the margin's basis.
   - Grading uses the held-out seeds of the v1 tasks, which are already scored and public. AGENTS.md rule 14 allows it, with `calibrate_v1.py` as the precedent.
   - The comment at `analytic.py:64` ("tuned on v1 only … frozen") stays as it is, because no other change is allowed. The Deviations row carries the correction instead.
3. `queueing_v2` on the dev8 rerank-std and rerank-deep tasks and on the devg2 gap tasks, before and after, on the `f2check` traces, scored `pass × min(1, oracle cost ÷ choice cost)` with the oracle re-simulated on the same traces.

"Before" and "after" both come from temporary worktrees: at 6c39f4b, and at the fix commit on top of it. The script runs each by path and reads its output back. `plan_probe` needs the whole package, so loading the base `analytic.py` side by side won't do. Never edit history to produce them. Remove the temporary worktrees afterwards.

## Branch and gate

- Branch `task-08-planner-fixes`, from the tip of `task-07-planner-gap-check` (6c39f4b). Don't rebase; merge later commits in.
- **Gate:** `analytic.py` is registered by hash in Addenda 4 and 5, and locked while tier (c) runs. Open the PR, into `v2-integrate`, only after:
  - the tier (c) results commit is on `origin/v2-integrate` (AC-0);
  - specs 03 and 07 have merged.
- The only file changed under `capacitybench/` is `analytic.py`, and only by the diff above. Nothing under `data/`, `modal_profiling/` or `scripts/` changes. Generation never imports `analytic`, so committed tasks and prompts are unaffected.
- Test first: the new test must fail on the base (AC-2).
- One appended Deviations row in `docs/v2/preregistration.md`. It covers:
  - the diff and the new sha256;
  - the fidelity check's outcome and numbers;
  - the diagnostics;
  - the effect on `plan_probe`;
  - the margin and δ* left at their tuned values;
  - the exposure note.

  Never edit an earlier row. No absolute local paths in committed files.

## Acceptance criteria

In the commands:
- **`PY`** is the project venv's Python (AGENTS.md section 8). Every Python command runs from the worktree root as `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY ...`.
- **`PT`** stands for `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider`.
- **`OWN`** is `origin/v2-integrate...HEAD` (three dots). Run AC-5 and AC-7 after specs 03 and 07 have merged and `v2-integrate` has been merged into this branch.

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-0 | The tier (c) results are committed before the PR opens | see the commands below the table | `1` or more |
| AC-1 | The fix: on a burst fixture with `min_containers` 0, `buffer_containers` 1, n = 1 and a cold start over the 5% share, the predicted p95 includes the cold start; with `min_containers` ≥ n it does not | PT `tests/test_analytic.py -k "cold and buffer"` | at least 1 passed, 0 failed |
| AC-2 | The new test fails on the base: it fails, not errors, so it may use only fixtures that exist at 6c39f4b | see the commands below the table | at least 1 failed, 0 errors |
| AC-3 | `analytic.py` is exactly the frozen fix | `shasum -a 256 capacitybench/analytic.py` | `0038c794…1811` |
| AC-4 | The check wrote its decision, and the decision is the rule's output (recomputed from the stored values), on two checkouts that differ only in `analytic.py` | see the commands below the table | `True True`, then the decision |
| AC-5 | Only this task's files change (`tests/conftest.py` only if a shared fixture is added) | `git diff --name-only OWN` | only `docs/tasks/08-planner-fixes.md`, `capacitybench/analytic.py`, `tests/test_analytic.py`, `analysis/planner_f2_check.py`, `tests/test_planner_f2_check.py`, `docs/v2/preregistration.md`, and paths under `results/v2/planner_fixes/` |
| AC-6 | Committed task data and default prompts unchanged | `git diff --stat OWN -- data/`, and PT `tests/test_prompts_v2.py tests/test_v1_golden.py` | no output; 0 failed |
| AC-7 | One Deviations row added, none edited, and it names the new hash | see the commands below the table | `1`, `0`, `1` |
| AC-8 | Full suite green | PT | 0 failed |

**On `reject`**, revert the diff and the new F2 test in one follow-up commit. Keep the check script, its own tests and its results. Then:
- AC-1 is not run;
- AC-3 expects `c3e69cc2…e3b4`;
- AC-7's third command expects `0`, and the row records the rejection;
- AC-8 still expects 0 failed.

AC-0:

```bash
git fetch -q origin && git log origin/v2-integrate --format=%s | grep -c '^data(v2): tier (c) results'
```

AC-2:

```bash
D=$(mktemp -d) && git worktree add -q "$D/base" 6c39f4b && cp tests/test_analytic.py "$D/base/tests/" && (cd "$D/base" && env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider tests/test_analytic.py -k "cold and buffer"); git worktree remove --force "$D/base"
```

AC-4:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "import json;d=json.load(open('results/v2/planner_fixes/f2_check.json'));ok=d['n_changed']>=20 and d['fail_share']>=0.5 and d['median_abs_log_fix']<d['median_abs_log_base'];h=d['hashes'];same=all(h['before'][f]==h['after'][f] for f in ('sim.py','grade.py','search.py')) and h['before']['analytic.py']!=h['after']['analytic.py'];print((d['decision']=='adopt')==ok, same);print(d['decision'], d['n_changed'], d['fail_share'], d['median_abs_log_base'], d['median_abs_log_fix'])"
```

AC-7:

```bash
git diff OWN -- docs/v2/preregistration.md | grep -c '^+| '
git diff OWN -- docs/v2/preregistration.md | grep -c '^-| '
git diff OWN -- docs/v2/preregistration.md | grep '^+| ' | grep -c 0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811
```

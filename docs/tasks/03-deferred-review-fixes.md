# 03: the review fixes that had to wait for the tier (c) test

**Who:** Leo and Claude (decided 2026-12-30). **Cost:** $0, no Modal. **Size:** about a day.

The review of PR #6 found five bugs in files that were locked while the tier (c) test ran (spec 01, table "Findings"). This task fixes them. Write and test the code now, on its own branch; open the pull request only once the test's results are committed (AC-0).

## Why it matters

Finding 1 is the important one. The scored v2 task set is drawn with `generate_v2.slot_is_low_rate`, so if the bug is still there when the set is drawn and tagged `frozen-v2`, it is frozen in for good. It must land before Task 6 of `docs/superpowers/plans/2026-12-23-capacitybench-v2-redesign.md` freezes the generator. The other four are small correctness fixes.

## Branch and gate

- Branch `task-03-deferred-review-fixes`, from the tip of `v2-teammate-tasks` (or whatever branch carries this spec). Don't rebase it onto later commits; merge them in instead.
- **Gate:** the tier (c) results commit is on `v2-integrate` before you open the PR (AC-0). Until then the files below are locked by their sha256 in `docs/v2/preregistration.md`, and changing them on `v2-integrate` would break the test's record.
- `capacitybench/schema.py` is also a frozen-v1 file (AGENTS.md rule 10). The A9 bullet in `docs/thesis.md` that discloses PR #6's frozen-v1 changes must name this change too.

## The fixes

| # | Bug (from spec 01) | Where | What "fixed" means |
| --- | --- | --- | --- |
| 1 | `slot_is_low_rate` keys the low-rate branch on the attempt's tightness. When an attempt is loosened (attempt 30 carries `t1.5` instead of `t0.8`), it takes the sibling slot's branch: 36 of 96 v2b (slot, looser level) pairs flip | `capacitybench/generate_v2.py:498-502`; the key comes from `generate.Slot.task_id` | The branch is decided once per slot (its own tightness and index), and every attempt of that slot, loosened or not, gets the same branch. Burst slots stay "high" |
| 2 | `prompts_v2.render` never describes a `handler_model` | `capacitybench/prompts_v2.py:212-214` | When `task.handler_model` is set, the prompt carries one sentence describing it, in the style of `_gap_line`. No profile has one today, so default prompts don't change by a byte |
| 3 | `analytic` and `generate_v2` helpers ignore the gap and handler models | `analytic.predict_v2`, `effective_batch`, `_on_demand`; `generate_v2._need`, `unit_rps`, `reference_configs_v2` | Each either uses the models or says in its docstring why it may ignore them (for example, the helper only orders candidates and the simulator decides). Your call, recorded as a `Ruling:` |
| 7 | `analytic._eff_wait` adds the re-arm delay R whenever `wait_ms > 0`, even at `max_batch_size == 1`, where every batch is full at once and the simulator never adds R | `capacitybench/analytic.py:78-81`; compare `sim.py:317-326` | At `max_batch_size == 1`, `_eff_wait` adds no R |
| 8 | `TaskSpec.rearm_ms` accepts -5 and NaN | `capacitybench/schema.py:240` | Negative, NaN and infinite values raise a validation error; `None` and values ≥ 0 still load |
| 9 | For a v2 task with a non-blocking overhead, the agent is told every p95 (target and `load_test`) is end to end, so its `predicted_p95_ms` is end to end, but the v1 scorer that v2 reuses (`inspect_task.capacity_scorer` → `grade.grade`, `p95_rel_error=_rel_err(ans.predicted_p95_ms, mean_p95)`) compares it with the simulated p95, which has no overhead. Example: overhead 63.9 ms, an exact forecast of 463.9 against a simulated 400 is stored as `p95_rel_error` 0.16 instead of 0. Only the calibration metadata is skewed, never pass/fail, efficiency or score | `capacitybench/inspect_task_v2.py` (task scorer); the cause is in `grade.py:136` and `inspect_task.py:160-191`, both frozen-v1 and left untouched: committed v1 and v2 tasks look the same to `grade` (same profiles, `nonblocking_overhead_ms` None on both), so a fix there would change v1 results | The v2 task has its own scorer, named `capacity_scorer` like v1's, that grades the answer with `predicted_p95_ms` less `served_overhead_ms(spec)` (the overhead `load_test_v2` and the prompt add), so `p95_rel_error` compares like with like. `Score.answer` stays the agent's text and the metadata gains `p95_overhead_ms`; everything else is as the v1 scorer produces it. With no prediction, no overhead or an unparseable answer the Score is v1's. The v1 task's scorer is unchanged |

Finding 9 was added on 2026-12-31, with the owner's approval, after `/code-review` of the `v2-integrate` branch.

## Rules

- Test first: write each test, watch it fail, then fix.
- Committed data must not change: `data/tasks.jsonl`, `data/v2/tasks.jsonl` and `data/v2/generation_log.jsonl` stay byte-identical (AC-6).
- Locked-file changes need one appended row in the Deviations table of `docs/v2/preregistration.md`: what changed, why, and the new sha256 of each changed file. Never edit an earlier row.
- Minimum code. No refactors of nearby code.

## Acceptance criteria

`PT='PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD .venv/bin/python -m pytest -q -o addopts="" -p no:cacheprovider'`

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-0 | The tier (c) results are committed before the PR opens | `git fetch -q origin && git log origin/v2-integrate --format=%s \| grep -c '^data(v2): tier (c) results'` (subject lines only: a body that mentions "tier (c) results" must not count) | `1` or more |
| AC-1 | Finding 1 fixed: remove the `xfail` marker from the existing test, and it passes | `$PT "tests/test_generate_v2.py::test_low_rate_branch_fixed_across_loosened_attempts"` | `1 passed` |
| AC-2 | Finding 2 | `$PT tests/test_prompts_v2.py -k handler_model` | at least 1 passed, 0 failed |
| AC-3 | Finding 7 | `$PT tests/test_analytic.py -k "eff_wait and batch_one"` | at least 1 passed, 0 failed |
| AC-4 | Finding 8 | `$PT tests/test_schema.py -k "rearm_ms and invalid"` | at least 1 passed, 0 failed |
| AC-5 | Finding 3: a ruling for each helper | `git log --format=%B origin/v2-integrate..HEAD \| grep -c '^Ruling:'` | `1` or more |
| AC-6 | Committed data unchanged | `.venv/bin/python -m capacitybench.generate --check data/tasks.jsonl \| shasum -a 256` and the same for `data/v2/tasks.jsonl` | `5cc63f699ff9f7d45f3484ece0f23e68c7744977a0def9492b04259582fd1f88` and `dbb4291c325305cd2eb763675df9182f08c05b38c3df7b599839894065a1312c` |
| AC-7 | Default prompts unchanged | `$PT tests/test_prompts_v2.py tests/test_v1_golden.py` | all pass |
| AC-8 | Disclosed | `git diff origin/v2-integrate -- docs/v2/preregistration.md \| grep -c '^+| '` and `grep -c 'rearm_ms' docs/thesis.md` | `1`, and `1` or more |
| AC-9 | Full suite | `$PT` | 0 failed; name the command and the counts in the PR |
| AC-10 | Finding 9 | `$PT tests/test_prompts_v2.py -k overhead_p95_rel_error` | at least 1 passed, 0 failed |

## Hand-back

Open a PR into `v2-integrate` after AC-0 holds, listing each `Ruling:` and the AC results. Leo reviews and merges.

# 04: make GPU test runs survive Modal taking a GPU back

**Who:** Leo and Claude (decided 2026-12-30). **Cost:** $0, no Modal (a fake `modal` command stands in). **Size:** one to two days.

## The problem

During the tier (c) test, two things cost us whole sessions and money:

1. **The shutdown script can't stop a busy app.** `scripts/modal_teardown.sh:16` runs `"$MODAL" app stop "$id"`. The current Modal CLI asks for confirmation when the app still has running containers and, with no terminal attached, gives up. The runner's check (`abort.check_apps_stopped`) then finds the app alive and stops the session. Each time, someone had to run `modal app stop -y <id>` by hand.
2. **A preempted run waits out its whole time limit.** When Modal takes a GPU back, it restarts the function on another machine and prints `Container terminated due to preemption` in the child's output. The runner only reads that output at the end (`runner.py:979`, `subprocess.run(..., capture_output=True, timeout=item_wall_limit_s(...))`). So it waits until the time limit fires (about 53 minutes for an L40S run), books the item's full budget as spent, and re-raises, which ends the session (`runner.py:981-988`). The item is then retried next session.

## What to build

1. **Teardown:** `app stop` gets `-y` (`modal app stop --help` lists `-y, --yes  Run without pausing for confirmation`). Keep everything else in the script the same.
2. **Early preemption handling** in `runner._run_session`, for registered validation items (`it.registered`):
   - Read the child's output as it arrives (for example `subprocess.Popen` with line reads), keeping the same wall limit and the same saved log.
   - On the line `Container terminated due to preemption`: stop the child, stop that item's Modal app with `modal app stop -y`, record the item as excluded with the existing reason `container_change` (`specs.B18A_REASONS`), and **carry on with the next item** instead of ending the session. The existing replace-once rule then applies as it does today.
   - Book `min(budget_i, elapsed_s × _wall_rate(it))` instead of the full budget. `_wall_rate` is dollars per second of wall time, and wall time includes queueing, so this stays an upper bound.
   - Anything else (the time limit, Ctrl-C) behaves exactly as today.
3. **Unknown cost after a failed child** (added 2026-12-31 with the owner's approval, after `/code-review` of `v2-integrate`). In `runner._run_session`, a child that printed no `CB_COST_USD` line was booked at the plan's estimate (`it.cost_usd()`), while the wall-limit and Ctrl-C branch books the item's worst case `budget_i` (1.5 × estimate + 0.05) for the same unknown spend. A child that billed most of its budget and then died before its final print would book only about 2/3 of what it may have billed, so the tier (c) and total caps would read low. (It did not happen in the tier (c) run: every failed child printed its cost.) Fix: when no `CB_COST_USD` line is found, charge and book `budget_i`. A child that printed a cost line books that cost, as before.

## Branch, gate and registration

- Branch `task-04-modal-run-robustness`, from the branch carrying this spec.
- `runner.py`, `specs.py` and `scripts/modal_teardown.sh` are locked by sha256 for the tier (c) test. Open the PR only after the tier (c) results are committed (AC-0).
- This changes how future runs exclude and book items. Before any future run uses it, that run's pre-registration must describe it. In your PR, append one Deviations row to `docs/v2/preregistration.md` that says what changed and lists the new sha256 of each changed file. Never edit earlier rows.
- No real Modal calls in tests. Use a fake `modal` on `PATH` (the existing tests `test_teardown_script_failure_aborts` and `test_teardown_ignores_sigterm_and_sighup` in `tests/test_modal_profiling.py` show how) and a fake child process that prints the preemption line.
- Test install and shell scripts with a temporary `HOME`.

## Acceptance criteria

`PT='PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD .venv/bin/python -m pytest -q -o addopts="" -p no:cacheprovider'`

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-0 | The tier (c) results are committed before the PR opens | `git fetch -q origin && git log origin/v2-integrate --format=%s \| grep -c '^data(v2): tier (c) results'` (subject lines only: a body that mentions "tier (c) results" must not count) | `1` or more |
| AC-1 | Teardown passes `-y` | `grep -c 'app stop -y' scripts/modal_teardown.sh` | `1` |
| AC-2 | A fake `modal` that refuses `app stop` without `-y` is stopped | `$PT tests/test_modal_profiling.py -k "teardown and yes"` | at least 1 passed, 0 failed |
| AC-3 | A child that prints the preemption line is stopped early, excluded as `container_change`, and the session goes on to the next item | `$PT tests/test_modal_profiling.py -k "preemption and continues"` | at least 1 passed, 0 failed |
| AC-4 | The early stop books `min(budget, elapsed × rate)`, never more than the budget | `$PT tests/test_modal_profiling.py -k "preemption and booking"` | at least 1 passed, 0 failed |
| AC-5 | The time limit and Ctrl-C still book the full budget and end the session | `$PT tests/test_modal_profiling.py -k "wall_limit or interrupt"` | 0 failed |
| AC-6 | Registered | `git diff origin/v2-integrate -- docs/v2/preregistration.md \| grep -c '^+| '` | `1` |
| AC-7 | Unknown cost books the worst case (item 3, added 2026-12-31) | `$PT tests/test_modal_profiling.py -k unknown_cost` | at least 1 passed, 0 failed |
| AC-8 | Full suite | `$PT` | 0 failed; name the command and the counts in the PR |

## Hand-back

Open a PR into `v2-integrate` after AC-0 holds, with your rulings (`Ruling: <what> — <why>` in commit messages) and the AC results. Leo reviews and merges.

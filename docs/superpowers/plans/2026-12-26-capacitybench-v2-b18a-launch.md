# B1.8a Launch Command Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Write the launch command `run_plan.py --b18a`, plus the guards that `docs/v2/preregistration.md` B1.8a addendum 2, items 1 and 7, require before the owner can set `B18A_READY = True`.

**Architecture:** Almost all of the B1.8a session logic already lives in `modal_profiling/runner.py`: `run_plan`, `b18a_queue`, `record_b18a_stop`, `analyse_b18a` and the replacements. This plan adds four things:
- a CLI mode that builds the registered plan;
- a per-item check against the $60 cap that writes a `budget` stop;
- B1.8a stop checks at session start;
- storing the top-up decision.

It also adds two guards to the manual entrypoint and a GPU-name check at probe time. A rehearsal test then drives the whole flow, planned run through top-up, with a fake Modal `run`.

**Tech Stack:** Python 3.11, numpy 2.4.6 (pinned), pytest. Modal is never called.

**Spec:** `docs/v2/preregistration.md` section 3.2, "B1.8a addendum 2":
- item 1: exclusions, budget enforcement, replace-once, run order;
- item 7: code guard.

Also binding: the validation-run prerequisites research report (docs/research/2026-12-25-validation-run-prerequisites/), and the ledger's READY-flip preconditions (a)–(f) in `.superpowers/sdd/2026-12-25-capacitybench-v2-validation-prerequisites/progress.md`.

## Global Constraints

- No Modal calls, no deploys. `specs.B18A_READY` stays `False`. Tests monkeypatch it to `True` where needed.
- The rules don't change. This plan implements registered rules only:
  - $60 B1.8a cap (`specs.B18A_BUDGET_USD`) on every billed B1.8a item, replacements and top-up included;
  - $15 session cap (`specs.SESSION_CAP_USD`);
  - $110 total cap (`specs.TOTAL_CAP_USD`);
  - replace once;
  - round-robin run order T4, L4, L40S, A100-40GB, A10 (`plan.B18A_GPU_ORDER`);
  - wrong_gpu by whole-token name match (`validate.gpu_name_matches`); a missing name is flagged, not excluded;
  - the top-up is decided once and runs only after the owner's go-ahead at its exact cost.
- Booked cost of one B1.8a item = `it.cost_usd()`, the price-sheet cost at 1700 billed seconds. B1.8a billed spend = max(ledger totals of the sessions named `b18a` and `b18a-topup`, booked cost of every B1.8a container with stored phase records), plus the current session's spend so far (final-review C1(c); exclusion stubs count 0). It also feeds the stored top-up decision's `spent_usd`.
- numpy 2.4.6 pinned. scipy is not installed; don't add it. No new dependencies.
- The repo is public: no absolute local paths, usernames or emails in committed files. A `git grep` for absolute local paths (home directories, the system temp folder, the owner's user name) shows nothing new.
- Test command: `PYTHONPATH=$PWD <venv>/bin/python -m pytest -q -o addopts=""`. The full suite passes.
- Commits end with a blank line and `Claude-Session: https://claude.ai/code/session_015aWRaByQgLxcxCoHX1EFFc`.

## Review Focus

1. **A crash between storing records and running `post_checks`.** The next `run_plan --b18a` must run the stop checks (analysis errors, NONEQUIV on 2+ GPUs) before it buys anything.
2. **A session that can't afford the next B1.8a item.** The session ends there. It must not skip that item and run a later one, which would break run order and let container indices fall out of order.
3. **A top-up decision made twice with different spend.** The first decision is stored; a later session reads it and never re-decides.
4. **An A100-40GB request that lands on an 80 GB host.** Excluded at probe time as wrong_gpu, replaced once. It never counts toward the runtime-failure stop, and it books only the probe's GPU time.
5. **Manual `modal run ...::validate` after a stop, or without `--container-index`, once READY is True.** Refused before any spend.

---

### Task 1: The launch CLI and B1.8a session control in the runner

**Files:**
- Modify: `modal_profiling/run_plan.py`, `modal_profiling/runner.py`
- Test: `tests/test_modal_profiling.py`, or the existing B1.8a runner test file if one exists (follow its fixtures)

**Interfaces:**
- Consumes:
  - `P.b18a_plan()`, `P.b18a_topup_plan(topup)`;
  - `V.topup_plan(doc, power_json, budget_usd, spent_usd)`, `V.STOP_KEY`, `V.TOPUP_KEY`;
  - `runner.record_b18a_stop`, `runner.analyse_b18a`, `runner.ledger_session_total`.
- Produces:
  - `runner.b18a_spent_usd(ledger, session_spent=0.0, measured=None) -> float`: max(ledger totals of `b18a` and `b18a-topup`, `runner.b18a_stored_usd(measured)`, the booked cost of every B1.8a container with stored phase records), plus `session_spent`. `measured` defaults to the primary measured file next to the ledger. (Final-review C1(c); the first version summed the ledger only.)
  - `runner.b18a_budget_ok(it, spent_usd) -> bool`: `spent_usd + it.cost_usd() <= S.B18A_BUDGET_USD`.
  - `runner.b18a_stop_checks(path) -> None`: the B1.8a part of `post_checks`, moved out unchanged. It covers the analysis-error stop and the NONEQUIV abort, with their stop records, and raises `A.AbortRule`. `post_checks` calls it.
  - `runner.record_b18a_topup(path, decision) -> None`: stores `decision` under `V.TOPUP_KEY` under the file lock, the same way `record_b18a_stop` does. If one is already stored, it keeps the stored one.
  - `run_plan.py --b18a [--topup] --budget-usd X [--dry-run]`.

- [ ] **Step 1: Write the failing tests.** They use a fake `run` and a temp `out_dir`, with `S.B18A_READY` monkeypatched to True.
  - `test_b18a_budget_stop`:
    - Ledger holds $59.00 under `b18a`; the next item's `cost_usd()` is > $1.
    - `run_plan` raises `P.BudgetExceeded`.
    - The measured file then holds `V.STOP_KEY` with `reason == "budget"`.
    - The fake `run` was never called for that item.
  - `test_b18a_budget_counts_session_spend`: same check with the ledger at $50 and $9.50 spent earlier in this session.
  - `test_b18a_session_shortfall_ends_session_in_order`:
    - The session has less than `b18a_min_budget_usd` left for item n.
    - No later item runs, and no skip record is written for item n.
    - A new session's first launched item is item n.
  - `test_b18a_start_runs_stop_checks`:
    - Seed the measured file with B1.8a records for 2 containers with analysis errors, and no stop record. This simulates a crash before `post_checks`.
    - `run_plan` raises `A.AbortRule` before calling `run`, and writes a stop with `reason == "analysis_errors"`.
    - Repeat for NONEQUIV on 2 GPUs (`reason == "nonequiv_abort"`).
  - `test_item_done_requires_660s`: a B1.8a record pair with `duration_s` ≠ `S.B18A_PHASE_S` → `item_done` is False.
  - `test_topup_decision_persisted_once`:
    - All planned containers are done, there's no stop, and the decision is due.
    - After `run_plan`, the file holds `V.TOPUP_KEY` whose `spent_usd` equals ledger plus session spend.
    - A second `run_plan --b18a` does not change it.
  - `test_topup_requires_stored_runs_decision`:
    - `--topup` with no stored decision, or with one whose `runs` is False → `SystemExit` or RuntimeError naming the reason.
    - With `runs: True`, the plan items equal `P.b18a_topup_plan(stored)`.
  - `test_b18a_cli_dry_run`: `main(["--b18a", "--budget-usd", "15", "--dry-run"])` prints the remaining items' estimate, the B1.8a spend so far and the $60 headroom, and calls nothing.
- [ ] **Step 2: Run them and see each fail for the expected reason.**
- [ ] **Step 3: Implement.**
  - **In `run_plan`, for B1.8a items:**
    - Right after the existing `_refuse_after_b18a_stop` per item, check `b18a_budget_ok(it, b18a_spent_usd(ledger, guard.spent_usd - guard.session_spent_at_start))`. On failure: `record_b18a_stop(path, {"reason": "budget", "gpu": it.gpu, "container_index": it.container_index, "spent_usd": ..., "item_usd": it.cost_usd(), "cap_usd": S.B18A_BUDGET_USD})`, then raise `P.BudgetExceeded`.
    - When `need > guard.remaining_usd()` for a B1.8a item: log it and `break`. Write no `record_skip`, and don't `continue`.
  - **At start,** after the existing `analyse_b18a`, call `b18a_stop_checks(path)` when the file exists, then `_refuse_after_b18a_stop(out_dir)`.
  - **When the queue empties** with `plan.planned_k` and no stop:
    - If `TOPUP_KEY` isn't stored, compute `V.topup_plan(doc, None, None, b18a_spent_usd(...))`.
    - When it is `decided`, `record_b18a_topup` it and log the cost, plus "running it needs the owner's go-ahead: run_plan --b18a --topup".
  - **`item_done` for B1.8a** also requires `duration_s == S.B18A_PHASE_S` on the records it counts.
  - **`run_plan.py --b18a`:**
    - Builds `P.b18a_plan()`, or with `--topup`, `P.b18a_topup_plan(stored)`.
    - Always resumes. Refuses any other mode flag alongside it. Out dir is `runner.MEASURED_DIR`.
    - `--budget-usd` stays capped at the session cap by the existing guard.
    - No `Plan.split`: a session ends when the next item doesn't fit.
- [ ] **Step 4: Run the tests and the full suite; all pass.**
- [ ] **Step 5: Commit:** `feat(v2): run_plan --b18a launch command: $60 budget stop, in-order session end, start-of-run stop checks, stored top-up decision, 660 s item_done`.

### Task 2: Entrypoint guards and the probe-time GPU check

**Files:**
- Modify: `modal_profiling/profile_modal.py` (`validate` entrypoint), `modal_profiling/runner.py` (marker classification), `modal_profiling/specs.py` (marker constant)
- Test: `tests/test_modal_profiling.py`, or the file holding the existing entrypoint stub tests

**Interfaces:**
- Consumes: Task 1's `b18a_spent_usd`, `b18a_budget_ok`, `_refuse_after_b18a_stop`, and `V.gpu_name_matches`.
- Produces: `S.B18A_WRONG_GPU_MARKER = "CB_B18A_WRONG_GPU="`.

- [ ] **Step 1: Write the failing tests.** Stub the Modal objects the way existing entrypoint tests do.
  - `test_validate_refuses_legacy_when_ready`: READY True and `container_index=-1` → RuntimeError before any Modal call.
  - `test_validate_refuses_after_stop`: READY True and the measured file holds `STOP_KEY` → RuntimeError before any Modal call.
  - `test_validate_refuses_over_b18a_cap`: the ledger's B1.8a spend + `plan.b18a_item(GPU, ci).cost_usd()` > $60 → RuntimeError before any Modal call.
  - `test_probe_wrong_gpu_marker`:
    - The probe reply's `fp_before.name` is "NVIDIA A100 80GB PCIe" for GPU A100-40GB.
    - The entrypoint prints `B18A_WRONG_GPU_MARKER`, books only the probe's GPU time (from `t_enter`, plus `BOOT_S`), raises, and never calls the driver.
    - A missing name proceeds.
  - `test_runner_classifies_wrong_gpu`:
    - Child output carries the marker and rc ≠ 0.
    - The container is recorded excluded with reason `wrong_gpu`, and one replacement is queued.
    - It doesn't count toward `B18A_RUNTIME_FAILURE_STOP`.
    - The marker is checked before the schedule, phase and probe markers.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - **In `validate`,** after the READY check, when READY:
    - refuse `container_index < 0`;
    - call `runner._refuse_after_b18a_stop(out_dir)`;
    - check the cap with the ledger at `CB_LEDGER`, or the out dir's ledger.
  - **After `model_ok(probe)`,** for B1.8a:
    - if the name is present and `not V.gpu_name_matches(GPU, name)`, print the marker with JSON `{name, region, container_id}`;
    - charge as in the model-mismatch branch, then raise.
  - **In the runner's failure branch,** test the marker first → `record_b18a_exclusion(it, "wrong_gpu", detail, out_dir)`, then `continue`. Don't touch `failures`.
- [ ] **Step 4: Run the tests and the full suite; all pass.**
- [ ] **Step 5: Commit:** `feat(v2): validate entrypoint refuses legacy runs, stopped files and over-cap items; wrong_gpu at probe time`.

### Task 3: Rehearsal and the owner's run sheet

**Files:**
- Create: `tests/test_b18a_rehearsal.py`
- Modify: `modal_profiling/README.md` (run sheet), `docs/v2/preregistration.md` (a dated Deviations row and the "as of this addendum" sentences in items 1 and 7)

- [ ] **Step 1: Write the rehearsal tests.**
  - **Setup.** READY monkeypatched True; temp `out_dir`. A fake `run` writes synthetic B1.8a records through the real `merge_measurement`, and prints the entrypoint's cost line and markers. Reuse the synthetic-record builders from the existing Task 2–6 tests; don't write new simulators.
  - **`test_rehearsal_pass_path`:**
    - The planned plan (k 13/6/5/4/4) runs across sessions at $15 each.
    - Sessions end in order, and replacements follow their GPU's planned containers.
    - The top-up decision is stored once. `--topup` runs exactly the stored items.
    - The final `condition_verdicts` come from the stored file.
    - Total booked B1.8a spend stays ≤ $60.
  - **`test_rehearsal_crash_resume`:**
    - The fake `run` raises `KeyboardInterrupt` after writing a container's records.
    - The next session neither rebuys that container nor skips the stop checks.
  - **`test_rehearsal_budget_stop`:**
    - Every planned container is replaced once, which pushes spend toward the ~$74.81 worst case.
    - Spend stops at ≤ $60 with a `budget` stop.
    - Conditions short of planned k are FAIL `stopped_short`.
  - **`test_rehearsal_wrong_gpu_a100`:** one A100 container returns the marker; it is replaced once, and the plan continues.
- [ ] **Step 2: Run them.** If one fails, fix the code in the task that owns it, as a separate commit naming the test.
- [ ] **Step 3: Write the run sheet.** In `modal_profiling/README.md`, give the owner's exact commands, each costing nothing until READY is True:
  - the dry run;
  - `python -m modal_profiling.run_plan --b18a --budget-usd 15`, repeated until it reports the queue empty;
  - reading the stored top-up decision and its cost;
  - `--topup`, after the go-ahead;
  - `scripts/modal_teardown.sh` and `modal app list` after each session.

  State the expected cost: $37.40 planned, at most $60 including replacements and top-up, and at least 3 sessions.
- [ ] **Step 4: Update the preregistration.** In `docs/v2/preregistration.md`, re-read before editing and edit surgically:
  - Replace the "as of this addendum ... the launch command is not yet written" sentences in items 1 and 7 with a dated pointer to the implementing commits.
  - Add one Deviations row dated 2026-12-26 that marks this as an implementation note with no rule change. It lists:
    - the session ending in order when an item doesn't fit (it implements the registered run order);
    - wrong_gpu decided at probe time (same rule, earlier and cheaper);
    - the stored top-up decision;
    - the start-of-run stop checks.

  Also say that 1 of 5 stored primary-model A100-40GB sweep containers reported an 80 GB host although `A100-40GB` was requested explicitly.
- [ ] **Step 5: Run the full suite and the path grep; commit:** `test(v2): B1.8a rehearsal with a fake Modal run; owner run sheet; prereg implementation note`.

## Owner steps after this plan (not tasks)

1. **Readiness switch.** Review, then set `B18A_READY = True` in a reviewed commit that names the commits closing each prerequisite (prereg item 7).
2. **Go-ahead for the planned design,** $37.40 at the price sheet. It covers the planned stage's replacements, each at its booked price-sheet cost (1700 billed s), within the $60 cap (owner decision, 2026-12-26); sessions don't pause before a replacement. A top-up needs its own go-ahead at its stored cost (point 3), and that go-ahead covers the top-up's replacements.
3. **Any top-up** gets its own go-ahead, at the cost the stored decision shows. It covers that top-up's replacements, within the $60 cap.

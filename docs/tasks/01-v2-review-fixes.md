# 01: PR #6 review fixes that touch no locked file

Branch `v2-review-fixes`, off `v2-integrate` at 57742bb. Two commits by others have since landed on this branch: 8905dd2 (tier (c) cap raise; `modal_profiling/specs.py` and `README.md` re-hashed in its Deviations row) and 4e7094a (Addendum 6, which registers `docs/tasks/02-tierc-reporting.md`). Spec 02 is being implemented on the same branch now, and **spec 01 is implemented after spec 02 lands**, including spec 02's code-registration row. `BASE` is the tip of `v2-review-fixes` when the controller dispatches spec 01, and the dispatch records it. Every acceptance criterion is relative to `BASE`. At the start of the work, refresh the locked list from the preregistration as it stands at `BASE` (any file registered after 4e7094a, such as spec 02's code, joins it), and re-record AC-C2 if `generate.py` or anything under `data/` changed since 4e7094a.

## Constraints

- **Locked files.** A file is locked if `docs/v2/preregistration.md` registers its sha256 in Addendum 4 or Addendum 5. Registered data files are locked too. A tier (c) validation run is executing from another checkout, and the run's analysis checks these hashes. No locked file may change in this task.
  - The list below is the union of Addendum 4 items 2–3 and Addendum 5 items 10–11, updated by the 2026-12-30 cap-raise Deviations row (8905dd2: new `specs.py` and `README.md` hashes) and Addendum 6 (`docs/tasks/02-tierc-reporting.md`).
  - All 26 hashes match at 4e7094a. Files registered after 4e7094a are added at `BASE` (see the top of this file).

  ```locked-sha256
  7a3efab99e263adfceb7c9a7807ae936283e6740bc4c3151ad741809f17e56d8  .gitignore
  c80ba9d405a4875c17d3f63064e202bfc5ad5dcfa1954c35c321cfee2e79eda0  analysis/rebuild_tiers.py
  05fe111f0836e89496fd4478e3027a93d2f090823ca75b3ab141505427a574dd  analysis/tierc_analysis.py
  99b0fcab910f9af3879ded3c0876a7da6b1927602a4f1afd57b8c36477ccb89a  capacitybench/analytic.py
  68489827cf6fec07add09aec2ea9a04e73f91db6f38efd2fb27b98f4267588f2  capacitybench/generate_v2.py
  03ab970e70ba11787d6876a8ddb7a68c7e78456f4c58c5b6c74cb261c5d13485  capacitybench/prompts_v2.py
  c9c7b6517d1abb9645db65d488164715cea5e698ea8b8e2c7234a8b7c04bfd51  capacitybench/prompts.py
  fa5e175ddb6042fd01b42c183f4972ba59e733510adc6c2d251d5371d8284e2c  capacitybench/schema.py
  82e1fe957b50e216f95b798da9a00092341a3ad3eb2f61f30128b221f9dff567  capacitybench/sim.py
  42412270a6d59591cb7175537d19f7415dc2d66862e6b780eac81bdf847eda02  data/measured/bge-reranker-v2-m3.json
  8331cab4f8d36f3b65f6c3f2e71c4301b86ea9561398d232ecb846c1410a5c3b  data/measured/rearm_probe_design4.json
  f47302681385d207b098dc304a61eb110d0c16dcd5efbe70d078b0707e0d7e15  data/v2/profiles_measured.json
  ff8806a4183d02bfe5d595181d98afe64d0c4002dab64e8ada19c18aed76feaf  data/v2/profiles_rebuilt.json
  d2631d677fc94c299cc4a91adaa19fc69586a889b2e5239642600549bcc22911  docs/tasks/02-tierc-reporting.md
  8cf1d387291d8f1e921457349f27c0a7bba87c8801b2a0cc6c4b4fb94a9a20d2  modal_profiling/abort.py
  5a292c145345bf1d005340ef55f9d5f51e8e774e6ee502120884572827f042b7  modal_profiling/build_profiles.py
  44465904f0d9af91edc44d86e62d6ce5783e0589d0c27472fb2b206ad7b2063e  modal_profiling/inrun_rebuild.py
  995d3fda9c77a1e7307982ba260edcf2f6d388764682ab4678f9ac4383c02955  modal_profiling/plan.py
  f156f4874cdf5be1c14a466878fd3b382abee143a807bc231eb0f2434d38d7cd  modal_profiling/profile_modal.py
  5ec958b1ae8dc44a18ec4e1490ebc79d6e34c4841428444c4713bd960275e0d6  modal_profiling/README.md
  2d231bdc8c7793cd5862a7d197d346a7188727db9d114cc614ffe8cd2b57f0fd  modal_profiling/run_plan.py
  fc9aae33aa33968639f7b9aadfb6de36722ff8117dd27fa1f6ec983b2776ef04  modal_profiling/runner.py
  f526bed0524436c8ac0e747b48947caa0b6758a433b84de98de6a5d4799ba513  modal_profiling/specs.py
  122bbd1a9b4a01cefe2f72f83f41d7ef4fdbd155d0e9cf29f6fe6e31526d355e  modal_profiling/tierc.py
  b04c07ff5126d391393765b5848d3e33ba28f07c99b718632cb8550d151ae535  modal_profiling/validate.py
  e0024ae240cc7705b0a35ced3a28a60d22d9ad4b4d7d1f25e4c307f693f39865  scripts/modal_teardown.sh
  ```

  Nothing under `data/` changes either. That covers every other file in `data/measured/` and the committed `data/v2/tasks.jsonl` and `data/v2/generation_log.jsonl`.
- **No Modal and no network spend.** Never edit the checkout that is running the validation.
- **The repo is public.** No changed file may contain a local absolute path.
- **frozen-v1 and frozen-v2.** Three of the files changed here are on the frozen-v2 list (AGENTS.md rule 10): `capacitybench/generate.py`, `capacitybench/inspect_task_v2.py` and `docs/v2/preregistration.md`; the preregistration changes only by an appended Deviations row. `frozen-v2` is not tagged yet (`git tag -l 'frozen-v2*'` prints nothing), so they may still change. `grade.py` is frozen-v1 and is **not** changed here.

In the commands, `PY` is the project venv's Python (AGENTS.md section 8). Every Python command runs as `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY ...` from the worktree root. `PT` stands for `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider`. `BASE` is defined at the top of this file.

## Verdicts

| # | Finding | Verdict | In this task |
|---|---|---|---|
| 1 | `generate_v2.slot_is_low_rate` key keeps the attempt's tightness | CONFIRMED (code); committed data unaffected | Deferred: `generate_v2.py` is locked. **Fix D** records the deadline and pins the bug with a strict xfail |
| 2 | `prompts_v2.render` omits `handler_model` | CONFIRMED, latent (no profile has a handler model) | Deferred: `prompts_v2.py` is locked |
| 3 | `analytic` and `generate_v2` helpers ignore gap and handler models | CONFIRMED | Deferred: locked files |
| 4 | Thesis A9 does not disclose PR #6's frozen-v1 changes | CONFIRMED | **Fix A** |
| 5 | v2b cell map refuses the committed Amendment A log | PARTLY: reproduced, but the refusal is deliberate | No change; redesign plan Task 7 resolves it |
| 6a | `grade._check_tables` skips seeds with no `gap_sha256` | NOT A DEFECT (by design) | No change |
| 6b | v2 `load_test` never checks the dev seed's table hash | CONFIRMED, latent on committed data | **Fix B** |
| 6c | `generate.check` skips the dev seed's gap hash | CONFIRMED, latent on committed data | **Fix C** |
| 7 | `analytic._eff_wait` adds R at `max_batch_size == 1` | CONFIRMED | Deferred: `analytic.py` is locked |
| 8 | `TaskSpec.rearm_ms` accepts negative and NaN | CONFIRMED | Deferred: `schema.py` is locked |

Every fix is also recorded in **Fix E**, a Deviations row.

## Fix A: disclose the frozen-v1 changes in thesis A9 (finding 4)

**Evidence.**
- `git diff --stat frozen-v1 57742bb` over the frozen-v1 files of rule 10 lists:
  - `capacitybench/grade.py` (24 lines), `schema.py` (107), `sim.py` (100) and `traffic.py` (71);
  - `pyproject.toml` (1), which is already on `main` and disclosed.
- `docs/thesis.md` A9 discloses only `pyproject.toml` (line 661). `grep -n "traffic.py\|grade.py" docs/thesis.md` prints nothing.
- The change list was checked against `git diff main...57742bb -- capacitybench/{schema,traffic,sim,grade}.py`.
  - Commits: c723583 (traffic, schema), a358a07 (sim, schema, grade), 0f5afa3, 3173e40, b643f64, ba0907f (sim, schema), 964b646.
  - The `derive_seed` hunk changes only its docstring.
- Scope of each piece of v1 evidence:
  - `data/tasks.jsonl` is unchanged since `frozen-v1`: `git diff --stat frozen-v1 57742bb -- data/tasks.jsonl` is empty.
  - Its 360 trace hashes were computed at `frozen-v1`. `generate --check` still matches them all, which covers `traffic.py`.
  - `tests/test_v1_guard.py` regrades the 24 frozen oracles (each must pass with score 1). It also regrades the naive, over-provision and heuristic baselines against the GradeResults stored in `data/tasks.jsonl` at `frozen-v1` (line 7). It does not regrade the random baseline.
  - `tests/test_v1_golden.py` digests cover the first 3 tasks only. They were recorded at 7d8a39c (2026-12-24 15:13), which is *after* the `traffic.py` change c723583 (14:14) and *before* the gap/handler (a358a07), routing (0f5afa3) and re-arm (ba0907f) changes. So they prove nothing before vs after for `traffic.py`.

**Change.** In `docs/thesis.md` A9, add one bullet directly after the `pyproject.toml` bullet, following its pattern. Write it as **one line**, as that bullet is, so that AC-A3 can check it with `grep`. Draft text:

> - **`capacitybench/{schema,traffic,sim,grade}.py` changed after `frozen-v1`, for the v2 study** (PR #6; the full change is `git diff frozen-v1 frozen-v2 -- capacitybench/{schema,traffic,sim,grade}.py`). `traffic.py` gained optional sub-second steady modes (`TrafficSpec.subsecond`). `sim.py` gained an optional per-container gap and handler factor (`gap_model`, `handler_model`, drawn from tables keyed by the trace seed), the re-arm extra `rearm_ms`, and a report-only `routing="random"` diagnostic; grading always uses `"mru"`. `schema.py` gained `SubsecondSpec`, `GapModel`, `HandlerModel` and the optional `TaskSpec` fields `gap_model`, `handler_model`, `gap_sha256`, `nonblocking_overhead_ms` and `rearm_ms`; the `derive_seed` docstring now names the roles "realism" and "stability" (the function is unchanged). `grade.py`: `evaluate` passes each seed to the simulator as `trace_seed` and checks its gap/handler table hash, and `grade` refuses a model task that is missing a held-out table hash. Every addition is off when its field is unset, and unset keys are dropped when a task is serialised. The checks that v1 is unaffected: `data/tasks.jsonl` is unchanged since `frozen-v1`; `generate --check` matches all 360 trace hashes stored at `frozen-v1` (this covers `traffic.py`); `tests/test_v1_guard.py` regrades all 24 frozen oracles, each passing with score 1, and the naive, over-provision and heuristic baselines match their GradeResults stored at `frozen-v1` field for field (the random baseline is not regraded); `tests/test_v1_golden.py` matches simulation, grade and lower-bound digests on the first 3 tasks, recorded at 7d8a39c, after the `traffic.py` change and before the gap/handler, routing and re-arm changes. AGENTS.md rule 10 requires the team's agreement and a new tag for this change; the tag is `frozen-v2`, and the change was approved on [approval: YYYY-MM-DD and by whom, supplied by the owner].

**Approval placeholder.** The implementer must not fill in the approval; they ask the owner for the date and the approver. Until the owner supplies them, the literal `[approval: ...]` stays in the file, AC-A3 fails, and the PR says it must not be merged. AGENTS.md section 9 applies: re-read `docs/thesis.md` right before the edit and change it surgically. No plan file mirrors the `pyproject.toml` bullet, so no plan edit is needed for Fix A.

**Test.** None: this is documentation. The facts it cites are checked by AC-A2.

## Fix B: v2 `load_test` checks the dev seed's table hash (finding 6b)

**Evidence.**
- `capacitybench/inspect_task_v2.py:64-65` simulates the dev trace with `sim.simulate(..., trace_seed=spec.dev_seed)` and checks no hash.
- Generation stores the dev seed's gap hash for every model task (`generate_v2.py:615-618`; asserted by `tests/test_generate_v2.py:823`).
- The dev seed has no trace hash, by v1 design: `generate.trace_hashes` covers oracle, held-out and validation seeds only (`generate.py:136-138`). Adding one would change stored records, so the trace itself is not checked.
- The gap is latent on committed data: no committed `.json` or `.jsonl` carries `gap_sha256`. It becomes live for the v2b draw, where `data/v2/profiles_rebuilt.json` gives `rerank-std` a `gap_model`.

**Change.** In `capacitybench/inspect_task_v2.py`, function `_load_test`, add these checks after the budget check and before `st.set(CALLS_KEY, used + 1)`:
1. If `grade._has_models(spec)` and `spec.dev_seed not in spec.gap_sha256`, raise `grade.TraceMismatchError` with a message that names the task and the dev seed.
2. Then call `grade._check_tables(spec, spec.dev_seed)`. It raises `TraceMismatchError` on a mismatch, and returns at once for a task without a model.

`grade` is the module already bound in `_load_test` (`_v1._grade()`). Nothing else changes. A task without a model therefore gets byte-identical output: the check draws no random numbers.

**Ruling: a mismatch raises `grade.TraceMismatchError` (by that class name) instead of returning an error JSON.**
- What the raise does: in Inspect (inspect_ai 0.3.295), a `RuntimeError` subclass raised in a tool is not turned into a tool error. The agent never sees it, and the sample errors. `scripts/run_all.sh:43` runs `--no-fail-on-error --retry-on-error=3`, so the sample is retried and then recorded as errored.
- How the analysis catches it: both log loaders match the class name and refuse the whole analysis (`analysis/report.py:61-62` and `120-123`, `analysis/_logs.py:96-97`). The exception must be `grade.TraceMismatchError` for this path to fire.
- Why not an error JSON: the agent would keep running on wrong tables, and the sample would be scored.
- Cost: up to 4 attempts per affected sample spend API tokens before the error is recorded.
- Alternative not chosen: a load-time check in `capacitybench()` would fail before any spend. No committed task has a model, so it is not needed now, and `_load_test` is the one place that simulates the dev trace.
- The counter assertion in the test pins only the ordering. The sample dies on the raise, and a retry starts with a fresh store.

**Failing-first test.** Add `tests/test_prompts_v2.py::test_v2_load_test_refuses_dev_seed_table_mismatch`. Build the task, store and `run` helper the way `test_v2_load_test_uses_dev_seed` does. Use `tiny_task_with_oracle` with `gap_model=GapModel()` and `handler_model=HandlerModel()`, and assert:
- with `gap_sha256 = {dev_seed: sim.model_tables_sha256(t, dev_seed)}`, the call returns JSON with `calls_remaining == 7`;
- with `gap_sha256 = {dev_seed: "0" * 64}`, `pytest.raises(grade.TraceMismatchError, match=str(t.dev_seed))`, and the store's `CALLS_KEY` is still 0;
- with `gap_sha256 = {}` (dev seed missing), the same `raises` and the same unchanged counter.

Run it before applying the change: it fails, because nothing raises.

**Existing test to update.** `test_v2_load_test_uses_dev_seed[True]` builds a model task with an empty `gap_sha256`, so it would now raise. Give it `gap_sha256={t.dev_seed: sim.model_tables_sha256(t, t.dev_seed)}`, computed on the copy that carries the models. Every assertion stays.

**Effect on committed data:** none. No committed task has a model.

## Fix C: `generate.check` verifies the dev seed's gap hash (finding 6c)

**Evidence.** The gap-hash loop at `capacitybench/generate.py:687` iterates `[*t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds]`, while generation has stored the dev seed's hash since the first model-task commit (0f5afa3). Committed task files have no model tasks, so the loop does not run on them, and nothing parses its summary line.

**Change.** In `capacitybench/generate.py`, function `check`, make the gap-hash loop iterate `[t.dev_seed, *t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds]`. The trace-hash loop (line 671) does not change, because no dev trace hash is stored.

**Failing-first test.** Add `tests/test_generate_v2.py::test_check_verifies_dev_seed_gap_sha256`. Build a model task as `test_check_verifies_gap_sha256` does, with `good` holding all 16 seeds (dev included), and assert:
- with `good`, no output line contains "gap hash mismatch" or "no gap hash", and one line reads `gap-hash check: 16 seeds match; 0 missing or mismatched`;
- with `good` minus the dev seed, a line contains "no gap hash" and `str(t.dev_seed)`;
- with `good` and the dev seed's hash set to `"0" * 64`, a line contains "gap hash mismatch" and `str(t.dev_seed)`.

Run it before applying the change: it fails, because the summary reads 15 seeds and the dev seed is never examined.

**Existing test to update.** In `test_check_verifies_gap_sha256`, `good` omits the dev seed, so its first assertion would now fail. Add the dev seed to `seeds` there. Every assertion stays, and the test becomes stricter.

**Effect on committed data:** none. The `--check` output for both committed task files must be byte-identical before and after. AC-C2 checks this, as a regression guard only: no committed task has a model, so it cannot exercise Fix C.

## Fix D: record the finding-1 deadline and pin the bug (finding 1, deferred)

**Why.** Of the deferred findings, only finding 1 would freeze a real bug into `frozen-v2`, because the v2b scored set is drawn with `slot_is_low_rate`. It must be fixed before Task 6 of the redesign plan freezes the generator. Task 6's tuning rounds draw through `sample_task_v2`, which calls `slot_is_low_rate` (`generate_v2.py:606`). Its freeze rule (item 6 and Step 6, a round with `all_pass`) is measured on the branch map that finding 1 corrupts, and `V2B_SEED` is not yet frozen. A fix after the freeze would draw the scored set under a different branch map from the one the passing round was measured on. The deadline must therefore be written where Task 6's executor will read it, with a pointer in Task 7. The suite should also carry a test that fails until the bug is fixed.

**Change 1.** Task 6 ("Development-seed tuning harness and the recorded tuning log") and Task 7 ("Draw the scored set once, verify, archive Amendment A") are defined in `docs/superpowers/plans/2026-12-23-capacitybench-v2-redesign.md`, at lines 464 and 530 at 4e7094a. Add two lines.

In Task 6, directly before `- [ ] **Step 6: Freeze commit.**`, add:

> **Blocked by finding 1 of `docs/tasks/01-v2-review-fixes.md`:** `generate_v2.slot_is_low_rate` keys the low-rate branch on the attempt's tightness, so a loosened attempt takes the sibling slot's branch (36 of 96 v2b slot/level pairs flip). The tuning rounds draw through it (`sample_task_v2`). Fix it under its own Deviations row, and remove the strict xfail on `tests/test_generate_v2.py::test_low_rate_branch_fixed_across_loosened_attempts`, before the freeze. Only rounds run after the fix, and their confirmation draws, count toward item 6.

In Task 7, at the top, before `**Files:**`, add:

> **Blocked by finding 1 of `docs/tasks/01-v2-review-fixes.md`:** see the note before Task 6 Step 6. Do not draw the set unless the fix landed before the freeze.

Re-read the plan right before the edit (AGENTS.md section 9). The thesis needs no matching change, because the thesis does not describe Tasks 6 and 7.

**Change 2.** Add to `tests/test_generate_v2.py` (`gen` and `g2` are imported there as in the existing tests):

```python
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="finding 1 (docs/tasks/01-v2-review-fixes.md): slot_is_low_rate keys on the "
                   "attempt's tightness; the fix needs generate_v2.py, locked until the tier (c) analysis")
def test_low_rate_branch_fixed_across_loosened_attempts():
    """Built on Slot.task_id, so it uses the IDs generation really produces (a loosened attempt carries the looser
    tightness), unlike test_branch_fixed_per_slot_not_per_attempt."""
    for s in g2.main_slots_v2b():
        if s.scenario == "burst":  # always "high"
            continue
        low = g2.slot_is_low_rate(s.task_id(0))
        for level in range(1, len(s.levels)):
            assert g2.slot_is_low_rate(s.task_id(level * gen.MAX_ATTEMPTS)) == low, s.name
```

Today it reports `1 xfailed`; this was checked on a scratch copy of this exact test against 57742bb, with and without `raises=AssertionError`. `raises=AssertionError` means an import or signature break shows as a failure, not as an expected failure. When finding 1 is fixed, the test passes, `strict=True` turns that into a failure, and whoever fixes it must remove the mark. If the fix changes `slot_is_low_rate`'s signature, the test's calls change with it. Its assertion, that the branch is the same at every level of a slot, stays.

## Fix E: a Deviations row in the preregistration (change log)

**Why.** The project records each code-review fix wave as a Deviations row in `docs/v2/preregistration.md`. The precedent is the 2026-12-28 row "Code-review fixes on PR #6", at line 926. That file is not locked: its hash is registered nowhere.

**Change.** Append one row at the end of the Deviations table (the table ends the file; at 4e7094a that is line 995, and at `BASE` it may be later, after spec 02's rows). Use the date of the commit and this form:

> | <date> | **PR #6 review fixes (spec 01, `docs/tasks/01-v2-review-fixes.md`).** (1) `inspect_task_v2._load_test` refuses a model task whose dev-seed gap/handler table hash is missing or wrong, raising `grade.TraceMismatchError`. Ruling: it raises rather than returning an error to the agent, so the sample errors and `analysis/report.py` and `analysis/_logs.py` refuse the analysis by name; a retried sample may spend up to 4 attempts first. (2) `generate.check` also verifies the dev seed's gap hash. (3) Thesis A9 discloses the frozen-v1 changes to `capacitybench/{schema,traffic,sim,grade}.py` (AGENTS.md rule 10). (4) Deferred, because each needs a file locked by Addendum 4 or 5: finding 1 (`generate_v2.slot_is_low_rate` keys on the attempt's tightness; must be fixed before redesign Task 6 freezes the generator, because the tuning rounds draw through it; pinned by a strict xfail; plan Tasks 6 and 7 carry the blocker), finding 2 (`prompts_v2.render` does not describe `handler_model`; before any profile gains one), finding 3 (analytic and generation helpers ignore gap and handler models), finding 7 (`analytic._eff_wait` adds R at batch size 1) and finding 8 (`TaskSpec.rearm_ms` accepts negative and NaN); 3, 7 and 8 after the tier (c) analysis. The finding-8 fix changes `schema.py`, a frozen-v1 file, again, and must update the A9 bullet of (3) in the same commit. | Each code fix has a test that failed before it (`tests/test_prompts_v2.py`, `tests/test_generate_v2.py`). No committed task carries a model, so no committed data or `generate --check` output changes. No locked file changed. Tier (c) results [did / did not] exist when this row was written (Addendum 6 item 0). No v2 scored-task model output was seen. |

Fill in the tier (c) clause from the facts at commit time. If any row is appended after `BASE` (the tier (c) results row, spec 02's code-registration row or any other), rebase, append after it, and run AC-E1 against the new base.

## Not fixed here, with reasons

- **Finding 1 (deferred; must be fixed before redesign Task 6 freezes the generator; Fix D records this).**
  - The bug: `Slot.task_id(a)` carries the tightness of the attempt's level (`generate.py:398-411`; levels loosen after 15 rejected attempts). `slot_is_low_rate` (`generate_v2.py:498-502`) strips only `-a<attempt>`, so a loosened attempt draws its branch from the sibling slot's key.
  - Its size: over `generate_v2.main_slots_v2b()`, 36 of the 96 (non-burst slot, looser level) pairs flip the branch. Burst slots are always "high", and full task IDs and rngs never collide.
  - Committed data: the Amendment A files (b1cd27f, 2026-12-22) predate `slot_is_low_rate` (f54acf1, 2026-12-23), and `check` never calls it. So neither committed data nor `--check` output can change.
  - Why it waits: the fix needs `generate_v2.py` (locked), plus a slot key passed from `generate._run_attempt`. Changing `Slot.task_id` instead would change task IDs and seeds.
  - Test gap: the existing `test_branch_fixed_per_slot_not_per_attempt` uses IDs like `...-t0.8-k{i}-a44`, which `Slot.task_id` never produces, so it cannot catch the bug.
- **Finding 2 (deferred).** Adding a handler sentence needs `prompts_v2.py` (locked). It is latent: no `handler_model` key exists in `data/profiles.json`, `data/v2/profiles.json`, `profiles_measured.json` or `profiles_rebuilt.json`. It must be fixed before any profile gains one.
- **Findings 3, 7, 8 (deferred until after the tier (c) analysis).** Each needs `analytic.py`, `generate_v2.py` or `schema.py`.
  - 7: on a v2 task with R = 61.3, B = 1 and W = 20, `_eff_wait` (`analytic.py:78-81`) returns 81.3. The simulator executes a batch at once when `len(batch) >= B` (`sim.py:317-326`), so it adds no R.
  - 8: `TaskSpec.model_validate` accepts `rearm_ms` of -5.0 and NaN. Its fix changes `schema.py` (frozen-v1) again, so it must update the Fix A bullet in thesis A9 in the same commit; so must the finding-7 fix if it touches a frozen-v1 file.
- **Finding 5 (no change).** Every `load_slots` caller passes `base=V2B_SLOT_BASE` (`search.py:395`, `set_diagnostics.py:425`, `v2_report.py:1777`, `variant_compare.py:118`, `tune_v2.py:137`). So `search --slots`, `v2_report` (`main`, `subset_ids_v2`) and `variant_compare` (default `--slots`) refuse the committed log, naming it "from another design" (`slots.py:17-30`, `v2_report.py:1717-1720`). That is the designed guard against silently re-clustering a stale log. The committed log is Amendment A (101 accepted rows, slot_index 200–295). Redesign plan Task 7 moves it to `data/v2/superseded/` and commits the v2b log (400–495). Pointing the tools at 200/24 would mis-cluster the v2b set, and auto-detecting the base would be a speculative refactor.
- **Finding 6a (no change).** `grade()` already refuses a model task that is missing any held-out gap hash (`grade.py:114-117`). `evaluate` is called on purpose with unregistered seeds: the `set_diagnostics` stability seeds (`set_diagnostics.py:241,329,335`) and the `analysis/robust_regrade.py` robust seeds (line 56). A strict `_check_tables` would break both on model tasks. The skip mirrors `_trace`, which skips seeds that have no trace hash.

## Acceptance criteria

Each criterion names the command that checks it and the output that passes. For AC-B1, AC-C1 and AC-D1, the "before" run is the TDD step: run the new test before applying the fix, and quote its output in the PR.

| ID | Criterion | Command | Pass |
|---|---|---|---|
| AC-B1 | Fix B test fails before, passes after | `$PT "tests/test_prompts_v2.py::test_v2_load_test_refuses_dev_seed_table_mismatch"` | before the fix: `1 failed`; after: `1 passed` |
| AC-B2 | v2 load_test tests pass | `$PT tests/test_prompts_v2.py` | 0 failed |
| AC-C1 | Fix C test fails before, passes after | `$PT "tests/test_generate_v2.py::test_check_verifies_dev_seed_gap_sha256" "tests/test_generate_v2.py::test_check_verifies_gap_sha256"` | before the fix: the new test fails; after: `2 passed` |
| AC-C2 | `--check` output on committed data unchanged (regression guard; cannot exercise Fix C) | `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m capacitybench.generate --check data/tasks.jsonl \| shasum -a 256`, and the same for `data/v2/tasks.jsonl` | `5cc63f699ff9f7d45f3484ece0f23e68c7744977a0def9492b04259582fd1f88` and `dbb4291c325305cd2eb763675df9182f08c05b38c3df7b599839894065a1312c` (recorded at 57742bb and again at 4e7094a) |
| AC-D1 | Finding 1 pinned | `$PT "tests/test_generate_v2.py::test_low_rate_branch_fixed_across_loosened_attempts"` | `1 xfailed` |
| AC-D2 | Blocker before Task 6's freeze, pointer in Task 7 | `awk '/^### Task 6:/{f=1} /Step 6: Freeze commit/{f=0} f' docs/superpowers/plans/2026-12-23-capacitybench-v2-redesign.md \| grep -c 'Blocked by finding 1'` and `awk '/^### Task 7:/{f=1} /^### Task 8:/{f=0} f' docs/superpowers/plans/2026-12-23-capacitybench-v2-redesign.md \| grep -c 'Blocked by finding 1'` | `1` and `1` |
| AC-A1 | A9 names the four files | `grep -c 'capacitybench/{schema,traffic,sim,grade}.py. changed after .frozen-v1.' docs/thesis.md` | `1` |
| AC-A2 | v1 evidence the bullet cites still holds | `$PT tests/test_v1_golden.py tests/test_v1_guard.py`; `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m capacitybench.generate --check data/tasks.jsonl \| grep 'trace-hash check'`; `git diff --stat frozen-v1 -- data/tasks.jsonl` | 0 failed; `trace-hash check: 360 traces match; 0 missing or mismatched`; empty |
| AC-A3 | The owner's approval is filled in (fails while the placeholder remains) | `grep -c '\[approval:' docs/thesis.md` and `grep 'capacitybench/{schema,traffic,sim,grade}.py. changed after .frozen-v1.' docs/thesis.md \| grep -cE 'approved on 20[0-9]{2}-[0-9]{2}-[0-9]{2}'` | `0` and `1` |
| AC-E1 | The preregistration gained exactly one appended row | `git diff --numstat $BASE -- docs/v2/preregistration.md`; `head -n $(git show $BASE:docs/v2/preregistration.md \| wc -l) docs/v2/preregistration.md \| shasum -a 256` against `git show $BASE:docs/v2/preregistration.md \| shasum -a 256`; `tail -n 1 docs/v2/preregistration.md \| grep -c 'PR #6 review fixes (spec 01'` | `1	0	docs/v2/preregistration.md`; the two hashes equal; `1` |
| AC-1 | Full suite green | `$PT`, at `BASE` before any change and again after | after: the `BASE` passed count plus 2, the `BASE` skipped count, the `BASE` xfailed count plus 1, and 0 failed, 0 errors (for reference: 1204 passed, 3 skipped at 57742bb; 4e7094a collects the same 1207 tests) |
| AC-2 | No locked file changed | `git diff --name-only $BASE \| grep -Fx -f <(grep -E '^  [0-9a-f]{64}  ' docs/tasks/01-v2-review-fixes.md \| awk '{print $2}')` | prints nothing |
| AC-3 | Locked hashes intact | `grep -E '^  [0-9a-f]{64}  ' docs/tasks/01-v2-review-fixes.md \| awk '{print $1"  "$2}' \| shasum -a 256 -c -` | 26 lines, each `OK` |
| AC-4 | No data file changed | `git diff --name-only $BASE -- data/` | prints nothing |
| AC-5 | No local absolute paths (public repo) | `grep -rnE '/(Users/\|private/tmp)' $(git diff --name-only $BASE) docs/tasks/01-v2-review-fixes.md` | prints nothing |
| AC-6 | Only the intended files changed | `git diff --name-only $BASE` | a subset of: `capacitybench/inspect_task_v2.py`, `capacitybench/generate.py`, `tests/test_prompts_v2.py`, `tests/test_generate_v2.py`, `docs/thesis.md`, `docs/superpowers/plans/2026-12-23-capacitybench-v2-redesign.md`, `docs/v2/preregistration.md` (only the row AC-E1 allows), `docs/tasks/01-v2-review-fixes.md` |

Notes on the commands:
- Inside the table, every `\|` stands for a plain `|`. Replace it when you copy a command.
- In AC-E1 the numstat columns are separated by tabs.
- AC-2 and AC-3 read the locked list from this file's 26 lines that begin with two spaces and a sha256.
- AC-5's pattern, `'/(Users/|private/tmp)'` once copied, is written so that it does not match itself.
- AC-2, AC-3, AC-5 and AC-A1 were run with `BASE=4e7094a` plus this file. They gave no output, 26 OK, no output, and `0` (before Fix A).

## Delivery

Commit on `v2-review-fixes`, with the Fix B `Ruling:` in the commit message. Open a PR against `v2-integrate` with `gh pr create`, then stop. The owner merges. If AC-A3 still fails because the owner has not yet supplied the approval, say so at the top of the PR and that it must not be merged until then. Do not touch the checkout running the validation.

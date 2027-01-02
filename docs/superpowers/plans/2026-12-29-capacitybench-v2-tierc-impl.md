# Tier (c) confirmatory fresh run: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal.** Build the code for tier (c), the only confirmatory test of the rebuilt rerank-std tables:
- the B = 16, W = 20 Modal class and the report-only B = 4, W = 20 class, driven by the existing B1.8a validation body made parameterisable;
- a tier (c) plan in `run_plan` (option A: T4 12, L4 12, A10 12, L40S 6, A100-40GB 6, plus 4 report-only B = 4 containers on each of L40S and A100-40GB), with its own budget cap, its own measured file, and the B1.8a safety machinery;
- the tier (c) analysis: per-condition r against the rebuilt table, the three-way TOST per physical GPU, the claim mapping and the diagnostics, written to a committed JSON;
- the README run sheet, and the controller's Addendum 5 items.

Nothing runs on Modal in this plan, and nothing spends. `specs.TIERC_READY` stays `False` throughout.

**Architecture.**
- **Records.** Tier (c) records live in their own file, `data/measured/tierc/bge-reranker-v2-m3.json`. They are stamped `protocol: "tierc"` (the B = 16 pair) or `"tierc-b4"` (the B = 4 phase), so no B1.8a reader ever pools them.
- **No ratio exists before the analysis.** The container body runs no live simulation for tier (c): no sim/measured ratio (`rel_error`, `sim_p95_ms`, `median_table`, `host_vs_median_ratio`, `ok`) is computed, stored or printed. At run time the runner computes only exclusions and the attribution check. r is computed once, by `analysis/tierc_analysis.py`, after the run has finished or stopped.
- **Reading the records.** The B1.8a readers in `validate.py` and `inrun_rebuild.py` check `protocol == "B1.8a"`. Tier (c) code reads its records through one adapter, `tierc.b18a_view(doc, protocol)`: a deep copy keeping only that protocol's records, relabelled `"B1.8a"`. Every file registered in Addendum 4 therefore stays byte-identical.
- **Running them.** The runner's B1.8a loop gains a second registered family. Plan items of kind `"tierc"` use the same replace-once, stop record, session lock, refusal after a stop, budget stop, runtime-failure stop and analysis-error stop, keyed by the tier (c) protocol, cap, ledger session and measured dir. They add one stop of their own, `total_cap`. The B1.8a path is unchanged in behaviour; `tests/test_b18a_rehearsal.py` proves it.

**Tech stack.** Python 3.11, numpy (pinned), pydantic, pytest. Modal code is tested only statically and under a stub `modal` module.

**Spec.**
- Design revision 3.1, [`2026-12-28-capacitybench-v2-profile-rebuild.md`](2026-12-28-capacitybench-v2-profile-rebuild.md): D5 (tier (c)), D6 (freeze order), and the section "Revision 3.1", which governs.
- The controller's rulings G1–G4 and the registered notes: `docs/research/2026-12-29-tierc-risk-review/controller-rulings.md`. **They are binding.**
- The independent risk review: `docs/research/2026-12-29-tierc-risk-review/risk-review.md`.
- `docs/v2/preregistration.md`: Addendum 4 (section 3.2); B1.8a and its addenda 1–3 (the machinery reused here); the Deviations rows of 2026-12-28 and 2026-12-29 (ruling R7: the rebuilt profile is `data/v2/profiles_rebuilt.json`).

Read D5, the rulings file and this plan's "Rulings made in this plan" before any task.

## Global constraints

- **Nothing runs on Modal, and nothing spends.** Child runs are faked in tests. `specs.TIERC_READY = False` in every commit of this plan. Tests that need it set it with `monkeypatch`.
- **Frozen files.** All 10 code files registered in Addendum 4 stay byte-identical to their registered sha256:
  - `modal_profiling/validate.py`, `inrun_rebuild.py` and `build_profiles.py`;
  - `capacitybench/sim.py`, `schema.py`, `generate_v2.py`, `prompts.py`, `prompts_v2.py` and `analytic.py`;
  - `analysis/rebuild_tiers.py` (Task 5a imports its helpers).

  `scripts/modal_teardown.sh` is also unchanged (the money path depends on it). If a task seems to need a change in any of these, stop and ask the controller.
- **Inputs, read-only.** Nothing writes to `data/v2/profiles_rebuilt.json` (sha256 `ff8806a4183d02bfe5d595181d98afe64d0c4002dab64e8ada19c18aed76feaf`), `data/measured/bge-reranker-v2-m3.json` (`42412270a6d59591cb7175537d19f7415dc2d66862e6b780eac81bdf847eda02`) or `data/v2/profiles_measured.json`.
  - Tier (c) never calls `runner.build_validation_profiles`.
  - The tier (c) analysis reads only the measured file, the rebuilt profile and the B1.8a calibration file. It never falls back to `profiles_measured.json` (ruling R25).
- **Pinned values (the rulings and D5).** These are pinned; every other number is derived:
  - **Conditions:** B = 16 and W = 20 at loads 0.5 and 0.8. The report-only phase is B = 4, W = 20 at load 0.8, on L40S and A100-40GB only, with 4 containers each (`TIERC_B4_K = 4`).
  - **Counts (option A):** T4 12, L4 12, A10 12, L40S 6, A100-40GB 6.
  - **Pair seeds:** `derive_seed(f"validate:r3:{gpu}:{load}", "run", container_index)`.
  - **Rates:** rate = load × 16 / (h′_gpu(16) + g_common), from `data/v2/profiles_rebuilt.json`. The B = 4 rate is 0.8 × 4 / (h′_gpu(4) + g_common) (Revision 3.1, N5).
  - **Replay:** `end_to_end_check(accounting="v2b", max_batch=16, wait_ms=20, rearm_ms=V2_REARM_MS, nonblocking_ms=<profile nonblocking_overhead_ms>)`, with `gap_model` the profile's.
  - **TOST:** ±10%, single stage, α = 0.05 per side (a 90% interval), using `equivalence_over_runs`' `outcome3`.
  - **Placement:** us-west, with exclusion and replacement rules inherited verbatim from B1.8a and its addenda. A100-80GB hosts are excluded as `wrong_gpu`.
  - **Caps:** `TOTAL_CAP_USD` = 180; `TIERC_BUDGET_USD` = 77. The per-session cap stays $15.
  - **Planned cost:** $66.54 at the price sheet (pair $58.28, B = 4 $8.26).
- **B1.8a must not change meaning.** The whole existing suite passes, with these exceptions only:
  - the `TOTAL_CAP_USD == 150.0` assertion in `tests/test_modal_profiling.py` becomes 180.0;
  - the two static assertions Task 3 names.

  Each exception is stated in its commit message. `tests/test_b18a_rehearsal.py` passes untouched.
- **Repo hygiene.** No absolute local paths in committed files; the repo is public.
- **Commits.**
  - Environment: `GIT_AUTHOR_EMAIL=113803000+leojqian@users.noreply.github.com GIT_COMMITTER_EMAIL=113803000+leojqian@users.noreply.github.com`.
  - Message trailer, on its own last line: `Claude-Session: https://claude.ai/code/session_015aWRaByQgLxcxCoHX1EFFc`.
- **Tests.** `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider <files>`.
  - `$PY` is a Python 3.11 venv installed per AGENTS.md section 8. This worktree has none of its own: use the main checkout's `.venv/bin/python`, with `PYTHONPATH=$PWD` so the worktree's code is imported.
  - `-n` is not available. The full suite takes about 6 minutes.
- **Modal API.** Before writing Modal code in Task 3, check `@app.cls`, `@modal.enter` and `@modal.batched` with Context7 (`/websites/modal`).
  - A class with a `@modal.batched` method may have no other methods (confirmed in review). The new classes copy `Fixed`'s decorator pattern exactly and share module-level helpers.
  - Do not use `Cls.with_batching` or `with_options` (ruling R3).

## Review focus

The six most likely failure modes that ordinary tests would miss:

1. **Something computes r, or a near-r, before the analysis.**
   - The B1.8a body's live sims would write `median_table.rel_error` against the graded table on every phase, and the entrypoint would print it. That is the confirmatory statistic minus only the re-arm term.
   - Task 3 turns the sims off for tier (c) and tests that the keys are absent. Task 4b patches every r path to raise and scans the stored records and logs.
2. **A tier (c) record reaches a B1.8a reader without the view.**
   - `validate.clock_line` returns None for a non-"B1.8a" protocol, so `end_to_end_check` silently falls back to the legacy FIFO-slack path.
   - `_b18a_pairs` and `b18a_containers` silently drop the record. They also drop every B = 4 record, because those have one load (Task 5b selects them directly).
   - Tasks 1 and 5a pin this: `clock_line` on the view equals `exact_line`, and the analysis's r equals `end_to_end_check` on a hand-relabelled copy.
3. **Cross-talk with B1.8a or another session.** Possible forms:
   - a tier (c) session writes into the B1.8a file, books under the `b18a` ledger session, or reads the $60 B1.8a cap;
   - it rebuilds `data/v2/profiles_measured.json` (the `kind == "validate"` path);
   - other Modal spend makes the total-cap END fire before any stop, stranding the analysis;
   - a session starts over another live app, and its teardown kills that app.

   Task 4b's rehearsal checks each of these.
4. **The wall limit is shorter than the child.** At its `1.5 × cost + $0.05` item budget, the B = 4 item's wall limit is shorter than probe + driver start + driver timeout:
   - A100-40GB: item budget $1.66 against a needed $2.17.
   - The runner would then kill a child that Modal is still billing.

   Task 4a makes the tier (c) item budget at least the minimum, and tests it for every item.
5. **The container runs a different batching configuration from the one replayed, or a spec key is missing.** Possible causes:
   - the driver instantiates a different class from the one the entrypoint probed;
   - the decorators are not (16, 20) and (4, 20);
   - the replay uses W = 10;
   - a key the body reads is missing from the B = 4 spec, which raises only after the paid 660 s phase.

   Task 3 checks the decorators under a recording stub and runs `_validation_body` against fakes with the entrypoint's own spec builder. Task 5a asserts W = 20 and B = 16 in every replay.
6. **Rates, order or seeds come from the wrong source.** Possible sources:
   - the host-capacity formula, which B1.8a used;
   - `profiles_measured.json`, the pre-rebuild table;
   - a replacement that does not inherit its slot's load order.

   Task 1 pins the rates to the rebuilt file under a sha256 check. Task 2 pins load-order inheritance. Task 4b asserts the stamped `rate_rps`, `seed` and `load_order` in the rehearsal's records.

---

### Task 1: Tier (c) constants and the pure helpers (`tierc.py`)

**Model:** cheap. This task is mechanical; the view and the spec builder are specified exactly.

**Files.**
- Modify: `modal_profiling/specs.py` (constants; `TOTAL_CAP_USD` 150 → 180, with the comment extended).
- Create: `modal_profiling/tierc.py` (no Modal import, not mounted in the image).
- Test: `tests/test_tierc_core.py` (new). Change `tests/test_modal_profiling.py` line `S.TOTAL_CAP_USD == 150.0` to `180.0`.

**Interfaces.**
- **Consumes:** `capacitybench.schema.derive_seed`; `validate.exact_line`, `line_summary`, `is_exact`, `b18a_containers`, `clock_line` (unchanged); `inrun_rebuild.sweep_handler`.
- **Produces in `specs.py`** (dependency-free, as the file requires):
  - `TOTAL_CAP_USD = 180.0`;
  - `TIERC_READY = False`, with a comment: set True only in a reviewed commit after Addendum 5;
  - `TIERC_PROTOCOL, TIERC_B4_PROTOCOL = "tierc", "tierc-b4"`;
  - `TIERC_BATCH, TIERC_WAIT_MS, TIERC_B4_BATCH, TIERC_B4_LOAD = 16, 20, 4, 0.8`;
  - `TIERC_B4_GPUS = ("L40S", "A100-40GB")`, and `TIERC_B4_K = 4`;
  - `TIERC_K = {"T4": 12, "L4": 12, "A10": 12, "L40S": 6, "A100-40GB": 6}`;
  - `TIERC_BUDGET_USD = 77.0` (ruling R12);
  - `TIERC_ALPHA = 0.05`;
  - `TIERC_SEED_TAG, TIERC_B4_SEED_TAG = "validate:r3", "validate:r3b4"`;
  - `TIERC_PROFILES = "data/v2/profiles_rebuilt.json"`;
  - `TIERC_PROFILES_SHA256` and `TIERC_CALIBRATION_SHA256`, the two sha256 values in Global constraints;
  - `TIERC_B4_DRIVER_TIMEOUT_S = 1500`;
  - `TIERC_DIR = "tierc"`;
  - `TIERC_SESSION = "tierc"` (the ledger session name);
  - `TIERC_WINDOW_UTC = (4.0, 12 + 40 / 60)` (hours; a warning, not a rule).
- **Produces in `tierc.py`:**
  - `seed(gpu: str, load: float, container_index: int, b4: bool = False) -> int`: `derive_seed(f"{tag}:{gpu}:{load}", "run", container_index)`, where tag is `TIERC_B4_SEED_TAG` when `b4`, else `TIERC_SEED_TAG`.
  - `first_load(container_index: int) -> float`: 0.5 for an even index, 0.8 for an odd one (ruling R9).
  - `profile_inputs(path=None, expected_sha256=S.TIERC_PROFILES_SHA256) -> dict`. The path is relative to the repo root by default. With `expected_sha256` None, the check is skipped; tests only.
    - It raises `ValueError` naming both hashes when the file's sha256 differs.
    - Returns `{"sha256", "g_common", "nb", "gap_model": dict, "tables": {gpu: {b: h′}}, "blocking_ms": {gpu: overhead_blocking_ms}, "gamma": {gpu: provenance.inrun.gpus[gpu].gamma}, "sweep": IR.sweep_handler(profiles), "rates": {gpu: {"pair": {0.5: r, 0.8: r}, "b4": {0.8: r}}}}`.
    - Rates are in rps; "b4" is present only for `TIERC_B4_GPUS`. `sweep` comes from the rebuilt file's `provenance.inrun.sweep_h_ms` (ruling R25).
  - **`driver_spec(gpu: str, container_index: int, variant: str, first_load: float, prof: dict) -> dict`.** The one spec builder, used by the entrypoint and by Task 3's body test (ruling R22).
    - **Common keys:** `wait_ms` 20; `duration_s` `S.B18A_PHASE_S` (660); `legacy_sims` False; `table` = {str(b): h′(b) + g_common}; `blocking_ms` = g_common; `o1_home_ms` = g_common + nb.
    - **Pair:** `cls` "B16W20"; `max_batch` 16; `loads` [first_load, the other load]; `rates_rps` and `seeds` in that order; `o1` True.
    - **b4:** `cls` "B4W20"; `max_batch` 4; `loads` [0.8]; `rates_rps` [the B = 4 rate]; `seeds` [`seed(gpu, 0.8, ci, b4=True)`]; `o1` False.
    - It raises `ValueError` for a variant other than "pair" or "b4", for b4 outside `TIERC_B4_GPUS`, or for a pair `first_load` outside `VALIDATION_LOADS`.
    - `table` and `blocking_ms` are read by the body only to build the host table and the capacity. With `legacy_sims` False and `rates_rps` given, neither changes what runs; `blocking_ms` is stored under `overheads`. Under v2b the analysis does not use `blocking_ms` either (it passes each GPU's own `overhead_blocking_ms` for completeness).
  - `b18a_view(doc: dict, protocol: str = S.TIERC_PROTOCOL) -> dict`. A deep copy holding:
    - the doc-level keys, with `validate.STOP_KEY` kept;
    - per GPU, only the records whose `protocol == protocol`, with `protocol` set to `"B1.8a"`;
    - for each record with `tierc_check`, a copy of it as `paired`.

    The input is never mutated.
  - `check_record(entry: dict) -> dict`. This is the run-time step, never r. It mutates and returns `entry`:
    - it requires exact attribution, else raises `ValueError`;
    - it runs `V.exact_line` on a relabelled copy; a `ValueError` propagates, and the caller stores it as `b18_error`;
    - on a clock fault it sets `excluded=True, reason="clock", detail`;
    - otherwise it stores `entry["tierc_check"] = V.line_summary(line)`.
  - `containers(doc: dict, gpu: str) -> dict`: `V.b18a_containers(b18a_view(doc), gpu)`. Pair records only.
  - `uuid_of(entry: dict) -> str | None`: `entry["host"]["fp_before"]["uuid"]`. Verified on the B1.8a file: present on every usable record of all 5 GPUs, and equal to `fp_after.uuid`. L40S containers 0, 2 and 3 share one UUID.

- [ ] **Step 1: Failing tests** in `tests/test_tierc_core.py`.
  - `test_specs_constants`:
    - `TOTAL_CAP_USD == 180.0`, and `TIERC_READY is False`;
    - `TIERC_K` exactly as above, `TIERC_B4_K == 4` and `TIERC_BUDGET_USD == 77.0`;
    - `TIERC_PROFILES_SHA256` equals the sha256 of the committed `data/v2/profiles_rebuilt.json`.
  - `test_seeds_are_registered_and_disjoint`:
    - `seed("T4", 0.5, 3) == derive_seed("validate:r3:T4:0.5", "run", 3)`;
    - over every GPU, load and index 0..2k − 1, the pair seeds are all distinct;
    - they are disjoint from `V.b18a_seeds(...)[0]` (round r2) and from the B = 4 seeds.
  - `test_rates_from_the_rebuilt_profile`, at abs 1e-3 rps:

    | GPU | Load 0.5 | Load 0.8 | B = 4, load 0.8 |
    |---|---|---|---|
    | T4 | 3.1565 | 5.0505 | – |
    | L4 | 4.8691 | 7.7905 | – |
    | A10 | 7.3707 | 11.7932 | – |
    | L40S | 14.6730 | 23.4769 | 17.3545 |
    | A100-40GB | 18.9798 | 30.3676 | 21.3919 |

    Also: g_common = 71.3167, nb = 63.9, and `sweep` equals the file's `provenance.inrun.sweep_h_ms` (as int keys).
  - `test_profile_inputs_refuse_another_file`: `data/v2/profiles_measured.json`, or a copy of the rebuilt file with one byte changed, raises `ValueError`.
  - `test_driver_spec`:
    - for a pair at index 3 (odd), `loads == [0.8, 0.5]`, with the rates and seeds in that order;
    - for b4 on A100-40GB, every key the body reads is present (`table`, `blocking_ms`, `o1_home_ms`, `seeds`, `rates_rps`, `loads`, `duration_s` 660, `wait_ms` 20, `max_batch` 4, `cls`, `o1` False, `legacy_sims` False);
    - b4 on T4 raises.
  - `test_view_relabels_only_its_protocol`. On a doc holding one B1.8a record, two tierc records and one tierc-b4 record:
    - the default view holds the two tierc records as "B1.8a", with `paired` equal to `tierc_check`;
    - the `TIERC_B4_PROTOCOL` view holds only the B = 4 record;
    - `STOP_KEY` is carried over, and the input is unchanged (compare `json.dumps` before and after).
  - `test_clock_line_on_the_view_is_the_exact_line`:
    - take one record of `synthetic_b18a_doc()` (from `tests/test_inrun_rebuild.py`), relabelled `"tierc"`;
    - `V.clock_line(view record)` is not None and equals `V.exact_line(record as B1.8a)` key by key (scalars);
    - `V.clock_line` on the unrelabelled tierc record is None. This documents the trap.
  - `test_check_record`:
    - an exact record gains `tierc_check`, and no `paired`, `log_ratio` or `e2e` key;
    - `reply_mismatch: 1` raises `ValueError`;
    - a record whose one batch ends after its reply arrived by more than 2 ms gets `reason == "clock"`;
    - a record without `attribution` raises.
  - `test_containers_statuses`: one container of each status: usable, excluded (a region of eu-west), pending (no `tierc_check`), and error (`b18_error`).
  - `test_uuid_of`: reads `host.fp_before.uuid`; None when `host` is missing.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** Keep `specs.py` free of imports beyond `json` and `os`.
- [ ] **Step 4: Run** `tests/test_tierc_core.py tests/test_modal_profiling.py tests/test_b18a_exact.py`.
- [ ] **Step 5: Commit** with the message `feat(v2): tier (c) constants and pure helpers (seeds, rebuilt-profile rates, spec builder, B1.8a view, run-time check); TOTAL_CAP_USD 180`.

### Task 2: The tier (c) plan, its items and their pricing

**Model:** cheap (mechanical).

**Files.**
- Modify: `modal_profiling/plan.py`.
- Test: `tests/test_tierc_plan.py` (new).

**Interfaces.**
- **Consumes:** Task 1 (`S.TIERC_*`, `tierc.first_load`, `tierc.containers`).
- **Produces:**
  - **`Item`:**
    - a new field `first_load: float | None = None`;
    - a new kind, `"tierc"` (`protocol` is `TIERC_PROTOCOL` or `TIERC_B4_PROTOCOL`);
    - a property `registered -> bool`, True for `self.b18a` or `kind == "tierc"`. `Item.b18a` is unchanged.
  - **`Item.seconds()` and `driver_seconds()` for a tierc item:** `b18a_billed_s()` (1700 s) for the pair, and `tierc_b4_billed_s()` for B = 4.
  - `tierc_b4_billed_s() -> float`: `S.CAL_BILLED_S + BOOT_S / 2 + S.B18A_PHASE_S + S.B18A_DRAIN_S + BOOT_S`, which is 860 s. This is the entrypoint's B = 4 booking: Fixed from `t_enter` to the driver's end, plus Fixed's boot, with no O1.
  - `TIERC_GPU_ORDER = B18A_GPU_ORDER`: T4, L4, L40S, A100-40GB, A10 (ruling R13).
  - `tierc_item(gpu, container_index, first_load=None) -> Item`: kind "tierc", `TIERC_PROTOCOL`, `pin=S.B18A_REGION`, `first_load` defaulting to `tierc.first_load(container_index)`.
  - `tierc_b4_item(gpu, container_index) -> Item`: `TIERC_B4_PROTOCOL`, `first_load=S.TIERC_B4_LOAD`, `pin=S.B18A_REGION`. Only `TIERC_B4_GPUS` and indices `0..TIERC_B4_K − 1` are allowed (ValueError otherwise).
  - `tierc_key(it) -> tuple[int, int, int]`: `(it.protocol == S.TIERC_B4_PROTOCOL, it.container_index, TIERC_GPU_ORDER.index(it.gpu))`. Every B = 4 item sorts after every pair item, replacements included.
  - `tierc_id(it) -> tuple[str, str, int]`: `(it.protocol, it.gpu, it.container_index)`. Every tier (c) queue, done-set and tried-set is keyed by it, because pair and B = 4 items share `(gpu, index)` on L40S and A100-40GB.
  - `tierc_plan() -> Plan`: name `"tierc"`. It holds the pair items for `S.TIERC_K`, then the B = 4 items, indices `0..TIERC_B4_K − 1` on each of `TIERC_B4_GPUS`, sorted by `tierc_key`. `planned_k = dict(S.TIERC_K)`.
  - `tierc_replacements(doc, planned_k) -> list[Item]`, the B1.8a rule:
    - one replacement per planned pair container whose `tierc.containers` status is "excluded" or "error";
    - index `planned_k + j`, with j counting that GPU's bad containers in stored order;
    - **`first_load` = the replaced container's `first_load(index)`** (ruling R9);
    - replacements are never replaced, B = 4 items are never replaced, and pending containers are not decided.
  - `registered_family(plan) -> str | None`: "B1.8a" if its items are B1.8a, `S.TIERC_PROTOCOL` if they are tierc (B = 4 included), None if neither. A mix raises `ValueError`.

- [ ] **Step 1: Failing tests** in `tests/test_tierc_plan.py`.
  - `test_tierc_plan_counts_and_order`:
    - `planned_k == S.TIERC_K`; 48 pair items and 8 B = 4 items;
    - the first 5 items are container 0 of T4, L4, L40S, A100-40GB, A10;
    - every B = 4 item comes after every pair item;
    - B = 4 items appear only on L40S and A100-40GB, indices 0..3.
  - `test_tierc_plan_cost_is_pinned`:
    - `tierc_plan().cost_usd() == approx(66.54, abs=0.005)`;
    - the pair items sum to $58.28 and the B = 4 items to $8.26;
    - a pair item takes 1700 s and a B = 4 item 860 s.
  - `test_tierc_cap_covers_replacements_and_fits_the_total`:
    - `S.TIERC_BUDGET_USD >= 1.15 * tierc_plan().cost_usd()`;
    - `96.2567 + S.TIERC_BUDGET_USD <= S.TOTAL_CAP_USD`, where 96.2567 is the ledger total when this plan was written.
  - `test_first_load_is_counterbalanced`: per GPU, exactly half the planned pair items start at 0.5.
  - `test_replacements_inherit_the_load_order`. A doc in which T4 containers 1 (odd) and 2 (even) are excluded, and container 3 is pending:
    - the replacements are T4 12 with `first_load` 0.8, then T4 13 with 0.5;
    - an excluded replacement (index 12) gets no replacement;
    - an excluded B = 4 record gets no replacement.
  - `test_tierc_ids_are_distinct`: the `tierc_id`s of `tierc_plan()`'s items are all distinct, though L40S pair 0 and L40S B = 4 0 share `(gpu, index)`.
  - `test_registered_family`: tierc → "tierc"; `b18a_plan()` → "B1.8a"; a mixed plan raises.
  - `test_b18a_plan_unchanged`: before editing `plan.py`, run `b18a_plan()` once on the unmodified commit and paste its `(gpu, container_index, protocol, seconds(), cost_usd())` tuples into the test as a literal. The test asserts that the modified `b18a_plan()` reproduces them exactly (cost at abs 1e-9).
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/test_tierc_plan.py tests/test_modal_profiling.py tests/test_b18a_rehearsal.py`.
- [ ] **Step 5: Commit** with the message `feat(v2): tier (c) plan (option A, B = 4 at k = 4), pricing, replacements that inherit their load order`.

### Task 3: The Modal side: the W = 20 and B = 4 classes, the parameterised body and the `tierc` entrypoint

**Model:** stronger (judgment). This code spends money and can only be tested statically and against fakes.

**Files.**
- Modify: `modal_profiling/profile_modal.py`.
- Test: `tests/test_tierc_modal.py` (new). In `tests/test_modal_profiling.py`, update exactly two static assertions:
  - add `"tierc_b4_driver"` to the function set in `test_n1_load_generators_run_in_a_modal_cpu_function`;
  - change that test's `"Fixed()" in _validation_body` check to `"FIXED_CLASSES[" in _validation_body`.

**Interfaces.**
- **Consumes:** Tasks 1 and 2 (lazily, in the entrypoint only, through `_plan()` as `validate` does); `validate.simulate`, `batches_from_replies`, `poisson_arrivals`, `host_table` and `p95` inside the image (unchanged).
- **Produces:**
  - **Helpers `_fixed_enter(self)` and `_fixed_score(self, xs) -> list[dict]`:** `Fixed.load` and `Fixed.score`'s bodies, moved verbatim.
    - The first parameter is named `self`, so the moved text, `self.` included, is byte-identical. The static assertions on `"**self.sc.meta()"`, `"calibrate(self.sc"`, `'"cal_ms": self.cal'` and `"self.t_enter = time.time()"` then still hold.
    - `Fixed`, `FixedB16W20` and `FixedB4W20` each call them from their own `@modal.enter() def load(self): _fixed_enter(self)` and `@modal.batched(...) def score(self, xs): return _fixed_score(self, xs)`.
    - Place the helpers and the two new classes between `class Fixed:` and `def o2_o3_driver`, so the existing static slices still find their strings.
  - **The new classes:** `class FixedB16W20` with `@modal.batched(max_batch_size=specs.TIERC_BATCH, wait_ms=specs.TIERC_WAIT_MS)`, and `class FixedB4W20` with `(max_batch_size=specs.TIERC_B4_BATCH, wait_ms=specs.TIERC_WAIT_MS)`. Both use `@app.cls(timeout=900, scaledown_window=300, **_ONE, **OH_REGION_KW)`, exactly as `Fixed`.
  - `FIXED_CLASSES = {"B16W10": Fixed, "B16W20": FixedB16W20, "B4W20": FixedB4W20}`.
  - **`_validation_body(spec)` reads optional keys:**
    - `cls` (default "B16W10");
    - `max_batch` and `wait_ms` (defaults `VALIDATION_BATCH` and `VALIDATION_WAIT_MS`);
    - `loads` (an ordered list; default `VALIDATION_LOADS`);
    - `rates_rps` (one per load; absent: `load × cap` from the host table, as today);
    - `o1` (default True);
    - `legacy_sims` (default True).

    Behaviour:
    - `fx = FIXED_CLASSES[spec.get("cls", "B16W10")]()`, the class the entrypoint probed.
    - With `o1` False, it makes no O1Noop call; `overheads.o1_driver_ms` is None, `nonblocking_used_ms` is 0.0, `where["o1noop"]` is None and `region_mismatch` is False.
    - **With `legacy_sims` False** (ruling R21), it skips `sim_host`, `sim_median`, `V.compare` and `host_vs_median_ratio`. The record then has none of `ok`, `rel_error`, `sim_p95_ms`, `median_table` or `host_vs_median_ratio`. With True, the legacy sims use the spec's B and W, and the line `"median_table": V.compare(sim_median` stays in the body text (a static test looks for it).
    - Each result adds `max_batch`, `wait_ms`, `phase_index` (li) and `t_start_unix` (wall clock just before the phase's `t0`).
    - With the default spec every other byte of the B1.8a path is as before.
  - **`tierc_b4_driver(spec) -> dict`:** `@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=specs.TIERC_B4_DRIVER_TIMEOUT_S, min_containers=0, secrets=SECRETS, region="us-west")`, calling `_validation_body(spec)`.
    - The pair reuses `validation_driver_west` and the other existing drivers, unchanged; their 2200 s timeout already covers the pair.
  - **The local entrypoint `tierc(budget_usd: float, out_dir: str = "data/measured/tierc", profiles: str = "data/v2/profiles_rebuilt.json", container_index: int = -1, variant: str = "pair", first_load: float = 0.5)`.** It goes at the end of the file, and leaves `validate` untouched (ruling R5). It mirrors `validate`'s sequence, and contains `os.environ.get("CB_LEDGER")` and `BudgetGuard(budget_usd` exactly once each (a static test counts them).

    Before any Modal object or spend, it refuses with `RuntimeError("... nothing was run or booked")` when:
    - `TIERC_READY` is False;
    - `container_index < 0`;
    - `tierc.driver_spec` raises (variant, GPU or `first_load` invalid);
    - `GPU` is not in `S.TIERC_K`;
    - `tierc.profile_inputs(profiles)` raises (a sha mismatch);
    - the tier (c) measured file holds a stop (`runner._refuse_after_b18a_stop(out_dir)`);
    - the item is already done (`runner.item_done(item, out_dir)`);
    - the total cap or the tier (c) cap would be passed (`runner.tierc_spent_usd`, `runner.tierc_budget_ok`, from Task 4a).

    A manual run, without `CB_DRIVER=1`, holds `runner._b18a_session_lock(out_dir)`.

    Its run:
    - the spec is `tierc.driver_spec(GPU, container_index, variant, first_load, prof)`;
    - then, in `validate`'s order: the probe `first_call(FIXED_CLASSES[spec["cls"]]().score.remote, -1)`, `model_ok`, the wrong-GPU marker (`B18A_WRONG_GPU_MARKER`) and the probe marker (`B18A_PROBE_MARKER`);
    - the driver: the pair picks it by `gpu_region` as `validate` does; b4 uses `tierc_b4_driver`;
    - the phase markers.

    **It prints no per-record ratio and no p95 comparison:** do not copy `validate`'s `rel_error` print. Per record it may print only load, n, rate and exclusion status.

    Its booking:
    - **pair:** as `validate` (`fixed_up_s` + 2 BOOT_S + 20 GPU seconds; `driver_s` at the driver price);
    - **b4:** `fixed_up_s` + BOOT_S;
    - the same worst-case booking on a driver failure, with b4 at `tierc_b4_billed_s()`.

    Each record gets: `protocol` (pair or B = 4); `container_index`; `run_index`; `variant`; `load_order`; `seed`; `rate_rps`; `profiles_sha256`; `session_id` (`CB_SESSION_ID`, else `"manual-" + UTC timestamp`). The records are merged into `runner.measurement_path(MODEL_KEY, out_dir)`, unanalysed.

    It ends with `_finish("tierc", guard, out_dir, session=S.TIERC_SESSION, ledger=ledger)`, where ledger is `CB_LEDGER`, else `data/measured/spend_ledger.json`, **never** `out_dir/spend_ledger.json`.

- [ ] **Step 1: Failing tests** in `tests/test_tierc_modal.py`.
  - `test_tierc_classes_batching_and_options`:
    - import `profile_modal` under a *recording* stub `modal`: `batched`, `cls` and `function` record their kwargs per decorated name (extend the stub of `test_profile_modal_imports_and_entrypoints_under_fake_modal`);
    - assert `FixedB16W20` → {max_batch_size 16, wait_ms 20}, `FixedB4W20` → {4, 20} and `Fixed` → {16, 10};
    - assert the three classes' `cls` kwargs are equal (timeout 900, scaledown_window 300, max_containers 1, the region from `CB_OVERHEAD_REGION=us-west`);
    - assert `FIXED_CLASSES` maps the three keys.
  - `test_fixed_helpers_are_verbatim`: the text of `_fixed_enter` and `_fixed_score`, minus their `def` lines and indentation, equals the old `Fixed.load` and `Fixed.score` bodies. Paste those bodies from the unmodified commit into the test as literals.
  - `test_b4_driver_timeout_covers_its_body`:
    - `TIERC_B4_DRIVER_TIMEOUT_S >= CAL_BILLED_S + BOOT_S + SCHEDULE_TIMEOUT_S + B18A_PHASE_S + B18A_DRAIN_S` (1430);
    - the AST decorator of `tierc_b4_driver` has `timeout=specs.TIERC_B4_DRIVER_TIMEOUT_S` and `region="us-west"`;
    - `test_every_modal_function_sets_timeout` (existing) still passes.
  - `test_validation_body_under_fakes`. Under the stub, monkeypatch:
    - `FIXED_CLASSES` with a fake class whose `score.remote(x)` serves each call as its own batch (sequence ids, `prev`, `start`/`end`, `n` 1, `cal_ms`, `t_enter`, `fp_before`/`fp_after` with a `uuid`, model fields, `container_id`, `region`);
    - `O1Noop` with a fake that counts calls;
    - `V.poisson_arrivals`, to 20 arrivals in 0.2 s;
    - `V.simulate` and `V.compare`, with spies that count calls;
    - `first_call`, to call directly.

    Build every tier (c) spec with `tierc.driver_spec` on `tierc.profile_inputs()`, never by hand. Then:
    - **(a)** The default spec gives loads (0.5, 0.8), rates from the host capacity, O1 called, the sims called, `max_batch` 16 and `wait_ms` 10 stamped, and `rel_error` and `median_table` present.
    - **(b)** The pair spec at an odd index gives records in the order [0.8, 0.5], `rate_rps` equal to the spec's rates, `phase_index` 0 and 1, and `wait_ms` 20. `V.simulate` and `V.compare` are never called, and no record has `ok`, `rel_error`, `sim_p95_ms`, `median_table` or `host_vs_median_ratio`.
    - **(c)** The b4 spec gives one record with `wait_ms == 20`, `max_batch == 4` and `duration_s == 660`. There is no O1 call, `where["o1noop"] is None`, `region_mismatch` is False, and the keys of (b) are absent.
    - **(d)** Each case instantiated the class named by `cls`.
  - `test_tierc_entrypoint_refuses_before_any_spend`. Under the stub, call `pm.tierc(...)` with a temp `out_dir` and `CB_LEDGER`. It raises `RuntimeError` and writes no ledger and no measured file when:
    - `TIERC_READY` is False;
    - (READY monkeypatched True from here) the variant is b4 on T4;
    - the GPU is H100;
    - the profiles file is `profiles_measured.json` (a sha mismatch);
    - a stop is stored in the out_dir's measured file;
    - the item is already done (a stored record with its protocol, index and loads);
    - the tier (c) cap would pass (a ledger with $76.50 under `tierc`).
  - `test_tierc_entrypoint_safety_steps`: static checks on the slice from `def tierc(` to the end:
    - present: `TIERC_READY`, `_refuse_after_b18a_stop`, `item_done`, `TOTAL_CAP_USD`, `tierc_budget_ok`, `profile_inputs`, `driver_spec`, `model_ok`, `B18A_WRONG_GPU_MARKER`, `B18A_PROBE_MARKER`, `B18A_PHASE_MARKER`, `_finish("tierc"`, `TIERC_PROTOCOL`, `TIERC_B4_PROTOCOL`, `CB_SESSION_ID`, `CB_LEDGER`;
    - absent: `apply_b18`, `build_validation_profiles`, `profiles_measured.json`, `rel_error`, `V.compare`, `median_table`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** Check the Modal decorators with Context7 first.
- [ ] **Step 4: Run** `tests/test_tierc_modal.py tests/test_modal_profiling.py tests/test_b18a_exact.py tests/test_validation_b18.py tests/test_b18a_rehearsal.py`.
- [ ] **Step 5: Commit** with the message `feat(v2): tier (c) Modal classes (B16 W20, B4 W20), parameterised validation body with the live sims off for tier (c), B = 4 driver, tierc entrypoint`. In the body, name the two static assertions changed in `test_modal_profiling.py` and why.

### Task 4a: The runner functions for tier (c), each with a unit test

**Model:** stronger (judgment). These are money paths.

**Files.**
- Modify: `modal_profiling/runner.py`.
- Test: `tests/test_tierc_runner.py` (new).

**Interfaces.**
- **Consumes:** Tasks 1–3.
- **Produces in `runner.py`:**
  - `TIERC_DIR = MEASURED_DIR / S.TIERC_DIR`, and `TIERC_PROFILES = ROOT / S.TIERC_PROFILES`.
  - **`analyse_b18a(path, require_exact=False, protocol=S.B18A_PROTOCOL) -> int`.** With `protocol` = `S.TIERC_PROTOCOL` or `S.TIERC_B4_PROTOCOL`:
    - the same pre-r exclusions run on that protocol's records: container_change, count_mismatch (rows only for exact records), wrong_gpu by nvidia-smi name, and region (us-west);
    - "pending" means no `tierc_check`, and the per-record step is `tierc.check_record(e)` (the clock check);
    - an exception is stored as `b18_error`, as today;
    - `V.apply_b18` is never called on a tier (c) record.
  - **`record_b18a_stop(path, stop, protocol=S.B18A_PROTOCOL)`:** `last_index` is taken over that protocol's records (tier (c): pair records only). The first stop stands.
  - **`record_tierc_owner_stop(path, note: str) -> None`** and a CLI `python -m modal_profiling.runner --tierc-owner-stop NOTE`: records a stop with reason `owner` (R7) through `record_b18a_stop(..., protocol=S.TIERC_PROTOCOL)`; it refuses if a stop already exists. Test `test_owner_stop_unblocks_analysis`: after it, `tierc_analysis.results` runs and marks unfinished GPUs `stopped_short`.
  - **`tierc_stop_checks(path) -> None`:**
    - `analyse_b18a(path, True, S.TIERC_PROTOCOL)`, then `analyse_b18a(path, True, S.TIERC_B4_PROTOCOL)`;
    - then the analysis-error stop over the pair records only (`A.check_analysis_errors`; reason `analysis_errors`; recorded with `record_b18a_stop(..., protocol=TIERC)`);
    - it prints per-GPU counts of usable, excluded, error and pending containers, and **never r**;
    - there is no NONEQUIV abort and no top-up (ruling R6).
  - `tierc_stored_usd(measured) -> float`: the booked cost of every tierc and tierc-b4 container with a `"where"` record, each `tierc_id` once.
  - `tierc_spent_usd(ledger, session_spent=0.0, measured=None) -> float`: `max(ledger_session_total("tierc"), tierc_stored_usd(measured)) + session_spent`. `measured` defaults to `TIERC_DIR`'s file.
  - `tierc_budget_ok(it, spent_usd) -> bool`: `spent_usd + it.cost_usd() <= S.TIERC_BUDGET_USD`.
  - `tierc_min_budget_usd(it) -> float`: `(B18A_DRIVER_START_S + timeout + B18A_WALL_MARGIN_S) × _wall_rate(it)`, where timeout is `B18A_DRIVER_TIMEOUT_S` for the pair and `TIERC_B4_DRIVER_TIMEOUT_S` for B = 4.
  - `tierc_queue(queue, planned_k, out_dir, tried) -> list[Item]`:
    - the remaining items plus `P.tierc_replacements`;
    - `have` and `tried` are keyed by `P.tierc_id`;
    - a GPU's replacements are held back until all its planned pair items are done;
    - the result is sorted by `P.tierc_key`.
  - **`item_done`:** a tierc item is done when a stored record has its protocol, `container_index` and 660 s phases covering its loads (`VALIDATION_LOADS` for the pair, `(TIERC_B4_LOAD,)` for B = 4).
  - **`item_command`:**
    - argv: `modal run modal_profiling/profile_modal.py::tierc --budget-usd B --out-dir TIERC_DIR --profiles <rebuilt> --container-index N --variant pair|b4 --first-load L`;
    - env: `CB_GPU`, `CB_MODEL`, `CB_DRIVER=1`, `CB_OVERHEAD_REGION=us-west`, `CB_LEDGER=<the shared ledger>`, and `CB_SESSION_ID` passed through.
  - **`item_budget`:** for a tierc item, `min(session_budget, max(1.5 × cost + 0.05, tierc_min_budget_usd(it)), remaining)`. B1.8a items are unchanged.
  - **`_wall_rate`:** counts the driver for kind "tierc".
  - **`record_b18a_exclusion`:** writes stubs for the item's own loads: `VALIDATION_LOADS` for the pair, `(TIERC_B4_LOAD,)` for B = 4, stamped with the item's protocol.
  - `preflight_apps(run=subprocess.run) -> None`: run `modal app list --json` and `A.check_apps_stopped`. A live capacitybench app raises `RuntimeError("... nothing was run or booked; check that no other session is running, then run scripts/modal_teardown.sh by hand")`. It is called from `run_plan.tierc_main` before the session lock and before `_run_session`, never inside its `try` (ruling R17).

- [ ] **Step 1: Failing tests** in `tests/test_tierc_runner.py`, one or more per function:
  - `test_analyse_tierc_exclusions`: on a temp file holding tierc pair records and tierc-b4 records:
    - both protocols get count_mismatch, container_change, wrong_gpu (an A100-80GB name), region and clock exclusions;
    - the good records get `tierc_check`, and a `reply_mismatch` record gets `b18_error`;
    - a B1.8a record in the same file is untouched, and `V.apply_b18` (patched to raise) is never called.
  - `test_record_stop_last_index_by_protocol`: with tierc pair records up to index 4 and B = 4 records up to index 3, `last_index` per GPU covers the pair records only; a second stop does not replace the first.
  - `test_stop_checks_count_pair_errors_only`: two pair `b18_error`s give an `analysis_errors` stop; two B = 4 `b18_error`s do not.
  - `test_tierc_spend`: `tierc_spent_usd` takes the larger of the ledger's `tierc` rows and the stored cost, plus the session spend; `b18a` rows do not count.
  - `test_tierc_budget_ok` at the boundary: with prior spend `77.0 - cost` the item passes (build the boundary that way, not from float sums); with prior spend `77.01 - cost` it fails.
  - `test_item_budget_covers_the_child_for_every_tierc_item`. For every item of `tierc_plan()` and a replacement on each GPU:
    - `item_budget(it, 15) >= tierc_min_budget_usd(it)`;
    - `SCHEDULE_TIMEOUT_S + B18A_DRIVER_START_S + timeout(it) < item_wall_limit_s(it, item_budget(it, 15))`;
    - B1.8a items' `item_budget` is unchanged.
  - `test_tierc_queue`: replacements are held back until the GPU's planned pair items are done; L40S pair 0 being done does not mark L40S B = 4 0 done; the order follows `tierc_key`.
  - `test_item_done_and_command`: the argv and env as specified, `CB_LEDGER` set to the shared ledger, never `out_dir/spend_ledger.json`.
  - `test_exclusion_stubs`: a B = 4 wrong-GPU stub is one record at load 0.8, protocol `tierc-b4`.
  - `test_preflight_apps`: an empty list passes; one live capacitybench app raises.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** Where a function gains a `protocol` argument, its default is B1.8a, and its B1.8a behaviour is unchanged.
- [ ] **Step 4: Run** `tests/test_tierc_runner.py tests/test_b18a_rehearsal.py tests/test_modal_profiling.py tests/test_b18a_exact.py`.
- [ ] **Step 5: Commit** with the message `feat(v2): runner functions for tier (c) (analysis without r, stops by protocol, spend, budgets, queue keyed by protocol, preflight)`.

### Task 4b: The session dispatch, `run_plan --tierc`, and the launch rehearsal

**Model:** stronger (judgment). This task holds the safety machinery that guards the money.

**Files.**
- Modify:
  - `modal_profiling/runner.py` (the `_run_session` and `post_checks` dispatch);
  - `modal_profiling/run_plan.py`;
  - `.gitignore`: add `data/measured/tierc/*.lock`, `data/measured/tierc/*.tmp` and `data/measured/tierc/logs/`. The child logs are not committed, as for B1.8a and region_exp.
- Test: `tests/test_tierc_rehearsal.py` (new). `tests/test_b18a_rehearsal.py` stays untouched and must pass.

**Interfaces.**
- **Consumes:** Task 4a.
- **Produces in `runner.py`.** Dispatch on `P.registered_family(plan)` wherever `_run_session` and `post_checks` special-case B1.8a:
  - **spend and cap:** `tierc_spent_usd` and `TIERC_BUDGET_USD`;
  - **budget stop:** a refusal is a stop with reason `budget`, recorded under the tierc protocol;
  - **total-cap stop** (ruling R23):
    - when the item's minimum budget exceeds what is left under `TOTAL_CAP_USD`, record a stop with reason `total_cap` (`gpu`, `container_index`, `total_left_usd`, `need_usd`) under the tierc protocol before the session ends;
    - a session-cap END (more is left in the total) stays an END with no stop;
  - **runtime-failure stop:** unchanged, and B = 4 failures count;
  - **queue:** `tierc_queue`;
  - **stop checks:** `tierc_stop_checks` at session start and after each item;
  - **no top-up, no PIT, no verdicts:** the B1.8a tail (`b18a_pits`, `topup_plan`, `condition_verdicts`, `b18a_stop_checks`) is never reached for tier (c);
  - **guards:** `run_plan` refuses any tierc item while `S.TIERC_READY` is False, and `kind == "tierc"` never reaches `build_validation_profiles`.
- **Produces in `run_plan.py`:**
  - **`--tierc`:** exclusive with `--b18a`, `--topup`, `--resume`, `--no-teardown` and every `B18A_EXCLUSIVE` flag. `--dry-run` applies.
  - **`tierc_main(a) -> int`:**
    1. `P.BudgetGuard(a.budget_usd)`.
    2. A stored stop: print `tier (c) is stopped: reason <reason>` and return 1.
    3. `plan = P.tierc_plan()`, and `left = _registered_left(plan, runner.TIERC_DIR)`.
    4. Print one line: `tier (c) plan tierc: planned cost $66.54 (pair $58.28, B = 4 $8.26); N items left, estimate $X; tier (c) spend so far $Y; headroom $Z under the $77 cap; project total $T of $180; TIERC_READY <S.TIERC_READY>; session budget $15.00`. The figures are computed, not literals.
    5. If UTC now lies outside `TIERC_WINDOW_UTC`, print a warning line. It never refuses.
    6. `--dry-run`: return 0. **The dry run works while `TIERC_READY` is False**, so the controller can register the cost.
    7. Otherwise refuse while not READY.
    8. `runner.preflight_apps()`. A refusal returns 1 with no ledger row, no lock and no teardown.
    9. On darwin, start `caffeinate -dimsu -w <pid>` (ruling R17).
    10. Set `os.environ["CB_SESSION_ID"]` to a UTC timestamp.
    11. Run `runner.run_plan(plan, budget, teardown=True, out_dir=runner.TIERC_DIR, ledger=runner.LEDGER_PATH, profiles_path=runner.TIERC_PROFILES)`. After the session, print `tier (c) queue empty`, `tier (c) is stopped: reason <reason>`, or `N tier (c) items left: run again`.
  - **`_registered_left(plan, out_dir)`:** generalises `_b18a_left`. It works on a temp copy of the family's measured file, with that family's analyse step.

- [ ] **Step 1: Failing tests** in `tests/test_tierc_rehearsal.py`. Build a rig modelled on `tests/test_b18a_rehearsal.py`:
  - **Setup:** `TIERC_READY` monkeypatched True (except in the READY test); `runner.MEASURED_DIR`, `TIERC_DIR` and `LEDGER_PATH` point into `tmp_path`; the ledger is seeded with `("other", 96.2567)`.
  - **Copies to watch:** `tmp_path/bge-reranker-v2-m3.json` (B1.8a) and a copy of `data/v2/profiles_measured.json`, whose bytes are checked unchanged.
  - **The fake child:** for `::tierc`, it writes tierc records through `merge_measurement` into `TIERC_DIR`, built as the entrypoint builds them from `tierc.driver_spec`. Each carries `host.fp_before.uuid`, `where`, `load_order`, `seed` and `rate_rps`, and none of the legacy sim keys. It prints the cost line and the markers.
  - **The other fakes:** `modal app list --json` returns `[]`, and the teardown succeeds and is counted.

  The tests:
  - `test_rehearsal_pass_path`. Inject one region exclusion (T4 2) and one schedule timeout (A10 0).
    - The dry run first: rc 0, nothing launched, no ledger row, no measured file, and the planned-cost line with `$66.54`.
    - Then sessions until `tier (c) queue empty`. The launched order is the pair items by `tierc_key`, then the T4 and A10 replacements, then the 8 B = 4 items last.
    - There are at least 5 sessions, ending in order (the next session starts with the item that did not fit).
    - Every ledger row is under `tierc`, and spend ≤ `TIERC_BUDGET_USD`.
    - Each child's env has `CB_LEDGER` = the shared ledger and `CB_OVERHEAD_REGION=us-west`; its argv has `--profiles` ending in `profiles_rebuilt.json`.
    - Records: replacement T4 12 replaces container 2 (even), so its `load_order == [0.5, 0.8]`; assert every replacement's order against `tierc.first_load` of the index it replaced. Seeds equal `tierc.seed`.
    - No record has `paired`, `log_ratio`, `e2e`, `rel_error`, `sim_p95_ms` or `median_table`.
    - No `b18a_topup` key is written.
    - The B1.8a file and the `profiles_measured.json` copy are byte-identical.
  - `test_rehearsal_r_is_never_computed`: monkeypatch `V.end_to_end_check`, `V.apply_b18`, `V.paired_log_ratio`, `V.compare`, `V.simulate`, `V.condition_verdicts`, `V.topup_plan` and `V.b18a_pits` to raise. A full pass-path run still completes. No stored record and no saved child log contains `rel_error`.
  - `test_rehearsal_budget_stop`:
    - every pair container is excluded (region) and replaced once;
    - the run stops with a `budget` stop whose `last_index` covers tierc pair records only, and spend ≤ `TIERC_BUDGET_USD`;
    - afterwards both the run and the dry run return 1, print `tier (c) is stopped: reason budget`, and launch nothing.
  - `test_rehearsal_total_cap_stop`: with the ledger seeded at 179.0 (the first item, T4 pair 0, needs $1.09, so 178.0 would correctly launch it), the session records a `total_cap` stop at its first item, launches nothing, and returns 1 on the next run. A second case, where the session cap and not the total cap binds, ends the session (END) with no stop record. `tierc_analysis.results` then runs on the stored records and marks the GPUs `stopped_short`.
  - `test_rehearsal_wrong_gpu_a100`:
    - A100-40GB pair container 1 prints the wrong-GPU marker: it gets a `wrong_gpu` stub for both loads, it is replaced once by index 6 with `first_load` 0.8, and only the probe is booked;
    - A100-40GB B = 4 item 2 prints the marker too: it gets one `wrong_gpu` stub for load 0.8, and **no** replacement.
  - `test_rehearsal_crash_resume_and_analysis_errors`, parametrised as B1.8a's: Ctrl-C after a child stored pending records.
    - The worst case (the item budget) is booked, and the teardown runs.
    - The next session analyses and stop-checks before buying.
    - With two `b18_error` pair containers, it stops with `analysis_errors` before any purchase.
  - `test_rehearsal_runtime_failures_stop`: two `did_not_start` failures in one session give a stop with reason `runtime_failures`.
  - `test_ready_guard`: with `TIERC_READY` False, `--tierc --dry-run` returns 0 and prints the cost and `TIERC_READY False`; `--tierc` returns non-zero before any `modal run`, ledger write or measured file.
  - `test_flags_are_exclusive`: `--tierc --b18a`, `--tierc --topup`, `--tierc --resume` and `--tierc --pilot` each error.
  - `test_preflight_refuses_a_live_app`: `modal app list --json` returns one live capacitybench app. `tierc_main` returns 1 before any `modal run`; there is no ledger file, no lock file, and no `modal_teardown.sh` call.
  - `test_caffeinate_on_darwin_only`: with `sys.platform` monkeypatched to "darwin", the `Popen` spy sees `["caffeinate", "-dimsu", "-w", str(pid)]` on a real run, and not on `--dry-run`. On "linux" there is no call.
  - `test_window_warning`: with the clock at 15:00 UTC the warning is printed; at 06:00 it is not. rc is 0 either way.
  - `test_gitignore_covers_the_tierc_dir`: `git check-ignore` reports `data/measured/tierc/x.lock`, `x.tmp` and `logs/a.log` as ignored, and the measured JSON as not ignored.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/test_tierc_rehearsal.py tests/test_tierc_runner.py tests/test_b18a_rehearsal.py tests/test_modal_profiling.py tests/test_b18a_exact.py tests/test_tierc_plan.py tests/test_tierc_modal.py`, then the full suite.
- [ ] **Step 5: Commit** with the message `feat(v2): run_plan --tierc: tier (c) through the B1.8a machinery (own file, cap, ledger session, total-cap stop, preflight; no interim r); launch rehearsal`.

### Task 5a: The tier (c) analysis: replay, the UUID primary and the claims

**Model:** stronger (judgment). This task holds the confirmatory statistics and the claim mapping.

**Files.**
- Create: `analysis/tierc_analysis.py`.
- Test: `tests/test_tierc_analysis.py` (new).
- Modify the test helper in `tests/test_inrun_rebuild.py`:
  - thread `w_ms` (default 10.0) through `synthetic_b18a_doc`, `_build`, `_entry` and `_phase`;
  - `_build` is `lru_cache`d, so `w_ms` joins its cache key;
  - `_phase` reads the global `W_TRUE` today, and reads `w_ms` instead.

  The default is unchanged, so its tests are unchanged.

**Interfaces.**
- **Consumes:**
  - `tierc.b18a_view`, `containers`, `uuid_of` and `profile_inputs` (Task 1); `runner.analyse_b18a` (Task 4a);
  - from `validate`: `end_to_end_check`, `equivalence_over_runs`, `_b18a_pairs`, `_exhausted`, `clock_line` and `STOP_KEY`;
  - `generate_v2.V2_REARM_MS`, `schema.GapModel`, and `rebuild_tiers.dumps`/`sha256`.
- **Produces:**
  - `RULE = "tierc-r3"`, and `class IncompleteRun(ValueError)`.
  - **`prepare(doc) -> dict`:** a temporary-file copy (as `_b18a_left` does; `analyse_b18a` takes a path) on which `runner.analyse_b18a` runs for both tier (c) protocols, so no pending record is left. It is idempotent and computes no r.
  - **`results(doc, prof, calibration_doc=None, planned_k=S.TIERC_K) -> dict`**, on a prepared doc, where `prof` is `tierc.profile_inputs(...)`'s output. It raises `IncompleteRun` unless every GPU is exhausted (`V._exhausted(tierc.containers(doc, g), planned_k[g])`) or the doc holds a stop (ruling R7). Keys:
    - **`runs`:** per usable container (from `V._b18a_pairs(view)`, so a stop's `last_index` applies) and load, `end_to_end_check(e, prof["tables"][gpu], prof["blocking_ms"][gpu], GapModel(**prof["gap_model"]), accounting="v2b", max_batch=16, wait_ms=20, rearm_ms=V2_REARM_MS, nonblocking_ms=prof["nb"], fifo=V.clock_line(e))`, plus `uuid`, `load_order`, `max_batch` and `wait_ms`.
    - **`conditions["<GPU> load=<load>"]`:**
      - `primary`: G3. Group the condition's runs by `uuid` (a missing UUID becomes its own unit, `"missing:<host>"`, flagged `uuid_missing`). Each unit's value is the mean of its containers' `log_ratio`. Then `equivalence_over_runs(units, alpha=S.TIERC_ALPHA)`, so `k` is the number of distinct UUIDs and k < 3 is `not_testable`.
      - `container_sensitivity`: `equivalence_over_runs(runs, alpha=0.05)`.
      - `k_containers`, `k_uuid`, `k_eff` (Kish: (Σ n_u)² / Σ n_u²), `uuid_sizes` and `stopped_short`.
      - `measured_utilisation`: the mean over runs of Σ handler time of every post-warm-up batch on the record's clock line (`V.clock_line`), divided by 600 s.
    - **`claims` (G2):**
      - a condition is `"established"` iff its `primary.outcome3 == "pass"` and its GPU is not `stopped_short`;
      - otherwise it is `"not_established"`, with `reason` ∈ {inconclusive, fail, not_testable, stopped_short};
      - a GPU is established iff both its loads are;
      - `headline = {"primary": "all_tasks", "secondary_excludes_oracle_gpus": [not-established GPUs]}`.
    - **`sensitivity_rescale`**, report-only, for not-established GPUs with a primary mean. Per load:
      - ε = the mean over runs of (log sim p95 at h′ × 1.02 − log sim p95 at h′ × 0.98) / log(1.02/0.98), using the same replay with `n_boot=2` (gap and nb fixed);
      - factor = exp(−mean_log_r / ε).

      The GPU factor is exp(mean over its testable loads of −mean_log_r / ε) (ruling R15).
    - **`inputs`:** the sha256 of the measured file, the profiles file and the calibration file; `RULE`; and the replay settings.
  - **CLI:** `python -m analysis.tierc_analysis MEASURED_JSON --out data/v2/tierc_results.json [--profiles data/v2/profiles_rebuilt.json] [--calibration data/measured/bge-reranker-v2-m3.json]`.
    - It checks both registered sha256 values, and exits 2 with a message on a mismatch or `IncompleteRun`, writing nothing.
    - It runs `prepare`, then `results`, then Task 5b's `diagnostics` and `b4_report`.
    - Its output is byte-deterministic (`rebuild_tiers.dumps`).

- [ ] **Step 1: Failing tests** in `tests/test_tierc_analysis.py`.
  - **Helper `_tierc_doc(w_ms=20.0, uuids=None)`:** `synthetic_b18a_doc(w_ms=20.0)`, relabelled to `"tierc"`. Each record gets `tierc_check`, `host.fp_before.uuid` (default: distinct per container), `host.cal_ms`, `max_batch` 16, `wait_ms` 20 and `load_order`.
  - **Helper `_truth_prof(scale=1.0)`:** the `profile_inputs` shape built from the synthetic truth: h′(b) = h(b) + (g1_gpu − g_common) + γ (b − 1), times `scale`; g_common is the median of g1; nb = `NB_TRUE`. `planned_k` = {T4: 3, L4: 3}.
  - **Spy `_set_log_ratios(monkeypatch, values)`:** patches `V.end_to_end_check` to return chosen `log_ratio`s per (gpu, container, load), as `tests/test_rebuild_tiers.py` does.

  The tests:
  - `test_replay_equals_end_to_end_check_on_a_relabelled_copy`: each run's `log_ratio` equals `V.end_to_end_check` on the hand-relabelled (`"B1.8a"`) record with the pinned arguments (Review focus 2). Each run records `wait_ms == 20` and `max_batch == 16`.
  - `test_truth_profile_is_centred`: on `_truth_prof()`, every |mean log r| < 0.02, and every `outcome3` is in ("pass", "fail", "inconclusive"). With k = 3 containers, the interval width is not pinned (the tier (a) precedent).
  - `test_claim_mapping` (spy): log ratios chosen to give pass on T4 at both loads, inconclusive on L4 at 0.8, and fail on L4 at 0.5. T4 is established; L4's conditions are not established with the matching reasons; the headline's secondary list is ["L4"].
  - `test_shifted_profile_moves_back` (real replay on `_truth_prof(1.15)`): the mean log r has the sign of the shift, ε > 0, and the GPU factor lies below 1. Pin the factor's range only after checking it once against the generator; record the observed value in the test's comment.
  - `test_uuid_repeats` (spy): on T4, containers 0 and 1 share a UUID.
    - The primary has k 2, `not_testable`, and claim reason `not_testable`.
    - `container_sensitivity` has k 3, and `k_eff == 9 / 5`.
    - The unit value is the mean of the two containers' log r.
  - `test_missing_uuid_is_its_own_unit`: one container has no `host`. Its unit is `missing:<host>` and `uuid_missing` is flagged.
  - `test_stop_freezes_and_marks_stopped_short`: `planned_k` T4 5 and a stop with `last_index` {T4: 1}.
    - T4 is judged on containers 0–1 (k 2, not_testable), `stopped_short` True, not established.
    - L4 is exhausted and judged as usual.
  - `test_refuses_an_incomplete_run`: `planned_k` T4 5, with no stop, raises `IncompleteRun`. The CLI exits 2 and writes nothing.
  - `test_alpha_is_0p05`: every primary has `confidence == 0.90`.
  - `test_utilisation_on_a_hand_record`: a small exact record with known handler times gives the hand value.
  - `test_cli_is_deterministic_and_checks_hashes`:
    - two CLI runs on a temp measured file, with the expected sha256 values monkeypatched to the temp files', give identical bytes;
    - the real constant against a temp profiles file exits 2.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** Do not run on any real tier (c) file; none exists.
- [ ] **Step 4: Run** `tests/test_tierc_analysis.py tests/test_inrun_rebuild.py tests/test_rebuild_tiers.py`.
- [ ] **Step 5: Commit** with the message `feat(v2): tier (c) analysis (replay, per-GPU UUID primary, container sensitivity, claims, rescale sensitivity)`.

### Task 5b: The G4 diagnostics and the B = 4 report

**Model:** stronger (judgment), with a narrower scope than 5a. Nothing here decides a claim.

**Files.**
- Modify: `analysis/tierc_analysis.py`.
- Test: `tests/test_tierc_diagnostics.py` (new).

**Interfaces.**
- **Consumes:** Task 5a; from `inrun_rebuild`: `collect`, `estimate` and `_phase_rows`.
- **Produces:**
  - **`diagnostics(doc, prof, calibration_doc=None) -> dict`** (G4), report-only, `"decides": False`. A per-GPU failure is stored as `{"error": ...}`, never raised. It holds:
    - **(a)** checks 1, 2 and 2b at W = 20: `IR.estimate` on the view's rows and phases for that GPU alone, with `wait_ms=20`, `rearm_ms=V2_REARM_MS` and **`sweep=prof["sweep"]`** passed explicitly, so `profiles_measured.json` is never read (ruling R25). A GPU missing key 1 or 16 is reported as `{"error": ...}`: a missing check is reported as missing.
    - **(b)** per container, the start-up `host.cal_ms["16"]` against the calibration file's usable containers (from `V._b18a_pairs(calibration_doc)`): the log ratio to their median, and whether it lies within their [min, max]. Also the per-GPU median log ratio.
    - **(c)** per container and load, the full-batch share (n == 16 among `_phase_rows`).
    - **(d)** the fill-start delay of full batches that filled after the previous handler ended: `gap_ms − last_ms` over `_phase_rows` rows with b == 16 and `last_ms >= 0`; its median per container and per GPU.
    - **(e)** the re-arm extra per container:
      - busy: median over partial-queued rows of (`gap_ms` + γ_gpu (16 − b)) − median over full-queued `gap_ms` − 20. This needs at least 3 full-queued and 5 partial-queued rows; γ_gpu is `prof["gamma"][gpu]`;
      - idle: median over idle b = 1 rows of `start_minus_first_ms` − 20.
    - **(f)** tier (c) UUIDs also seen in the calibration's usable containers.
  - **`b4_report(doc, prof) -> dict`**, report-only, `"decides": False` (ruling R24). It needs its own selection, because `_b18a_pairs`, `b18a_containers` and `IR.collect` require both loads and return nothing for B = 4.
    - **Selection:** records with protocol `tierc-b4`, `duration_s == 660`, `V._run_region(e) == "us-west"`, not `excluded`, no `b18_error`, and a `tierc_check`, taken from the prepared doc (Task 5a's `prepare` applied the pre-r exclusions and the clock check).
    - **Exclusions** are listed per container with their reason, and errors with their message.
    - **Per usable container:**
      - the full-batch share (n == 4);
      - the fill-start delay as in (d), classifying full batches on b == 4 yourself from `IR._phase_rows` on the relabelled record;
      - the measured p95;
      - `end_to_end_check(..., max_batch=4, wait_ms=20, ...)`'s r against the rebuilt table.
    - **Per GPU:** `equivalence_over_runs` over the containers' r. With k = 4 it is labelled descriptive.

- [ ] **Step 1: Failing tests** in `tests/test_tierc_diagnostics.py`.
  - `test_diagnostics_are_report_only`: the output has `decides` False, and Task 5a's claims are identical whether `calibration_doc` is None or given.
  - `test_checks_near_zero_on_the_truth`: on `_tierc_doc()` with `_truth_prof()`, every |check 1|, |check 2| and |check 2b| < 6 ms.
  - `test_sweep_is_passed_explicitly`: with `build_profiles.OUT_PATH` monkeypatched to a missing path, the diagnostics still compute.
  - `test_cal_drift`: uses `host.cal_ms["16"]`; a container at 1.05 × the calibration median gives log ratio log 1.05 and `within_range` False.
  - `test_fill_start_delay_on_a_hand_record`: a small exact B = 4 record with three full batches filling 15, 20 and 25 ms before their start gives a median delay of 20 ms. The full-batch share equals the hand value.
  - `test_b4_selection_and_exclusions`: of four B = 4 records, one wrong_gpu (A100-80GB name) and one with a clock fault are listed as excluded with their reasons. The other two are reported, with r computed at `max_batch=4`, `wait_ms=20`. A pair record in the same doc is not picked up.
  - `test_rearm_extra_needs_enough_rows`: with 2 full-queued rows the busy path is None, with a reason.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/test_tierc_diagnostics.py tests/test_tierc_analysis.py tests/test_inrun_rebuild.py`.
- [ ] **Step 5: Commit** with the message `feat(v2): tier (c) G4 diagnostics and the B = 4 report (report-only)`.

### Task 6: The README run sheet for tier (c)

**Model:** cheap (mechanical).

**Files.**
- Modify: `modal_profiling/README.md`. Add the section "Tier (c) confirmatory run: the owner's run sheet" after the B1.8a run sheet, and update the `plan.py` row's caps ($15 per session; $180 in total).

**Content (state each point; keep it short):**
- **Preconditions.**
  - `TIERC_READY` is True only after Addendum 5 and its reviewed flip commit.
  - The owner's go-ahead is at the exact dry-run cost.
  - It runs on a later day than the calibration (B1.8a ran 2026-12-26 to 2026-12-28).
- **Commands.**
  - The dry run: `python -m modal_profiling.run_plan --tierc --budget-usd 15 --dry-run`. It costs $0 and works while not READY.
  - Each session: `caffeinate -dimsu python -m modal_profiling.run_plan --tierc --budget-usd 15`. The command starts `caffeinate` itself on macOS, but keep the machine on AC power with the lid open.
  - After each session: `bash scripts/modal_teardown.sh && modal app list`.
  - Repeat until it prints `tier (c) queue empty` or a stop.
  - Then `python -m analysis.tierc_analysis data/measured/tierc/bge-reranker-v2-m3.json --out data/v2/tierc_results.json`. It refuses before the run is complete or stopped.
- **Session rules.**
  - There are at least 5 sessions at $15, and the order is round-robin (T4, L4, L40S, A100-40GB, A10). The 8 B = 4 items run last.
  - Aim for 04:00–12:40 UTC (the run prints a warning outside it).
  - Run inside `tmux`.
  - **No other Modal spend from the first tier (c) session until the tier (c) analysis has run, including echo probe session 2** (ruling R23). Other spend could end tier (c) at the total cap, and a teardown from another session would kill a tier (c) child.
  - **If the preflight refuses** (a live capacitybench app): check `modal app list` and make sure no other session is running. Only then run `bash scripts/modal_teardown.sh` by hand.
  - The first session after the flip rebuilds the image layer that mounts `specs.py`, inside the first child's wall limit. The slack is enough; a slow first item is expected.
- **What a session can print.**
  - `END of session ...` (the session cap: run again).
  - The stops, which are final: `budget` at the $77 tier (c) cap, `total_cap` at the $180 project cap, two `analysis_errors`, or two `runtime_failures` in a session. There is no NONEQUIV abort and no top-up.
  - Exclusions are printed. No ratio, r or p95 comparison is printed during the run, and nobody reads the measured file for r before the analysis CLI.
- **Expected cost.**
  - The planned cost is $66.54 at the price sheet: 48 pair containers of 1700 s ($58.28), plus 8 B = 4 containers of 860 s ($8.26).
  - The tier (c) cap is $77; the project cap is $180.
  - The last item may book past the cap by its item budget minus its cost: at most about $1.11 (an A100-40GB pair) or $1.10 (an A100-40GB B = 4 item).
- **Files.** The tier (c) measured file is `data/measured/tierc/bge-reranker-v2-m3.json`, separate from the B1.8a file; the ledger is shared under the session `tierc`. Lock, tmp and log files there are git-ignored.

- [ ] **Step 1: Write the section.** Check that it holds no absolute local paths.
- [ ] **Step 2: Commit** with the message `docs(v2): tier (c) run sheet`.

---

## Rulings made in this plan

Each ruling decides a point where the rulings file, D5 and the code conflict or are silent. Each gives its reason, and the cost if it is wrong.

| # | Ruling | Why | Cost if wrong |
|---|---|---|---|
| R1 | **The B = 4 phase runs as its own plan item, in a fresh `FixedB4W20` container, after every pair item and replacement, on 4 containers per GPU.** It is never replaced and never counted, and it is report-only. This departs from D5's wording "as a third phase in their containers", and the departure is disclosed. | A batched class fixes B, so any other B is necessarily another container. Inside the pair's child, the B16 container would idle-bill up to 300 s while B = 4 ran, and a B = 4 crash would lose the pair's unreturned data. As its own item it gets failure isolation, and confirmatory spend comes first under the cap. k = 4 (controller decision) keeps the plan near the approved ~$67. | The fill-start delay is measured on a different container (possibly a different host) from the pair it accompanies, and k = 4 gives a descriptive interval only. It is report-only, so no claim moves. |
| R2 | **The B = 4 container keeps the shared start-up calibration.** | One `enter` path, no new code. It records the GPU UUID and cal_ms for the diagnostics. | About $0.8 more than skipping it at k = 4. |
| R3 | **Static decorator classes**, not `with_batching` or `with_options`. | Auditable in source, and registered by hash. It needs no unverified client-version behaviour and no $ probe. | None known. |
| R4 | **No per-container `with_options`.** | Each item is its own `modal run` app, so every container is already fresh, as in B1.8a. | None. Repeats of a physical GPU are handled by G3. |
| R5 | **Records are stamped `tierc` / `tierc-b4`, in a separate file; the B1.8a readers see them only through `tierc.b18a_view`. The Addendum 4 files are unchanged, and so is the `validate` entrypoint.** | No B1.8a reader can pool tier (c) data, and the Addendum 4 hashes stay valid. | A reader reached without the view silently takes the legacy path (Review focus 2, tested). The `tierc` entrypoint mirrors `validate` (about 100 duplicated lines). |
| R6 | **No interim r; no NONEQUIV abort; no top-up.** The stops are budget, total_cap, runtime_failures and analysis_errors. | D5 is single-stage. Claims are per GPU, so a 2-GPU abort would only censor good GPUs. Not computing r removes the forking path of an operator stopping on interim r. | A gross platform shift is not caught early: up to about $35 more could be spent on T4, L4 and A10. Exclusions and failures are still printed. |
| R7 | **The analysis CLI refuses until every GPU is exhausted or a stop is stored.** | It enforces the single look. With R23, every recorded way a run ends (a stop, or every GPU exhausted) leaves one of the two; a run the owner abandons, or one that ends on an unrecorded error, leaves the analysis refusing until the owner records an `owner` stop (`runner` CLI), which marks the unfinished GPUs stopped_short. | No progress view of outcomes. The dry run shows items left. |
| R8 | **A GPU not exhausted at a stop is `stopped_short` and "not established".** Its outcome3 is still reported. | It mirrors B1.8a's FAIL ("stopped_short") and G2. The stops never read r, so judging available data would not bias, but the conservative label avoids a claim on a partial plan. | A GPU that passes on fewer containers is not credited. |
| R9 | **Load order: an even index starts at 0.5, an odd one at 0.8. A replacement inherits the order of the container it replaces.** | It counterbalances per GPU (D5), and holds the balance among usable containers when exclusions hit one order. It is outcome-independent, since exclusions are decided before r. | None material. |
| R10 | **B = 4 seeds:** `derive_seed(f"validate:r3b4:{gpu}:0.8", "run", idx)`. | The rulings fix only the pair seeds. This tag is disjoint from r2, r3 and every other registered tag. | None. |
| R11 | **Rates are computed from `profiles_rebuilt.json` under a sha256 check, and stamped with `profiles_sha256`. The runner never builds profiles for tier (c).** | It pins the graded artifact (R7 of 2026-12-29). The `kind == "validate"` path would rebuild `profiles_measured.json`. | None. |
| R12 | **Tier (c) cap: $77, with B = 4 items counted against it.** | $77 ≥ 1.15 × $66.54 = $76.52 (rounded up, controller decision), ($66.54 excludes replacements; the approved ~$67 was the pair plus 15% replacements without B = 4, so like for like this plan is about $75.3, corrected after the Addendum 5 review). $96.26 + $77 = $173.26 ≤ $180. | If replacements exceed about $10.5 (about 16% of the plan), a budget stop leaves GPUs `stopped_short`. Raising the cap needs an owner decision and a row. |
| R13 | **The GPU order is B1.8a's (A10 last).** | It is owner decision 3 of 2026-12-25, and its A10 scheduling rationale still holds. | None. |
| R14 | **UUIDs come from `host.fp_before.uuid`. A missing one counts as its own unit, flagged. `k_eff` is Kish's.** | The rulings name the UUID as the unit but not these edge cases. | A missing UUID may inflate k. Expect it to be rare: it was present on every B1.8a record. |
| R15 | **Elasticity is a central difference of ±2% on h′ through the same replay (gap and nb fixed), averaged over containers. The GPU factor is the log-mean over its testable loads.** | The rulings say "log r / elasticity" for one table per GPU. The risk review used the same perturbation. | A different but equally defensible factor. It is report-only. |
| R16 | **Records carry `session_id` and `t_start_unix`.** | They support the ≥ 2-session and run-window disclosures. | None. Leave-one-session-out is not registered for tier (c). |
| R17 | **Operations.** The window is a warning only. `caffeinate` starts automatically on macOS. A pre-flight check refuses to start a session while any capacitybench app is live; it runs before the session lock and `_run_session`, so a refusal books nothing and tears nothing down. | B1.8a lost two containers to a sleeping laptop. The teardown kills every capacitybench app, so concurrent sessions destroy each other. A window rule would be day selection, which the rulings forbid. | None. |
| R18 | **The tier (c) item budget is max(1.5 × cost + $0.05, the minimum budget).** | Otherwise the B = 4 wall limit is shorter than its child (Review focus 4). B1.8a items are unchanged. | The worst-case booking on an interrupt rises by about $0.5 for a B = 4 item. |
| R19 | **`TIERC_READY` lives in `specs.py`; Addendum 5 registers `specs.py`'s sha256 as it will be after the flip. The flip commit applies exactly the registered `sed`.** | The flip then reproduces a registered hash, rather than changing an unregistered file. | None. |
| R20 | **α = 0.05 per side (a 90% interval)**, not B1.8a's 0.0294. | D5: single stage, no top-up. | None. |
| R21 | **The tier (c) container body runs no live simulation (`legacy_sims` False).** No `ok`, `rel_error`, `sim_p95_ms`, `median_table` or `host_vs_median_ratio` is stored or printed. | With the rebuilt table as the spec's table and W = 20, `median_table.rel_error` would be the confirmatory statistic minus the re-arm term, computed and printed on every phase: an interim look. | The live sanity check B1.8a had is lost. Exclusions and the attribution check still run. |
| R22 | **One spec builder (`tierc.driver_spec`) serves the entrypoint and the body test, and it states every key the body reads.** | A missing key raises only after the paid 660 s phase. | None. |
| R23 | **A `total_cap` stop is recorded when the project cap ends a tier (c) session. No other Modal spend runs from the first tier (c) session until the tier (c) analysis has run** (echo probe session 2 waits). | Without the stop, a total-cap END leaves the run neither exhausted nor stopped, so the analysis could never run. Without the rule, other spend could trigger that END, and another session's teardown could kill a tier (c) child. | Echo probe session 2 ($1.31) is delayed by the length of tier (c). |
| R24 | **The B = 4 report selects its records directly** (protocol `tierc-b4`, 660 s, us-west, not excluded, no error, `tierc_check` present), after the same pre-r exclusions and clock check as the pair. Exclusions are listed with their reasons. | The B1.8a readers require both loads and return nothing for B = 4. | None. It is report-only. |
| R25 | **The G4 check (a) takes the sweep from the rebuilt file's `provenance.inrun.sweep_h_ms`, passed explicitly.** | `IR.estimate` with no sweep reads `profiles_measured.json`. With it passed, the analysis reads only the three hashed inputs. | None. |

## Concerns and flags for the controller

1. **Money.**
   - The planned cost is $66.54 at the price sheet (pair $58.28, B = 4 at k = 4 $8.26), close to the approved ~$67.
   - With the $77 cap, the project can reach $173.26 of $180, plus the last item's overshoot (at most about $1.11).
   - Echo probe session 2 ($1.31) fits within the cap, but waits until tier (c) is analysed (R23).
   - Dropping B = 4 entirely would save a further $8.26; it is report-only.
2. **Overshoot.** The cap check uses booked cost. The last item may book up to its item budget minus its cost past the cap. The total-cap guard stops any further item; it does not claw back the overshoot.
3. **Concurrency.** `scripts/modal_teardown.sh` stops every `capacitybench*` app. The pre-flight check stops a tier (c) session from starting over a live app. Only the no-other-spend rule (R23) stops another session from tearing a tier (c) child down.
4. **G1 honesty.** The registered expectation is P(all 10 pass) of about 0.64 with no drift, 0.42 at 1% drift and 0.17 at 2%. L40S may end not testable on G3: its calibration ran 3 of 4 containers on one GPU. Both must be in Addendum 5 before the flip.
5. **The live sanity check is gone (R21).** If a container misbehaves in a way the exclusions do not catch, it shows only in the analysis. That is the price of the single look.
6. **Downstream wiring is out of scope.** The headline variants and the rescale sensitivity are computed here as data. Applying them to the `frozen-v2` scores (`analysis/v2_report.py`) is a later, separately registered step.

---

## Controller steps after Task 6 (not delegated)

1. **Verify.**
   - Run the full suite, and check the repo for absolute local paths.
   - `shasum -a 256` of all 10 Addendum 4 code files equals Addendum 4's values. `scripts/modal_teardown.sh` is unchanged.
   - The B1.8a file, `profiles_measured.json` and `profiles_rebuilt.json` are unchanged.
   - Each task was reviewed by a fresh reviewer, and the branch by `/code-review` before the PR.
2. **The dry run ($0, while not READY):** `python -m modal_profiling.run_plan --tierc --budget-usd 15 --dry-run`. Keep its cost line verbatim.
3. **The post-flip hash:** `sed 's/^TIERC_READY = False/TIERC_READY = True/' modal_profiling/specs.py | shasum -a 256`.
4. **Addendum 5** in `docs/v2/preregistration.md`, section 3.2, written after the tier (c) code landed and was reviewed, and before any tier (c) data. Its text items:
   1. **Scope.** No tier (c) data exists, and no v2 scored-task model output was seen. Tier (c) is confirmatory; tiers (a) and (b) stand as recorded.
   2. **G1:** the operating characteristics (0.64 / 0.42 / 0.17; 0.85 at the LOCO point estimates; P(any fail) ≤ 0.03 unless drift ≥ 2%), and the elasticities (2.8–3.9 on T4, L4 and A10; 1.2 on A100; 1.5 on L40S). They are registered as an expectation, not a rule.
   3. **G2:** established only on outcome3 = pass; inconclusive and fail are both "not established", and inconclusive is reported as such; claims are per GPU; the primary and secondary headline; the report-only rescale (R15).
   4. **G3:** the physical-GPU primary (mean log r per UUID; k = distinct UUIDs; k < 3 not testable; counts still count containers; no top-up for repeats); the container-level sensitivity with `k_eff`; the L40S disclosure.
   5. **G4:** the diagnostics as Task 5b lists them. They are report-only, with no drift sentinel and no day selection. A check that cannot be computed is reported as missing.
   6. **The single look (R21, R6, R7):** tier (c) records hold no sim/measured ratio; nothing computes or prints r, or a near-r, during the run; nobody reads the measured file for r before the analysis CLI, which refuses until the run is exhausted or stopped.
   7. **The stops and the spend rule (R23):** budget at $77, total_cap at $180, two analysis errors, two runtime failures; no other Modal spend from the first tier (c) session until the analysis has run (echo probe session 2 waits).
   8. **The registered notes:**
      - validation p95 (540–2950 ms) far above the graded targets (200–500 ms);
      - load 0.8 is the least representative condition;
      - the counterbalanced order (R9); ≥ 2 sessions; us-west; the run window; no sleep; A100-80GB as `wrong_gpu`;
      - the rates and seeds; the replay settings;
      - B = 4 report-only, k = 4 per GPU, selected and excluded as R24 states.
   9. **This plan's rulings R1–R25,** and the departure from D5's "third phase in their containers" (R1).
   10. **Code by sha256, at the commit:**
       - new or changed: `modal_profiling/profile_modal.py`, `plan.py`, `runner.py`, `run_plan.py` and `tierc.py`; `modal_profiling/specs.py` (its **post-flip** hash); `analysis/tierc_analysis.py`; `.gitignore`;
       - unchanged since Addendum 4, with all 10 hashes restated: `modal_profiling/validate.py`, `inrun_rebuild.py`, `build_profiles.py`; `capacitybench/sim.py`, `schema.py`, `generate_v2.py`, `prompts.py`, `prompts_v2.py`, `analytic.py`; `analysis/rebuild_tiers.py`;
       - `modal_profiling/abort.py` (unchanged; corrected from the first list) and `scripts/modal_teardown.sh`, which the money path depends on.
   11. **Inputs by sha256:**
       - `data/v2/profiles_rebuilt.json` (`ff8806a4…`): the tables, the rates and, for G4 (a), the sweep (R25);
       - `data/measured/bge-reranker-v2-m3.json` (`42412270…`): the calibration for the G4 drift;
       - `data/measured/rearm_probe_design4.json` (`8331cab4…`): the provenance of R.
   12. **Spend:** the dry-run cost line ($66.54 planned); `TIERC_BUDGET_USD` $77; `TOTAL_CAP_USD` $180 (from $150); the ledger total at registration.
5. **Deviations rows, in the same commit:**
   - Addendum 5;
   - the cap rising from $150 to $180, with the exact value and the dry-run cost (owner decision of 2026-12-28, item 2);
   - B = 4 at k = 4 (controller decision of 2026-12-29).
6. **The flip:** a separate reviewed commit that applies exactly the step 3 `sed`, and names the Addendum 5 commit. Check that `specs.py`'s sha256 now equals the registered post-flip value.
7. **The owner's go-ahead** at the exact dry-run cost. Record it in a Deviations row before the first session.
8. **The run,** on a later day per the README, then the analysis CLI. Commit `data/measured/tierc/bge-reranker-v2-m3.json` and `data/v2/tierc_results.json` with a Deviations row giving the outcomes, the claims and any stop. Nothing is refit.

---

## Changes after the plan review

The independent review of the first draft found 1 blocker, 11 should-fix items and 10 nits. Each is handled here:

| Finding | Handled in |
|---|---|
| B1: the live sims compute and print a near-r | R21; Architecture; Review focus 1; Task 3 (`legacy_sims`, body test (b)/(c), entrypoint static test); Task 4b (`test_rehearsal_r_is_never_computed`, record keys); Task 6; Addendum 5 item 6 |
| S1: a total-cap END strands the analysis | R23; Task 4b (`total_cap` stop, `test_rehearsal_total_cap_stop`); Task 6 (no other Modal spend); Concerns 1 and 3; Addendum 5 item 7 |
| S2: more static assertions read `self.` | Task 3: helpers take `self`, and `test_fixed_helpers_are_verbatim`; the `CB_LEDGER` / `BudgetGuard` count is stated |
| S3: the B = 4 spec is incomplete | R22; Task 1 (`driver_spec`, `test_driver_spec`); Task 3 (the body test uses the builder; b4 asserts `wait_ms` and `duration_s`) |
| S4: where the preflight runs | R17; Task 4a (`preflight_apps`); Task 4b (step 8 of `tierc_main`, `test_preflight_refuses_a_live_app`); Task 6 |
| S5: B = 4 at k = 4 | `TIERC_B4_K`; Task 2 (8 items, $66.54); Task 4b; Task 6; R1, R12 (cap $77); Concern 1; Addendum 5 items 8 and 12; Deviations row |
| S6: B = 4 records are not selected or excluded | R24; Task 4a (`analyse_b18a` for `tierc-b4`); Task 5a (`prepare`); Task 5b (`b4_report`, `test_b4_selection_and_exclusions`) |
| S7: the synthetic truth test fails by construction | Task 5a: `test_truth_profile_is_centred`, the spy-based `test_claim_mapping`, the factor range pinned only after one check, `w_ms` threaded through `_build` and its cache key |
| S8: the frozen list and hash list are incomplete | Global constraints (all 10 files, `modal_teardown.sh`); R25 (the sweep passed explicitly); Task 5b `test_sweep_is_passed_explicitly`; Addendum 5 items 10 and 11 |
| S9: `.gitignore` | Task 4b (files and `test_gitignore_covers_the_tierc_dir`); Task 6; Addendum 5 item 10 |
| S10: Task 4 and Task 5 too big; queue keys | Tasks 4a/4b and 5a/5b; `P.tierc_id` keys every tier (c) queue (Task 2, Task 4a) |
| S11: other paths to r | Task 4b: `condition_verdicts`, `topup_plan`, `b18a_pits`, `compare`, `simulate` patched to raise |
| Nit 1: venv | Global constraints, Tests |
| Nit 2: dry-run READY literal | Task 4b step 4 |
| Nit 3: overshoot | Task 6; Concern 2 |
| Nit 4: the flip by the registered `sed` | R19; controller step 6 |
| Nit 5: utilisation undercounts | Task 5a (`measured_utilisation` on the clock line; `test_utilisation_on_a_hand_record`) |
| Nit 6: `blocking_ms` | Task 1 (`driver_spec` note) |
| Nit 7: image rebuild after the flip | Task 6 |
| Nit 8: what to do if the preflight refuses | Task 4a (the refusal message); Task 6 |
| Nit 9: the untested refusals | Task 3 (`test_tierc_entrypoint_refuses_before_any_spend`: item done, tier (c) cap) |
| Nit 10: G4 (a) may raise | Task 5b (a); Addendum 5 item 5 |

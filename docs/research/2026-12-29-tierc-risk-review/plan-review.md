# Review: tier (c) implementation plan (2026-12-29-capacitybench-v2-tierc-impl.md)

Reviewer: independent, adversarial, read-only. Repo `cb-v2-integrate`, branch `v2-integrate`, HEAD c3c56de, plan uncommitted.
Nothing was modified, committed, run on Modal or spent.

**Checked in this session**
- All 10 Addendum 4 code hashes and the 3 input hashes (`shasum -a 256`) match the registered values today, as do `profiles_rebuilt.json` (`ff8806a4…`) and the B1.8a file (`42412270…`).
- Ledger total is $96.2567 (B1.8a sessions $48.33).
- Plan pricing, recomputed with `plan.py` and `runner.py` (the dridteam venv, PYTHONPATH set to the worktree):
  - pair: $58.2788;
  - B = 4 at k = 6: $12.3845; at k = 4: $8.2563 (saving $4.1282);
  - plan total at k = 4: **$66.5351**;
  - A100 B = 4: item budget $1.66 against $2.17 needed;
  - all five rate rows and g_common 71.3167 / nb 63.9 match `profiles_rebuilt.json`.
- `host.fp_before.uuid` is on every usable B1.8a record and equals `fp_after.uuid`. L40S containers 0, 2 and 3 share `…ab59360be498`.
- Modal docs (Context7, `/websites/modal`) confirm that a class with a `@modal.batched` method may have no other methods. Module-level helpers and static per-class decorators are fine.

## Verdict: ready with changes

The architecture holds up:
- a separate file, protocol stamps and a view adapter;
- the frozen files stay frozen;
- B = 4 runs as its own item, and R18 fixes the wall limit.

There is one blocker against the single-look claim. Several should-fix items would either strand the analysis or break the plan's own "only two static assertions change" promise.

---

## Blockers

### B1. A near-r is computed, stored and printed at run time, which breaks the single look (plan lines 11, 17, 270–272; R6, R7)

**Where it happens.** `_validation_body` computes, for every phase:
- `sim_host` and `sim_median` (`modal_profiling/profile_modal.py:582–583`);
- `V.compare(sim_host, measured)`, which writes `ok`, `rel_error` and `sim_p95_ms` into the record (`:585`);
- `"median_table": V.compare(sim_median, measured)`.

`validate` then prints `rel_error` (`:1355`). The runner saves the child's stdout to `logs/`.

**Why it matters for tier (c).** The plan makes:
- `median_table` = `spec["table"]` = **h′ + g_common, the rebuilt graded table** (plan line 291);
- the legacy sims use "the spec's B and W" (line 270), so B = 16 and W = 20.

So `median_table.rel_error` is the confirmatory statistic minus only the re-arm term. It is computed in-container on every phase, stored in the committed measured file and printed to the log during the run.

**What the plan's tests miss.**
- `test_rehearsal_r_is_never_computed` (line 422) patches only `end_to_end_check`, `apply_b18` and `paired_log_ratio`. It cannot see this, because the container body is faked in the rehearsal.
- The B1.8a records prove the fields exist: every B1.8a record carries `rel_error`, `sim_p95_ms` and `median_table`.

**Fix.**
1. Add a spec key, e.g. `"legacy_sims": False`, set by the `tierc` entrypoint. With it, `_validation_body` skips `sim_host`, `sim_median`, `V.compare` and `host_vs_median_ratio`, and writes none of `ok`, `rel_error`, `sim_p95_ms`, `median_table`, `host_vs_median_ratio`. The default (B1.8a) path stays byte-identical in behaviour.
2. The `tierc` entrypoint prints no per-record ratio (do not copy `:1355`).
3. Tests:
   - in `test_validation_body_under_fakes` (b) and (c), assert those keys are absent;
   - in `test_tierc_entrypoint_safety_steps`, assert `rel_error` and `V.compare` are absent from the `def tierc(` slice;
   - in the rehearsal, assert no stored record or saved log contains `rel_error`.
4. Keep the `'"median_table": V.compare(sim_median'` string in the body: `tests/test_modal_profiling.py:1164` looks for it.
5. Register in Addendum 5 that the tier (c) records carry no sim/measured ratio, and that nobody reads the measured file for r before the CLI runs.

---

## Should-fix

### S1. The analysis can be stranded with no registered way out (plan lines 466, 517; R7; concern 1 at line 603)

**The gap.** `results()` raises `IncompleteRun` unless every GPU is exhausted or a stop is stored. But the total-cap END path (`runner.py:744–752`) ends a session **without recording a stop**.

**Why it is real.** The session-end test compares the item's *minimum budget* (A100 pair $3.05, A100 B = 4 $2.17 under R18), not its cost, against what is left under $180.
- Without outside spend, the $82 tier (c) budget stop always fires first (by my arithmetic: an A100 pair needs tier (c) spend above $79.88 for the budget stop and above $80.69 for the END).
- Any extra spend of about $0.8 or more breaks that, for example echo-probe session 2 at $1.31, which concern 1 explicitly allows ("would still fit, at $179.57"). Once the END fires first, every later session ends at its first item. The run is neither exhausted nor stopped, so the confirmatory analysis can never run.

**Fix.**
- For registered tier (c) items, when `total_left < need`, record a stop (`reason: "total_cap"`, `last_index` over the pair records) before ending.
- Extend `test_rehearsal_total_cap_binds` (line 435) to assert the stop record and that the CLI then runs, with `stopped_short`.
- Correct concern 1: an echo probe during or before tier (c) can trigger exactly this.
- In the README, forbid other Modal spend until tier (c) has finished or stopped.

### S2. More than the two named static assertions break (plan lines 246–248, 253–255)

`_fixed_enter(obj)` and `_fixed_score(obj, xs)`, "moved verbatim", would turn `self.` into `obj.`. These tests look for `self.` in the `class Fixed … def o2_o3_driver` slice:
- `tests/test_modal_profiling.py:858` (`"**self.sc.meta()"`);
- `:1161` (`"calibrate(self.sc"`);
- `:1162` (`'"cal_ms": self.cal'`);
- `:1282` (`"self.t_enter = time.time()"`).

**Fix.** Name the helpers' first parameter `self` (`def _fixed_enter(self):`, `def _fixed_score(self, xs):`) so the moved text really is verbatim and those assertions hold. Otherwise list them as exceptions in Global constraints.

Also keep `tests/test_modal_profiling.py:1233` balanced: `SRC.count('os.environ.get("CB_LEDGER")') == SRC.count("BudgetGuard(budget_usd")`. The `tierc` entrypoint must contain each exactly once.

### S3. The B = 4 spec is under-specified; a missing key loses a paid phase (plan line 292)

**The problem.** `_validation_body` reads several keys unconditionally:
- `spec["table"]` (`profile_modal.py:533`);
- `spec["blocking_ms"]` (`:537` and `:596`);
- `spec["o1_home_ms"]` (`:596`).

The b4 spec lists only "cls, max_batch 4, loads [0.8], rate, seed, o1 False". It omits those three keys, plus `wait_ms` 20 and `duration_s` 660.

**What goes wrong.**
- A missing key raises a `KeyError` *after* the 660 s phase has run. The driver fails, the records are lost, the worst case is booked, and the failure counts toward `runtime_failures`.
- A missing `wait_ms` stamps 10, which mislabels the record.

**Fix.**
- State the b4 spec in full: the pair's keys, with the listed overrides.
- In `test_validation_body_under_fakes`, build the spec with the entrypoint's own spec builder (factor out `_tierc_spec(variant, …)`), not by hand, and assert `wait_ms == 20` and `duration_s == 660` on the b4 record.

### S4. The run-time preflight's placement is unspecified (plan line 374; test line 442)

`_run_session`'s `finally` always:
- writes a ledger row (`runner.py:838–840`, which writes a $0 row when nothing was booked);
- runs `modal_teardown.sh` (`:842–851`), which stops **every** `capacitybench*` app.

A preflight that raises inside the `try` would therefore book a row and tear down the very live app it detected (an echo-probe session, say).

**Fix.**
- Run `preflight_apps` in `tierc_main`, or at the top of `run_plan` before the session lock and `_run_session`, outside its `try`.
- A refusal books nothing and runs no teardown.
- Assert both in `test_preflight_refuses_a_live_app`: no ledger file, and no `modal_teardown.sh` call.
- In the README: if the preflight refuses, check that no other session is running, then run the teardown by hand.

### S5. Adopt the k = 4 B = 4 ruling: concrete edits

- **`specs.py`:** add `TIERC_B4_K = 4`. Test it in `test_specs_constants`.
- **Task 2:**
  - line 207: indices `0..TIERC_B4_K−1`;
  - line 217: 48 pair + **8** B = 4 items;
  - line 220: indices 0..3;
  - lines 222–223: `tierc_plan().cost_usd() == approx(66.54, abs=0.005)`, pair $58.28, B = 4 **$8.26**.
- **Task 4:**
  - line 396: the dry-run line reads `$66.54 (pair $58.28, B = 4 $8.26)`;
  - line 413: `$66.54`;
  - line 414: "the 8 B = 4 items last";
  - line 429: B = 4 item index 2 is still valid at k = 4.
- **Task 6, line 561:** $66.54; 8 B = 4 containers ($8.26).
- **R12 and concern 1:** 1.15 × $66.54 = $76.52.
- **Decide explicitly:** keep the cap at $82 (more replacement headroom, maximum exposure $82 + overshoot) or lower it to about $77 (in proportion to the approved ~$67). Either way, `test_tierc_cap_covers_replacements_and_fits_the_total` still passes. Record the choice in Addendum 5 item 10.

### S6. The B = 4 report has no record selection and no exclusions (plan lines 362, 489–493)

**Why the existing readers return nothing for B = 4.**
- `V._b18a_pairs` keeps only containers with **both** loads (`validate.py:1845`).
- `b18a_containers` marks a container `complete` only with both loads (`validate.py:1257–1258`) and calls a record without `paired` "pending".
- `IR.collect` and `IR._phases` go through `_b18a_pairs`.

So any of them on the B = 4 view (load 0.8 only, no `tierc_check`, because B = 4 is "not analysed at run time") returns nothing.

**What is also missing.** B = 4 records never get the pre-r exclusions: count_mismatch, container_change, wrong_gpu by name, region, and clock.

**Fix.** Specify that Task 5 selects B = 4 records directly (protocol `tierc-b4`, `duration_s == 660`, `_run_region == "us-west"`, not `excluded`). On a deep copy, apply the same exclusions, either through `runner.analyse_b18a(..., protocol=TIERC_B4)` with the clock check, or an equivalent helper. Excluded records are listed with their reason. Add a test with one wrong_gpu and one clock-fault B = 4 record.

### S7. The synthetic "truth passes" test is likely to fail by construction (plan line 505)

**Why.** `_truth_prof` has only k = 3 containers per GPU (df 2, t₀.₉₅ = 2.92), and the synthetic host effect is ±2% (`tests/test_inrun_rebuild.py:24`) under a sawtooth load reaching 1.4× capacity (`:51`). Between-container SDs of a few percent then give half-widths near the ±0.095 margin.

**Precedent.** The tier (a) test on the same generator deliberately asserts only `outcome3 in ("pass", "fail", "inconclusive")` (`tests/test_rebuild_tiers.py:66–67`).

**Fix.**
- Keep `|mean log r| < 0.02` on the truth.
- Test the claim mapping (pass → established, inconclusive/fail/not_testable/stopped_short → not established, the headline list) with a spy on `end_to_end_check` that sets log ratios, as `tests/test_rebuild_tiers.py:28` does.
- Apply the same caution to `test_shifted_profile_is_not_established`'s factor range [0.80, 0.92]. Check it once against the generator before pinning it.
- Also: `_build` is `lru_cache`d on `variant` only (`tests/test_inrun_rebuild.py:131`), and `_phase` uses the global `W_TRUE`. Thread `w_ms` through `_build`, `_entry` and `_phase`, and into the cache key.

### S8. The frozen list and the Addendum 5 hash list are incomplete (plan lines 32–35, 641–645, 9)

**Global constraints** freeze 5 of the 10 Addendum 4 files. Add `build_profiles.py`, `prompts.py`, `prompts_v2.py`, `analytic.py` and `rebuild_tiers.py` (whose helpers Task 5 imports).

**Addendum 5 item 8** restates only four "unchanged" hashes.
- Restate all 10. `sim.py` is in the frozen list but missing from item 8.
- Add `scripts/modal_teardown.sh`: the money path depends on it.

**Inputs.** `IR.estimate(sweep=None)` reads `build_profiles.OUT_PATH` = `data/v2/profiles_measured.json` (`inrun_rebuild.py:311–315`; `build_profiles.py:23`). Either:
- have Task 5's G4 (a) pass `sweep=IR.sweep_handler(profiles_rebuilt)` (it carries `provenance.inrun.sweep_h_ms`), so the analysis reads only the three hashed files; or
- add `profiles_measured.json` (`f4730268…`) to item 9.

### S9. `.gitignore` does not cover the tier (c) dir (Controller step 8, plan line 652)

`.gitignore:8–10` ignores only `data/measured/*.lock`, `*.tmp` and `logs/` at the top level. The new dir gains `bge-reranker-v2-m3.lock`, `.session.lock` and `.tmp` files and a `logs/` folder of full child stdout, and "commit `data/measured/tierc/`" would sweep them in.

**Fix.** Add `data/measured/tierc/*.lock`, `data/measured/tierc/*.tmp` and `data/measured/tierc/logs/` in Task 4. Decide whether the logs are committed; after B1 they carry no ratio.

### S10. Task 4 is too big for one implementer; Task 5 is borderline (plan lines 345–448, 450–530)

**Task 4** spans:
- about 12 runner touch points: `_run_session` lines 691, 701–715, 725–731 (PIT and top-up), 733–756, 793–822, 835; plus `post_checks`, `item_done`, `item_command`, `item_budget`, `_wall_rate`, `analyse_b18a`, `record_b18a_stop`;
- a new CLI mode;
- 14 rehearsal tests.

Every one of those is a money path. Split it:
- **4a:** the runner functions, each with a unit test: `analyse_b18a(protocol)`, `record_b18a_stop(protocol)`, `tierc_spent_usd`, `tierc_budget_ok`, `tierc_min_budget_usd`, `tierc_queue`, `item_done`, `item_command`, `item_budget`, `_wall_rate`, `preflight_apps`.
- **4b:** the `_run_session` dispatch, `run_plan --tierc`, `.gitignore`, and the rehearsal.

**Task 5:** split G4 diagnostics and the B = 4 report (5b) from the primary statistics and claims (5a). That gives a reviewer the decision path alone.

**Interface notes for 4a.** `b18a_queue`'s keys (`have`, `tried`, `runner.py:529`) are `(gpu, container_index)`. Pair and B = 4 items share those on L40S and A100 (index 0..3). There is no collision today, because replacements start at 6. Still, key tier (c) by `(protocol, gpu, index)` and say so in the interface.

### S11. Make the "never r" rehearsal check cover every path to r (plan line 422)

Also patch these to raise in `test_rehearsal_r_is_never_computed`:
- `V.condition_verdicts` (printed by `_b18a_verdict_checks`, `runner.py:254–257`);
- `V.topup_plan` (`runner.py:557`);
- `V.b18a_pits` (`runner.py:514`).

They show the B1.8a tail of `_run_session` (`runner.py:727–730`) and `b18a_stop_checks` are never reached on the tier (c) path. Add the record-key absence check from B1.

---

## Nits

1. **Venv path** (plan line 58). The worktree has no `.venv`; `.venv/bin/python` fails with "no such file". Name the interpreter: the main checkout's venv with `PYTHONPATH=$PWD`.
2. **Dry-run line** (line 396). It hard-codes `TIERC_READY False`. Print `S.TIERC_READY`.
3. **README overshoot** (line 563). "0.5 × its cost + $0.05" is wrong for B = 4 under R18: the worst-case booking is the item budget, which is the minimum budget. State the overshoot as item budget − cost, at most about $1.11 (A100 pair) and $1.10 (A100 B = 4).
4. **The flip** (R19, Controller step 3). Do the flip commit with exactly the registered `sed`, so the post-flip bytes match.
5. **`measured_utilisation`** (line 471). Built from `_phase_rows`, it keeps only batches with a consecutive predecessor, so it undercounts. Sum the handler time over all post-warm-up batches of the record on the clock line.
6. **`blocking_ms`.** The entrypoint passes g_common (line 291) and the analysis passes per-GPU `overhead_blocking_ms` (line 467). It is harmless under v2b (unused), but say so, or pass g_common in both places.
7. **Image rebuild after the flip.** The flip changes `specs.py`, which is mounted before `run_function(_download)` (`profile_modal.py:55–60`). The first session after the flip therefore rebuilds the download layer inside the first child's wall limit. Slack is at least 270 s on pair items, so it is fine; note it in the run sheet.
8. **README, if the preflight refuses.** Check `modal app list`. Tear down only once sure no other session runs.
9. **Spend-safety test.** `test_tierc_entrypoint_refuses_before_any_spend` should also cover "item already done" and "the tier (c) cap would pass". Both are listed refusals (line 285–286) but untested.
10. **G4 (a) at W = 20.** It may raise when a GPU lacks key 1 or 16 at the floor, and is then stored as `{"error": …}`. That is acceptable, but say in Addendum 5 that a missing check is reported as missing.

## What the run sheet / Addendum 5 additionally needs

- The k = 4 B = 4 ruling, the new planned cost ($66.54 at the price sheet), and the cap decision from S5.
- B1's statement: tier (c) records hold no sim/measured ratio, and the measured file is not read for r before the CLI.
- S1's `total_cap` stop, plus the rule that no other Modal spend runs until tier (c) has finished or stopped.
- The B = 4 selection and exclusion rule from S6.
- The full hash restatement from S8 (all 10 Addendum 4 files, `modal_teardown.sh`, the sweep source of G4 (a)).
- `.gitignore` for the tier (c) dir (S9).

---

# Re-review (revised plan, 786 lines, "Changes after the plan review" at lines 758–785)

This is a scoped, read-only re-review. I checked each earlier finding against the revised text and looked for new money-path or single-look problems in what changed. I re-ran one computation in this session: the minimum item budget per GPU (`runner.b18a_min_budget_usd`). It is T4 $1.09, L4 $1.33, A10 $1.62, L40S $2.81 and A100-40GB $3.05.

## Verdict: ready with changes

The blocker is resolved, and so are all 11 should-fix items. One new should-fix was introduced: a test seed that contradicts the code it tests. Three nits.

## Earlier findings: status

| Finding | Status | Plan lines |
|---|---|---|
| B1: the live sims compute a near-r | **Resolved.** The `legacy_sims` flag, default True so B1.8a is unchanged, skips the sims, `V.compare` and `host_vs_median_ratio`. The body test asserts `V.simulate` and `V.compare` are never called and the keys are absent. The entrypoint prints only load, n, rate and exclusion status, and a static test bars `rel_error`, `V.compare` and `median_table`. The rehearsal patches 8 r paths to raise and scans records and logs. Addendum 5 item 6 registers it. The static test string the B1.8a path needs is kept. | 15, 72–73, 141, 286, 291, 316, 346–348, 360, 483, 486, 656, 694, 730 |
| S1: a total-cap END strands the analysis | **Resolved in the design**, but its test is mis-seeded (see N1 below). A `total_cap` stop is recorded under the tier (c) protocol; a session-cap END stays an END. The no-other-spend rule is in the run sheet, R23 and Addendum 5. | 445–447, 491, 650, 655, 696, 731 |
| S2: more static assertions read `self.` | **Resolved.** The helpers take `self`; `test_fixed_helpers_are_verbatim` pins the moved text; the `CB_LEDGER` / `BudgetGuard` counts are stated. | 274–276, 296, 333 |
| S3: the B = 4 spec is incomplete | **Resolved.** One `driver_spec` builder states every key the body reads, the body test must use it, and the b4 record asserts `wait_ms` 20, `max_batch` 4 and `duration_s` 660. | 140–145, 181–184, 345, 348, 695 |
| S4: where the preflight runs | **Resolved.** It runs in `tierc_main` before the lock and `_run_session`. A refusal returns 1 with no ledger row, no lock and no teardown, all tested. | 405, 463, 502, 651, 690 |
| S5: B = 4 at k = 4 | **Resolved.** `TIERC_B4_K = 4`, 8 items, $66.54 (pair $58.28, B = 4 $8.26), cap $77. $77 ≥ 1.15 × $66.54 = $76.52, and $96.26 + $77 = $173.26. The figures agree across Tasks 2, 4b and 6, R12, the concerns and Addendum 5, with a Deviations row. | 42, 49–50, 122, 124, 227, 237–243, 459, 477–478, 658–660, 685, 747, 751 |
| S6: B = 4 records not selected or excluded | **Resolved.** The run-time analysis covers both protocols; Task 5a's `prepare` runs it on a copy; `b4_report` selects records directly; one test covers a wrong GPU and a clock fault. | 378–382, 385, 532, 605–607, 621, 697 |
| S7: the truth test fails by construction | **Resolved.** The truth test asserts centring only; claim mapping goes through a spy; the factor range is pinned only after one check; `w_ms` is threaded through `_build` and its cache key. | 518–521, 559–565 |
| S8: frozen and hash lists incomplete | **Resolved.** All 10 Addendum 4 files and `modal_teardown.sh` are frozen and restated in Addendum 5. The sweep comes from the rebuilt file and is passed explicitly, with a test. | 32–40, 138–139, 597, 618, 698, 719, 739–746 |
| S9: `.gitignore` | **Resolved**, with a `git check-ignore` test. | 437, 505, 661 |
| S10: task size; queue keys | **Resolved.** Tasks 4a/4b and 5a/5b; `tierc_id` keys every tier (c) queue, done-set and tried-set, and a test checks the L40S pair-0 / B = 4-0 case. | 226, 253, 366–509, 511–626, 395, 420 |
| S11: other paths to r | **Resolved.** | 451, 486 |

## The planner's two decisions

**(1) Child logs git-ignored, not committed: acceptable.**
- It matches the B1.8a and region_exp precedent (`.gitignore:10–11`).
- The evidence that matters is in the records: exclusion `detail` holds the tail of the child's output (`runner.py:794`), and the markers drive the stubs.
- After B1 the logs hold no ratio, so committing them would also have been safe.
- One gap: an ignored log can be lost with the laptop. The controller may want an off-repo archive of `data/measured/tierc/logs/` after the run. This is optional, not a finding.

**(2) B = 4 records get the pre-r exclusions and the clock check at run time through the same function as the pair; they are never replaced and do not count toward the analysis-error stop: sound.**
- `check_record` computes only the clock line, never a sim, so no near-r appears. The single look holds.
- Leaving B = 4 out of the analysis-error stop is right for a report-only phase: such a stop would freeze the confirmatory pair data (`last_index`) because of a report-only fault.
- A defect specific to B = 4 would make every B = 4 record error out with nothing stopping the run. The cost is at most the 8 B = 4 items ($8.26), and `b4_report` lists the errors. That trade is acceptable.
- B = 4 `did_not_start` and `incomplete_trace` still count toward the runtime-failure stop (448). After all pair items, that stop is harmless.

## New in the revision

**N1 (should-fix). The total-cap test seed contradicts the code it tests (line 491).**
- The test seeds the ledger at $178.0 and expects a `total_cap` stop "at its first item, launches nothing".
- The first item is T4 pair 0, whose minimum budget is $1.09. With $2.00 left under $180, `need > guard.remaining_usd()` is false (`runner.py:745`), so the code launches it.
- As written, the test either fails against correct code or pushes the implementer to stop too early.
- **Fix:** seed at least $178.92. $179.0, as in the first draft, works. Alternatively keep $178.0 and assert one T4 pair item runs before the stop. Add a second case where the session cap, not the total, is the binding limit, and assert an END with no stop record (line 447).

**N2 (nit). `prepare(doc)` and `runner.analyse_b18a` (line 532).** `analyse_b18a` takes a *path* and works under a file lock. State that `prepare` writes the deep copy to a temp file, analyses it there, and reads it back, as `_b18a_left` does (`run_plan.py:120–129`), so the measured file is never touched.

**N3 (nit). The budget boundary test (line 415).** "Brings spend to exactly $77.00" depends on float sums. Build the case with `spent = 77.0 − it.cost_usd()`, and assert `spent + 0.01` fails.

**N4 (nit). R7's new sentence (line 680), "every way a run can end leaves one of the two".**
- It covers the registered stops and `total_cap`, not an owner who abandons the run.
- The model-mismatch and "no GPU evidence" `RuntimeError`s (`runner.py:801–811`) also end a session with no stop, though there the intent is to fix the cause and rerun.
- Either soften the wording, or register that an owner decision to end tier (c) is recorded as a stop (`reason: "owner"`) before the analysis runs.

**No other new money-path or single-look problem found.** Specifically:
- The preflight runs before the lock, and two concurrent `tierc_main` runs still collide on the lock.
- `CB_SESSION_ID` is passed through.
- With `legacy_sims` False, `measured_p95_ms` is no longer stored. Nothing downstream needs it, because exact records carry `requests`.
- The host table and capacity are still computed, which is harmless.
- The $77 cap leaves about $10.5 for replacements, as R12 discloses.

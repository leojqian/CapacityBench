# Review: spec 10 frozen-v2, revision 4.1 (`spec10-frozen-v2-draft-rev4.md`)

Reviewer: independent, clean context, read-only. Repo `cb-v2-integrate` at 5f4351d (`v2-integrate`, clean). `data/v2/profiles_rebuilt.json` sha256 `ff8806a4…eaf`, which I confirmed and which equals `modal_profiling/specs.py:282`. I ran no draw or simulation in any namespace. Scratch scripts:
- `<scratchpad>/rv10b/rule.py`: the settings rule and N1–N5, reimplemented on `generate_v2.nonblocking_overhead_ms`, `schema.interp_latency` and the gap median.
- `<scratchpad>/rv10b/props.py`: the low-rate clip and sub-second shares, through `generate_v2._anchors` and `_median_gpu`.
- `<scratchpad>/rv10b/embed_old.py` and `curve.py`: the old bge-m3 curves.

I also ran the drafter's `rev3calc/degen.py`. The only network calls were two reads of the public drand chain info.

**Verdict: CHANGES REQUIRED.** Critical 0, Important 6, Minor 16.

Every Important finding can be fixed locally in the text or in an AC. Most of them must be fixed **before** `docs/tasks/10-frozen-v2.md` is first committed (S10). Once S10 exists and spec 12's sweep has run, any change to the rule sections counts as a change made after the embed data existed.

## What holds up (checked)

- **The settings rule reproduces from the tables.** I reimplemented it independently and got the same numbers:
  - `rerank-qwen3-std`, no T4: e = 262.6455 ms, c = 7.7403 req/s, reference `rerank-std`. The raw menu (287.276, 502.732, 718.189) rounds to **(300, 500, 700)**. The raw rates (2.5333, 20.2665) round to **(2.5, 20.3)**. N1–N5 all pass. Containers needed at m2 and hi: L4 11, A10 8, L40S 4, A100 3.
  - `rerank-qwen3-deep`, no T4: e = 803.6665 ms, c = 1.5892 req/s, reference `rerank-deep`. The raw menu (874.349, 1311.523, 1748.698) rounds to **(850, 1300, 1750)**. The raw rates (1.047, 5.235) round to **(1.0, 5.2)**. N1–N5 all pass. Needed: L4 infeasible, A10 8, L40S 5, A100 3.
  - With T4, both profiles fail N2: qwen3-std because T4's t(1) = 1057.8 > 695.8. qwen3-deep fails N2 (6216.9 ms) and also N5 (T4 `max_batch` 8). Exactly one GPU is removed.
- **The reference anchors are correct:** `rerank-std` e = 182.85, c = 15.277; `rerank-deep` e = 459.58, c = 3.036. The corrected rationale also checks out: 182.9 and 212.1 = 119.0 + 63.9 and 148.2 + 63.9; 459.6 and 623.5 = 455.4 + 4.2 and 619.3 + 4.2.
- **The predicted properties (spec 181–189) reproduce:**
  - low-rate clip to `lo`: 0.476, 0.433, 0.331, 0.501;
  - sub-second share on the steady high branch: 0.667 and 0.338;
  - the tight-target GPU sets.
- **Every GPU of every profile in P has `latency_ms[32]` after exclusion,** so the C3 rejection is sound as long as the exclusion reaches `sample_task_v2`. `_median_gpu`, `_cold_start_s`, `batch1_rps`, `mid_gpu`, `fastest_gpu` and `ConfigSpace` all receive `gp` (generate_v2.py:633-641).
- **The `profiles_v2b.json` ruling is right.** Tier (c) code reads only `profiles["rerank-std"]` from the sha-pinned file (`v2_report.py:1866, 2016-2037`; `tierc.profile_inputs`; `tierc_analysis.py:555-566`). A parsed-equal copy of `rerank-std` in a new file leaves R2/R3 untouched. `traffic.load_profiles` and `tune_v2.run_round` skip `_meta` (traffic.py:130, tune_v2.py:101).
- **The fingerprint check works.** `tune_v2.fingerprint` hashes only `generate_v2.py`, the profiles file named relative to `root`, `subsecond_fit.json` and the profile set (tune_v2.py:58-73). So `replicates.json` and `scored_seed.json` are outside it, and AC-4's fingerprint call (root = `$T/frz`) really reads the freeze checkout.
- **The drand parameters are correct.** I read the chain info live: chain `8990e7a9…b2ce`, genesis 1595431050, period 30, scheme `pedersen-bls-chained`, so randomness = sha256(signature). The round formula ⌊(ct − g)/30⌋ + 2 gives the first round strictly after ct. numpy 2.4.6 accepts a 64-bit seed in `default_rng([seed, idx, a])`.
- **Most AC commands are runnable.** Every function and CLI flag named exists: `cluster_design_problems`, `v2_cluster_map`, `subset_ids_v2`, `filter_baseline_delta`, `baseline_records`, `v3_comparator`, `resolve_family`, `gate_report`, `g_ratio` (`lin_lo`/`lin_hi`), `search.DELTA_STAR`, and the `--json`, `--slots`, `--reps`, `--oracle-answers`, `--deltas` and `--shift-target` flags. The output strings `verified n/n`, `trace-hash check` (15 per task) and `problems:` exist. `## Deviations` is the prereg's last section (line 927 to EOF), so AC-19's prefix check is valid.

## 1. Status of the rev 2 review's Critical and Important findings

| Rev 2 | Status in rev 4.1 | Hinges on |
| --- | --- | --- |
| C1 generator not tied to `dev10` | **Resolved.** R and the seed live in data files outside the fingerprint. Nothing may change from D10 to FRZ (AC-4 diff plus fingerprint). `--replicates` reaches `main_slots_v2b` and `load_slots`. *Residual:* no remedy if `dev10` exposes a defect; see Important 3. | spec 27-30, 311, 351, AC-4 |
| C2 anchors leave out the gap | **Resolved.** Recomputed as above. | spec 98-115 |
| C3 reserve and fallback fork | **Resolved.** The fourth profile is decided on tables before `dev10`; no swap. The `_median_gpu` crash is avoided by exclusion plus N5. *Residual:* a missed exclusion would silently empty cells, not crash; see Important 3. | spec 126, 137, 179 |
| I1 realism and arms | **Resolved.** "off" is the registered MMPP, as in dev7; tick and gamma use `subsecond_spec(base_rps, mode)`. | spec 208-217 |
| I2 predictable properties | **Partly.** Stated for the fallback set only. No embed-candidate equivalent is required before `dev10` (only "GPU coverage"); see Minor 7. | spec 174, 181-189 |
| I3 unequal cells | **Partly.** The core items (Ĝ, Γ, V7, infra cap, cluster check, byte identity) are handled. Other balanced-design passages are not listed; see Minor 6. | spec 236-251 |
| I4 AC-17 | **Resolved.** AC-19 does the prefix check, which is valid because Deviations is last. | AC-19 |
| I5 ACs without commands | **Partly.** Commands are inline, but AC-21 cannot fail and `PT` is used without `$`; see Important 6. | AC-1, 2b, 13, 20, 21, 22 |
| I6 owed rows | **Resolved.** Row (g)'s quoted phrases match prereg line 1005 verbatim. Row (h) is present. | spec 431-435 |
| I7 hard-check remedy | **Resolved** for the scored draw. | spec 364-372 |
| I8 provenance | **Partly.** The beacon helps, but the round is keyed to a committer timestamp that the committer sets; see Important 1. | spec 255-260, AC-6 |
| I9 R and cost | **Resolved.** R ∈ {2, 3}, 1.5× stated, and the owner's 2026-12-31 approval to raise caps. | spec 223-226 |
| I10 arms and labels | **Resolved.** | spec 314-325 |

## 2. Important

### Important 1. The seed round is keyed to `$FRZ`'s committer time, which the committer chooses, so "unknowable until after the freeze is pushed" is not checked
- **Spec:** 76, 255-260; AC-6 (466).
- **Evidence:**
  - The round is ⌊(ct − 1595431050)/30⌋ + 2, with ct = `git log --format=%ct $FRZ`.
  - Committer time is set locally (`GIT_COMMITTER_DATE`), and nothing binds it to the push. GitHub's push time is recorded only "as corroboration", and no AC compares it with the round.
  - An operator could therefore back-date ct, or commit, wait more than 30 s, see the round and then decide whether to push or to amend (amending gives a new ct and a new round). That is seed shopping. The code and R are pinned (AC-4, AC-5), but the seed, the only free input to the draw, is not.
  - The fallback, `sha256(<FRZ commit id>)`, can also be ground, by varying the message or time, and its trigger ("cannot be reached for 24 h") is self-reported. The fallback is also unnecessary: a past round can be fetched at any later time.
  - AC-6's `curl https://api.drand.sh/public/<round>` resolves through the default beacon, not the pinned chain hash.
- **Fix:**
  - Key the round to a server-side push time. For example: "the first round whose time is at least 60 s after the push of `$FRZ` as recorded by GitHub". GitHub's repository activity API (`GET /repos/{owner}/{repo}/activity`, `activity_type=push`, fields `after` and `timestamp`) would serve; verify that it is available for this repo.
  - Save that API response in `scored_seed.json`. Add to AC-6: the recorded push's `after` equals `$FRZ`, and the round's time `1595431050 + 30·(round − 1)` is later than its `timestamp`.
  - Require ct ≤ push time.
  - Delete the sha256 fallback: if the beacon is down, wait, since a round's value never changes. Alternatively name a second public beacon at the same time rule.
  - Use `https://api.drand.sh/8990e7a9…b2ce/public/<round>` in step 5 and AC-6. I confirmed that this chain-pinned endpoint works.

### Important 2. The S10 anchor contradicts the Branch section and does not survive a rebase or squash
- **Spec:** 13 and 451 against 265-266; AC-24 (483).
- **Evidence:**
  - Line 13 requires `docs/tasks/10-frozen-v2.md` to be committed and pushed on `task-10-frozen-v2` *before spec 12's sweep runs*.
  - Lines 265-266 create that branch "from `v2-integrate`, after these have merged: spec 12, with its sweep done". Both cannot hold.
  - Today neither branch state exists: spec 12 is uncommitted in `cb-t12` and its sweep has not run, so the anchor is still achievable, but only by ignoring the Branch section.
  - AGENTS.md §4 step 5 says "rebase on main". A rebase rewrites S10 with a new committer time (AC-24's `before` then fails), and a squash merge breaks `--is-ancestor $S10 $M10`.
- **Fix:**
  - Rewrite the Branch section: create `task-10-frozen-v2` now from 5f4351d, commit and push S10, and later *merge* `v2-integrate` into it once specs 12, 07-rerun etc. land. AC-0 and AC-0b already check ancestry, not the branch point.
  - State "no rebase, no squash: the PR is merged with a merge commit".
  - Settle this review's rule-related fixes (Minor 1-3, Important 4) **before** S10 is committed.

### Important 3. AC-24 does not prove that the decision rule was fixed before the embed data existed
- **Spec:** 13-14, 198-204; AC-24 (483); "what may change" (394-398).
- **Evidence:**
  - AC-24 compares `V2B_RULE_CONSTANTS` at `$FRZ` with a dict literal written inside the AC. That AC lives in the same spec, which "may change up to the `prereg(v2b)` commit" (397-398), so the constants and the literal can be edited together after spec 12's data exists and AC-24 still passes.
  - N1–N5, the removal rule, the settings rule and "smallest passing k" are not checked at all, and those are what decide the embed choice.
  - `C12` is the *commit* time of `data/measured/bge_m3_ext/bge-m3.json`, not the time the sweep ran. The data exists locally before it is committed, and both times are set by the committer.
  - The measured files carry only a date (`bge-m3.json` `date: 2026-12-25`), and the spend ledger records dates only.
- **Fix:**
  - Add to AC-24: `diff <(git show $S10:docs/tasks/10-frozen-v2.md | awk '/^### Settings rule/,/^### Result/') <(awk '/^### Settings rule/,/^### Result/' docs/tasks/10-frozen-v2.md)` is empty, or a stricter variant over the "Settings rule", "Non-degeneracy criterion", "Embed shape" and constants text. Compare the constants with `git show $S10:` rather than with a literal.
  - Anchor by content as well: require `git merge-base --is-ancestor $S10 <commit adding bge_m3_ext/bge-m3.json>`, for example by merging S10 into `task-12-bge-m3-sweep` before the run.
  - Have spec 12's `run_plan` record a per-run UTC start time and the Modal app ID in the measured file, and check that it is later than GitHub's push time of S10.
  - State in "What may change" that the rule sections are immutable after S10.

### Important 4. Sampler exceptions become rejected attempts, so a code defect appears as "empty cells", which the spec accepts; `dev10` has no defect remedy
- **Spec:** 85-89 (O3), 351, 372; step 7 hard checks (365).
- **Evidence:**
  - `generate._run_attempt` catches every exception and logs it as `step="error"`, a rejected attempt (generate.py:472-473). A slot whose attempts all raise ends "EMPTY".
  - So a missed `exclude_gpus` path would give every attempt for that profile a `KeyError: 32` (C3's crash) and silently empty its cells. Examples of such a path: any helper still seeing qwen3-deep's T4, or `tune_v2` run without `--profiles`, which with `PROFILES_V2` = P makes every attempt `KeyError` in the synthetic `data/v2/profiles.json`.
  - The spec says "An empty cell is not a failure".
  - None of the hard checks (`generate --check`, the cluster rule, `verify_oracles`) counts error attempts. AC-7 catches only a profile that has vanished entirely.
  - On `dev10`, such errors would inflate R through the fill rule.
  - Spec 351 forbids any code change after `dev10`, and `tune_v2` forbids reusing `dev10` (tune_v2.py:110-111), so a defect found at `dev10` has no defined path.
- **Fix:**
  - Add a hard check, used both before the freeze and as AC-8b: `grep -c '"step": "error"' results/v2/tuning/dev10/generation_log.jsonl data/v2/generation_log.jsonl` gives `0`.
  - Define the `dev10` remedy: a code defect is fixed with a test, and the reading is repeated once as `dev11` (seed 1011). R is computed from the repeat, and both readings are disclosed in a Deviations row. Any other error means no freeze.
  - Make `tune_v2` refuse `--profile-set`/`PROFILES_V2` profiles missing from the profiles file actually used. It already does this for an explicit `--profiles` (tune_v2.py:100-103), but not for the default path.

### Important 5. The spec 12 dependency leaves the partial-data cases undefined
- **Spec:** 128-137, 458 (AC-0b), 265-266.
- **Evidence:** the fallback covers only "no candidate passes". Neither spec says what happens if:
  - **(a) a GPU is absent from a candidate.** `build_profile` lists it under `skipped_gpus`, for example "B=1 needs k pairs, measured up to pmax" or an undecidable overhead (build_profiles.py:226-247), and spec 12's AC-13 merely prints `skipped_gpus`. Is the menu then 4 GPUs without counting a removal, or is that a removal?
  - **(b) the sweep stops early or cannot finish:** budget stop at $6.5, Modal outage, or spec 12's AC-13 failing. Spec 10's precondition "sweep done" then blocks forever, and any later call is made after seeing partial embed data, which is exactly the discretion the order of steps is meant to remove.
  - AC-0b checks only the four candidate names. It does not check that `profiles_embed_ext.json` was built from `data/measured/bge_m3_ext/bge-m3.json` (`_meta` source sha).
- **Fix:** state in the rule, before S10:
  - "a GPU missing from a candidate's table counts as failing N5 and uses the one removal";
  - "if spec 12's sweep has not produced all four candidates by <date> or within its budget, the fallback applies";
  - in AC-0b, check the `_meta` source sha256 against `shasum -a 256 data/measured/bge_m3_ext/bge-m3.json`.

### Important 6. AC-21 cannot fail, and five ACs call `PT` without `$`
- **Spec:** AC-21 (481); AC-1, AC-2b, AC-13, AC-20, AC-22 (459, 461, 473, 480, 482); AC-15 (475).
- **Evidence:**
  - AC-21 runs `git diff OWN -- models_v2.txt | wc -l`. With the literal `OWN`, git fails with "ambiguous argument 'OWN'", writes to stderr, and `wc -l` prints `0`, which is the expected value. A change to the frozen `models_v2.txt` would pass.
  - The five ACs that write `PT …` fail with "command not found". They fail loudly, but as written they are not the runnable commands the project rule requires.
  - AC-15 passes vacuously the same way if `$DRW` is empty (`$DRW^` → `^`).
- **Fix:**
  - Write `git diff $OWN -- models_v2.txt | wc -l` and `$PT …`.
  - Guard the variable ACs with `test -n "$DRW" && …` (and the same for `$FRZ`, `$SD`, `$REG`, `$S10`, `$M10`).

## 3. Minor

1. **N1 is undefined for an infeasible GPU** (spec 121). `degen.py` counts an infeasible GPU as "binding" (`(bmax or 0) < max_batch`), which makes N1 nearly vacuous whenever any GPU is infeasible. No verdict in the table changes: counting only feasible GPUs still passes every member of P, by my `rule.py`. But spec 12's candidates may differ.
   - **Fix:** before S10, define N1 over GPUs feasible at that menu value.
   - Also name b_max in N4 explicitly ("the largest feasible batch at m2").
   - State that N3 is evaluated on the rounded scaled values.
2. **Rounding modes are not specified** (spec 105-106). "Nearest 50 ms" is implemented as half-up; "0.1 req/s" as Python `round` (half-even on binary floats). `rerank-qwen3-deep`'s m1 raw value is 874.349, 0.65 ms from the 875 boundary.
   - **Fix:** name the functions (`floor(x/50 + 0.5)·50`, `round(x, 1)`) in the rule and in `test_profile_settings_rule`.
3. **The "design constants have no source" disclosure is inaccurate** (spec 198-204, 489-492):
   - 0.7 is the generator's own `_need` utilisation (generate_v2.py:571-578);
   - "> 4" is the smallest `max_containers` grid value (`V2_MAX_CONTAINERS`), and 32 is the largest;
   - N1–N5 ("written before computing", spec 119) were written after the rev 2 review had computed qwen3's T4 infeasibility and embed's N5/N3 behaviour on these same tables.
   - None of this is outcome tuning (tables are not outcomes), but the text should say "set on the tables, after the rev 2 review's table computations, before any draw" and give the sources.
4. **Steps 1 and 2 are circular** (spec 303-347). Step 1's code sets `PROFILES_V2` = P and step 1's tests read `results/v2/profile_choice.json` and `data/v2/profiles_v2b.json`, but both are produced in step 2.
   - **Fix:** produce the choice (by a named, committed command, for example `python -m capacitybench.generate_v2 --choose-profile`) as step 1a, before the code that consumes it.
5. **The REG → D10 window is unchecked** (AC-3). AC-4 covers D10 → FRZ only, so generator code could change after registration and before `dev10`.
   - **Fix:** add `git diff --name-only $REG $D10 -- capacitybench analysis data/v2/profiles_v2b.json data/v2/subsecond_fit.json` gives empty.
   - Also add `tests/`, `profiles_v2b.json` and `subsecond_fit.json` to AC-4's third (post-freeze) diff.
6. **The I3 table misses balanced-design passages:**
   - prereg 39 ("all 96 tasks");
   - 85 ("c(i) … 2 tasks per cell");
   - 93 (N1 "over all 96 tasks");
   - 103 and 117 ("df 47", "× 96/D");
   - 133 (F3 "resample the 48 cells", which should be the G non-empty cells);
   - 612 (Addendum 6, "96-task headline");
   - 707 (section 6, "all 96 tasks");
   - 756 (section 6.2, "24 clusters of one task each"; the subset may be smaller than 24);
   - 768 already says "24 clusters of 4", a pre-existing inconsistency with the code's 48 × 2.
   - **Fix:** extend the last row to "sections 1–10 and Addenda" and list these lines. Also state that `v2_cluster_map` drops "must cover all 48 cells" (v2_report.py:1811-1813); "sizes 1..R" alone does not say so.
7. **Embed's predictable properties are not required before `dev10`** (spec 174). From the old curves I extrapolate that k = 1, 2 and 4 fail N3: k = 4's c ≈ 33 req/s gives `lo` ≈ 10.9 > 9, which is infeasible for bursts (`generate_v2.py:493-494` raises). k = 8 (c ≈ 18, rates ≈ 5.9–46.9) is the likely choice. Its low-rate tops would clip to `lo` with probability ≈ 0.56.
   - **Fix:** require `profile_choice.json` to carry the same table-derived properties as spec 181-189 (low-rate clip share, burst peak range, sub-second share, tight-target GPU sets, tier (c) coverage) for the chosen X.
8. **The old-sweep embed rows' e = 198.2 for every k is an artefact.** `aggregate_curve` keeps only the points that every container measured (P ∈ {10, 20, 40, 50}), and `curve_to_table`'s `np.interp` clamps below P = 10. So the shipped k = 1 table's B ≤ 8 entries all equal the P = 10 latency (T4 323.693 at every k; `embed_old.py`, `curve.py`). "No extrapolation" holds only at the top.
   - Spec 12's tables (P = 1 measured everywhere) will differ from the shipped k = 1 table, not just extend it.
   - **Fix:** say so in the Result note. Add a build assertion that the smallest common P ≤ k, so that B = 1 is measured, not clamped.
9. **Name collision** (spec 135, 142). Renaming the chosen candidate to `embed-bge-m3` makes two different tables with that name in the repo; `profiles_rebuilt.json` keeps the old, degenerate one.
   - **Fix:** keep `embed-bge-m3-k<k>` as the profile name, and as the `PROFILE_SETTINGS` key.
10. **AC-3's expected value is hard-coded to the fallback profile set,** and AC-2b's "names equal (`embed-bge-m3` with `k`)" is not a defined string.
    - **Fix:** compare with `profile_choice.json` (`chosen`, P) instead of literals.
11. **"What may change" omits items the steps write:**
    - `data/v2/profiles_v2b.json`, `results/v2/profile_choice.json` and the prereg row (a) before REG;
    - the prereg row (c) and the `dev10` arms rehearsal outputs inside the REG → FRZ window, where only `results/v2/tuning/` and `replicates.json` are allowed.
    - **Fix:** list them, and put the rehearsal outputs under `results/v2/tuning/dev10/`.
12. **`REPLICATES` read from a data file at import changes the global R for every test after the freeze,** while only `tests/test_search.py` may change then. Suites that monkeypatch nothing would see R = 3; `byte_identical_57742bb` needs R = 2.
    - **Fix:** require before REG that the R-dependent tests pin `REPLICATES`, and that the suite passes with `replicates.json` at R = 2 and at R = 3. Anchor the path on `REPO`.
13. **The `--scored` path is never shown to equal the `dev10` path.**
    - **Fix:** give `generate_v2.main` a non-scored `--seed` mode, as the redesign plan line 549 already specifies, and add a test or AC that `main --namespace dev10 --seed 1010 --replicates 4` reproduces `results/v2/tuning/dev10/tasks.jsonl` byte for byte.
14. **Rule-10 frozen list:** add `data/measured/bge_m3_ext/bge-m3.json` (the source of `profiles_embed_ext.json`) and `results/v2/profile_choice.json`. AC-21's grep checks only one of the added lines.
15. **F4 and step 7:** state that the step 7 code-defect re-run is the hard-check remedy that F4 preserves ("hard checks … keep their existing remedy", prereg 137), so that the re-run is not read as a re-draw.
16. **AC-6 in the fallback case reads `randomness`, which a fallback file lacks** (`KeyError`). This is moot if the fallback is deleted (Important 1).

## 4. Spec 12 coherence

- **Coherent:**
  - the choice is made on tables only and registered before `dev10` (spec 137; AC-3 orders REG before D10);
  - the names, paths, k set and build path agree with spec 12's draft (`cb-t12/docs/tasks/12-bge-m3-sweep-extension.md` lines 16-24);
  - the non-blocking constant (4.2) is the same;
  - the k = 1 rebuild on the old file reproduces the shipped table, which I confirmed;
  - the cost is $4.16 estimated, under the cap.
- **Not coherent:**
  - the partial-data and failed-sweep cases (Important 5);
  - the S10 ordering (Important 2, Important 3).
- **Fallback:** well defined for "no candidate passes". `rerank-qwen3-deep` without T4 is non-degenerate, which I confirmed. It is undefined for the partial cases.

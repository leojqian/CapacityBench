# Review: spec 10 frozen-v2, revision 5 (`spec10-frozen-v2-draft-rev5.md`)

Reviewer: independent, scoped re-review, read-only. Repo `cb-v2-integrate` at e559f67 (`v2-integrate`, clean). Spec 12 read at `origin/task-12-bge-m3-sweep` (36b5325) and its working tree `cb-t12`. I ran no draw or simulation. Network reads: one past drand round from the three relays, a future round (HTTP 425), and the GitHub repository activity API for this repo. Scratch: `<scratchpad>/rv10c/`:
- `rule5.py`: an independent implementation of the rev 5 rule block, with `Decimal` half-up rounding, the one-removal rule and N1–N5. N5 includes the measured-batch-1 test, read from `data/measured/<model>.json`. `--keys` switches b to table keys only.
- `t12/`: a `git archive` of the spec 12 branch, used to exercise `build_profiles.build_embed_ext`.
- `T/`: AC scratch files.

**Verdict: CHANGES REQUIRED.** Critical 0, Important 4, Minor 14.

Important 1, 2 and 4 touch text inside `RULE-BEGIN/END`. AC-24 freezes that block from S10, so they must be fixed **before** the `task-10-spec` merge. After S10 they cannot be fixed at all. The sweep has not run yet: `cb-t12`'s ledger is still $171.13 and there is no `bge_m3_ext/` directory. So S10-first is still achievable.

## What holds up (checked this session)

- **RULE-EXPECT for the four rerankers reproduces exactly** in `rule5.py`. My reference anchors: `rerank-std` e = 182.853, c = 15.2769; `rerank-deep` e = 459.580, c = 3.0357.
  - `rerank-std`: menu 200, 350, 500; rates 5.0, 40.0. No removal, non-degenerate.
  - `rerank-deep`: menu 500, 750, 1000; rates 2.0, 10.0. No removal, non-degenerate.
  - `rerank-qwen3-std`:
    - on 5 GPUs, e = 320.71, the reference is deep, menu 350, 500, 700 and T4 fails N2;
    - on 4 GPUs, e = 262.65, c = 7.74, the reference is std, menu **300, 500, 700**, rates **2.5, 20.3**, and it is non-degenerate.
  - `rerank-qwen3-deep`: on 4 GPUs, e = 803.67, c = 1.589, the reference is deep, menu **850, 1300, 1750**, rates **1.0, 5.2**. Non-degenerate.
  - The verdicts are the same whether b runs over the integers or over the table keys.
- **The constants' sources are right** (Minor 3):
  - 0.7 is `_need` (generate_v2.py:571-578);
  - 4 and 32 are `V2_MAX_CONTAINERS`;
  - 9 is `ONOFF_PEAK_RPS[1]`;
  - 90 is `PARAMS.rate_cap_rps` (`REALISTIC_PEAK_MAX_RPS` = 90.0; the dataclass default of 1200 is overridden at generate_v2.py:219).
- **The rounding definitions give the stated test cases:** 874.999 → 850, 875 → 900, 2.25 → 2.3 and 2.35 → 2.4.
- **drand:**
  - the chain-pinned path `/<CH>/public/<round>` works on `api.drand.sh`, `api2.drand.sh` and `drand.cloudflare.com`;
  - all three returned the same round, and randomness = sha256(signature) on each;
  - a future round returns HTTP 425, so the `curl -sf` loop leaves `$T/b.json` empty and AC-6's Python fails.
- **GitHub activity API:**
  - `ref=refs/heads/<branch>` filtering works, with the fields `after`, `before`, `timestamp` and `activity_type`;
  - a `gh pr merge` shows as `pr_merge`, with `after` = the merge commit (5f4351d), so AC-24's `select(.after==S10)` matches either merge route;
  - history reaches back to 2026-12-05, and `force_push` events are listed (1 so far).
- **The ULID time anchor is well supported.**
  - The container IDs in the 2026-12-25 files decode to 2026-12-24 00:04 through 2026-12-25 08:50 UTC.
  - For cold starts, the decoded time is 0.4–9 s after the client's own recorded `t0`, and 3–6 s before the container's `t_import`, in all three model files.
  - With mock S10 times, AC-24's Python prints `True True` or `False False` as the times require.
  - Spec 12's `merge_measurement` starts the `bge_m3_ext` file empty, and the extension writes no cold starts. The old 2026-12-24 IDs therefore cannot leak into the minimum.
- **AC-8b reads the right field.** `generate.on_attempt` logs every attempt record, including `step: "error"`, at the top level. An injected error line is counted (`1`).
- **AC-15 is meaningful.** Today `git log -S 'v2b-' HEAD -- data results` returns 0 commits.
- **AC-2c:** the sha256 matches `ff8806a4…eaf`.
- **AC-21 fails correctly before the change:** it lists the 2 elements that are missing from AGENTS.md.
- **The S10 extraction pattern works.** The same command, with `task-07-gap-rerun`, returns e559f67.

## 1. Status of the rev 4.1 findings

| Rev 4.1 | Rev 5 | Hinges on |
| --- | --- | --- |
| I1 future-round seed | **Partly.** The round is now named in advance, the push before the round time is checked on GitHub's server time, the path is chain-pinned and the fallback is gone. Shopping on a single branch is closed. Shopping across several branches or by force-push is not detected (new Important 3). | 285-299; AC-6 591, 593 |
| I2 branch order | **Resolved.** There is a docs-only `task-10-spec` merge commit, merges only, and the build branch comes later. *Residual:* spec 12 itself has no S10 gate (new Important 4). | 304-313, 346, 508 |
| I3 rule checkable | **Partly.** The block is byte-checked at S10, FRZ and HEAD, and time-anchored by the ULIDs (AC-24 714-718). But the block's own `RULE-EXPECT` contradicts N5 (new Important 1). The code that applies the rule is written after spec 12's data exists, and the text leaves choices that change the N4 values (new Important 2). | 97-162, 348-363, AC-24 |
| I4 error attempts | **Resolved,** with Minor residuals: AC-8b passes vacuously before `dev10` exists (Minor 5), and there is no path for an aborted run (Minor 10). | 377, 408-409, 422; AC-8b 611 |
| I5 partial spec 12 data | **Partly.** A missing GPU counts as an N5 failure, and the one-resume rule is stated. The rebuild check in the frozen block cannot be done as written (Minor 1). Spec 12's AC-12 has no partial-data clause (Minor 13). | 127, 138-140; AC-0b 529 |
| I6 ACs | **Partly.** `$PT` and `$OWN` are fixed and the commit variables are guarded. Executing the ACs found new defects: AC-19 false-fails on macOS, AC-0 reads the wrong file, AC-1's threshold is already met, AC-8b is vacuous, AC-4 and AC-22 cannot be re-run, and AC-10 will likely false-fail (Minor 2-7). | AC-0, 1, 4, 8b, 10, 19, 22 |
| M1 N1, b_max, N3 | Resolved | 120, 122-123 |
| M2 rounding | Resolved | 108-110, 357 |
| M3 constants | Resolved (sources verified above) | 147-152 |
| M4 circular steps | Resolved as ordering. But 1a now runs after spec 12's data exists; see Important 2. | 348-365 |
| M5 REG→D10 | Resolved | AC-3 561; AC-4 570 |
| M6 I3 passages | Resolved: every line the review listed is in the table, and the 48-cell coverage requirement is dropped | 253-273 |
| M7 embed properties | Resolved (AC-3 checks that the keys are present; AC-2b re-derives their values) | 193-199, 562 |
| M8 clamp artefact | Resolved | 124, 184-188 |
| M9 names | Resolved | 133 |
| M10 AC-3, AC-2b | Resolved | 547, 562 |
| M11 what may change | Resolved | 452-466 |
| M12 R in tests | Resolved | 370, AC-22 |
| M13 scored path | **Partly.** AC-5b exists, but the `--seed` mode's profiles path and sub-second mode are not specified (Minor 9). | 372, AC-5b |
| M14 frozen list | Resolved. *Caveat:* one element of AC-21 cannot fail (Minor 12). | 477-486, AC-21 |
| M15 F4 | Resolved | 429 |
| M16 fallback seed | Resolved (moot) | 298 |

## 2. Important

### Important 1. `RULE-EXPECT` for the old embed profile contradicts N5, inside the frozen block
- **Spec:** 124 (N5), 160 (`RULE-EXPECT embed-bge-m3@profiles_rebuilt k=1 verdict=degenerate fails=N3`), 180, 357-362; AC-1.
- **Evidence:**
  - The shipped k = 1 table is clamped. `latency_ms` for B = 1, 2, 4 and 8 are identical on every GPU (T4 323.693, L4 228.808, A10 194.016, L40S 160.287, A100 154.307). The smallest pair count that every container measured is 10 on all five GPUs (`rule5.py`), which is greater than k = 1.
  - So by N5 as written ("a measured (not clamped) batch-1 point: the smallest pair count measured by every container is ≤ k"), all 5 GPUs fail N5. The profile fails **N3 and N5**.
  - Line 361 requires "a clamped batch-1 table failing N5". An implementation that is faithful to the rule therefore cannot pass `fails=N3` unless `fails=` means "some of the failures". The block does not define `fails=`, and from S10 it cannot be corrected (AC-24).
  - N5's measured-batch-1 test also cannot be evaluated from the profiles files alone. `profiles_rebuilt.json` provenance carries `max_pairs_measured` (the common maximum), not the common minimum. The CLI (line 355) passes only `--rebuilt`, `--ext` and `--ext-source`, so for the four rerankers and the old embed profile the code would have to find `data/measured/<model>.json` on its own.
  - The same applies outside the block: row 176 lists only N2 for `rerank-qwen3-std`, but T4 also fails N5 there (its smallest common P is 50, greater than k = 20). The removal is still one GPU, so the result stands.
- **Fix (before S10):**
  - Write `fails=N3,N5`, and define `fails=` in the block as "the sorted set of criteria failed on the full five-GPU menu".
  - Add `--measured-dir data/measured` to the CLI. N5 reads `<measured-dir>/<provenance.model>.json` at `tokens_per_pair` (and `--ext-source` for the candidates).
  - Change row 176 to "N2, N5 (T4)".

### Important 2. The code that applies the frozen rule is written after spec 12's data exists, and the text leaves choices that move the N1–N5 values
- **Spec:** 106, 123-124, 140, 347-363 (step 1a runs "once the prerequisites have merged", that is, after spec 12's sweep); 73 ("The rule. It is fixed in S10, before spec 12's sweep ran").
- **Evidence:**
  - **b_max.** "the largest b ≤ `max_batch` with t_g(b) ≤ T" does not say whether b runs over the integers (with `interp_latency`) or over the table keys {1, 2, 4, 8, 16, 32}.
    - On the existing tables, the two readings give different N4 needs: old embed T4 12 against 15; `rerank-deep` A100 2 against 3; `rerank-qwen3-deep` L40S 5 against 4 (`rule5.py` against `rule5.py --keys`).
    - No verdict flips here. But N4's thresholds (> 4, ≤ 32) are what a borderline embed candidate would hinge on.
  - **N5's containers** are not defined: whether aborted containers count, and at which token shape.
    - `build_profile` keeps aborted containers' points (build_profiles.py, the `conts` filter).
    - After a resumed sweep (the partial-data path, line 139), an early-stopped container decides k = 8's `max_batch`.
  - **The rebuild check** cannot be done as written (Minor 1).
  - These choices are settled in `analysis/profile_settings.py`, written in step 1a with the spec 12 tables in hand. AC-1 tests the code only on synthetic tables and on the reranker and old-embed expectations, and AC-2b only re-runs the same code. Nothing pins how it behaves on the candidates.
- **Fix (before S10):**
  - Tighten the block:
    - "b ranges over the integers 1..`max_batch`; t_g(b) by `interp_latency`";
    - "N5's containers are those `build_profile` keeps (aborted included), at the profile's `tokens_per_pair`".
  - Then pin the code. Either of these works:
    - **(a), preferred.** Land `analysis/profile_settings.py` and `tests/test_profile_settings.py` in the `task-10-spec` PR, since they need no spec 12 input. Add to AC-24: `git diff --quiet $S10 $FRZ -- analysis/profile_settings.py tests/test_profile_settings.py`. This changes the controller's docs-only ruling, so the controller decides.
    - **(b)** At step 1b, have a clean-context reviewer reimplement the rule and run it on the spec 12 tables. Its anchors, settings, N1–N5 values and verdicts must equal `profile_choice.json`, and that is recorded in the step 2 Deviations row.

### Important 3. Seed shopping across branches or by force-push is not detected
- **Spec:** 288, 299; AC-6 591, 593.
- **Evidence:**
  - AC-6 queries the activity API only for `ref=refs/heads/task-10-frozen-v2` and only for `after == $FRZ`.
  - `$FRZ` is the first `freeze(v2b)` commit reachable from HEAD, and the count of 1 is also taken from HEAD's history.
  - An operator could push several freeze commits, each naming a different future round, either to other branches or by force-pushing the same branch. After the rounds publish, they could keep the branch whose seed they prefer. The discarded commits leave HEAD's history, so `wc -l` gives 1 and every AC-6 check passes.
  - Line 299's "a second freeze commit (visible on GitHub) is disclosed" relies on self-reporting.
  - The activity API without a ref filter does list every ref's pushes, branch creations, deletions and `force_push` events (live today: 85 push, 23 branch_creation, 9 pr_merge, 1 force_push). So the check is feasible.
- **Fix:** add to AC-6, and store the listing in `scored_seed.json`:
  - (a) Between the `$REG` push and the `$DRW` push, the unfiltered activity list has no `force_push` or `branch_deletion` event on any ref, unless a Deviations row names it.
  - (b) For every event in that window whose ref is not `task-10-frozen-v2`, `gh api repos/{owner}/{repo}/compare/<before>...<after> --jq '.commits[].commit.message'` contains no line starting `freeze(v2b)`.
  - (c) On `task-10-frozen-v2`, exactly one event in the window has an `after` whose compare range contains a `freeze(v2b)` commit, and that commit is `$FRZ`.

### Important 4. Spec 12 has no S10 gate, and spec 10 has no defined outcome if the time anchor fails
- **Spec:** 306, 728 ("Still open 2"); AC-24 718. Spec 12, "Branch and gate": "The command the controller runs, once, after review". This is the same at 36b5325 and in the `cb-t12` working tree.
- **Evidence:**
  - Spec 12 is implemented, and its run command carries no condition on S10. Spec 10 leaves the order to coordination between controllers.
  - If the sweep runs before S10 is pushed, AC-24 prints `False False`, and nothing in the rule block says what follows.
  - Any decision taken then (re-running the sweep, waiving the anchor, falling back) would be made after seeing the embed data. That is exactly the discretion the block exists to remove.
- **Fix:**
  - In spec 12's Branch and gate: "run only after `git merge-base --is-ancestor <S10> origin/v2-integrate` holds; name S10 in the sweep's commit message".
  - In spec 10's block, before S10: "If the earliest container time in `data/measured/bge_m3_ext/bge-m3.json` is not later than S10's push time, the fourth profile is the fallback (`rerank-qwen3-deep` without T4), disclosed". This outcome does not depend on the data.

## 3. Minor

1. **The rebuild check inside the block (line 140) cannot be done literally.**
   - `build_profile(meas, 512, k)` on the extension file alone raises `ValueError: no overhead measurement (O1)`. Given the overhead, it raises `no cold-start samples`.
   - The candidates are made by `build_profiles.build_embed_ext(Path('data/measured'), ext_path)`. It takes O1/O3 from the primary model's file, cold starts from `data/measured/bge-m3.json`, and the pooled non-blocking constant through `_build_with_pooled_nonblocking`. Its `_meta.built` is the build date.
   - On a simulated extension file (the old file without cold starts), `build_embed_ext` k = 1 equals the shipped `embed-bge-m3` entry, and the dict equals its JSON round trip. So entry-wise equality is feasible.
   - **Fix (before S10):** "rebuild with `build_profiles.build_embed_ext(data/measured, data/measured/bge_m3_ext/bge-m3.json)` and compare each `embed-bge-m3-k<k>` entry, not `_meta`". Also record the sha256 of `data/measured/bge-m3.json` and `data/measured/bge-reranker-v2-m3.json` in `profile_choice.json`.
2. **AC-19 false-fails on macOS whenever a row is appended.**
   - With `/usr/bin/cmp -n N a b`, where `a` has exactly N bytes and `b` is longer, cmp prints `cmp: EOF on a` and exits 1. Tested with `abc\n` against `abc\nde\n`, and with the real Deviations section plus one appended row.
   - An edited row is caught correctly.
   - **Fix:** `head -c "$(wc -c < $T/dev0)" $T/dev1 | cmp -s - $T/dev0 && echo prefix`.
3. **AC-0 reads the wrong file.**
   - `results/v2/planner_gap_check/summary.json` gives `devg2 3002 V1`.
   - The rerun is in `results/v2/planner_gap_check_devg3/summary.json`, which gives `devg3 3003 V0`.
   - **Fix:** use the second path.
4. **AC-1's "at least 10 passed" is met today.** The same `-k` already collects 11 existing tests in `tests/test_v2_report.py`. **Fix:** name the new tests' node IDs, or run one `-k` per keyword and require at least 1 passed for each.
5. **AC-8b passes vacuously now** and prints `0 0`. With no `dev10` row, `DN` falls back to the last row (`dev8`), and `data/v2/generation_log.jsonl` is Amendment A's. **Fix:** prefix the AC with `[[ $DN == dev10 || $DN == dev10b ]] &&`, and also require that the draw log has more than 0 accepted rows, all of them `v2b-`.
6. **AC-4 and AC-22 cannot be re-run in the same `$T`.** `rm -rf $T/x && git worktree add $T/x` fails the second time: "missing but already registered worktree", exit 128 (tested). **Fix:** run `git worktree remove --force $T/x 2>/dev/null; git worktree prune` first.
7. **AC-10 will likely false-fail.**
   - Arm runs write per-arm task files: `dev7`'s arms hold 352-384 of `dev7`'s seeds in `results/v2/tuning/dev7/arms/{off,tick,gamma}/tasks.jsonl` (tested).
   - `results/v2/robustness/` is committed after the draw, and AC-10 scans every `*.jsonl` file at HEAD.
   - **Fix:** test freshness against the tree before the draw, for example `git grep -F -f $T/seeds.txt $DRW^ -- '*.jsonl'` is empty.
8. **AC-3 reads `r['replicates']`,** which no rounds row has today (the row keys are listed in `tune_v2.run_round`). Step 1c does not ask for it. **Fix:** add "record `replicates` in the row" to step 1c.
9. **AC-5b needs the `--seed` mode's sampler to equal step 3's,** that is `sampler_for('default', profiles_v2b)` with `PROFILES_V2`. Line 372 specifies this only for `--scored`. **Fix:** state it for `--seed` too.
10. **There is no path for an aborted run.**
    - `tune_v2` writes the row only after diagnostics finish and refuses a non-empty output directory.
    - `--rerun` needs a row with errors.
    - `--scored` refuses non-empty output.
    - So a crash (OOM, `BrokenProcessPool`, sleep), or diagnostics failing on a broken set, leaves no allowed next step.
    - **Fix:**
      - "An infrastructure abort is re-run with the same namespace and seed after its partial output is removed. It is disclosed and is not a re-draw."
      - Make `--rerun`'s precondition the error count in the generation log.
11. **`|| exit 1` in AC-6 and AC-24** closes an interactive shell, and in a script it aborts the remaining ACs. **Fix:** wrap each AC in `( … )`.
12. **AC-21:**
    - `requirements-lock.txt` already appears in AGENTS.md (§8 Commands), so that element cannot fail.
    - `$OWN` is not guarded: with it empty, `git diff --quiet -- models_v2.txt` compares the working tree with the index and passes (tested).
    - **Fix:** search only the rule-10 v2 block, for example with `awk '/\*\*v2:\*\*/,/^11\./'`, and add `test -n "$OWN"`.
13. **Spec 12 and partial data.** Spec 12's AC-12 expects `(n, 0, 256)` on every GPU and has no "after one `--resume`, what exists merges" clause, but spec 10's AC-0 needs spec 12 merged. **Fix:** in spec 12's AC-12, add "or, after one `--resume`, the shortfall is named in the report and the PR merges".
14. **`DRW`'s grep `^data(v2b)` also matches** step 1b's `data(v2b): profile choice` and any later data commit, and `-1` takes the latest. **Fix:** grep `'^data(v2b): scored set drawn once'`.

## 4. Scope note

The unchanged sections (sub-second traffic, the balanced-cell table's contents beyond the rev 4.1 Minor 6 check, baselines, the properties' values) were not re-reviewed beyond the checks above.

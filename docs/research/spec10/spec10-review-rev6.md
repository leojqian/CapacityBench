# Review: spec 10 frozen-v2, revision 6.1 (`spec10-frozen-v2-draft-rev6.md`)

Reviewer: independent, scoped re-review, read-only. Repo `cb-v2-integrate` at `origin/v2-integrate` bb6a156 (clean; `delete_branch_on_merge` false). Spec 12 read at bb6a156 (`docs/tasks/12-bge-m3-sweep-extension.md`, 74 lines). Code read: `modal_profiling/run_plan.py` (stamp, unstamp, resume), `runner.py` (ledger booking), `build_profiles.py` (`build_profile`, `build_embed_ext`, `aggregate_curve`). No draw, simulation or Modal call. Network reads: GitHub activity and compare API for this repository only.

**Verdict: CHANGES REQUIRED.** Critical 0, Important 3, Minor 8.

All three Important findings touch text inside `RULE-BEGIN/END` (lines 132, 183-186, 196). AC-24 freezes the block from S10, so they must be fixed before the `task-10-spec` merge.

## What holds up (checked this session)

- **The `RULE-EXPECT` lines reproduce exactly.** `rv10c/rule5.py --keys` was re-run against bb6a156. Every field of all 12 lines matches: e, c, ref, menu, rate, `need`, `minp`, `failing`, the removals and the verdicts, including `fails=N3,N5` for the old embed. The 12 lines match AC-1's `expect-all-12`.
- **The builder-split facts (rev 6.1) are right.** In the 2026-12-25 files:
  - `bge-reranker-v2-m3` has 4 aborted containers (T4 2, L4 1, A10 1) and `qwen3-reranker-0.6b` has 1 (T4);
  - dropping them changes the smallest common P exactly as line 22 says (T4 50→10 and 160→10; rerank-std T4/L4/A10 20→10);
  - `bge-m3` has none.
  - `provenance.model` exists on all five `profiles_rebuilt.json` entries, so N5's `<measured-dir>/<provenance.model>.json` resolves.
- **The builder split is consistent with the code.**
  - `build_embed_ext` (build_profiles.py:351-380) drops `aborted` containers, then `build_profile`'s points filter applies. So "kept" means non-aborted with at least one point, as block line 168 says.
  - `_meta` carries `source_dir`, `source_sha256` (of the ext file's bytes) and `dropped_aborted`.
  - Cold starts are copied from `bge-m3.json` only in memory, so condition (b) on the raw sweep file sees only post-S10 container IDs.
  - Spec 12 line 41 agrees with spec 10.
- **The session stamp matches spec 12 and run_plan.py.**
  - `_stamp_embed_ext` (run_plan.py:159-168) writes `{"started_utc": "%Y-%m-%dT%H:%M:%SZ", "mode", "resume"}` before `runner.run_plan`. It is not written on a dry run or on a resume with nothing missing (that path returns at line 133, before the stamp).
  - The element is removed when `ledger_session_total("embed-ext")` did not change. `runner.run_plan` books under `plan.name` ("embed-ext") through `book()` (runner.py:1025-1028), so the removal test is effective.
  - `session.json` is not gitignored.
  - AC-24's `ts()` parses the format.
  - Spec 12's "first element (and each resume)" equals spec 10's "every element".
- **Merge order.** bb6a156 is PR #16's merge on `v2-integrate`, and `build_embed_ext` there has the signature line 449 quotes. `S12`'s grep returns bb6a156, and the `task-10-spec` grep finds no earlier merge. `origin/task-12-bge-m3-sweep` still exists, so AC-0's first line works today.
- **The AC-6 audit logic is sound against the shopping attacks.**
  - `tf` requires a push of `$FRZ` itself on `task-10-frozen-v2` before the round time. Any usable alternative freeze commit must therefore also have been pushed there, which makes it a push in the window that `named` sees.
  - A recreate-after-delete or force-push re-freeze is caught twice: by `named` (the earlier push) and by `rewrites` (its `before`).
  - Tag-only pushes cannot help, because they give no `tf`.
  - `compare/v2-integrate...48f20ca7` returns 4 commits as stated. The only `force_push` in the log is that one, and there is no `branch_deletion`.
  - No existing commit message on any ref matches the `drand…\d{6,}` pattern.
- **AC-19's prefix test** works with macOS `cmp` (re-tested).
- **AC-21's awk range** captures the v2 block through the `11.` line.

## 1. Status of the rev 5 findings

| Rev 5 | Rev 6.1 | Where |
| --- | --- | --- |
| I1 `RULE-EXPECT` vs N5 | **Resolved.** `fails=N3,N5`, `fails=` defined, `--measured-dir`, row 253 "N2, N5 (T4)" | 139, 176, 237, 253 |
| I2 rule code after data | **Resolved** as asked: the code and tests are in S10, b is over keys, and N5's containers are defined. *Residual:* the defect-fix escape reopens a post-data code change (new Important 3) | 131-133, 143, 168, AC-24 945-946 |
| I3 cross-branch shopping | **Resolved** (AC-6 audit; logic checked above). The API failure mode is in new Minor 1 | AC-6 746-806 |
| I4 spec 12 gate and anchor outcome | **Resolved.** The gate is in spec 12 line 38 (the `test -f <(...)` bug of 8738ef3 is fixed to `git cat-file -e`), and the block states its outcome. *Residual:* spec 12 does not require the sweep commit to name S10, which spec 10 line 397 claims (Minor 3). The fallback can be reached by omission (new Important 1) | 180-187, 395-399 |
| M1 rebuild check | Resolved | 197-200 |
| M2 AC-19 | Resolved (tested) | 902 |
| M3 AC-0 path | Resolved | 662 |
| M4 AC-1 | Resolved | 686-688 |
| M5 AC-8b | Resolved | 822-824 |
| M6 AC-4/AC-22 worktrees | Resolved | 725-727, 924-927 |
| M7 AC-10 | Resolved | 841 |
| M8 `replicates` row | Resolved | 484 |
| M9 `--seed` sampler | Resolved | 480 |
| M10 abort path | Resolved | 523-526, 542, 486 |
| M11 subshells | Resolved | 635 |
| M12 AC-21 | Resolved | 914-917 |
| M13 spec 12 partial data | Resolved in spec 12 (AC-12 at bb6a156 already has the "partial … reported, not fixed" clause) | spec 12 AC-12 |
| M14 `DRW` grep | Resolved | 652 |

## 2. Important

### Important 1. The fallback can be chosen by omission after the sweep data is seen, and nothing cross-checks it since the ledger input was removed
- **Spec:**
  - 183 (a), "sweep file or candidates file missing";
  - 185 (c), "`session.json` missing or empty";
  - 13 (rev 6.1 removed `--ledger` and `anchor_session`);
  - AC-0b 670, 679;
  - AC-24 963-965.
- **Failure scenario:**
  1. The sweep runs after S10.
  2. The controller builds the candidates locally (or runs S10's `profile_settings.py`, which is on `v2-integrate`) and sees that, say, `embed-bge-m3-k2` would be chosen.
  3. They prefer the 2 × 2 qwen3 design, so they do not merge `task-12-data` (→ (a) `sweep data missing`), or they commit the data without `session.json` (→ (c) `session stamp`).
  4. AC-0b's `no-data-commit` path and AC-24 both pass, because each fallback is "by rule".
  5. The Modal spend is real and is booked under session `embed-ext` in the worktree's `data/measured/spend_ledger.json` (runner.py:1026). No AC reads it, so the choice was made after seeing data and nothing shows it.
- The block's own standard ("whatever the tables show", line 182; "The choice is made on the tables only", line 193) is broken. A missing `session.json` is also not evidence of a pre-S10 start: it is just as consistent with deletion.
- **Fix (before S10), inside the block:**
  - "(a) and (c) apply only if no spend was booked under session `embed-ext`: the ledger at HEAD has no `embed-ext` row, and the activity log has no event on `refs/heads/task-12-data`.
  - If spend was booked, the sweep file, the candidates file and `session.json` must be merged from `task-12-data` whatever they show. A missing one stops the chain, which means no tag; it is not a fallback."
- **ACs:**
  - In AC-0b's no-data branch, add `not any(s['session']=='embed-ext' for s in json.load(open('data/measured/spend_ledger.json'))['sessions'])` and an empty activity query for `refs/heads/task-12-data`.
  - In AC-24, require `session.json` to be non-empty whenever the ledger has an `embed-ext` row.

### Important 2. When to `--resume` is a discretionary call made after seeing partial data, and the rev 6.1 builder split makes it decide the verdict
- **Spec:** 196 ("If spec 12's sweep stops early, the controller runs `run_plan --embed-ext --resume` once"). Spec 12 line 39 says the same, and spec 12 AC-12 says a short GPU is "reported, not fixed".
- **Failure scenario:**
  - "Stops early" is undefined. A run that finishes normally but has an aborted container leaves its GPU short of the planned number of non-aborted containers. Whether that is "stopping early" is open, and spec 12's AC-12 wording ("reported, not fixed") argues against resuming.
  - Since rev 6.1, `build_embed_ext` and N5 drop aborted containers. So resuming (a replacement container that runs the full grid, run_plan.py `_embed_ext_missing`) and not resuming (fewer containers, or a GPU with none left → `skipped_gpus` → N5 failure → removal) give different tables and possibly different verdicts.
  - The controller can compute both outcomes with S10's merged code before deciding.
  - Nothing afterwards checks which path was due.
- **Fix (before S10), inside the block:**
  - "After the first run, `--resume` is run once if and only if some GPU has fewer stored non-aborted containers than planned (`run_plan._embed_ext_missing` is non-empty). It is run in that case and not otherwise. A resume refused before booking (its stamp removed) is recorded, not retried."
- **AC-0b check:**
  - `session.json` has 1 element, and no GPU in the final file is short; or
  - it has 2 elements, the second with `resume: true`; or
  - it has 1 element, a GPU is short, and a Deviations row names a refused resume.
  - Never more than 2 elements.

### Important 3. The defect-fix escape allows a post-data change to the rule code, and S10's tests do not pin its behaviour on the candidates
- **Spec:** 132-133 (inside the block); 47, 577; AC-24 945-946, 973.
- **Failure scenario:**
  - Between S10 and the freeze, after spec 12's data exists, `profile_settings.py` may change by a "defect fix". The only conditions are a Deviations row and S10's test file still passing.
  - Those tests pin the rerankers, the old embed and synthetic cases. None runs on the spec 12 candidates.
  - So a "fix" to how N4's need, N1 or N5's container filter handle a candidate (for example a GPU whose kept containers leave a key missing, or a resumed full-grid container) can flip the chosen k. It would pass AC-24 with only a disclosure.
  - This is the channel rev 5's Important 2 was meant to close.
- **Fix (before S10), inside the block:**
  - "Under a defect fix, S10's `profile_settings.py` is also run on the same inputs, and both outputs are stored in `profile_choice.json` (`s10_code_output`).
  - If S10's code completes and its `chosen`, `settings` or any candidate stage record differs from the fixed code's, the chain stops and the owner decides.
  - If S10's code cannot complete on the inputs, the fourth profile is the fallback (or the owner decides; the controller picks one of these two before S10)."
- **AC-24:** under the escape, run `git show $S10:analysis/profile_settings.py` on the same flags and compare the outputs.

## 3. Minor

1. **AC-6's `compare` calls can fail with HTTP 422 on large ranges.**
   - `gh api repos/{owner}/{repo}/compare/main...v2-integrate` returned `422 "Sorry, this diff is taking too long to generate"` this session (316 commits). The endpoint computes the diff even when only `.commits` is read.
   - `msgs()` (769-773) uses `check=True`, so one large range anywhere in the window fails AC-6 with no tag. Candidates are a `branch_creation` whose `S10...after` range is long, or a teammate's large merge.
   - `gone()` (777-780) turns the same error into "unretrievable", which also fails.
   - The PR-sized merges tested (5-41 commits, including the 2.6M-line and 6.8M-line data commits) work.
   - **Fix:** take messages from local git first (`git log --format=%H%x1f%B base..after`) when both ends are present locally. Use `compare` only for commits that are absent locally, and record a 422 separately from a 404.
2. **AC-0b's ancestry test is weaker than its claim** (670).
   - `! git merge-base --is-ancestor $A $S10` holds for a data commit made on a branch cut *before* S10 (say from bb6a156) and merged after.
   - Line 394 requires `task-12-data` to come from `v2-integrate` after S10.
   - **Fix:** use `git merge-base --is-ancestor $S10 $A`.
3. **Spec 12 at bb6a156 does not match spec 10's account of it.**
   - Spec 12's "Branch and gate" names only `task-12-bge-m3-sweep` (from 5f4351d). It never mentions `task-12-data`, and it does not require the sweep's commit message to name S10, which spec 10 line 397 states as spec 12's text.
   - If spec 12's controller follows spec 12 and the data lands through `task-12-bge-m3-sweep`, `M12D` is empty and AC-0b fails. AC-0 line 660 also fails while that branch carries unmerged commits.
   - Stale wording:
     - line 28 and line 66: "is being added", although both items are already at bb6a156;
     - line 65 and line 395: "added at 8738ef3, line 38", although the gate was rewritten since.
   - **Fix:** add `task-12-data` (and, if wanted, the commit-message rule) to spec 12's Branch and gate in the spec 12 edit, or drop the claim at line 397. Refresh the stale lines.
4. **Step 0 describes N5's filter as "copied from `build_profile`"** (447). For candidates the block (168) also drops `aborted` containers. **Fix:** "`build_profile`'s filter for `--rebuilt` profiles; for candidates, `build_embed_ext`'s drop of `aborted` first."
5. **`measured_sha256` omits `qwen3-reranker-0.6b.json`** (200, 274; AC-0b 677). N5 reads that file for `rerank-qwen3-std` (always in P) and for the fallback. **Fix:** record every file N5 and the rebuild read.
6. **Condition (d) cannot lead to a tag** (186).
   - When the listing has no S10 event, the block takes the fallback.
   - But AC-24 (`min(...)` at line 955) and AC-6 (`t0` at line 764) raise, so a run under (d) never passes.
   - **Fix:** state that (d) means no tag and that the owner decides, or let AC-24 and AC-6 accept the stored push record.
7. **AC-6's regex is broader than "names a drand round"** (774). It matches any line that contains `drand` and a run of 6 or more digits. The chain hash has such runs (`7092123`, `289930540`, `7651336225`). So a seed or draw commit body that cites "drand chain 8990e7a9…" fails AC-6, which means no tag. **Fix:** state in the seed section and steps 5-6 that no commit message other than `$FRZ` may put `drand` on a line with the chain hash or any 6-digit number.
8. **The session stamp is the operator's clock** (`_utcnow()`, run_plan.py:276), truncated to the second, and the operator can edit it. It only checks honest ordering; the ULIDs are the server-side evidence. **Fix:** say so in "Still open" (line 1006), and merge the duplicate items 1 and 6.

## 4. Scope note

This was a scoped re-review: the rev 5 findings, the rev 6 and 6.1 changes, and the ACs those changes touch (0, 0b, 1, 6, 19, 21, 24). The sub-second traffic, the balanced-cell passages, the baselines and the arms were not re-reviewed. The owner rulings were not reopened.

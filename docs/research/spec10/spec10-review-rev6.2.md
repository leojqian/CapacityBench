# Review: spec 10 frozen-v2, revision 6.2 (`spec10-frozen-v2-draft-rev6.md`)

Reviewer: independent, scoped re-review, read-only. Repo `cb-v2-integrate` at `origin/v2-integrate` bb6a156 (clean). I read spec 12 at bb6a156 (`docs/tasks/12-bge-m3-sweep-extension.md`) and the code in `modal_profiling/{plan,run_plan,runner,build_profiles,specs}.py`. I used the implementation worktree `cb-t10s` (027ad29, `task-10-spec`) for reference only.

Checks run this session:
- `plan.embed_ext_plan().split(specs.SESSION_CAP_USD)`, evaluated with the dridteam venv.
- `tests/test_profile_settings.py` in `cb-t10s`: 23 passed. Its rule block is byte-identical to the draft's.
- `git diff bb6a156 027ad29 -- docs/tasks/12-bge-m3-sweep-extension.md`.

There was no draw, no simulation, no Modal call and no network call.

**Verdict: CHANGES REQUIRED.** Critical 0, Important 3, Minor 4.

All three Important findings touch text inside `RULE-BEGIN/END`, which is frozen byte for byte at the S10 merge.

## 1. Status of the rev 6.1 findings

| Rev 6.1 | Rev 6.2 | Where |
| --- | --- | --- |
| I1 fallback by omission | **Partly.** The logic is in place: spend booked, the chain stop for missing files, the order of the conditions, AC-0b's no-data branch and AC-24's sixth value. But the ledger arm tests the wrong session name, so it never fires (new Important 1). | block 236-241, 247; AC-0b 752-756; AC-24 1073-1076 |
| I2 resume discretion | **Partly.** The resume is now mechanical (`_embed_ext_missing` non-empty), and AC-0b checks the shape of `session.json`. The "refused resume" escape is still self-certified, by a phrase anywhere in the prereg (new Important 2). | block 259-261; AC-0b 758-761; appendix 1179 |
| I3 defect-fix escape | **Partly.** S10's `profile_settings.py` is re-run and compared, and the stop is unconditional. But it runs against HEAD's imported modules, so the rule's code closure is not pinned at S10 (new Important 3). | block 180-184; 344; step 1b 542-545; AC-24 1050-1052 |
| M1 AC-6 HTTP 422 | **Resolved.** Commits are read from local git first, `compare` is the fallback, and 422 and 404 are recorded apart. Both still fail. The parsing of `%H%x1f%B%x1e` is correct, and the trailing chunk is skipped. | AC-6 866-875, 886; 901 |
| M2 AC-0b ancestry | **Resolved** (`--is-ancestor $S10 $A`). | 744, 774 |
| M3 spec 12 vs spec 10 | **Resolved.** The appendix's three "Old" passages match spec 12 at bb6a156, lines 35, 39 (first two sentences) and 44, character for character. 027ad29 applies exactly that edit and nothing else. The stale lines are refreshed (113 now reads as history). *Residual:* the new `S10: <sha>` commit-message requirement is not checked by any AC (Minor 2). | 1165-1187, 464-466, 113 |
| M4 step 0 N5 filter | **Resolved.** | 516 |
| M5 `measured_sha256` | **Resolved.** Checked: `build_embed_ext` reads only `bge-m3.json` and the primary model's file (`_overhead_by_gpu`) from `meas_dir`. N5 reads the three named files. | 267, 341, AC-0b 754, 763 |
| M6 (d) | **Resolved.** (d) is a chain stop, and AC-24's note is consistent with it. | 242, 185, 1091 |
| M7 AC-6 regex vs commit bodies | **Resolved.** | 439, 612, 617 |
| M8 session stamp clock | **Resolved.** The duplicate items are merged. | 1114-1115 |

## 2. What holds up in the rule block (checked)

- **`RULE-CONSTANTS` and the block agree.**
  - `max_batch_min=32` is N5's threshold (line 220), sourced at line 278. `modal_profiling.specs.BATCH_KEYS = (1, 2, 4, 8, 16, 32)` exists (specs.py:77).
  - `util=0.7`, `containers_min=4` and `containers_max=32` appear in N4; `rate_lo_cap=9` and `rate_hi_cap=90` in N3; `menu_round_ms=50` and `rate_round_rps=0.1` under Rounding; `embed_k=1,2,4,8` at line 251; `removal_max=1` at line 227; `empty_bound=2`, `fill_floor=0.125` and `R_allowed=2,3` at lines 271-272.
  - The implementer's `test_s10_rule_constants` and all 12 `test_s10_rule_expect` cases pass against this exact block (23 passed).
- **The conditions are checked in the order (a), (d), (b), (c), and the outcomes are consistent.**
  - A missing file with spend booked is a chain stop, at (a) or (c). (d) is a stop. (b) and (c) otherwise lead to the fallback. The fallback reasons match `s10_anchor.fallback` (line 249).
  - AC-24's third and fourth values hold under the tables-only fallback (`fallback` null, `chosen` = `rerank-qwen3-deep`).
- **The two-element shape of `session.json` cannot be manufactured.** `run_plan --embed-ext --resume` returns before stamping when `_embed_ext_missing` is empty (run_plan.py, `if not plan.items: return 0`), so a second element implies a short GPU after the first run. A third resume makes AC-0b fail.
- **Child failures cannot fake a "refused" resume.** `runner._run_session` books the item's whole budget when a child fails or reports no cost (runner.py, `reported = ... else budget_i`). So a child that fails on auth or network keeps its stamp. Only refusals before any child runs leave no element.
- **AC-0b's shell is sound.** `$E T12=… $PY -` works, because `env` takes several assignments. `gh api … || exit 1` turns an API failure into a failure, while a ref with no events gives empty output and rc 0. The ledger shape (`{"total_usd", "sessions": [{"session", "usd", "date"}]}`) matches `runner.ledger_add`. The session name does not; see Important 1.

## 3. Important

### Important 1. The ledger records the sweep's spend under `embed-ext-s1`, not `embed-ext`, so the spend-booked ledger arm never fires
- **Spec:**
  - block 237 ("a `sessions` row with `session` equal to `embed-ext`");
  - Rev 6.2 notes 12 and 17;
  - step 0, line 517;
  - `test_s10_anchor_fallback` (533);
  - AC-0b 752 and 777;
  - AC-24 1073 and 1084;
  - Still open 3 (1116).
- **Evidence:**
  - `run_plan.main` sends `--embed-ext` through the session split, because `embed_ext` is not in the `if not (a.pilot or a.region_exp or …)` exclusion. So the plan is `sessions[0]`, named by `Plan.split` as `f"{self.name}-s{n}"`.
  - Evaluated this session: `P.embed_ext_plan().split(S.SESSION_CAP_USD)` → `['embed-ext-s1']`.
  - `runner.run_plan` books through `book()` → `ledger_add(plan.name, …)`, that is, as `embed-ext-s1`. Spec 12's own test seeds the ledger with `runner.ledger_add("embed-ext-s1", …)` (tests/test_embed_ext.py:226).
  - The rev 6.1 review's statement that it books under "embed-ext" was wrong. Rev 6.2 inherited the mistake.
- **Failure scenario:**
  1. The sweep runs and books under `embed-ext-s1`.
  2. Its ledger rows reach HEAD, but `refs/heads/task-12-data` has no activity: the sweep was run on a branch with another name, or never pushed, and the ledger rows were committed later through the shared ledger file.
  3. The spec 12 files are absent.
  4. `booked` is False, so (a) gives the fallback `sweep data missing`. AC-0b's no-data branch prints `no-data True True True True`. This is exactly the I1 omission channel, now open whenever the branch-activity arm misses.
- **Separately,** AC-24's sixth value is always True, because the ledger never has an `embed-ext` row. The implementer's test, written to the spec with a synthetic `embed-ext` row, would pass and cement the error into the frozen block.
- **Also:** a ledger row with `usd` 0 can exist without a stamp. `_unstamp_embed_ext` keys on an unchanged session *total*, and a child that prints a $0 cost line gives a $0.0 row. So "a row exists" would turn an honest $0 refusal into a chain stop.
- **Fix (before S10, inside the block):** "the spend ledger has a positive total under the embed-ext session name, `runner.ledger_session_total(N, ledger) > 0` with N = `plan.embed_ext_plan().split(specs.SESSION_CAP_USD)[0].name` (today `embed-ext-s1`)."
  - Mirror this in AC-0b and AC-24: `sum(r['usd'] for r in …['sessions'] if r['session'] == 'embed-ext-s1') > 0`, or compute N by import.
  - Mirror it in the Rev 6.2 notes and in Still open 3.
  - The test's ledger case uses `embed-ext-s1`.

### Important 2. The "refused resume" escape is self-certified: any prereg text containing the phrase satisfies AC-0b, and the refusal's cause is not checked
- **Spec:** block 260; AC-0b 760-761; appendix 1179; Rev 6.2 note 20.
- **What can actually refuse a resume before booking:**
  - `BudgetGuard.check_estimate`, which runs *before* `_stamp_embed_ext`, so no element is ever written. The block's phrase "its `session.json` element removed" does not describe this case;
  - the session-budget and total-cap checks inside `runner._run_session`;
  - an interrupt before the first child starts.

  The first two are deterministic, given the ledger, the plan estimate and `--budget-usd`. A child that fails books its budget, so it is not a refusal (section 2).
- **Failure scenario:**
  1. After the first run, a GPU is short. The controller computes both outcomes with S10's merged code, and prefers the outcome without the resume.
  2. They run `--embed-ext --resume` with a lower `--budget-usd` than spec 12's 6.5 (or interrupt it before the first child). The guard refuses, and nothing is stamped or booked.
  3. They append a Deviations row saying "refused resume".
  4. AC-0b's `shape` is True (1 element, short, `refused`). No record shows the budget that was passed, and nothing checks that the refusal was the deterministic one.
- **AC-0b's test is weaker still.** `'refused resume' in open('docs/v2/preregistration.md').read()` scans the whole file. The step 2 registration row (which records "the rule block", line 587) or any paraphrase of this rule satisfies it, with no refusal at all.
- **Fix (before S10, inside the block):** "Only a refusal by the budget guard counts: the ledger total under N (Important 1) plus the estimate of the missing containers, `plan.Plan(N, _embed_ext_missing(…)).cost_usd()`, exceeds $6.5, or the project total cap binds. The Deviations row quotes the refusal message. Any other failure before booking is retried with the same command."
  - In AC-0b, replace `refused` with that arithmetic on the ledger at HEAD, and search the phrase only in the Deviations text appended after `$S10` (`git show $S10:docs/v2/preregistration.md` as the prefix, as AC-19 does).
  - Also require `st[0].get('resume') is False` (Minor 3).

### Important 3. The S10-code comparison runs S10's file against HEAD's modules, so the rule's dependencies can change after the data without detection
- **Spec:** block 180-183 ("S10's `profile_settings.py` is also run on the same inputs"); step 1b 543 (`git show $S10:analysis/profile_settings.py > $T/ps_s10.py`, run under `$E`, so `PYTHONPATH=$PWD`); AC-24 1048-1051.
- **What the rule depends on outside that file:**
  - `generate_v2.nonblocking_overhead_ms`: nb, so e, the menus, N1 and N4 (block 198);
  - `build_profiles.aggregate_curve`, which is N5;
  - `build_profiles.build_embed_ext`, which is the rebuild check;
  - `modal_profiling.specs`.

  The implementation confirms that these come from the path: `sys.path.insert(0, parent.parent of __file__)`, `from capacitybench import generate_v2`, `from modal_profiling import build_profiles`, and `REPO = g2.REPO`.
- **These modules may change after the data exists:**
  - `capacitybench/generate_v2.py` is explicitly editable in steps 1b-1c (line 655);
  - specs 08 and 09 merge into `v2-integrate` before the build branch (lines 476-477);
  - `modal_profiling/` is in no frozen list of this spec. AC-4 diffs `capacitybench analysis tests scripts modal_serving`, not `modal_profiling`, and only from `D10`.
- **Failure scenario:**
  1. After spec 12's data is merged, a change to how `nonblocking_overhead_ms` or `aggregate_curve` treats a profile with a measured per-GPU constant, or an extension container, flips N1, N4 or N5 for `embed-bge-m3-k1`.
  2. `profile_settings.py` itself is unchanged, so `code-same` prints and the escape block never runs.
  3. Even under the escape, the comparison runs S10's file with the changed modules and agrees with the fixed output.
  4. S10's tests pin only the reranker and old-embed lines (`RULE-EXPECT`), not the candidates.
  5. AC-2b reproduces at HEAD with the changed modules.

  The choice moves with only the generic "corrections are Deviations rows".
- **Fix (before S10, inside the block):** "S10's code" means S10's tree.
  - Always, not only under a defect fix: `git worktree add --detach $T/s10 $S10`, then run `$T/s10/analysis/profile_settings.py` with `PYTHONPATH=$T/s10` and HEAD's data files given as absolute paths. Its `chosen`, `settings` and `candidates` must equal `profile_choice.json`'s, or that is a chain stop.
  - Store the output as `s10_code_output` in every case.
  - Make AC-24's escape block unconditional on that basis, and remove the worktree afterwards (as AC-4 does).

## 4. Minor

1. **The `task-12-data` listing has no retry rule** (block 238).
   - Line 235 says, for the `v2-integrate` listing, "a failed API call is retried; it is not a missing event". Line 238 gives neither the command nor that rule for `refs/heads/task-12-data`.
   - An implementation that treats an API error there as "no events" turns spend booked to False, so a missing file becomes the fallback instead of a chain stop. AC-0b exits on the error (`|| exit 1`), but the CLI's behaviour is what the block freezes.
   - **Fix:** in the block, give the `task-12-data` listing URL and say "the same retry rule applies; an API failure is not an empty listing".
2. **The `S10: <sha>` commit-message rule is stated but never checked** (466; appendix 1173). AC-0b's first line already has `$A`. **Fix:** add `git log -1 --format=%B $A | grep -qF "S10: $S10"` to it, or drop the claim at 466.
3. **AC-0b's shape check does not require the first element to be a plain run** (761). A single element with `resume: true` (a refused plain run followed by a "resume" that bought the full set) passes. It is harmless today, but it is outside the intended shapes. **Fix:** add `st[0].get('resume') is False`.
4. **The spec 12 edit does not say that all three files land in the data PR** (appendix 1173: "Its data and its ledger rows").
   - Spec 10 requires the sweep file, `profiles_embed_ext.json` and `session.json` once spend is booked (block 239), and a missing one is a chain stop.
   - Spec 12's controller, reading only spec 12, could treat `session.json` as a run artefact and leave it out.
   - **Fix:** in the appendix's new line 35, name `data/measured/bge_m3_ext/{bge-m3.json,session.json}` and `data/v2/profiles_embed_ext.json`.

## 5. Acceptance criteria changed in rev 6.2

- **AC-0b.**
  - The shell is correct (section 2), and so is the ancestry line.
  - The ledger arm is vacuous because of the session name (Important 1). The `refused` test is vacuous because the phrase is searched across the whole file (Important 2). Minor 3 also applies.
  - It does not vacuously pass on missing inputs: a missing `profile_choice.json` or ledger raises, and the data branch asserts that the files exist.
- **AC-6.**
  - Rev 6.2 changed `commits()` and the `lost` list. The local path requires both ends to be present (`cat-file -e …^{commit}`, which also accepts the ref name `origin/v2-integrate`), and `check=True` makes a local error fail loudly.
  - The `compare` fallback classifies 422 and 404 from gh's stderr (`… (HTTP 422)`). The verdict requires `lost == []`. No new issue.
- **AC-24.**
  - The `s10-tests-pass` line and the `code-same` line are unchanged in substance.
  - The escape block's `&&` chain prints nothing when S10's code exits 2, as the spec says.
  - The sixth value is vacuous (Important 1), and the escape compares against the wrong code closure (Important 3).
  - Its shell is otherwise sound: the `rm -f` of the scratch files is inside the `if`, and the `$E $PY $T/ps_s10.py` form runs.
- **AC-2b** gained `--spend-ledger` and drops `s10_code_output`. It is correct as written. It re-reads the live `task-12-data` listing, so a push to that branch after step 1b would flip `spend_booked` and fail it. That over-fails rather than passing vacuously.

## 6. Scope note

This was a scoped re-review: the rev 6.1 findings, the whole rule block, the spec 12 appendix against bb6a156, and the ACs that rev 6.2 changed (0b, 2b, 6, 24). Sections that rev 6.2 did not touch, and the owner rulings, were not re-reviewed.

**CHANGES REQUIRED** (Important 1-3, all inside `RULE-BEGIN/END`).

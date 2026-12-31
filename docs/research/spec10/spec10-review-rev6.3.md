# Review: spec 10 frozen-v2, revision 6.3 (`spec10-frozen-v2-draft-rev6.md`)

Reviewer: independent, clean-context, scoped, read-only.
- Inputs: the rev 6.3 draft (1221 lines) and its diff against `rv6/rev6.2-final-backup.md`; the rev 6.2 review.
- Repo: `cb-v2-integrate` at `origin/v2-integrate` bb6a156 (HEAD = bb6a156). I read `modal_profiling/{plan,run_plan,runner,build_profiles}.py`, `capacitybench/generate_v2.py` and spec 12.
- Implementation, for reference only: `cb-t10s` at bf125cc (`analysis/profile_settings.py`, `tests/test_profile_settings.py`).

Checks run this session:
- `[s.name for s in P.embed_ext_plan().split(S.SESSION_CAP_USD)]` gave `['embed-ext-s1']`. The plan name is `embed-ext` and the estimate is $4.158.
- I read `runner.ledger_session_total` (runner.py:48-52), the `run_plan.main` session and resume path (run_plan.py:54-157), and `build_embed_ext`'s `relative_to(ROOT)` guard (build_profiles.py:366-369).

There was no draw, no simulation, no Modal call, and no network call. Scope: the rev 6.2 findings, the rev 6.2 to 6.3 diff, and the ways to steer the choice that the diff leaves open. Untouched sections and owner rulings were not reviewed.

**Verdict: CHANGES REQUIRED.** Critical 0, Important 1, Minor 4.

## 1. Status of the rev 6.2 findings

| Rev 6.2 | Rev 6.3 | Where |
| --- | --- | --- |
| I1 ledger session name | **Resolved.** N = `plan.embed_ext_plan().split(specs.SESSION_CAP_USD)[0].name` evaluates to `embed-ext-s1`. That is the name `book()` writes for both the first run and the resume: the resume keeps `plan.name` (run_plan.py:127), and the name comes from `sessions[0]` (run_plan.py:93-100, since `--embed-ext` forces `a.session = 1`). `runner.ledger_session_total(name, path=LEDGER_PATH) -> float` exists with that signature (runner.py:48), and runner.py is registered unchanged by spec 12. A $0 row is excluded by `> 0`. The fix is mirrored everywhere: block 264, notes 40 and 45, step 0 545, test 561, AC-0b 781-783 and 805-807, AC-24 1105-1106 and 1118, Still open 3 at 1150. *New defect:* a missing ledger now reads as "not booked" (Important 1 below). | 264, 545, 561, 781-783, 1105-1106, 1150 |
| I2 refused-resume escape | **Resolved**, more strictly than the review asked: the escape is deleted. The resume command is spec 12's exact command with `--budget-usd 6.5`. A refusal by the guard or the cap is a chain stop. AC-0b accepts exactly two shapes and no longer searches the prereg. The appendix (1213) matches the block. *Residual:* the 6.5 budget is not verified (Minor 1). | 286-289, 790-791, 805-809, 1213, 14-21 |
| I3 S10's code closure | **Resolved.** S10's tree runs every time (block 202-211; 372; step 1b 570-575; AC-24 1080-1084 and 1115-1116). The escape is gone everywhere it had force: 515, 681, and Deviations ends at (i) on line 734. I verified that the run works with how `profile_settings.py` resolves the repo; see section 3. *Residuals:* step 1b's worktree hygiene (Minor 3) and stale text (Minor 4). | 202-211, 372, 570-575, 681, 734, 1080-1084 |
| Minor 1 `task-12-data` retry | **Resolved** (265). bf125cc's `fetch_activity` already retries 3 times and then raises. | 265 |
| Minor 2 `S10: <sha>` unchecked | **Resolved** (773, 804). | 773, 804 |
| Minor 3 first element must be a plain run | **Resolved** (790-791). | 790-791 |
| Minor 4 all three files in spec 12's text | **Resolved** (1207). | 1207 |

## 2. Important

### Important 1. `runner.ledger_session_total` returns 0.0 when the ledger file is missing, so the frozen spend-booked test now fails open, and AC-0b's line 811 is false
- **Spec:**
  - block 264: "`runner.ledger_session_total(N, ledger) > 0`", frozen byte for byte at S10;
  - implementer note 32;
  - AC-0b 782-783 and line 811: "A missing `profile_choice.json` or ledger raises, which fails";
  - AC-24 1106 and its sixth value (1118).
- **Evidence:** runner.py:48-52 reads `p = Path(path); if not p.exists(): return 0.0`. Rev 6.2's form, `json.load(open(ledger))['sessions']` (and bf125cc's `json.loads(Path(ledger).read_text())`), raised on a missing file. Rev 6.3 swapped in a function that treats "no ledger" as "no spend".
- **Failure scenario:**
  1. The build branch's `data/measured/spend_ledger.json` is missing. It may have been deleted or moved, or `--spend-ledger` was pointed at a path that does not exist. The ledger is the only file whose absence alone is silent: every other input path crashes the run if it is wrong.
  2. `refs/heads/task-12-data` has no activity (the I1 premise: the sweep ran on a branch with another name).
  3. The spec 12 files are absent.
  4. `booked` is False, and the rule takes the fallback `sweep data missing` instead of the chain stop. AC-0b prints `no-data True True True True`, and AC-24's sixth value is vacuously True.

  This is the I1 omission channel, reopened through a fail-open in the frozen block. The S10-tree run does not catch it, because it reads the same file and calls the same function.
- **Fix (before S10, inside the block):** "The ledger file must exist. A missing ledger is a chain stop." In the code, raise `ChainStop` when `Path(ledger)` does not exist, before calling `ledger_session_total`. In AC-0b and AC-24, add `assert os.path.exists('data/measured/spend_ledger.json')` before `booked`. Add a missing-ledger case (exit 2) to `test_s10_anchor_fallback`.

## 3. The S10-tree run, checked against `profile_settings.py` (bf125cc)

- **Imports come from S10's tree.** `sys.path.insert(0, Path(__file__).resolve().parent.parent)` resolves to `$T/s10`, and so does `PYTHONPATH=$T/s10`. So `capacitybench.generate_v2`, `modal_profiling.{build_profiles,specs,plan,runner}` and N all come from S10's tree, which is the intent. Capacitybench is not installed in the inspected venv. A setuptools editable finder is appended to `sys.meta_path`, so `sys.path` would win anyway.
- **`REPO = g2.REPO` is `$T/s10` in that run.** It is used in three places, none of which breaks the comparison:
  - as `cwd` for `gh api`. A worktree shares the remotes, so `{owner}/{repo}` resolves.
  - in `_shown`. Its `relative_to` raises on HEAD's absolute paths and falls back to `str(path)`, so `p_s10.json`'s `_meta.sources` holds absolute paths. Harmless: `p_s10.json` is not compared.
  - as the default `--spend-ledger`, which is overridden by the explicit absolute path.
- **No data is read implicitly through S10's tree.** Every data read in the rule takes an explicit path:
  - `g2.load_v2_profiles(p.path)` and `g2.nonblocking_overhead_ms(name, self.path)`;
  - `build_embed_ext(measured_dir, ext_source)`. Its `relative_to(ROOT)` is guarded (build_profiles.py:366-369), and `_meta` is not compared except `source_sha256`.

  `V2_PROFILES_PATH` and `SUBSECOND_FIT_PATH` are never reached with `path=None`. The candidate records hold no paths. So comparing `chosen`, `settings` and `candidates` is well defined.
- **What a module drift after S10 does:**
  - A drift that changes a candidate shows up as a mismatch.
  - A drift that only makes HEAD's rebuild pass shows up as `RebuildMismatch` in S10's tree (exit 2, "cannot complete").
  - A drift in N at HEAD flips spend-booked only at HEAD, and the two runs disagree on `chosen` or on completing.

  All of these are chain stops. The closure is pinned.

## 4. Minor

1. **The resume's 6.5 budget is not verified, so the controller can choose between "chain stop" and "resume" after seeing first-run data** (block 286-288; AC-0b 790-791).
   - **Scenario:** a GPU is short, and the ledger total under N plus the estimate for the missing containers exceeds 6.5 (for example L40S and A100 missing after about $4 spent). The honest path is a guard refusal, which is a chain stop. A controller who prefers the resume's outcome runs it with `--budget-usd 8`. The stamp has 2 elements, so AC-0b passes, and nothing records the budget.
   - **Fix:** in AC-0b's data branch, require `runner.ledger_session_total(N, ledger) <= 6.5`. Both runs share one 6.5 session budget, because run_plan deducts `prior` (run_plan.py:128), so this holds on the honest path as long as the runner never books beyond its budget. Also commit the runs' stdout (`embed-ext resume: … budget left $…`, `reported spend $…`) with the data.
2. **Interrupts and retries are open-ended** (287-288).
   - "Any other failure before anything is booked is retried" has no bound.
   - Nothing covers a deliberate interrupt after booking. That would freeze partial data, with 2 elements as the final shape, and container counts drive N5.
   - **Fix:**
     - "the first run and the resume run to completion; a run that raises after booking is a chain stop";
     - "a failure that persists after 3 retries is a chain stop";
     - the committed stdout of Minor 1 shows completion.
3. **Step 1b's worktree command lacks AC-24's `rm -rf $T/s10`** (571 vs 1083).
   - A stale non-worktree `$T/s10` makes `git worktree add` fail. That is a spurious "cannot complete" chain stop.
   - Also, the "Commit as `data(v2b): profile choice <X>`" instruction (568) comes before the S10-tree sub-step, which says "before the commit" (574).
   - **Fix:** add `rm -rf $T/s10` after `git worktree prune`, and move the commit sentence after the S10-tree sub-step.
4. **Stale escape text survives:**
   - **Line 117** (rev 6.1 notes): "The one escape is a disclosed defect fix…" is not marked superseded, unlike notes 48-50.
   - **The implementation, which freezes byte for byte at S10:**
     - `profile_settings.py:10-11` ("S10's code under the defect-fix escape"; "found through the capacitybench package, not this file's path", which is moot now that the tree's own path is used);
     - `SPEND_SESSION = "embed-ext"` and its comment (63);
     - `spend_booked`'s docstring (265).

     Note 35 says "Nothing else in the code or tests changes", which would freeze that stale text.
   - **Fix:** mark line 117 superseded. Extend note 32-35 to cover removing `SPEND_SESSION` and correcting the docstrings at 10-11 and 265.

## 5. Other checks on the diff (no finding)

- **The AC-0b shell and Python are correct.**
  - `git log -1 --format=%B $A | grep -qF "S10: $S10"` sits correctly in the `&&` chain.
  - `st[0].get('resume') is False` matches `_stamp_embed_ext`'s `bool(resume)`, written as a JSON boolean.
  - A non-dict element raises, which fails.
  - The two-element shape still cannot be manufactured: a resume with nothing missing returns before stamping (run_plan.py:131-132), and a refusal unstamps.
- **AC-24's new block is sound.** It cleans up before and after. Its `&&` chain prints nothing on failure. The `code-same` line now also pins HEAD.
- **No reference to Deviations row (j) or to the "refused resume" escape is left** outside notes marked superseded, apart from line 117 (Minor 4).

**CHANGES REQUIRED** (Important 1, inside `RULE-BEGIN/END`).

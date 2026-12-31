# 10: draw the v2b scored task set, compute its baselines and robustness arms, and tag `frozen-v2`

**Revision 6.1 (2026-12-31).** Written read-only on the repo. Rev 6 was written against `cb-v2-integrate` at e559f67, with spec 12 read in `cb-t12` at 8738ef3. Rev 6.1 was written against `origin/v2-integrate` at bb6a156, which includes spec 12's PR #16; spec 12 was read there. Every number comes from the measured tables, computed in this session or by the reviews. There was no draw or simulation in any namespace. The only network reads were the public drand chain info and rounds, and the GitHub API for this repository (activity, compare, repository settings).

## Changes from rev 5

The rev 5 review (`spec10-review-rev5.md`) found 0 Critical, 4 Important and 14 Minor issues. The controller ruled on the four Important ones (cited as "controller ruling, rev 5"). All 18 are addressed here, and none is rejected.

**Rev 6.1 (controller rulings on rev 6's open items, 2026-12-31).**
- **Session stamp.** Fallback condition (c) now refers to "the `embed-ext` session stamp defined in spec 12 ('Time stamps')".
  - The stamp is `started_utc` of every element of `data/measured/bge_m3_ext/session.json`. That file is a JSON list written by `run_plan --embed-ext` before its first Modal command; a `--resume` appends to it, and it is removed if the run booked nothing (spec 12 at `origin/v2-integrate` bb6a156, line 40).
  - (c) is met if `session.json` is missing or empty, or if any element's `started_utc` is missing or not later than t_S10. Condition (b), the container-ID ULID check, stays.
  - Removed: the `--ledger` input, the `anchor_session` constant, and the ledger field in `s10_anchor`. The record key is now `session_stamp`, and the fallback reason is `session stamp`.
  - AC-24 reads `session.json` directly, without going through the S10 code.
- **Merge order.** Spec 12's code PR (#16, no data) is merged into `v2-integrate` as bb6a156. The S10 PR comes next.
  - S10's `profile_settings.py` imports the real `build_embed_ext`. Only unit tests that want synthetic data stub it.
  - The sweep runs after S10, on a new branch `task-12-data` from `v2-integrate`, and its data lands in its own PR.
  - Updated: the Branches section, step 0, AC-0 (#16 before S10) and AC-0b. In AC-0b, the candidates file and the sweep file must come from `task-12-data`'s merge, which follows S10, and the candidates file's `_meta.source_sha256` must equal the sweep file's sha256.
- **N5's containers follow the builder that made the table.**
  - For a spec 12 candidate, they are the containers `build_embed_ext` keeps: stored, with at least one point, and not flagged `aborted`. The dropped ones are listed in `_meta.dropped_aborted`.
  - For a profile from `profiles_rebuilt.json`, they are the containers `build_profile` keeps, aborted ones included. That is how the shipped tables were built, and `build_profile` is unchanged.
  - This matters, and the `RULE-EXPECT` lines are unchanged because of it. Checked this session: `bge-reranker-v2-m3.json` has 4 aborted containers and `qwen3-reranker-0.6b.json` has 1. Dropping them would lower the smallest common pair count on T4 for both qwen3 profiles (50 → 10 and 160 → 10) and on `rerank-std`'s T4, L4 and A10 (20 → 10). That would no longer describe the shipped tables. `bge-m3.json` has no aborted container.
- **Audit refinement.** No blanket ban. AC-6 lists every `force_push` and `branch_deletion` event in the window in `seed_audit.json`. For each one it takes the commits of the event's `before` that are not on `v2-integrate` (`compare/v2-integrate...<before>`): a superset of the commits the event made unreachable. It fails only if:
  - one of those commits, other than `$FRZ`, names a drand round or has a subject starting `freeze(v2b)`; or
  - those commits cannot be retrieved (404 or any other API error).

  The empty-listing failure stays. Tested this session: on the existing `force_push` (`will-branch`, before 48f20ca7) the compare returns 4 commits, and a non-existent sha returns HTTP 404 with exit 1.
- **Spec 12's AC-12 partial-data clause** is being added in spec 12, so it is dropped from this spec.

The rest of this list is rev 6's, edited where rev 6.1 supersedes it.

- **Important 1, `RULE-EXPECT` contradicted N5** (controller ruling).
  - The old-embed line now reads `fails=N3,N5`.
  - The block defines `fails=`: the sorted set of criteria that fail after the one-step removal attempt.
  - The CLI takes `--measured-dir data/measured`. N5 reads `<measured-dir>/<provenance.model>.json` for profiles from `--rebuilt`, and `--ext-source` for the spec 12 candidates.
  - Row 176 of the result table now reads "N2, N5 (T4)". `rerank-qwen3-std`'s T4 has smallest common pair count 50, which is greater than k = 20.
  - The old-sweep k = 2 row now also lists N3 (hi 126.3 > 90).
- **Important 2, the rule code lands before the data** (controller ruling).
  - `analysis/profile_settings.py` and `tests/test_profile_settings.py` are in the S10 PR (`task-10-spec`), with this spec. They are reviewed there and merged before spec 12's sweep runs. Step 1a is now step 0.
  - The block now fixes the two choices the review found open:
    - b ranges over the table keys only, {1, 2, 4, 8, 16, 32}. `max_batch` is the largest key.
    - N5 is evaluated on the built table, and its containers are exactly those the builder of that table keeps, at the profile's `tokens_per_pair`. Rev 6.1 refines this: `build_embed_ext` drops aborted containers, while `build_profile` keeps them.
  - Every `RULE-EXPECT` line now carries the anchors, the reference, the N4 need per feasible GPU and the N5 smallest common pair count per GPU, for each stage (full menu, after removal, result).
    - The values are the output of the reviewer's `rv10c/rule5.py --keys`, run in this session.
    - `tests/test_profile_settings.py` asserts every line, and also holds the same numbers as Python literals. It does not import the scratch script.
  - AC-24 adds: `git diff --quiet $S10 $FRZ -- analysis/profile_settings.py`.
    - The one escape is a disclosed defect fix. It needs a Deviations row naming the fix commit, and S10's own `tests/test_profile_settings.py` must still pass against the fixed code, which shows unchanged outputs on every `RULE-EXPECT` line.
    - S10's test file must pass at HEAD in every case.
  - The review's mismatches between integer and key batch sizes are moot. Old embed T4: 15 by keys. `rerank-deep` A100: 3 by keys. `rerank-qwen3-deep` L40S: 5 by keys.
- **Important 3, seed shopping across branches** (controller ruling).
  - AC-6 now audits the unfiltered repository activity log, from S10's push on `v2-integrate` to the first push on `task-10-frozen-v2` that contains the draw commit. It fails on any of:
    - an empty listing, or no event in the window;
    - a `force_push` or `branch_deletion` event whose rewritten commits name a drand round or start `freeze(v2b)`, or cannot be retrieved (rev 6.1);
    - any commit on any branch whose message names a drand round (a line with `drand` followed by a run of six or more digits), or starts `freeze(v2b)`, other than `$FRZ` itself.
  - The command is in the AC: Python over `gh api --paginate`, with `compare` for each event's commits. The listing is stored in `results/v2/seed_audit.json`, committed after the draw push. It is not stored in `scored_seed.json`, which is committed inside the window.
  - So that honest runs pass, the seed and draw commits no longer name the round. They are now `seed(v2b): scored seed recorded` and `data(v2b): scored set drawn once`. The round is recorded in `scored_seed.json`.
  - Rev 5's "a second freeze commit is disclosed and the first round used" is gone. A second freeze commit now fails AC-6, which means no tag, and the owner decides.
  - Rev 6's blanket ban on force-pushes and branch deletions is replaced by the rev 6.1 audit refinement above.
- **Important 4, the time anchor and spec 12's gate** (controller ruling).
  - The block now states its own outcome. If any of these holds at step 1b, the fourth profile is the fallback (`rerank-qwen3-deep` without T4), whatever the tables show:
    - the sweep data is missing;
    - a container-ID ULID time is not later than S10's push time;
    - the `embed-ext` session stamp defined in spec 12 is missing or not later than S10's push time (rev 6.1 wording);
    - the activity listing has no S10 push.
  - Spec 12's gate (`git merge-base --is-ancestor "$S10" origin/v2-integrate` before the run command) is described under "Branches and gates". It is spec 12's text: its controller added it at 8738ef3.
  - Rev 6 flagged that `run_plan --embed-ext` wrote no session start stamp. Spec 12 is adding one (rev 6.1).
- **Minor 1.** The rebuild check uses `build_profiles.build_embed_ext(data/measured, data/measured/bge_m3_ext/bge-m3.json)` and compares each `embed-bge-m3-k<k>` entry, not `_meta`. `profile_choice.json` also records the sha256 of `data/measured/bge-m3.json` and `data/measured/bge-reranker-v2-m3.json` (`measured_sha256`).
- **Minor 2.** AC-19 uses `head -c "$(wc -c < $T/dev0)" $T/dev1 | cmp -s - $T/dev0`, which works with macOS `cmp`.
- **Minor 3.** AC-0 reads `results/v2/planner_gap_check_devg3/summary.json`.
- **Minor 4.** Each new test is named `test_s10_<keyword>`. AC-1 runs one `-k s10_<keyword>` per keyword, and pytest exits 5 if a keyword selects nothing. It also checks that the number of collected `test_s10_rule_expect[...]` cases equals the number of `RULE-EXPECT` lines.
- **Minor 5.** AC-8b requires `$DN` to be `dev10` or `dev10b`, both logs to exist and be non-empty, the dev log's rows to carry the `$DN-` prefix, and the draw log to have more than 0 accepted rows, all `v2b-`.
- **Minor 6.** AC-4 and AC-22 run `git worktree remove --force … 2>/dev/null; git worktree prune; rm -rf …` first, and remove the worktree afterwards.
- **Minor 7.** AC-10 checks freshness against the tree before the draw: `git grep -c -w -F -f $T/seeds.txt $DRW^ -- '*.jsonl'` must exit 1 with no output.
- **Minor 8.** Step 1c records `replicates` in the round's row.
- **Minor 9.** Step 1c states that the `--seed` mode uses `tune_v2.sampler_for("default", V2B_PROFILES_PATH)`, `PROFILES_V2` and the same `main_slots_v2b` call as `tune_v2`'s round.
- **Minor 10.** There is now an abort path (steps 3 and 6). An infrastructure abort is re-run with the same namespace and seed after its partial output is removed. It is disclosed and is not a re-draw. `--rerun`'s precondition is the error count in the round's generation log.
- **Minor 11.** Each AC is wrapped in `( … )`, so `exit 1` leaves only the subshell.
- **Minor 12.** AC-21 searches only the rule-10 v2 block (`awk '/\*\*v2:\*\*/,/^11\./'`). It checks that `origin/v2-integrate` resolves before the `$OWN` diff.
- **Minor 13.** Dropped in rev 6.1: spec 12 is adding the AC-12 partial-data clause itself.
- **Minor 14.** `DRW` greps `'^data(v2b): scored set drawn once'`.
- **Vacuity pass.** Every AC was re-read for a pass on missing input. Each one that writes into `$T` now removes its outputs first: a stale `$T/b.json` could otherwise pass AC-6's drand check. The guards are listed after the ACs.

Earlier change lists are under "Revision history".

**Who:** Leo and Claude. **Cost:** $0: CPU only, no Modal, no LLM, and no model output is looked at. Spec 12's sweep is budgeted in spec 12. **Size:** about 2 days, mostly wall time.

The committed `data/v2/tasks.jsonl` is still the Amendment A set (96 tasks, slots 200–295). This step:
- fixes the profile set and settings by a rule and code merged before spec 12's data exists;
- measures fill on `dev10` and fixes R by a rule;
- freezes;
- takes the seed from a future drand round;
- draws once and runs the gates;
- computes the non-LLM baselines;
- registers the robustness arms;
- updates the registration and tags it.

The scored run is a later spec. **Never simulate or draw in `devg3`/3003 in this step.**

## Why it matters

Every confirmatory test runs on this file, with these baselines and this code. The order of the steps is the safeguard, and each link can be checked:
- **The rule and its code.** Both are merged in S10, before spec 12's sweep ran. Spec 12's container times and session stamp are later than S10's push, or the fallback applies by rule. The block is byte-identical, and the code unchanged, through the freeze (AC-24).
- **The profile choice.** It follows from the rule on the tables, and is committed and registered before `dev10` (AC-2b, AC-3).
- **From `dev10` to the freeze.** The code and settings are identical, and only R is added (AC-4, AC-5).
- **The seed.** It comes from a drand round that was named and pushed at least an hour before it was published. No other round was named on any branch, and no history was rewritten in the window (AC-6).
- **The draw.** It is committed before any number is computed on it (AC-15).

Nothing is tuned, dropped, filled, swapped or re-drawn because of `dev10` or the draw.

## Owner rulings

- **2026-12-31, "lets do those"; for the tag, "approval on all":**
  - **O1.** Four measured profiles keep the registered 48-cell design: 3 shapes × 4 profiles × 4 tightness levels, with cluster rule (slot_index − 400) % 48.
  - **O2.** Sub-second traffic is on as the primary graded mode (Poisson plus the slow OU drift, as decided on 2026-12-24). No re-fit and no re-tune.
  - **O3.** The draw is accepted as it falls: no re-draws, and an empty cell is reported, not filled.
  - **O4.** The robustness arms are registered before the tag and are analysis-only.
  - **O5.** The search baselines get the same budget as `loadtest`.
  - **O6.** All five GPUs stay on the menu. L40S and A100-40GB are not established.
  - **O7.** The controller makes and pushes the annotated tag after the PR merges.
- **2026-12-31, AskUserQuestion:**
  - "Measure bge-m3 bigger (Recommended)": the fourth profile comes from spec 12's extended sweep by the rule below.
  - "Remove T4 for Qwen3 (Recommended)": T4 is off both qwen3 profiles.

## The profile set and its settings

The block between the markers is the decision rule. It is byte-identical from S10 onwards (AC-24).

<!-- RULE-BEGIN -->
### Decision rule (fixed at S10)

**The code.** `analysis/profile_settings.py` implements this block, and `tests/test_profile_settings.py` checks it. Both are merged in S10, with this block.
- From S10 to the freeze, the code changes only by a defect fix. That fix is disclosed in a Deviations row naming its commit, and S10's own test file still passes against the fixed code, which shows unchanged outputs on every `RULE-EXPECT` line.
- S10's test file passes at HEAD in every case (AC-24).

**Inputs** (CLI flags):
- `--rebuilt data/v2/profiles_rebuilt.json`;
- `--ext data/v2/profiles_embed_ext.json`;
- `--ext-source data/measured/bge_m3_ext/bge-m3.json`;
- `--measured-dir data/measured`;
- `--s10 <S10 sha>`.

**Definitions.**
- **Batch sizes.** For GPU g, b ranges over the keys of g's `latency_ms` table only, a subset of {1, 2, 4, 8, 16, 32}. There is no interpolation between keys. `max_batch` is the largest key.
- **Batch time.** t_g(b) = `latency_ms[b]` + the gap model's `median_ms` (0 for a profile without one), as `sim.py` and `generate_v2._need` count it.
- **Overhead and target.** nb = `generate_v2.nonblocking_overhead_ms(profile, path)`. The simulated target is T = menu value − nb.
- **Service rate.** μ_g(b) = 1000·b / t_g(b).
- **Largest feasible batch.** b_max(g, T) is the largest key b with t_g(b) ≤ T.
- **Feasible.** A GPU is feasible at T if t_g(1) ≤ T.
- **Rounding.** All rounding is half-up through `decimal`:
  - menu values: `int((Decimal(str(x)) / 50).quantize(Decimal(1), ROUND_HALF_UP)) * 50`;
  - rates: `float(Decimal(str(x)).quantize(Decimal("0.1"), ROUND_HALF_UP))`.

**Settings rule** (for a profile on GPU menu M):
1. **Anchors.** e = median over M of t_g(1) + nb. c = median over M of max_b μ_g(b). The median of an even count is the mean of the middle two.
2. **Reference.** Of `rerank-std` and `rerank-deep` (on their full five-GPU menus), the one whose e is nearer on a log scale. A tie goes to `rerank-std`.
3. **Workload label.** `f"k={k_per_request} x {tokens_per_pair} tokens"`, from the profile's `provenance`.
4. **p95 menu.** The reference's menu × e / e_ref, each value rounded to 50 ms.
5. **Rate range.** The reference's `rate_rps` × c / c_ref, rounded to 0.1 req/s.

**Non-degeneracy.** The profile is non-degenerate if all of N1–N5 hold.
- **N1, the target binds.** At every menu value, some GPU in M that is feasible at that T has b_max(g, T) < its `max_batch`. An infeasible GPU does not count.
- **N2, no GPU is infeasible everywhere.** Every GPU in M is feasible at the loosest menu value.
- **N3, rates are not clipped.** The rounded scaled range satisfies lo ≤ 9 and hi ≤ 90.
- **N4, `max_containers` matters.** At the middle menu value and the top rate hi, each feasible GPU has a need of ⌈hi / (0.7 · μ_g(b_max(g, T)))⌉. N4 holds if some feasible GPU needs more than 4, and some needs at most 32.
- **N5, the full grid with a measured batch-1 point.** Every GPU in M meets three conditions:
  - it has a table;
  - its `max_batch` is ≥ 32;
  - its batch-1 point is measured, not clamped. The measured containers `conts` are exactly the ones the builder of that table keeps for that GPU: those with at least one measured point at any token shape. For a spec 12 candidate (`build_profiles.build_embed_ext`), containers flagged `aborted` are dropped. For a profile from `--rebuilt` (`build_profiles.build_profile`), they are kept. The smallest pair count in `build_profiles.aggregate_curve(conts, provenance.tokens_per_pair)` must be ≤ `provenance.k_per_request`.

  The measured file is `<measured-dir>/<provenance.model>.json` for a profile from `--rebuilt`, and `--ext-source` for a spec 12 candidate. A missing file, GPU or token shape fails N5 for that GPU.

**GPU removal, once.**
- A GPU that fails N2 or N5 is removed from that profile's menu. This includes a GPU missing from the candidate (listed in `skipped_gpus`, or never reached by the sweep).
- If exactly one GPU is to be removed, the anchors and settings are recomputed on the remaining GPUs and N1–N5 are checked again. If none or more than one is to be removed, there is no removal.
- A profile is degenerate if it needs more than one GPU removed, or if it fails any criterion after the removal attempt.
- **`fails=`** is the sorted set of criteria that fail after the one-step removal attempt. That is, on the reduced menu if one GPU was removed, and otherwise on the full menu. It is empty for a non-degenerate profile.
- An excluded GPU is recorded as `exclude_gpus`. Tables are never edited.

**The fourth profile.**
- **The time anchor comes first.**
  - **S10's push time** t_S10 is the earliest `timestamp` among the repository activity events on `refs/heads/v2-integrate` whose `after` is S10. The listing is `gh api --paginate "repos/{owner}/{repo}/activity?ref=refs/heads/v2-integrate&per_page=100"`.
  - The fourth profile is the fallback, whatever the tables show, if any of these holds when step 1b runs:
    - (a) `data/measured/bge_m3_ext/bge-m3.json` or `data/v2/profiles_embed_ext.json` is missing;
    - (b) the sweep file lists no container, or any `container_id` among the `containers` and `cold_starts` of its GPUs does not match `ta-` followed by 26 Crockford base-32 characters, or its first 10 characters, read as a ULID millisecond UTC time, are not later than t_S10;
    - (c) the `embed-ext` session stamp defined in spec 12 ('Time stamps') fails. That stamp is `started_utc` of every element of `data/measured/bge_m3_ext/session.json`. (c) is met if that file is missing or holds no element, or if any element's `started_utc` is missing or not later than t_S10;
    - (d) a complete activity listing has no S10 event. A failed API call is retried; it is not a missing event.
  - The reason is recorded as `s10_anchor.fallback`: one of `sweep data missing`, `container time`, `session stamp`, `no S10 event`, or `null`.
- **Then the tables.**
  - Among spec 12's candidates `embed-bge-m3-k1`, `-k2`, `-k4` and `-k8` (`data/v2/profiles_embed_ext.json`), take the smallest k that is non-degenerate. It becomes the fourth profile, named `embed-bge-m3-k<k>`, with workload label `k=<k> x 512 tokens`.
  - A candidate missing from the file fails.
  - If no candidate passes, the fourth profile is the fallback.
- **The fallback** is `rerank-qwen3-deep` with T4 removed (non-degenerate by its `RULE-EXPECT` lines).
- The choice is made on the tables only, before `dev10`.

**Partial spec 12 data.**
- If spec 12's sweep stops early, the controller runs `run_plan --embed-ext --resume` once, within spec 12's budget. Whatever exists after that is final, and the rule is applied to it.
- **The rebuild check.** It runs whenever both spec 12 files exist.
  - `build_profiles.build_embed_ext(Path(measured_dir), Path(ext_source))` is called. Each `embed-bge-m3-k<k>` entry of its result, after a JSON round trip, must equal the same entry of `profiles_embed_ext.json`. `_meta` is not compared as a whole, but `profiles_embed_ext.json`'s `_meta.source_sha256` must equal the sha256 of the sweep file.
  - If an entry differs and no anchor fallback (a)–(d) applies, the chain stops and the owner decides. Under an anchor fallback the result is recorded and does not stop the chain.
  - Recorded in `profile_choice.json`: the sha256 of the sweep file, of `profiles_embed_ext.json`, and of `<measured-dir>/bge-m3.json` and `<measured-dir>/bge-reranker-v2-m3.json`.

**The replicate rule** (applied at the freeze to the last development reading's generation log).
- f̂_c = (accepted tasks in cell c) ÷ 4.
- R = 2 if Σ_c (1 − max(f̂_c, 1/8))² ≤ 2; otherwise R = 3.
- R is never 4. A shortfall at R = 3 is disclosed.

**Constants and their sources.** They were set on the tables, after the rev 2 review's computations on the old sweep, and before spec 12's data and any draw. None was tuned on an outcome.
- 0.7: the generator's own `_need` utilisation (generate_v2.py:571-578).
- 4 and 32: the smallest and largest `max_containers` grid values (`V2_MAX_CONTAINERS`).
- 9 and 90: the top of `ONOFF_PEAK_RPS` and `PARAMS.rate_cap_rps`.
- 1, 2, 4, 8, 16, 32: `schema.BATCH_KEYS`, the keys `curve_to_table` writes.
- 50 ms and 0.1 req/s: judgment, at the granularity of the registered menus and rate ranges.
- 2 and 1/8 in the replicate rule: judgment.

**How to read the expectation lines.** Each line is `RULE-EXPECT <profile> <stage> key=value …`.
- **Stages.** `full` is the five-GPU menu, `removed` is the menu after the one removal, and `result` is the verdict.
- **e and c** are compared as `round(e, 2)` and `round(c, 3)`.
- **`need`** gives each feasible GPU's N4 need at the middle menu value. Infeasible GPUs are omitted.
- **`minp`** gives each GPU's smallest common pair count (N5).
- **`failing`** lists the criteria failing at that stage. For N2 and N5, the failing GPUs follow a colon, joined by `+`.

The numbers are the output of `rv10c/rule5.py --keys` (reviewer's script, run 2026-12-31) on `profiles_rebuilt.json` (sha256 `ff8806a4…eaf`) and `data/measured/{bge-reranker-v2-m3,qwen3-reranker-0.6b,bge-m3}.json`.

```
RULE-CONSTANTS util=0.7 containers_min=4 containers_max=32 rate_lo_cap=9 rate_hi_cap=90 batch_keys=1,2,4,8,16,32 menu_round_ms=50 rate_round_rps=0.1 rounding=ROUND_HALF_UP embed_k=1,2,4,8 removal_max=1 empty_bound=2 fill_floor=0.125 R_allowed=2,3
RULE-EXPECT rerank-std full M=T4,L4,A10,L40S,A100-40GB e=182.85 c=15.277 ref=rerank-std menu=200,350,500 rate=5.0,40.0 need=T4:12,L4:8,A10:5,L40S:3,A100-40GB:2 minp=T4:20,L4:20,A10:20,L40S:10,A100-40GB:10 failing=
RULE-EXPECT rerank-std result exclude= fails= verdict=non-degenerate
RULE-EXPECT rerank-deep full M=T4,L4,A10,L40S,A100-40GB e=459.58 c=3.036 ref=rerank-deep menu=500,750,1000 rate=2.0,10.0 need=L4:9,A10:7,L40S:3,A100-40GB:3 minp=T4:10,L4:10,A10:10,L40S:10,A100-40GB:10 failing=
RULE-EXPECT rerank-deep result exclude= fails= verdict=non-degenerate
RULE-EXPECT rerank-qwen3-std full M=T4,L4,A10,L40S,A100-40GB e=320.71 c=5.65 ref=rerank-deep menu=350,500,700 rate=3.7,18.6 need=L4:10,A10:7,L40S:4,A100-40GB:3 minp=T4:50,L4:10,A10:10,L40S:10,A100-40GB:10 failing=N2:T4,N5:T4
RULE-EXPECT rerank-qwen3-std removed M=L4,A10,L40S,A100-40GB e=262.65 c=7.74 ref=rerank-std menu=300,500,700 rate=2.5,20.3 need=L4:11,A10:8,L40S:4,A100-40GB:3 minp=L4:10,A10:10,L40S:10,A100-40GB:10 failing=
RULE-EXPECT rerank-qwen3-std result exclude=T4 fails= verdict=non-degenerate
RULE-EXPECT rerank-qwen3-deep full M=T4,L4,A10,L40S,A100-40GB e=1005.72 c=1.145 ref=rerank-deep menu=1100,1650,2200 rate=0.8,3.8 need=L4:9,A10:6,L40S:4,A100-40GB:2 minp=T4:160,L4:10,A10:10,L40S:10,A100-40GB:10 failing=N2:T4,N5:T4
RULE-EXPECT rerank-qwen3-deep removed M=L4,A10,L40S,A100-40GB e=803.67 c=1.589 ref=rerank-deep menu=850,1300,1750 rate=1.0,5.2 need=A10:8,L40S:5,A100-40GB:3 minp=L4:10,A10:10,L40S:10,A100-40GB:10 failing=
RULE-EXPECT rerank-qwen3-deep result exclude=T4 fails= verdict=non-degenerate
RULE-EXPECT embed-bge-m3@profiles_rebuilt full M=T4,L4,A10,L40S,A100-40GB e=198.22 c=96.477 ref=rerank-std menu=200,400,550 rate=31.6,252.6 need=T4:15,L4:7,A10:4,L40S:3,A100-40GB:3 minp=T4:10,L4:10,A10:10,L40S:10,A100-40GB:10 failing=N3,N5:T4+L4+A10+L40S+A100-40GB
RULE-EXPECT embed-bge-m3@profiles_rebuilt result exclude= fails=N3,N5 verdict=degenerate
```
<!-- RULE-END -->

**Why the two registered profiles' values cannot be derived from the tables alone:**
- They were set by hand on 2026-12-23 (commit 46245f1), and the tables arrived on 2026-12-25.
- On the simulator's basis the two profiles are alike: each lowest target sits between A10 and L4, and each top rate is close to 1 when divided by A100's single-container rate.
- Only the menu shapes differ (1 : 1.75 : 2.5 against 1 : 1.5 : 2).
- The rule reproduces both exactly, because their scale factor is 1.

### Result on the tables that exist (computed this session with `rule5.py --keys`; the review reproduced the settings independently)

| Candidate | M | e (ms) | c (req/s) | Ref | Menu (ms) | Rates | Fails | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rerank-std` | 5 | 182.9 | 15.28 | itself | 200, 350, 500 | 5.0–40.0 | none | non-degenerate |
| `rerank-deep` | 5 | 459.6 | 3.04 | itself | 500, 750, 1000 | 2.0–10.0 | none | non-degenerate |
| `rerank-qwen3-std` | 5 | 320.7 | 5.65 | deep | 350, 500, 700 | 3.7–18.6 | N2, N5 (T4) | remove T4 |
| `rerank-qwen3-std` | 4, no T4 | 262.6 | 7.74 | std | 300, 500, 700 | 2.5–20.3 | none | non-degenerate |
| `rerank-qwen3-deep` | 5 | 1005.7 | 1.14 | deep | 1100, 1650, 2200 | 0.8–3.8 | N2, N5 (T4) | remove T4 |
| `rerank-qwen3-deep` | 4, no T4 | 803.7 | 1.59 | deep | 850, 1300, 1750 | 1.0–5.2 | none | non-degenerate |
| `embed-bge-m3`, k = 1, old sweep (record only) | 5 | 198.2 | 96.48 | std | 200, 400, 550 | 31.6–252.6 | N3, N5 (all 5 GPUs) | degenerate |
| `embed-bge-m3`, k = 2 / 4 / 8, old sweep (record only) | 5 | 198.2 | 48.2 / 24.1 / 12.1 | std | 200, 400, 550 | 15.8–126.3 / 7.9–63.2 / 3.9–31.6 | N3 and N5 (k = 2); N5 (k = 4, 8); N5 on all 5 GPUs | degenerate |
| `embed-bge-m3-k1` / `-k2` / `-k4` / `-k8` (spec 12) | to be computed from spec 12 tables | | | | | | | smallest passing k is chosen |

**About the old-sweep rows.** They are the record of why spec 12 exists:
- The old sweep's common pair counts are only {10, 20, 40, 50}. `curve_to_table` therefore clamps every batch below P = 10 to the P = 10 latency, and e = 198.2 ms at every k is an artefact of that clamp.
- Spec 12 measures P = 1 to 256 on every container, so its k = 1 table can differ from the shipped one and does not merely extend it.
- N5's measured-batch-1 condition excludes clamped tables.
- The builder's container filter, applied to the measured files, gives each GPU's `provenance.n_containers` in `profiles_rebuilt.json` for all five profiles (checked this session).

**The profile set P** = (`rerank-std`, `rerank-deep`, `rerank-qwen3-std`, X).
- X is `embed-bge-m3-k<k>` (the smallest passing spec 12 candidate, if the time anchor holds). Otherwise, under the fallback, X is `rerank-qwen3-deep` without T4, and P is a 2 × 2 of model (bge-reranker-v2-m3, Qwen3-Reranker-0.6B) by workload (k=20 × 256 tokens, k=50 × 512 tokens).
- `analysis/profile_settings.py` writes the choice to `results/v2/profile_choice.json` and builds `data/v2/profiles_v2b.json` (step 1b).
- **The keys of `profile_choice.json`** (the ACs read them):
  - `P` and `chosen`;
  - `candidates`, with each candidate's stage records as in the `RULE-EXPECT` lines;
  - `settings[p]` = {`menu`, `rate`, `exclude`, `workload`};
  - `ext_source_sha256`, `ext_sha256` and `measured_sha256` (a map from file name to sha256 for `bge-m3.json` and `bge-reranker-v2-m3.json`);
  - `provenance_rebuild_equal`;
  - `s10_anchor` = {`s10`, `s10_push_time` (epoch seconds), `push_record`, `earliest_container_time`, `session_stamp`, `fallback`};
  - `properties` = {`low_rate_clip`, `burst_peak`, `subsecond_share`, `tight_gpus`, `tierc_feasible`}.
- **The properties, stated before `dev10` and reported, never acted on.** These values are for the three fixed profiles and for `rerank-qwen3-deep`. For an embed X they are computed the same way:
  - **Low-rate clip.** The share of low-rate tops clipped up to `lo` is 0.48 for `rerank-std`, 0.43 for `rerank-deep`, 0.33 for `rerank-qwen3-std` and 0.50 for `rerank-qwen3-deep`.
  - **Burst peaks.** Peaks fall in [max(1, lo), min(9, hi)].
  - **Sub-second share.** On the steady high branch it is 0.67 for `rerank-std` and 0.34 for `rerank-qwen3-std`. It is never sub-second for `rerank-qwen3-deep`, and in practice never for `rerank-deep`.
  - **Feasible GPUs at the tightest menu value:**
    - `rerank-std` 200 ms: A100, L40S and A10;
    - `rerank-deep` 500 ms: A100, L40S and A10 (at batch 1);
    - `rerank-qwen3-std` 300 ms: L40S and A100;
    - `rerank-qwen3-deep` 850 ms: L40S and A100.
  - **Tier (c) GPUs.** For each menu value, which established GPUs (T4, L4 and A10) are feasible. Tasks at the tightest qwen3 targets cannot have an established oracle GPU, so the Addendum 6 secondary may fall below its floor of 24 of 48 cells. It is then reported as "not computed".

**Where the profiles live** (controller ruling, rev 4.1).
- **The file.** `data/v2/profiles_v2b.json` holds exactly P:
  - the three fixed rerankers, parsed-equal to `profiles_rebuilt.json`;
  - X, parsed-equal to its source (the spec 12 candidate, under its own name `embed-bge-m3-k<k>`, or `rerank-qwen3-deep` from `profiles_rebuilt.json`);
  - a `_meta` that names the sources and their sha256s.
- **Who reads it.** `generate_v2.V2B_PROFILES_PATH` and every `--profiles` point at it.
- **What stays untouched.** `profiles_rebuilt.json` stays byte-identical (`ff8806a4183d02bfe5d595181d98afe64d0c4002dab64e8ada19c18aed76feaf`). It is pinned by:
  - `specs.TIERC_PROFILES_SHA256`;
  - the R3 refusal in `v2_report` (`v2_report.py:2019-2022`);
  - `tierc.profile_inputs`, which reads only its `rerank-std` entry.

**Disclosures (prereg section 10 and thesis A9):**
- Only `rerank-std` has a gap model, B1.8a validation and tier (c) evidence. Tier (c) established T4, L4 and A10 on `rerank-std` only.
- The other profiles carry the sweep's folded, pooled overhead (blocking overhead per GPU, nonblocking 4.2 ms) and `rearm_ms` 61.3 (D7). None of them was validated end to end.
- T4 is off both qwen3 menus under N2/N5 (owner, 2026-12-31). Their tight targets depend on L40S and A100-40GB, which tier (c) did not validate.
- If embed is chosen, it comes from a separate, later sweep (spec 12, the same build path), and its GPU coverage is computed from its tables and stated.
- If the fallback was taken, its reason is stated (the tables, or the time anchor's reason). Under the fallback, the benchmark has no embedding profile.
- The constants, with their sources and timing, are as in the rule block.

## Sub-second traffic, realism labels and arrival arms

- **Realism labels.**
  - With sub-second on, every steady task at 10–100 req/s is sub-second. `realism.final_labels` applies every core statistic to those tasks (`realism.py:152-169`), and on `dev7` all of them were labelled stress.
  - These tasks are therefore expected to carry the realism label "stress". The labels are descriptive: the stratum is defined by namespace (`generate_v2.stratum`), so every `v2b-` task is confirmatory.
  - Section 10 says this before any result.
- **Arrival arms** (built in memory and re-graded):
  - **`off`:** the registered MMPP steady process (`dev7`'s "off"), with top rate equal to the task's `base_rps`. Its draws come from `np.random.default_rng(derive_seed(task_id, "stability", 0))`, through `MMPP_K`, `_mean_for_peak`, `MMPP_MAX_CONTRAST` and `_mmpp_windows`.
  - **`tick` and `gamma`:** `traffic.subsecond = generate_v2.subsecond_spec(base_rps, mode)`, with the band's fitted parameters. Gamma takes the poisson band's OU parameters and `gamma_shape` (B1.7).
  - Only sub-second tasks change.
- **B1.7's other arms** (gap sigma, straggler, handler, routing) are unchanged and apply to `rerank-std`.
- **Smoother than real (kept):** gaps under 1 ms make up 0.02–0.06 of the total, against 0.13–0.40 in real traffic.

## The draw as it falls, and R

- **`dev10`** is a reading only, at 4 replicates (192 slots). R comes from the replicate rule in the block.
  - The MDE at the realised design is reported but does not enter the rule. At R = 2 it is 0.167–0.179 for f̂ between 1.0 and 0.81.
  - At R = 3 the scored run is 1.5 times the registered 96 tasks. The scored-run spec states its budget.
- **With unequal cells:**
  - a cell with at least 1 task enters the analysis;
  - empty cells and substitutions are reported per profile and per tightness;
  - tightness 1.5 cannot loosen, so empty cells are expected to concentrate there.
- **Error attempts** (`step: "error"`) are not empty cells; they are hard-check failures. **Infrastructure aborts** (the process dies before writing its output) are neither. The remedies are in steps 3, 6 and 7.

## Registered passages that assume balanced cells

All of these are edited before the tag, under one Deviations row. That row states that the tier (c) results existed when it was written (Addendum 6 item 0).

| Passage (prereg line) | Now | Replacement |
| --- | --- | --- |
| 3, headline (39) | "all 96 tasks", "this 96-task block" | "all n scored tasks", "this n-task block" |
| 3, N2 (49) | Ĝ: "on balanced cells, exactly the registered mean difference" | Ĝ (task-weighted) comes with its linearised interval (`g_ratio` `lin_lo`/`lin_hi`). With unequal cells it can differ from the cell-mean V3/V4 estimate, even in sign. The verdict is V3/V4's. |
| 3.1, notation (85) | "i is a task (1–96); c(i) its cell (1–48, 2 tasks per cell)" | "i is a task (1–n); c(i) its cell (one of the G non-empty cells, 1 to R tasks each)" |
| 3.1, N1 (93) | "over all 96 tasks" | "over all n tasks" |
| 3.1, N2 and NW intervals (103, 117) | "(df 47) × 96/D", "(df 47)" | "(df G − 1) × n/D", "(df G − 1)" |
| 3.1, F2 (128) | Γ = max_f (1/96)·Σ_i | (1/n)·Σ_i: a task mean that weights cells by size, unlike the estimator |
| 3.1, F3 (133) | "resample the 48 cells" | "resample the G non-empty cells" |
| 3.2, Addendum 6 (612) | "the 96-task headline and the 91-task weak-oracle block" | "the n-task headline and the (n − w)-task weak-oracle block, where w is the number of weak oracles" |
| 3.2, Addendum 6 item 1 (617) | byte-identical to `v2_report.py` at 57742bb | byte-identical on any balanced 48 × 2 input (AC-20); a set with unequal cells, which 57742bb refuses, has no comparison |
| 6 (707) | "on all 96 tasks and on the 91-task subset" | "on all n tasks and on the (n − w)-task subset" |
| 6.1, V7 (720) | split-half of "the 24 clusters"; `ranking_stability` at k = 24 | split-half over the G non-empty cells (⌊G/2⌋ against ⌈G/2⌉); k = G |
| 6.2, variants (756) | "24 clusters of one task each" | "one cluster per selected non-empty cell (at most 24)" |
| 7, infrastructure cap (766) | "more than 5 of 288" | "more than 2% of its 3n samples" (`INFRA_ERROR_CAP` = 0.02) |
| 7, cluster design (768) | "exactly 96 tasks in 24 clusters of 4" (this also contradicted the code's 48 × 2) | every task is in `--slots`; cells 0..47; each non-empty cell holds 1 to R tasks; empty cells are allowed |
| 1, 2, 4, 9 | 96, 48 × 2, df 47 | n, G, df G − 1; the exact sign flip over 2^G (G ≤ 48 = `SIGN_FLIP_EXACT_MAX`) |

`analysis/v2_report.py` changes:
- `cluster_design_problems` accepts cells of size 1..R, with rows inside [400, 400 + 48R).
- `v2_cluster_map` drops "must cover all 48 cells" (`v2_report.py:1811-1813`).
- `subset_ids_v2` takes the lowest accepted replicate in each selected cell, so at most 24 tasks.
- V7 runs at k = G.

The new sha256 of `v2_report.py` and of its tests replace `ab59d519…` (Addendum 6 item 9) in a Deviations row.

## The scored seed

- **The chain.** drand mainnet default chain:
  - chain hash `8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce`;
  - genesis 1595431050, period 30 s, scheme `pedersen-bls-chained`, so randomness = sha256(signature).
  - The chain info was read from `https://api.drand.sh/info`. The same round was read from all three relays through the chain-pinned path `https://<host>/8990e7a9…b2ce/public/<round>`. A future round returns HTTP 425.
- **Choosing the round, before the freeze commit.**
  - N is the first round whose time, 1595431050 + 30·(N − 1), is at least 75 minutes after the moment the freeze commit is composed. The extra 15 minutes are margin, so that the check "at least 60 minutes after the committer time" holds.
  - The freeze commit's message names "drand round N" and the full chain hash. **It is the only commit, on any branch, whose message names a drand round** (AC-6).
  - The freeze commit is pushed as the branch head immediately, before anything is committed on top of it.
- **Checks** (AC-6):
  - round time ≥ committer time + 3600 s;
  - GitHub's push time for `$FRZ` < round time;
  - the randomness matches drand;
  - the audit of the activity log from S10's push to the draw push: no other commit names a drand round or starts `freeze(v2b)`, whether it was pushed or rewritten away by a force-push or branch deletion. Every such event is listed.
- **The seed** is `int(randomness[:16], 16)`.
- **`data/v2/scored_seed.json`** holds:
  - the chain hash, round, randomness, signature and seed;
  - the relay used;
  - the GitHub activity record of the freeze push.
- **`results/v2/seed_audit.json`** holds the audit's window, its events, the commits named and the verdict. It is committed after the draw push (step 8).
- **If drand is unreachable,** wait and retry `api.drand.sh`, `api2.drand.sh` and `drand.cloudflare.com` on the same chain hash. A round's value never changes. There is no fallback seed.
- **A second freeze commit** pushed anywhere, or any other commit naming a drand round, fails AC-6. Then there is no tag and the owner decides. A defect found after the freeze push is handled the same way. There is no amended freeze.
- **This replaces the redesign plan's `V2B_SEED = 2026122301`.** That seed has been public since 2026-12-23. The plan is updated in the same commit.

## Branches and gates

- **Merge order** (controller ruling, rev 6.1):
  1. **Spec 12's code.** Its code PR (#16, branch `task-12-bge-m3-sweep`, no data) is merged into `v2-integrate` as bb6a156. `build_embed_ext` is real there, drops aborted containers, and records `source_dir`, `source_sha256` and `dropped_aborted` in `_meta`.
  2. **The spec and the rule code (S10).** This spec (`docs/tasks/10-frozen-v2.md`, after its independent review), `analysis/profile_settings.py` and `tests/test_profile_settings.py` go on branch `task-10-spec`, from `v2-integrate`.
     - The PR gets a clean-context review and `/code-review`, and the full suite must be green.
     - It is merged into `v2-integrate` with a merge commit (`gh pr merge --merge`, or locally `git merge --no-ff`, then push). That merge commit is S10.
  3. **Spec 12's data.** The sweep runs after S10's push, on a new branch `task-12-data` from `v2-integrate`. Its data (`data/measured/bge_m3_ext/`, `data/v2/profiles_embed_ext.json`) lands in its own PR, merged with a merge commit.
- **Spec 12's gate.** This is spec 12's text, added by its controller at 8738ef3, line 38. Before the run command:
  - `git fetch origin && git merge-base --is-ancestor "$S10" origin/v2-integrate` must succeed;
  - the sweep's commit message names S10.

  Spec 10 does not rely on the gate alone. The time anchor in the block decides the outcome if the gate was skipped.
- **The session stamp.** Spec 12 defines it in its "Time stamps" section: `data/measured/bge_m3_ext/session.json`, a JSON list of `{"started_utc", "mode", "resume"}` objects, one per run. It is written before the first Modal command and removed if the run booked nothing. `profile_settings.session_stamps(ext_dir)` returns every element's `started_utc` as UTC epoch seconds.
- **The audit window**, from S10's push to the draw push.
  - Every force-push and branch deletion in it is listed in `seed_audit.json`.
  - Such an event fails AC-6 only if a commit it rewrote away (not on `v2-integrate`) names a drand round or starts `freeze(v2b)`, other than `$FRZ`, or if its commits cannot be retrieved.
  - Teammates' unrelated activity is therefore not a failure.
- **The build later.** `task-10-frozen-v2` is created from `v2-integrate` after these have merged:
  - spec 12's code PR (#16), and `task-12-data` with the sweep done and resumed at most once;
  - spec 08;
  - spec 09;
  - the spec 07 re-run on `devg3`, with its decision final;
  - any `analytic.py` follow-up it adopts.
- **Its PR** goes into `v2-integrate` with a merge commit, and the owner merges it. Nothing is rebased or squashed; later `v2-integrate` changes are merged in, not rebased onto.
- **These files do not change on the build branch:**
  - `capacitybench/{sim,oracle,grade,traffic,schema,search,analytic,prompts_v2,inspect_task_v2}.py`;
  - `data/v2/subsecond_fit.json`;
  - `data/v2/profiles_rebuilt.json`, which stays byte-identical (AC-2c);
  - `data/measured/bge_m3_ext/` (including the session stamp) and `data/v2/profiles_embed_ext.json`, as merged from `task-12-data`;
  - `models_v2.txt`, `modal_serving/`, `scripts/run_all.sh` and `pyproject.toml`;
  - the rule block of this spec, and `analysis/profile_settings.py`, from S10 on (except the disclosed defect fix in the block).

## What is generated

| Item | Value |
| --- | --- |
| Design | 48 cells × R, R ∈ {2, 3}; slots 400 + 48k + j, largest index 543 |
| Profiles | P, from `data/v2/profiles_v2b.json`, with `exclude_gpus` applied |
| Shapes and tightness | `steady`, `ramp` and `burst`; 0.6, 0.8, 1.0 and 1.5 |
| Grid | the v1 grid, with `max_containers` {4, 8, 16, 32} |
| Per task | `rearm_ms` 61.3; `nonblocking_overhead_ms` from the profile; on `rerank-std` only, the gap model and `gap_sha256`; the canary |
| Sampler | `tune_v2.sampler_for("default", data/v2/profiles_v2b.json)` |
| Namespace and seed | `v2b`, with the seed from `data/v2/scored_seed.json` |

**Namespaces already used, none of which may be reused:**
- `dev1`–`dev8` (seeds 1001–1008);
- `devx1` and `devx2` (901–902), `devr1` (903), `devr2` and `devs1`;
- `dev9` (1009);
- `devg1`–`devg3` (3001–3003);
- `q09dev`, `q09rev6`, `q09smoke` (3010) and `q09g` (3009);
- Amendment A and v1.

This spec uses `dev10` (seed 1010) and, only under the step 3 remedy, `dev10b` (seed 1011). `v2s` is reserved.

## Steps

0. **The spec-and-rule PR (S10)**, on `task-10-spec`, from `v2-integrate` after spec 12's code PR (#16, bb6a156).
   - **`analysis/profile_settings.py`** implements the rule block. No spec 12 input is needed. It contains:
     - the anchors, the settings, N1–N5 and the removal, on table keys;
     - N5's measured batch-1 point, through the builder's container filter (copied from `build_profile`) and `build_profiles.aggregate_curve`, reading `--measured-dir` or `--ext-source`;
     - the time anchor (a)–(d). t_S10 comes from the activity listing. The session stamp is read by `session_stamps(ext_dir)`, which returns every `started_utc` in `session.json` as UTC epoch seconds;
     - the rebuild check (entries equal, and `_meta.source_sha256` equal to the sweep file's sha256), through the real `modal_profiling.build_profiles.build_embed_ext`. It is on `v2-integrate` from spec 12's PR #16 (bb6a156). Its signature is `build_embed_ext(meas_dir, ext_path=EMBED_EXT_PATH, ks=(1, 2, 4, 8), fold_mode="auto")`. Only unit tests with synthetic data stub it;
     - the `s10_anchor` record;
     - the properties for X;
     - `choose_replicates(cell_fill)`.
   - **Its CLI** takes the inputs listed in the block, plus `--choice <out json> --profiles-out <out json>`. Its output is deterministic, apart from `s10_anchor.push_record` (a live API response).
   - **`tests/test_profile_settings.py`** uses no `conftest.py` fixture. It finds the repo as `Path(capacitybench.__file__).resolve().parents[1]`, so a copy of the file run from elsewhere still works (AC-24). It parses `RULE-CONSTANTS` and `RULE-EXPECT` from `docs/tasks/10-frozen-v2.md`. Its tests are:
     - `test_s10_rule_constants`: the code's constants equal `RULE-CONSTANTS`.
     - `test_s10_rule_expect[<profile>-<stage>]`, one case per `RULE-EXPECT` line: the code, run on `profiles_rebuilt.json` and `data/measured/`, reproduces every field of the line, including `need` and `minp`.
     - `test_s10_rule5_literals`: the same numbers held as Python literals, copied from `rule5.py --keys` output, equal both the parsed lines and the code's output. The scratch script is not imported.
     - `test_s10_rounding`: 874.999 → 850, 875 → 900, 2.25 → 2.3 and 2.35 → 2.4.
     - `test_s10_n5_builder_containers`: for every GPU of the five profiles in `profiles_rebuilt.json`, the `build_profile` filter's container count equals `provenance.n_containers`. On a synthetic candidate with an aborted container, the candidate filter drops it, and the count equals the candidate entry's `provenance.n_containers`.
     - `test_s10_missing_gpu`: a GPU missing from a candidate fails N5.
     - `test_s10_infeasible_n1`: an infeasible GPU is ignored by N1.
     - `test_s10_clamped_batch1`: a clamped batch-1 table fails N5.
     - `test_s10_fails_definition`: `fails=` after a successful removal, and with two GPUs to remove.
     - `test_s10_anchor_fallback`: on synthetic files in spec 12's formats and a stubbed listing, each of (a)–(d) forces the fallback, and a clean anchor does not. Its cases for (c): `session.json` missing, an empty list, an element without `started_utc`, and a resume element earlier than t_S10.
     - `test_s10_rebuild_check`: with `build_embed_ext` stubbed, an equal rebuild passes, a differing entry stops, and `_meta` is ignored.
     - `test_s10_choose_replicates`: the replicate rule, at the boundary 2.
   - **Commits:** `docs(v2b): spec 10 and its decision rule` and `feat(v2b): profile settings rule`.
   - **Review and merge.** Clean-context review and `/code-review`; full suite green; merged with a merge commit, then pushed. That merge is S10. Spec 12's sweep runs only after this.
1. **The build**, on `task-10-frozen-v2`, once the prerequisites have merged.
   - **1a. Check the prerequisites.** AC-0 passes, and the S10 subset of AC-1 passes at the branch head.
   - **1b. The choice.** Run `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY analysis/profile_settings.py --rebuilt data/v2/profiles_rebuilt.json --ext data/v2/profiles_embed_ext.json --ext-source data/measured/bge_m3_ext/bge-m3.json --measured-dir data/measured --s10 $S10 --choice results/v2/profile_choice.json --profiles-out data/v2/profiles_v2b.json`. Commit as `data(v2b): profile choice <X>`.
   - **1c. The generator and analysis code**, consuming 1b's output.
     - **`generate_v2.py`:**
       - `PROFILES_V2` = P, and the `PROFILE_SETTINGS` entries for `rerank-qwen3-std` and X, copied from `profile_choice.json` (AC-2 compares them);
       - `V2B_PROFILES_PATH = REPO / "data/v2/profiles_v2b.json"`;
       - `profile_gpus(profile, path)`, which applies `exclude_gpus` in `sample_task_v2`;
       - `REPLICATES`, read at import from `REPO / "data/v2/replicates.json"` if that file exists, else 2;
       - `append_canary`;
       - `main(argv)` with `--namespace --out --log [--workers]`, and either `--scored` or `--seed N --replicates R`.
         - **Both modes** use `tune_v2.sampler_for("default", V2B_PROFILES_PATH)`, `PROFILES_V2`, and the same `gen.generate(main_slots_v2b(namespace=…, profiles=PROFILES_V2, replicates=…), …)` call that `tune_v2.run_round` makes. So `--seed 1010 --replicates 4 --namespace dev10` reproduces `dev10`'s `tasks.jsonl` byte for byte (AC-5b).
         - **With `--scored`,** it reads the seed from `scored_seed.json`, uses `REPLICATES`, and refuses a non-empty output or a missing seed file.
     - **`tune_v2.py`:**
       - `--replicates N`, passed to `main_slots_v2b` and `load_slots`;
       - `replicates` recorded in the round's row;
       - the error-attempt count recorded in the round's row;
       - `--rerun`, allowed once, only for round 10, and only if `results/v2/tuning/dev10/generation_log.jsonl` has at least one `step == "error"` row. It gives namespace `dev10b` and seed 1011;
       - a refusal when the profile set is missing from the profiles file actually used, including the default path.
     - **`analysis/v2_report.py`**, as in the balanced-cells section.
     - **`analysis/robustness_arms.py`:**
       - the ±10% arms: the whole L40S and A100-40GB `latency_ms` tables, × 0.9 and × 1.1, in every profile, each GPU alone and both together, with targets unchanged.
         - For folded profiles this also scales the folded overhead. For `rerank-std` it scales h only and leaves the gap unchanged.
         - Tier (c)'s A100 point at load 0.8 (0.791) lies outside ±10%, which is disclosed.
       - the arrival arms;
       - per arm: re-solve the oracle and keep a task only if it passes ≥ 4 of 5 validation seeds; re-grade the answers and the baseline configs, held fixed; report V3–V5 with Holm and the primary's comparator, Kendall τ-a, the largest rank shift, and task and cell counts;
       - the arms are reported one by one, with no summary label, and they do not enter Addendum 6 item 6's claim label.
       - The latency arms are `analysis/sensitivity.py --deltas 0 45 90 --shift-target`.
     - **`analysis/scored_set_gate.py`:** F3, from `resolve_family` and `gate_report` (B = 2000, seed 0).
     - **Tests**, named `test_s10_<keyword>`, use fixtures and synthetic tables, with `REPLICATES` pinned by fixture:
       - `test_s10_batch32`: every GPU of every profile in a fixture P has `latency_ms[32]` after exclusion;
       - `test_s10_scored`: the `--scored` guards;
       - `test_s10_seed_mode`: the `--seed` mode equals a `tune_v2` round on a fixture;
       - `test_s10_canary`;
       - `test_s10_rerun`;
       - `test_s10_missing_profile`;
       - `test_s10_replicates`: the row field and the import-time read;
       - `test_s10_unequal`: unequal cells;
       - `test_s10_subset`: the subset rule;
       - `test_s10_byte_identical_57742bb`: a balanced fixture;
       - in `tests/test_robustness_arms.py` and `tests/test_scored_set_gate.py`: the arms' identity arm, and F3.
     - Commit: `feat(v2b): measured profile set, scored-draw CLI, robustness arms`.
2. **Register before `dev10`.** Append a Deviations row recording:
   - the owner rulings and the controller rulings;
   - the rule block, its code, and S10;
   - the choice, the fallback reason if any, and the sha256 of `profiles_v2b.json`;
   - the replicate rule;
   - the seed rule and the audit;
   - the `dev10b` remedy and the abort path.

   Commit it as `prereg(v2b): profile set and settings rule registered before dev10`.
3. **Development reading.** Run `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m capacitybench.tune_v2 --round 10 --replicates 4 --subsecond default --profiles data/v2/profiles_v2b.json --profile-set <P, comma-separated, from profile_choice.json> --note "final dev reading, frozen config" --workers 14`.
   - F2 and F4 read it. If Γ > 0.60, F4 applies: a Deviations row and an A8 entry, with no re-tune.
   - The arms and latency-arm rehearsal on oracle answers writes under `results/v2/tuning/dev10/rehearsal/`. The review estimates about 7 h for it.
   - **Infrastructure abort.** This means the process dies or is killed before `tune_v2` writes the round's row: for example OOM, `BrokenProcessPool`, or the host sleeping.
     - Remove the uncommitted partial `results/v2/tuning/dev10/` and re-run the same command once more, with the same namespace and seed.
     - It is disclosed in Deviations row (c) and is not a re-draw. The generator is deterministic given the seed, so the re-run yields the same set an uninterrupted run would have.
     - A second abort goes to the owner.
   - **If `dev10` has any error attempt:**
     - fix the defect only, with a test, and change no setting, rule or anything else;
     - re-run once with `tune_v2 --round 10 --rerun …` (`dev10b`, seed 1011);
     - disclose both readings and the fix's files in a Deviations row. R comes from `dev10b`.
   - Error attempts in `dev10b` stop the chain, and the owner decides.
   - Otherwise nothing in the code or settings changes after this step.
4. **Freeze.**
   - Compute R with `choose_replicates` from the last reading's log.
   - Write `data/v2/replicates.json` (`cell_fill`, the expected empties at R = 2 and 3, `R`, the MDE) and the "Frozen" section of `tuning_log.md`.
   - Choose the drand round N, as in the seed section.
   - Commit as `freeze(v2b): generator frozen at <fingerprint>; R=<R>; seed drand round <N>`, with the chain hash in the body. Push immediately.
5. **Seed.** After round N's time, fetch it from the chain-pinned endpoint (or a relay) and write `data/v2/scored_seed.json`. Commit as `seed(v2b): scored seed recorded`, a message that names no round.
6. **Draw once.**
   - `git mv` the Amendment A files into `superseded/`.
   - Run `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m capacitybench.generate_v2 --scored --namespace v2b --out data/v2/tasks.jsonl --log data/v2/generation_log.jsonl --workers 14`, then `append_canary`.
   - **Infrastructure abort,** before both output files are complete: remove the uncommitted partial outputs and re-run the same command once. It is disclosed and is not a re-draw, because the seed and code are fixed and the output is deterministic. A second abort goes to the owner.
   - Commit as `data(v2b): scored set drawn once`, before any diagnostic, and push immediately. This push ends the audit window.
7. **Hard checks.**
   - **Error attempts at the draw** (AC-8b): any error stops the chain and goes to the owner. There is no re-draw.
   - **The other checks:** `generate --check`, the cluster rule, and `verify_oracles` at n/n. The fixed remedy:
     - fix only a code defect, with a test;
     - re-run with the same namespace, seed, settings and R;
     - disclose the diff and both outcomes.

     A failure that is not a code defect means no tag.
   - These are the hard-check remedies that F4 preserves ("hard checks … keep their existing remedy", prereg line 137). A same-seed re-run is not a re-draw.
   - An empty cell is not a failure.
8. **Gates, reported.**
   - Run AC-6's audit with its output at `results/v2/seed_audit.json`, and commit it as `results(v2b): seed audit`.
   - `set_diagnostics --slots` gives R5 and Γ. `scored_set_gate.py` gives F3, and F4 applies if Γ > 0.60.
   - Also reported, all descriptive:
     - empty cells, fill and substitutions per profile and per tightness;
     - realism labels;
     - sub-second counts;
     - tasks of spec 08's F2 shape (burst kind, base ≥ 10 req/s);
     - the predicted coverage of the tier (c) secondary.
   - Held-out passes are never used to reject a task (rule 14).
9. **Baselines, before any model run.**
   - Run `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m capacitybench.search --tasks data/v2/tasks.jsonl --reps 10 --slots data/v2/generation_log.jsonl --workers 14 --out results/v2/search_baselines.csv`.
   - Same budget as `loadtest`: `random`, `tpe`, `tpe_warm` (optuna 5.1.0, pinned), `gpbo`, `local`, `local_rs`, `plan_probe`, `template_probe` and `template_probe_long`. No new code.
   - Run `oracle_structure.py`, report-only.
   - The V3 comparator goes into the prereg.
10. **Docs, review, PR, tag.**
    - Edit the docs, run `/code-review`, and open the PR.
    - After the merge, the controller runs `git tag -a frozen-v2 <merge-sha> -m "CapacityBench v2 frozen: tasks sha256 <sha>"` and `git push origin frozen-v2`.

## What may change

- **From S10:**
  - The rule block never changes.
  - `analysis/profile_settings.py` changes only by the disclosed defect fix (AC-24).
  - `tests/test_profile_settings.py` may gain tests, but S10's version must still pass.
  - The rest of this spec may be corrected on the build branch, and each correction is a Deviations row.
- **Steps 1b–1c, before REG:**
  - `capacitybench/{generate_v2,tune_v2}.py`;
  - `analysis/{v2_report,variant_compare,robustness_arms,scored_set_gate}.py`;
  - their tests, and tests that assumed the synthetic profiles or exactly 96 tasks;
  - `results/v2/profile_choice.json` and `data/v2/profiles_v2b.json`;
  - the prereg row for step 2.
- **REG to the freeze:** only these, plus a step 3 defect fix that is disclosed:
  - `results/v2/tuning/` (`dev10/`, `dev10b/`, `rehearsal/`, `rounds.jsonl`, `tuning_log.md`);
  - `data/v2/replicates.json`;
  - the prereg row (c).
- **After the freeze:** data and results only, plus a step 7 defect fix that is disclosed:
  - `data/v2/{scored_seed.json,tasks.jsonl,generation_log.jsonl}`;
  - `superseded/`;
  - `results/v2/{seed_audit.json,search_baselines.csv,scored_set_diagnostics.json,scored_set_gate.json,oracle_verification.csv,oracle_structure/,robustness/}`;
  - `tests/test_search.py` (the tasks sha256 and the baseline names).
- **Docs before the tag** (the prereg is edited surgically and re-read before each edit):
  - the balanced-cells table;
  - section 1;
  - section 4;
  - section 6.2 (the arms);
  - section 8 (the commands);
  - section 9 (`dev10`/`dev10b`, `replicates.json`, the seed and its audit, R5 and Γ, baselines, oracle verification, held-out passes);
  - section 10 (the disclosures);
  - thesis A8 and A9;
  - the redesign plan's seed text.
- **AGENTS.md rule 10, the v2 list.** Add:
  - `capacitybench/{generate_v2,set_diagnostics,shortcut_gate,tune_v2,realism}.py`;
  - `analysis/{profile_settings,robustness_arms,scored_set_gate}.py`;
  - `data/v2/{profiles_rebuilt,profiles_v2b,profiles_embed_ext,subsecond_fit,realism_reference,tierc_results,replicates,scored_seed}.json`;
  - `data/measured/bge_m3_ext/` (the sweep file and `session.json`);
  - `results/v2/profile_choice.json`;
  - `results/v2/{scored_set_diagnostics,scored_set_gate,seed_audit}.json`;
  - `results/v2/tuning/`;
  - `docs/tasks/{02-tierc-reporting,10-frozen-v2}.md`;
  - `requirements-lock.txt`.
- **Deviations rows, appended only:**
  - (a) the step 2 registration;
  - (b) the code, with `v2_report`'s new sha256 and the text changes;
  - (c) `dev10` (and `dev10b`, if run), any infrastructure abort, R and the freeze;
  - (d) the seed and its audit;
  - (e) the draw, any infrastructure abort, its checks and its gates;
  - (f) the baselines and the V3 comparator;
  - (g) **the spec 09 correction:**
    - "windowed with no positive-rate segment (27 configs) median inf vs 0.051" becomes "unstable at `max_containers` (serving count none) (27 configs)";
    - the "(44 configs)" phrase gets the same correction;
    - PR #14 was merged before the fix.
  - (h) **spec 11 dropped:**
    - its review found that the waiver reintroduces false passes on on/off bursts;
    - spec 08's F2 cold-start error stays (13 configs on 8 MMPP tasks; conservative direction);
    - the scored set has no MMPP steady tasks, but the `off` arm does, and step 8 counts any task of that shape.
  - (i) the text and the frozen list;
  - (j) if used, the `profile_settings.py` defect fix, naming its commit.

## Acceptance criteria

Run them from the worktree root, in bash. Each AC is one subshell `( … )`, so `exit 1` ends only that AC. Each AC that writes into `$T` removes its outputs first.

Variables:
- `PY`: the project venv's Python.
- `E='env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='$PWD`.
- `PT="$E $PY -m pytest -q -o addopts= -p no:cacheprovider"`.
- `OWN=origin/v2-integrate...HEAD`.
- `T`: a scratch directory outside the repo.
- `CH=8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce`.
- `S10=$(git log --merges --first-parent --format=%H --grep 'task-10-spec' origin/v2-integrate | tail -1)`.
- `M10=$(git log --merges --first-parent --format=%H --grep 'task-10-frozen-v2' origin/v2-integrate | head -1)`.
- `S12=$(git log --merges --first-parent --format=%H --grep 'task-12-bge-m3-sweep' origin/v2-integrate | tail -1)` (spec 12's code PR #16).
- `M12D=$(git log --merges --first-parent --format=%H --grep 'task-12-data' origin/v2-integrate | tail -1)` (spec 12's data PR).
- `CHC=$(git log --diff-filter=A --format=%H -- results/v2/profile_choice.json | tail -1)`.
- `REG=$(git log -1 --format=%H --grep '^prereg(v2b): profile set')`.
- `FRZ=$(git log --reverse --format=%H --grep '^freeze(v2b)' | head -1)`.
- `SD=$(git log -1 --format=%H --grep '^seed(v2b): scored seed recorded')`.
- `DRW=$(git log -1 --format=%H --grep '^data(v2b): scored set drawn once')`.
- `D10=$($E $PY -c "import json;print([json.loads(l) for l in open('results/v2/tuning/rounds.jsonl')][-1]['git_head'])")`.
- `DN=$($E $PY -c "import json;print([json.loads(l) for l in open('results/v2/tuning/rounds.jsonl')][-1]['namespace'])")`.

Every AC that uses a commit variable starts with `test -n` on it, so an empty variable fails instead of passing vacuously.

**AC-0. Prerequisites merged; spec 07 re-run final.**
```
( git merge-base --is-ancestor origin/task-08-planner-fixes HEAD && git merge-base --is-ancestor origin/task-09-planner-queue-model HEAD && git merge-base --is-ancestor origin/task-12-bge-m3-sweep HEAD && echo merged
test -n "$S12" -a -n "$S10" && git merge-base --is-ancestor $S12 $S10 && echo code-before-s10
$E $PY -c "import json;d=json.load(open('results/v2/planner_gap_check_devg3/summary.json'));print(d['namespace'],d['seed'],d['decision'])" )
```
Expected: `merged`; `code-before-s10`; `devg3 3003 V0`. Run on e559f67 this session: the file gives `devg3 3003 V0`.

**AC-0b. Spec 12's data came from `task-12-data`'s merge after S10, and the choice records its sha256s; or the recorded missing-data fallback.**
```
( test -n "$S10" || exit 1
A=$(git log --diff-filter=A --format=%H -- data/measured/bge_m3_ext/bge-m3.json data/v2/profiles_embed_ext.json | tail -1)
if [ -n "$A" ]; then test -n "$M12D" && git merge-base --is-ancestor $S10 $M12D && git merge-base --is-ancestor $A $M12D && ! git merge-base --is-ancestor $A $S10 && git diff --quiet $M12D HEAD -- data/measured/bge_m3_ext data/v2/profiles_embed_ext.json && echo from-task-12-data; else echo no-data-commit; fi
$E $PY -c "
import json,hashlib,os
h=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest()
c=json.load(open('results/v2/profile_choice.json'))
S,X='data/measured/bge_m3_ext/bge-m3.json','data/v2/profiles_embed_ext.json'
if os.path.exists(S) and os.path.exists(X):
    print('data',c['ext_source_sha256']==h(S),c['ext_sha256']==h(X),json.load(open(X))['_meta']['source_sha256']==h(S),c['measured_sha256']=={f:h('data/measured/'+f) for f in ('bge-m3.json','bge-reranker-v2-m3.json')},c['provenance_rebuild_equal'] is True or c['s10_anchor']['fallback'] is not None,sorted(k for k in json.load(open(X)) if k!='_meta'))
else:
    print('no-data',c['chosen']=='rerank-qwen3-deep',c['s10_anchor']['fallback']=='sweep data missing')
" )
```
Expected: either `from-task-12-data` then `data True True True True True [<candidates present>]`, or `no-data-commit` then `no-data True True`. The first line means: the oldest commit adding either file is in `task-12-data`'s merge and not before S10; that merge follows S10; and the files at HEAD equal those at the merge. A missing `profile_choice.json` raises, which fails.

**AC-1. The rule code and the generator and report tests: every named test exists and passes.**
```
( for k in rule_constants rule_expect rule5_literals rounding n5_builder_containers missing_gpu infeasible_n1 clamped_batch1 fails_definition anchor_fallback rebuild_check choose_replicates; do $PT tests/test_profile_settings.py -k s10_$k >/dev/null || echo FAIL:$k; done
n=$($PT tests/test_profile_settings.py --collect-only -k s10_rule_expect | grep -c '::test_s10_rule_expect\['); m=$(sed -n '/^<!-- RULE-BEGIN -->$/,/^<!-- RULE-END -->$/p' docs/tasks/10-frozen-v2.md | grep -c '^RULE-EXPECT '); test $m -gt 0 -a $n -eq $m && echo expect-all-$m
for k in batch32 scored seed_mode canary rerun missing_profile replicates unequal subset byte_identical_57742bb; do $PT tests/test_generate_v2.py tests/test_v2_report.py tests/test_tune_v2.py -k s10_$k >/dev/null || echo FAIL:$k; done; echo done )
```
Expected: `expect-all-12`; `done`; no `FAIL:` line. pytest exits 5 when a `-k` selects nothing, so a missing test prints `FAIL:`. No test named `test_s10_*` exists today (checked: `grep -n "def test_s10" tests/*.py` is empty). In step 1a, only the first two lines are run.

**AC-2. The generator's profile set and settings equal the choice.**
```
( $E $PY -c "import json;from capacitybench import generate_v2 as g;c=json.load(open('results/v2/profile_choice.json'));print(len(c['P'])==4 and list(g.PROFILES_V2)==c['P'] and all([list(g.PROFILE_SETTINGS[p]['p95_targets_ms']),list(g.PROFILE_SETTINGS[p]['rate_rps']),list(g.PROFILE_SETTINGS[p].get('exclude_gpus',()))]==[c['settings'][p]['menu'],c['settings'][p]['rate'],c['settings'][p]['exclude']] for p in c['P']))" )
```
Expected: `True`.

**AC-2b. The choice reproduces from the tables.**
```
( test -n "$S10" || exit 1; rm -f $T/c.json $T/p.json
$E $PY analysis/profile_settings.py --rebuilt data/v2/profiles_rebuilt.json --ext data/v2/profiles_embed_ext.json --ext-source data/measured/bge_m3_ext/bge-m3.json --measured-dir data/measured --s10 $S10 --choice $T/c.json --profiles-out $T/p.json && cmp $T/p.json data/v2/profiles_v2b.json && $E $PY -c "import json;a=json.load(open('$T/c.json'));b=json.load(open('results/v2/profile_choice.json'));[d['s10_anchor'].pop('push_record') for d in (a,b)];print(a==b)" )
```
Expected: no `cmp` output; `True`. Only the raw API response is excluded. The decoded push time and the fallback reason are compared.

**AC-2c. `profiles_rebuilt.json` is untouched, and the generator reads `profiles_v2b.json`.**
```
( shasum -a 256 data/v2/profiles_rebuilt.json | cut -d' ' -f1
$E $PY -c "from capacitybench import generate_v2 as g;print(str(g.V2B_PROFILES_PATH).endswith('data/v2/profiles_v2b.json'))" )
```
Expected: `ff8806a4183d02bfe5d595181d98afe64d0c4002dab64e8ada19c18aed76feaf`; `True`.

**AC-3. The choice and registration come before the reading; nothing changed between them; the reading is at the frozen configuration.**
```
( test -n "$CHC" -a -n "$REG" -a -n "$D10" || exit 1
git merge-base --is-ancestor $CHC $REG && git merge-base --is-ancestor $REG $D10 && echo ordered
git diff --name-only $REG $D10 -- capacitybench analysis tests data/v2/profiles_v2b.json data/v2/subsecond_fit.json; echo diff-rc=$?
$E $PY -c "import json;r=[json.loads(l) for l in open('results/v2/tuning/rounds.jsonl')][-1];c=json.load(open('results/v2/profile_choice.json'));print(r['namespace'] in ('dev10','dev10b'),r['seed']=={'dev10':1010,'dev10b':1011}.get(r['namespace']),r['subsecond']=='default',r['profile_set']==c['P'],r['replicates']==4,all(k in c.get('properties',{}) for k in ('low_rate_clip','burst_peak','subsecond_share','tight_gpus','tierc_feasible')))" )
```
Expected: `ordered`; no file listed (only for `dev10b`, exactly the defect-fix files named in the Deviations row), then `diff-rc=0`; `True True True True True True`. A bad ref gives `diff-rc=128`.

**AC-4. The freeze equals the reading's code; nothing changes after the freeze.**
```
( test -n "$FRZ" -a -n "$D10" || exit 1
git diff --name-only $D10 $FRZ -- capacitybench analysis tests scripts modal_serving pyproject.toml data/v2/profiles_rebuilt.json data/v2/profiles_v2b.json data/v2/subsecond_fit.json && echo diff-done
git worktree remove --force $T/frz 2>/dev/null; git worktree prune; rm -rf $T/frz
git worktree add --detach $T/frz $FRZ >/dev/null && $E $PY -c "import json;from pathlib import Path;from capacitybench import tune_v2 as t;r=[json.loads(l) for l in open('results/v2/tuning/rounds.jsonl')][-1];print(t.fingerprint(Path('$T/frz'),'default','data/v2/profiles_v2b.json',tuple(r['profile_set']))==r['fingerprint'])"
git worktree remove --force $T/frz
git diff --name-only $FRZ HEAD -- capacitybench analysis tests scripts modal_serving pyproject.toml data/v2/profiles_v2b.json data/v2/subsecond_fit.json; echo diff-rc=$? )
```
Expected: `diff-done` with no file listed; `True`; no file listed except `tests/test_search.py`, or a step 7 defect fix named in a Deviations row; `diff-rc=0`.

**AC-5. R follows the rule, from the last reading's log, and the generator reads it.**
```
( test "$DN" = dev10 -o "$DN" = dev10b || exit 1
$E $PY -c "import json,sys;sys.path.insert(0,'analysis');import profile_settings as P;from collections import Counter;from capacitybench import generate as G,slots as S,generate_v2 as g;m=S.load_slots('results/v2/tuning/$DN/generation_log.jsonl',base=400,n_slots=48,replicates=4);c=Counter(m[t.task_id] for t in G.read_jsonl('results/v2/tuning/$DN/tasks.jsonl'));fc=[c[j]/4 for j in range(48)];d=json.load(open('data/v2/replicates.json'));e2=sum((1-max(x,1/8))**2 for x in fc);print(sum(c.values())>0 and fc==d['cell_fill'],d['R']==(2 if e2<=2 else 3)==P.choose_replicates(fc)==g.REPLICATES)" )
```
Expected: `True True`.

**AC-5b. The non-scored CLI reproduces the reading.**
```
( test "$DN" = dev10 -o "$DN" = dev10b || exit 1; rm -f $T/r.jsonl $T/r.log
$E $PY -m capacitybench.generate_v2 --namespace $DN --seed $([ "$DN" = dev10b ] && echo 1011 || echo 1010) --replicates 4 --out $T/r.jsonl --log $T/r.log --workers 14 && test -s $T/r.jsonl && cmp $T/r.jsonl results/v2/tuning/$DN/tasks.jsonl && echo same )
```
Expected: `same`.

**AC-6. The seed comes from a future round, named and pushed in advance, with no other round named and no history rewritten.**
```
( test -n "$S10" -a -n "$FRZ" -a -n "$SD" -a -n "$DRW" || exit 1
N=$(git log -1 --format=%B $FRZ | grep -oE 'drand round [0-9]+' | head -1 | grep -oE '[0-9]+'); test -n "$N" || exit 1
git log -1 --format=%B $FRZ | grep -q "$CH" && echo named
CT=$(git log -1 --format=%ct $FRZ); RT=$((1595431050 + 30*(N-1))); test $RT -ge $((CT+3600)) && echo hour-ahead
rm -f $T/act.jsonl $T/b.json $T/audit.json
gh api --paginate "repos/{owner}/{repo}/activity?per_page=100" --jq '.[] | tojson' > $T/act.jsonl && test -s $T/act.jsonl || exit 1
for h in api.drand.sh api2.drand.sh drand.cloudflare.com; do curl -sf https://$h/$CH/public/$N > $T/b.json && break; done
$E $PY -c "import json,hashlib;b=json.load(open('$T/b.json'));d=json.load(open('data/v2/scored_seed.json'));print(d['chain_hash']=='$CH',d['round']==$N==b['round'],d['randomness']==b['randomness']==hashlib.sha256(bytes.fromhex(b['signature'])).hexdigest(),d['seed']==int(b['randomness'][:16],16))"
git merge-base --is-ancestor $FRZ $SD && git merge-base --is-ancestor $SD $DRW && echo ordered
$E S10=$S10 FRZ=$FRZ DRW=$DRW RT=$RT $PY - $T/act.jsonl $T/audit.json <<'EOF'
import json, os, re, sys, subprocess as sp, datetime as dt
E = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
S10, FRZ, DRW, RT = os.environ['S10'], os.environ['FRZ'], os.environ['DRW'], int(os.environ['RT'])
ts = lambda e: dt.datetime.fromisoformat(e['timestamp'].replace('Z', '+00:00')).timestamp()
have = lambda c: sp.run(['git', 'cat-file', '-e', c + '^{commit}'], capture_output=True).returncode == 0
anc = lambda a, b: sp.run(['git', 'merge-base', '--is-ancestor', a, b], capture_output=True).returncode == 0
t0 = min(ts(e) for e in E if e['ref'] == 'refs/heads/v2-integrate' and e['after'] == S10)
tf = min(ts(e) for e in E if e['ref'] == 'refs/heads/task-10-frozen-v2' and e['after'] == FRZ)
t1 = min(ts(e) for e in E if e['ref'] == 'refs/heads/task-10-frozen-v2' and have(e['after']) and anc(DRW, e['after']))
W = [e for e in E if t0 < ts(e) <= t1]
Z = '0' * 40
def msgs(e):
    base = S10 if e['before'] == Z else e['before']
    out = sp.run(['gh', 'api', '--paginate', f"repos/{{owner}}/{{repo}}/compare/{base}...{e['after']}", '--jq',
                  '.commits[] | [.sha, .commit.message] | tojson'], capture_output=True, text=True, check=True).stdout
    return [json.loads(l) for l in out.splitlines() if l]
pat = re.compile(r'(?i)drand[^\n]*\d{6,}')
hit = lambda m: bool(pat.search(m)) or m.startswith('freeze(v2b)')
named = sorted({s for e in W if e['after'] != Z for s, m in msgs(e) if hit(m)})
def gone(e):  # commits of the event's `before` not on v2-integrate: a superset of those it made unreachable
    r = sp.run(['gh', 'api', '--paginate', f"repos/{{owner}}/{{repo}}/compare/v2-integrate...{e['before']}", '--jq',
                '.commits[] | [.sha, .commit.message] | tojson'], capture_output=True, text=True)
    return None if r.returncode else [json.loads(l) for l in r.stdout.splitlines() if l]
rw = [{'id': e['id'], 'type': e['activity_type'], 'ref': e['ref'], 'before': e['before'], 'commits': gone(e)}
      for e in W if e['activity_type'] in ('force_push', 'branch_deletion')]
lost = [r['id'] for r in rw if r['commits'] is None]
rnamed = sorted({s for r in rw for s, m in (r['commits'] or []) if hit(m) and s != FRZ})
v = [tf < RT, len(W) > 0 and lost == [] and rnamed == [], named == [FRZ]]
json.dump({'t_s10_push': t0, 't_frz_push': tf, 't_draw_push': t1, 'events': W, 'named': named, 'rewrites': rw,
           'unretrievable': lost, 'rewritten_named': rnamed, 'verdict': v}, open(sys.argv[2], 'w'), indent=1)
print(*v)
EOF
$E $PY -c "import json;a=json.load(open('$T/audit.json'));s=json.load(open('results/v2/seed_audit.json'));print(s['verdict']==[True,True,True],{e['id'] for e in s['events']}=={e['id'] for e in a['events']})" )
```
Expected:
- `named`; `hour-ahead`;
- `True True True True` (drand);
- `ordered`;
- `True True True`:
  - the freeze was pushed before the round time;
  - the window has events, and every force-push or branch deletion in it is listed under `rewrites`, with its commits retrieved and none of them, other than `$FRZ`, naming a drand round or starting `freeze(v2b)`;
  - the only pushed commit naming a drand round or starting `freeze(v2b)` is `$FRZ`;
- `True True`: the stored audit passed, and it lists the same events.

Notes:
- A missing S10, freeze or draw push event makes `min()` raise, which fails.
- If all relays fail, `$T/b.json` is absent or empty, and the drand line raises.
- If the API's retention has dropped the window, the stored `seed_audit.json` is the evidence, and a Deviations row says so.
- Tested this session on the live log: the listing parses (120 events: 87 push, 23 branch creation, 9 PR merge, 1 force push, all before any S10), and `compare` returns commit messages for push events.

**AC-7. The draw: `v2b-` IDs, P, cells 0..47, sizes ≤ R, empty cells listed.**
```
( $E $PY -c "import json;from collections import Counter;from capacitybench import generate as G,generate_v2 as g,slots as S;t=G.read_jsonl('data/v2/tasks.jsonl');m=S.load_slots('data/v2/generation_log.jsonl',base=400,n_slots=48,replicates=g.REPLICATES);c=Counter(m[x.task_id] for x in t);print(len(t)>0,all(x.task_id.startswith('v2b-') for x in t),sorted({x.profile for x in t})==sorted(json.load(open('results/v2/profile_choice.json'))['P']),max(c.values())<=g.REPLICATES,sorted(set(range(48))-set(c)))" )
```
Expected: `True True True True [<empty cells>]`, as stated in section 9.

**AC-8. Hard checks.**
```
( $E $PY -m capacitybench.generate --check data/v2/tasks.jsonl )
```
Expected: exit 0; `trace-hash check: <15n> traces match; 0 missing or mismatched`; 0 gap mismatches; `problems: 0`.

**AC-8b. No error attempts, at the last reading or at the draw.**
```
( test "$DN" = dev10 -o "$DN" = dev10b || exit 1
L=results/v2/tuning/$DN/generation_log.jsonl; test -s $L -a -s data/v2/generation_log.jsonl || exit 1
$E $PY -c "import json;r=lambda p:[json.loads(l) for l in open(p) if l.strip()];a,b=r('$L'),r('data/v2/generation_log.jsonl');acc=[x for x in b if x.get('accepted')];print(sum(x.get('step')=='error' for x in a),sum(x.get('step')=='error' for x in b),all(x['task_id'].startswith('$DN-') for x in a),len(acc)>0 and all(x['task_id'].startswith('v2b-') for x in acc))" )
```
Expected: `0 0 True True`. Today this AC exits 1, because no `dev10` row exists.

**AC-9. The canary is on every line, and every steady task at 10–100 req/s carries the default sub-second spec.**
```
( test -s data/v2/tasks.jsonl || exit 1
test $(grep -c '"canary":"BENCHMARK DATA SHOULD NEVER APPEAR' data/v2/tasks.jsonl) -eq $(wc -l < data/v2/tasks.jsonl) && echo all
$E $PY -c "from capacitybench import generate as G,generate_v2 as g;t=[x for x in G.read_jsonl('data/v2/tasks.jsonl') if x.traffic.kind=='steady' and 10<=x.traffic.base_rps<=100];print(len(t)>0,all(x.traffic.subsecond==g.subsecond_spec(x.traffic.base_rps) for x in t))" )
```
Expected: `all`; `True True`.

**AC-10. Fresh seeds: no seed of the scored set appears in any committed `*.jsonl` before the draw.**
```
( test -n "$DRW" -a -s data/v2/tasks.jsonl || exit 1; rm -f $T/seeds.txt
$E $PY -c "from capacitybench import generate as G;print('\n'.join(sorted({str(s) for t in G.read_jsonl('data/v2/tasks.jsonl') for s in [t.dev_seed,*t.oracle_seeds,*t.heldout_seeds,*t.validation_seeds]})))" > $T/seeds.txt
test -s $T/seeds.txt || exit 1
git grep -c -w -F -f $T/seeds.txt $DRW^ -- '*.jsonl'; echo rc=$? )
```
Expected: no file listed, then `rc=1` (git grep found nothing). `rc=0` lists stale files, and `rc=128` is an error. Both fail. Robustness-arm files written after the draw are outside `$DRW^`.

**AC-11. Each task carries its profile's tables, overhead and gap model; T4 is off both qwen3 profiles.**
```
( $E $PY -c "from capacitybench import generate as G,generate_v2 as g;P=g.V2B_PROFILES_PATH;t=G.read_jsonl('data/v2/tasks.jsonl');gm=g.profile_models('rerank-std',P)['gap_model'];print(len(t)>0,all(x.gpus==g.profile_gpus(x.profile,P) for x in t),all(x.nonblocking_overhead_ms==g.nonblocking_overhead_ms(x.profile,P) for x in t),all((x.gap_model==gm and x.rearm_ms==g.V2_REARM_MS) if x.profile=='rerank-std' else x.gap_model is None for x in t),all('T4' not in x.gpus for x in t if x.profile.startswith('rerank-qwen3')))" )
```
Expected: `True True True True True`.

**AC-12. The gates are deterministic.**
```
( rm -f $T/d.json; $E $PY -m capacitybench.set_diagnostics --tasks data/v2/tasks.jsonl --slots data/v2/generation_log.jsonl --workers 14 --json $T/d.json; $E $PY -c "import json;print(json.load(open('$T/d.json'))['metrics']==json.load(open('results/v2/scored_set_diagnostics.json'))['metrics'])" )
```
Expected: `True`. Exit 1 from the diagnostics is allowed, because R5 is reported. A missing `$T/d.json` raises, which fails.

**AC-13. F3 and the arms.**
```
( $PT tests/test_scored_set_gate.py tests/test_robustness_arms.py )
```
Expected: at least 6 passed, 0 failed. Both files are new.

**AC-14. The baselines reproduce, with the same-budget searches.**
```
( rm -f $T/sb.csv; $E $PY -m capacitybench.search --tasks data/v2/tasks.jsonl --reps 10 --slots data/v2/generation_log.jsonl --workers 14 --out $T/sb.csv && cmp $T/sb.csv results/v2/search_baselines.csv && cut -d, -f2 results/v2/search_baselines.csv | sort -u | tr '\n' ' ' )
```
Expected: no `cmp` output, and the list includes `gpbo local local_rs plan_probe random template_probe template_probe_long tpe tpe_warm`.

**AC-15. No v2b content exists before the draw commit, and no v2b model run exists.**
```
( test -n "$DRW" || exit 1; git log --format=%h -S 'v2b-' $DRW^ -- data results | wc -l
git ls-files | grep -c '^logs-v2/' )
```
Expected: `0`; `0`. Today the first command returns 0 commits at HEAD, which the review checked. The AC can still fail: a `v2b-` task committed early shows up.

**AC-16. The oracles are verified (a hard check).**
```
( $E $PY analysis/verify_oracles.py --tasks data/v2/tasks.jsonl --workers 14 --out results/v2/oracle_verification.csv )
```
Expected: `verified n/n`, with n equal to the number of tasks.

**AC-17. The harness works without a model.**
```
( rm -f $T/oa.jsonl $T/r.jsonl
$E $PY -c "from capacitybench import generate as G,prompts_v2 as p;ts=G.read_jsonl('data/v2/tasks.jsonl');print(len(ts)>0,sum(any(str(s) in p.render(t,m,8,v) for s in [t.dev_seed,*t.oracle_seeds,*t.heldout_seeds,*t.validation_seeds]) for t in ts for m in ('oneshot','loadtest') for v in (0,1,2)))"
$E $PY -m capacitybench.generate --check data/v2/tasks.jsonl --oracle-answers $T/oa.jsonl && $E $PY -m capacitybench.grade --tasks data/v2/tasks.jsonl --answers $T/oa.jsonl --out $T/r.jsonl && $E $PY -c "import json;from capacitybench import generate as G;h={t.task_id:t.oracle.heldout_passes for t in G.read_jsonl('data/v2/tasks.jsonl')};r=[json.loads(l) for l in open('$T/r.jsonl')];print(len(r)==len(h)>0,all((x['score']==1.0)==(h[x['task_id']]>=4) for x in r))" )
```
Expected: `True 0`; `True True`.

**AC-18. The prereg pins the file and the comparator that the code picks.**
```
( test -s data/v2/tasks.jsonl || exit 1; grep -c "$(shasum -a 256 data/v2/tasks.jsonl | cut -d' ' -f1)" docs/v2/preregistration.md
$E $PY -c "import csv,sys;sys.path.insert(0,'analysis');import v2_report as V;from capacitybench import search;r=V.filter_baseline_delta(list(csv.DictReader(open('results/v2/search_baselines.csv'))),search.DELTA_STAR);print(f'V3 comparator: \`{V.v3_comparator(V.baseline_records(r))}\`' in open('docs/v2/preregistration.md').read())" )
```
Expected: ≥ 1; `True`.

**AC-19. Deviations rows are appended, none edited.**
```
( rm -f $T/dev0 $T/dev1
git show origin/v2-integrate:docs/v2/preregistration.md | awk '/^## Deviations/,0' > $T/dev0; awk '/^## Deviations/,0' docs/v2/preregistration.md > $T/dev1
test -s $T/dev0 -a -s $T/dev1 || exit 1
head -c "$(wc -c < $T/dev0)" $T/dev1 | cmp -s - $T/dev0 && echo prefix )
```
Expected: `prefix`. This works with macOS `cmp`, and an edited row breaks the prefix.

**AC-20. `v2_report`'s new sha256 is recorded; balanced input is byte-identical.**
```
( grep -c "$(shasum -a 256 analysis/v2_report.py | cut -d' ' -f1)" docs/v2/preregistration.md; $PT tests/test_v2_report.py -k s10_byte_identical_57742bb )
```
Expected: ≥ 1; at least 1 passed. A `-k` that selects nothing exits 5.

**AC-21. Every path added to the rule-10 v2 list is in that list; `models_v2.txt` is unchanged.**
```
( test -n "$OWN" && git rev-parse -q --verify origin/v2-integrate >/dev/null || exit 1; rm -f $T/v2list
awk '/\*\*v2:\*\*/,/^11\./' AGENTS.md > $T/v2list; test -s $T/v2list || exit 1
$E $PY -c "s=open('$T/v2list').read();need=['generate_v2,set_diagnostics,shortcut_gate,tune_v2,realism','profile_settings,robustness_arms,scored_set_gate','profiles_rebuilt,profiles_v2b,profiles_embed_ext,subsecond_fit,realism_reference,tierc_results,replicates,scored_seed','data/measured/bge_m3_ext/','results/v2/profile_choice.json','scored_set_diagnostics,scored_set_gate,seed_audit','results/v2/tuning/','02-tierc-reporting,10-frozen-v2','requirements-lock.txt'];print([n for n in need if n not in s])"
git diff --quiet $OWN -- models_v2.txt && echo unchanged )
```
Expected: `[]`; `unchanged`. Run on e559f67 this session: the awk range holds the v2 block (9 lines, through the `11.` line), which does not yet contain `requirements-lock.txt`. So that element can now fail.

**AC-22. The full suite passes, at R = 2 and at R = 3.**
```
( $PT >/dev/null && echo suite-ok
git worktree remove --force $T/r 2>/dev/null; git worktree prune; rm -rf $T/r
git worktree add --detach $T/r HEAD >/dev/null || exit 1
for R in 2 3; do (cd $T/r && printf '{"R": %s}' $R > data/v2/replicates.json && env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T/r $PY -m pytest -q -o addopts= -p no:cacheprovider >/dev/null && echo R$R-ok); done
git worktree remove --force $T/r )
```
Expected: `suite-ok`; `R2-ok`; `R3-ok`.

**AC-23. The tag is on the merge commit, pushed, and matches the prereg.**
```
( test -n "$M10" || exit 1; git cat-file -t frozen-v2; test "$(git rev-list -n1 frozen-v2)" = "$M10" && echo on-merge; git ls-remote --tags origin frozen-v2 | wc -l; git show frozen-v2:data/v2/tasks.jsonl | shasum -a 256 )
```
Expected: `tag`; `on-merge`; `1`; the sha in section 1.

**AC-24. The rule and its code are unchanged from S10, and spec 12's sweep came after S10's push.**
```
( test -n "$S10" -a -n "$M10" -a -n "$FRZ" || exit 1; rm -f $T/r0 $T/r1 $T/r2 $T/test_s10_rule.py
blk() { sed -n '/^<!-- RULE-BEGIN -->$/,/^<!-- RULE-END -->$/p'; }
git show $S10:docs/tasks/10-frozen-v2.md | blk > $T/r0; git show $FRZ:docs/tasks/10-frozen-v2.md | blk > $T/r1; blk < docs/tasks/10-frozen-v2.md > $T/r2
test $(grep -c '^RULE-CONSTANTS ' $T/r0) -eq 1 && cmp $T/r0 $T/r1 && cmp $T/r0 $T/r2 && echo rule-same
git merge-base --is-ancestor $S10 $M10 && echo ancestor
git cat-file -e $S10:analysis/profile_settings.py && git cat-file -e $S10:tests/test_profile_settings.py && echo code-at-s10
git diff --quiet $S10 $FRZ -- analysis/profile_settings.py && echo code-same
git show $S10:tests/test_profile_settings.py > $T/test_s10_rule.py && $PT $T/test_s10_rule.py >/dev/null && echo s10-tests-pass
$E S10=$S10 $PY - <<'EOF'
import json, os, re, sys, subprocess as sp, datetime as dt
S10 = os.environ['S10']
A = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'
u = lambda s: sum(A.index(ch) * 32 ** (9 - i) for i, ch in enumerate(s[3:13])) / 1000
ts = lambda x: dt.datetime.fromisoformat(x.replace('Z', '+00:00')).timestamp()
ev = [json.loads(l) for l in sp.check_output(['gh', 'api', '--paginate', 'repos/{owner}/{repo}/activity?ref=refs/heads/v2-integrate&per_page=100',
                                               '--jq', '.[] | tojson'], text=True).splitlines() if l]
pt = min(ts(e['timestamp']) for e in ev if e['after'] == S10)
c = json.load(open('results/v2/profile_choice.json'))
S, X = 'data/measured/bge_m3_ext/bge-m3.json', 'data/v2/profiles_embed_ext.json'
a = b = False
if os.path.exists(S) and os.path.exists(X):
    m = json.load(open(S))
    ids = [x['container_id'] for g in m['gpus'].values() for x in g.get('containers', []) + g.get('cold_starts', [])]
    a = bool(ids) and all(re.fullmatch(r'ta-[0-9A-HJKMNP-TV-Z]{26}', i) for i in ids) and min(map(u, ids)) > pt
    sj = 'data/measured/bge_m3_ext/session.json'
    st = json.load(open(sj)) if os.path.exists(sj) else []
    b = isinstance(st, list) and bool(st) and all('started_utc' in x and ts(x['started_utc']) > pt for x in st)
print(a, b, (c['s10_anchor']['fallback'] is None) == (a and b),
      (a and b) or c['chosen'] == 'rerank-qwen3-deep', abs(c['s10_anchor']['s10_push_time'] - pt) < 1)
EOF
)
```
Expected:
- `rule-same`; `ancestor`; `code-at-s10`;
- `code-same`. Under the defect-fix escape, `code-same` is absent, and a Deviations row names the fix commit;
- `s10-tests-pass`, in every case;
- `True True True True True`. If the anchor failed:
  - the first two values show which field failed (container IDs, session stamp);
  - the third and fourth must still be `True`, meaning the fallback was taken and its reason recorded;
  - the fifth must be `True`;
  - the outcome is disclosed.

Notes:
- An empty push list raises, which fails.
- **The time fields.**
  - (a) The Modal `container_id` of every container and cold start in `data/measured/bge_m3_ext/bge-m3.json` (`ta-<ULID>`).
  - (b) the `embed-ext` session stamp defined in spec 12 ("Time stamps"): `started_utc` of every element of `data/measured/bge_m3_ext/session.json`. The AC reads it directly, not through the S10 code.
- **The ULID decoding is an inference.** The first 10 characters, read as a ULID, give a millisecond UTC time assigned by Modal's servers.
  - On the 2026-12-25 sweep they decode to 2026-12-24 00:04 through 2026-12-25 08:50 UTC across the three model files (review); `bge-m3.json` alone spans 2026-12-24 12:31 to 2026-12-25 08:50 (this session).
  - Cold-start decoded times sit 0.4–9 s after the client's `t0`, and 3–6 s before `t_import` (review).
  - All 69 IDs in `data/measured/bge-m3.json` match the pattern (checked this session).
- **The record.** `profile_choice.json` keeps the decoded times and the push record, in case the activity API's retention lapses.

### Vacuity guards (rev 6 re-check)

Each AC was re-read for a pass on missing or empty input:
- **Commit variables.** Every AC that uses one starts with `test -n … || exit 1`, inside its subshell.
- **`$DN`-dependent ACs** (5, 5b, 8b) require `dev10` or `dev10b`.
- **Scratch files in `$T`** are removed before they are written (2b, 5b, 6, 10, 12, 14, 17, 19, 21, 24). A stale file can no longer stand in for a failed command. Each file that is read is required to be non-empty (`test -s`), or reading it raises (`json.load`, `min()` of an empty sequence).
- **pytest selections** (AC-1, AC-20) use names that exist nowhere today (`test_s10_*`), and an empty selection exits 5.
- **`git diff --name-only` ACs** (3, 4) print `diff-rc`, so a bad ref (rc 128) shows instead of an empty list.
- **`git grep`** (AC-10) must return exactly rc 1.
- **Remaining limit.** AC-8, AC-14 and AC-16 assert printed text, so they need the operator to read the output rather than an exit code.

## Still open

1. **The ULID time anchor is an inference about Modal's ID format.** The 2026-12-25 file and the cold-start timing support it, but Modal does not document it.
2. **`session.json` is removed when a run books nothing.** A run that fails before booking spend leaves no stamp. If the data were somehow merged without `session.json`, (c) forces the fallback, which is the intended outcome.
3. **The extension builder drops aborted containers, but the shipped builder does not.** N5 follows whichever builder made the table, so the reranker expectations are unchanged. If a teammate later rebuilds the shipped tables with aborted containers dropped, `profiles_rebuilt.json`'s sha256 changes, and AC-2c and the tier (c) pin catch it.
4. **GitHub activity API retention.** AC-6 and AC-24 read it live, and its retention was not confirmed. Today it reaches back to 2026-12-05. The records are also stored (`scored_seed.json`, `profile_choice.json`, `seed_audit.json`).
5. **The rewrite check is a superset.** For a force-push or deletion, AC-6 checks every commit of `before` not on `v2-integrate`, not only those that became unreachable. It can only over-fail, and then only on a commit, other than `$FRZ`, that names a drand round or starts `freeze(v2b)`. A force-push whose old commits GitHub has pruned (404) fails AC-6. The owner then decides.
6. **The ULID anchor** is still an inference about Modal's ID format (item 1).
7. **No harness pilot.** AC-17 replaces it. There is no H100. The B1.9 extras and `v2s` are not needed for the tag.

## Revision history

- **Rev 5 (2026-12-31):** addressed the rev 4.1 review (0 Critical, 6 Important, 16 Minor). All of it was by controller ruling or as proposed:
  - the seed from a future drand round, named in the freeze commit and pushed before the round time; no fallback seed (I1);
  - the docs-only S10 merge before spec 12's sweep, with the build branch later and no rebase (I2; superseded in rev 6 by code-in-S10);
  - the rule block between markers, byte-checked at S10, the freeze and HEAD, with a ULID time anchor (I3);
  - error attempts as hard-check failures, with the `dev10b` remedy (I4);
  - partial spec 12 data, with one resume and the rebuild check (I5);
  - AC hygiene (I6);
  - M1–M16, including:
    - N1 counting feasible GPUs only;
    - `Decimal` rounding;
    - constant sources;
    - the step reorder;
    - the M6 passages;
    - the embed properties;
    - the clamp explanation;
    - `embed-bge-m3-k<k>` names;
    - R in tests;
    - the `--seed` mode;
    - the frozen list.
- **Rev 4.1 and rev 4 (2026-12-31):**
  - the embed comes from spec 12 by the rev 3 rule (owner: "Measure bge-m3 bigger (Recommended)");
  - T4 is off the qwen3 profiles (owner: "Remove T4 for Qwen3 (Recommended)");
  - `profiles_v2b.json`, so that `profiles_rebuilt.json` stays byte-identical, because of the tier (c) sha pin (controller ruling; it replaces rev 4's entry replacement);
  - the uniform embed label;
  - the AC-24 anchor, superseded in rev 5.
- **Rev 3 (2026-12-31):** addressed the rev 2 review (3 Critical, 10 Important, 13 Minor):
  - R and the seed moved to data files, plus the fingerprint ACs (C1);
  - the anchors on the simulator's basis (C2);
  - the non-degeneracy criterion and GPU removal, with the fallback and swaps deleted (C3, I2);
  - the realism labels and arms (I1);
  - the balanced-cell passages (I3);
  - inline ACs (I4, I5);
  - the spec 09 and spec 11 rows (I6);
  - the hard-check remedy (I7);
  - a beacon seed (I8);
  - R ∈ {2, 3} (I9);
  - the arm boundaries (I10).

  Rejected then: hardening `_median_gpu` (N5 makes it unnecessary), and storing R under `results/`.
- **Rev 2 (2026-12-31):** the owner rulings O1–O7.

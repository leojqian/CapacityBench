# 02: tier (c) results in the v2 scoring report

This is a spec only. Nothing here is implemented yet. Revision 2 (2026-12-30) applies an independent review and the controller's rulings on it (C1, C2, I1–I8 and the minor findings).

**Branch.** Branch from `v2-review-fixes` after Task 01 (`docs/tasks/01-v2-review-fixes.md`) has landed on it. This task changes `analysis/v2_report.py`, so it comes after whatever Task 01 changes in that file. Task 01 may change nothing in it (its Finding 5 is "no change"). Either way, the base commit for the byte-identity checks below is the tip of `v2-review-fixes` once Task 01 has landed. This spec calls that commit **BASE**.

**Registered text this implements.** `docs/v2/preregistration.md`, Addendum 5, item 3 (G2):

> The downstream headline is primary over all tasks, with a secondary that excludes tasks whose oracle GPU is not established. A report-only sensitivity rescales a not-established GPU's table by exp(−mean log r / elasticity), with elasticity a ±2% central difference on h′ through the same replay (R15). Applying the headline variants and the rescale to the `frozen-v2` scores (`analysis/v2_report.py`) is a later, separately registered step; tier (c) computes them as data only.

This task is that later step.

**Registration.** The rules are registered by Addendum 6, drafted at the end of this spec, together with this spec file by sha256.
- This spec and the literature notes are committed in the same commit as Addendum 6. The notes go to `docs/research/2026-12-29-tierc-downstream-reporting/notes.md`.
- That commit must exist before `data/v2/tierc_results.json` does, that is, before `python -m analysis.tierc_analysis` runs. The tier (c) run started on 2026-12-29 at about 23:23 UTC.
- After that commit, this spec is frozen. A change needs a Deviations row, and so does any later `Ruling:` line. Each must say whether the tier (c) results existed when it was written.

**Literature** (`docs/research/2026-12-29-tierc-downstream-reporting/notes.md`, committed with this spec). The rules below adopt its recommendations 1–5:
- The headline stays primary.
- The secondary excludes tasks by oracle GPU only. The oracle GPU is a task property, so every arm is compared on the same tasks. Excluding by the agent's GPU would be post-treatment selection (Montgomery, Nyhan & Torres 2018).
- The agent's GPU appears only in a descriptive exposure table.
- A registered claim that disagrees between the primary and a variant is labelled, as ICH E9(R1) A.5.3 asks. The headline is never swapped.
- The rescale is report-only and is never refit on validation data.
- GPUs carry three status labels.

## Reading of the request

Restated as a question: *when `v2_report` is given the tier (c) results file, what must it print beside the unchanged headline, and how does it label a registered claim that disagrees across variants?*

Answer, in short:
- Without the new flag, the report and every existing CSV are byte-identical to BASE.
- With the flag, the existing outputs are still byte-identical. In addition:
  - `report_output.txt` gets a tier (c) section appended;
  - new `tierc_*` CSVs are written.
- The tier (c) section has:
  - a per-GPU status block;
  - the headline recomputed on the pre-registered secondary subset (if it clears a registered floor);
  - the headline recomputed under two report-only rescale variants;
  - a robustness table;
  - a descriptive exposure table.
- The robustness table labels V3, V4, V5 and each significant primary model ordering with one of `robust`, `attenuated`, `not robust`, `variant-only` or `not evaluated`.
- Nothing replaces the 96-task verdicts.

## Constraints

- **Locked files.** No file locked in Task 01's `locked-sha256` block may change. That block holds the 25 sha256 values of Addenda 4 and 5, including `scripts/modal_teardown.sh` and the four registered input files. Nothing under `data/` changes in this task.
- `analysis/v2_report.py` is not locked.
- `capacitybench/grade.py`, `capacitybench/oracle.py` and `analysis/sensitivity.py` are not changed. They are only imported.
- **Profile tables change only in memory.** The rescale builds new `TaskSpec` objects with `model_copy`, as `analysis/sensitivity.py::perturb` does. It never writes a task file or a profiles file. `data/v2/profiles_rebuilt.json` is read only to check its identity.
  - This is allowed: rescaling `latency_ms` leaves `gap_sha256` valid, because `gap_sha256` covers only the gap and handler draws (`sim.model_tables_sha256`).
  - A test checks this on v2b-form tasks (I7).
- **No Modal, no network.** Everything runs locally on the CPU.
- **The repo is public.** No changed file may contain a local absolute path.
- **Tests use synthetic fixtures only.** No test writes or names `data/v2/tierc_results.json`. Every fixture results dict carries `"_fixture": "SYNTHETIC: not tier (c) data"`, and the code refuses any file that contains that key (R9). Values are round: mean log r 0.0, 0.2 or −0.2; factors 1.0, 1.25 or 0.8.
- **Paths.** Every registered relative path (`TIERC_PROFILES`, the calibration file and the measured file) is resolved against the repo root (`v2_report._ROOT`), never against the working directory.

In the commands below:
- `PY` is the project venv's Python (AGENTS.md section 8; on the controller's machine, the `cb-v2` checkout's `.venv`).
- Every Python command runs from the worktree root as `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY ...`.
- `PT` stands for `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider`.

## Preconditions for a real run (not for the code or its tests)

1. **The scored task file must carry the table that tier (c) validated.** Tier (c) validates the `rerank-std` profile of `data/v2/profiles_rebuilt.json`: `tierc.profile_inputs` reads `profiles["rerank-std"]`.
   - The committed `data/v2/tasks.jsonl` at 57742bb is the Amendment A set: 48 `embed-small` and 48 `rerank-large` tasks, none of them `rerank-std`. On that file the flag refuses (R4).
   - A real run needs the v2b scored set. Redesign plan Task 7 draws it with the explicit profiles path `data/v2/profiles_rebuilt.json` (rebuild design D7; Deviations row of 2026-12-29, ruling R7).
2. `data/v2/tierc_results.json` and the measured file `data/measured/tierc/bge-reranker-v2-m3.json` have been written by the registered CLI and committed with their Deviations row (Addendum 5, item 13).
3. Addendum 6 and this spec have been committed. The code's sha256 is registered as Addendum 6 item 9 says.

## Inputs

### CLI

There is one new option on `analysis/v2_report.py`:

```
--tierc-results PATH   tier (c) results JSON written by analysis/tierc_analysis.py (Addendum 6).
                       Omitted: nothing below runs, nothing extra is read or imported, and every output is byte-identical to BASE.
```

`--workers` (at most `slack.MAX_WORKERS` = 6) also sets the process count for rescale variant S2. No other option is added.

A real run:

```
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m analysis.v2_report logs-v2 \
    --slots data/v2/generation_log.jsonl --tasks data/v2/tasks.jsonl \
    --baselines results/v2/search_baselines.csv --sens-pertask <V2 pertask CSV> \
    --tierc-results data/v2/tierc_results.json --workers 6 --out results/v2/report
```

### Registered inputs

The validated profile name is a module constant, `TIERC_PROFILE = "rerank-std"`.

One function, `tierc_registered_inputs() -> dict`, returns the registered values. It imports `modal_profiling.specs`, `modal_profiling.runner` and `capacitybench.generate_v2` lazily, inside the function. It returns:
- `profiles_path`: `_ROOT / specs.TIERC_PROFILES`;
- `profiles_sha256`: `specs.TIERC_PROFILES_SHA256`;
- `calibration_sha256`: `specs.TIERC_CALIBRATION_SHA256`;
- `measured_path`: `runner.measurement_path(specs.PRIMARY_MODEL, runner.TIERC_DIR)`, that is, `data/measured/tierc/bge-reranker-v2-m3.json`;
- `replay`: `{"accounting": "v2b", "max_batch": specs.TIERC_BATCH, "wait_ms": specs.TIERC_WAIT_MS, "rearm_ms": generate_v2.V2_REARM_MS, "nonblocking_ms": <rerank-std nonblocking_overhead_ms of the profiles file>}`.

Flagged tests monkeypatch this function. The `main` fixture does not, so that the BASE test still runs (I8).

### What is read from the results file

The schema is fixed by `analysis/tierc_analysis.py` (locked, sha256 `05fe111f…`). In the paths below:
- c ranges over `"<gpu> load=<ld>"` for every GPU g in `claims.gpus` and every ld in {0.5, 0.8}.
- "NE" means g is not established.

**Required.** R1 refuses if any of these is missing, or has the wrong type:

| Path | Type | Use |
|---|---|---|
| `rule` | `"tierc-r3"` | identity |
| `inputs.profiles.sha256`, `inputs.measured.sha256`, `inputs.calibration.sha256` | hex strings | R2, R10, R11 |
| `inputs.replay` | object | R12 |
| `stopped` | bool | printed |
| `claims.gpus` | `{gpu: "established" \| "not_established"}` | status, secondary |
| `claims.conditions[c].claim`, `claims.conditions[c].outcome3` | strings | labels |
| `claims.headline.secondary_excludes_oracle_gpus` | list | R6 |
| `conditions[c].primary.outcome3`, `conditions[c].stopped_short`, `conditions[c].k_uuid` | string, bool, int | printed |
| `conditions[c].primary` has the keys `mean_log_ratio` and `interval` | keys present, values may be null (below) | printed |
| `sensitivity_rescale.gpus` | object, may be empty | rescale |
| for each NE g: `sensitivity_rescale.gpus[g]` with the keys `factor` and `loads` | object (`_rescale` writes one for every NE GPU) | rescale |

**May legitimately be absent or null.** These are all the cases `tierc_analysis.py` and `validate.equivalence_over_runs` produce. None of them is refused.

| Path | When | Printed as |
|---|---|---|
| `stop` | null when `stopped` is false | `stop: none` |
| `claims.conditions[c].reason` | absent when the condition is established | (nothing) |
| `conditions[c].primary.mean_log_ratio` | null when k = 0 usable units | `mean log r n/a (k = 0)` |
| `conditions[c].primary.interval` | null when `outcome3 == "not_testable"` (k < 3); `primary.reason` then says why | `interval n/a (not testable: <primary.reason>)` |
| `sensitivity_rescale.gpus[g]` | absent for every established g | (no rescale line) |
| `sensitivity_rescale.gpus[g].loads[ld]` | absent when that condition's `mean_log_ratio` is null | `load <ld>: no estimate` |
| `sensitivity_rescale.gpus[g].loads[ld].factor` | null when the elasticity is ≤ 0 | `load <ld>: factor n/a (elasticity <e> ≤ 0)` |
| `sensitivity_rescale.gpus[g].factor` | null when g has no testable load with a factor | `no factor (no testable load)`; g is not rescaled |

Nothing else in the file is read.

### Refusals and where they run (I6)

Each refusal is a `SystemExit` whose message starts `refusing --tierc-results:`.

**Where the checks sit.** All of them run inside `main` after `records, sec_records = split_family(...)` and after `base` is built, and before the line `out = Path(a.out)`. That means before `out.mkdir` and before the first `_write`. So nothing is written on any refusal. In order:
1. `load_tierc` (R1–R7, R9–R12);
2. the S1 factor-1 re-grade (R8), which needs only the admitted records, `base` and the tasks.

The variant computations run after the existing subsets loop and cannot refuse.

| ID | Condition | Message names |
|---|---|---|
| R1 | file missing or not JSON; `rule` ≠ `"tierc-r3"`; a **required** path missing or of the wrong type | the path |
| R2 | `inputs.profiles.sha256` ≠ registered `profiles_sha256` | both hashes |
| R3 | sha256 of the file at `profiles_path` ≠ registered `profiles_sha256` | both hashes |
| R4 | no task in `--tasks` has `profile == "rerank-std"` | "no scored task carries the rerank-std table tier (c) validated" |
| R5 | a `rerank-std` task differs from the profiles file's `rerank-std` entry (checks below) | task id and field |
| R6 | `claims.headline.secondary_excludes_oracle_gpus` ≠ `sorted(g for g, s in claims.gpus.items() if s != "established")`, or a `claims.gpus` value is outside the two labels | both lists |
| R7 | a non-null `factor` (GPU-level or per-load) that is not a finite number > 0 | the GPU |
| R8 | re-grading an affected record on the unrescaled task does not reproduce its logged score within 1e-9 | task id, arm, epoch |
| R9 | the file contains a `_fixture` key anywhere (recursive) | "a test fixture is not a tier (c) result" |
| R10 | `inputs.calibration.sha256` ≠ registered `calibration_sha256` | both hashes |
| R11 | the file at `measured_path` is missing, or its sha256 ≠ `inputs.measured.sha256` | both hashes |
| R12 | `inputs.replay` ≠ the registered `replay` | both objects |

The R5 checks. Any of these refuses:
- for some GPU in the task's `gpus`, `latency_ms` (int keys, float values) is not exactly the file's `rerank-std.gpus[gpu].latency_ms`, or that GPU is absent from the file;
- `task.gap_model != GapModel(**file["rerank-std"]["gap_model"])`;
- `task.nonblocking_overhead_ms` ≠ the file's `rerank-std.nonblocking_overhead_ms`;
- `task.rearm_ms` ≠ `generate_v2.V2_REARM_MS`.

**Identity of the results.** The chain is:
- R2 and R3: the results name the registered profile file.
- R5: every `rerank-std` task carries that file's tables.
- R10 and R11: the results were computed from the registered calibration file and from the committed measured file.
- R12: the replay is the registered one.

Block 1 prints the sha256 of the results file itself and of the measured file. The committed blobs, and so the Deviations row of Addendum 5 item 13 that records them, pin both. A results file other than the committed one fails R11 unless it was computed from the committed measured file by the registered CLI, whose output is byte-deterministic (Addendum 5 item 6).

## Outputs (only with the flag)

The tier (c) section is appended to `report_output.txt` after its last existing line. Every line BASE writes stays as it is, in the same order. The existing CSVs are byte-identical with or without the flag.

The new CSVs:
- `tierc_status.csv`;
- `tierc_robustness.csv`;
- `tierc_exposure.csv`;
- for each variant table, one file with the existing columns: `tierc_metrics.csv`, `tierc_ranking.csv`, `tierc_maxt.csv`, `tierc_pairwise_maxt.csv`, `tierc_v1_strata.csv`, `tierc_normalised.csv`, `tierc_net_wins.csv`. Their `subset` column is `tierc_secondary`, `tierc_rescale_s1` or `tierc_rescale_s2`.

`build_headlines` gets two changes:
- **A new keyword, `variant: str | None = None`.** With `None`, its output is unchanged. With a variant name, it labels lines as Blocks 2 and 3 say.
- **A new key in its returned dict, `confirm`:** the existing `{"V3": (est, p) | None, …}` dict.

`confirmatory_block`'s verdict rule is factored into `confirmatory_verdicts(entries) -> {h: verdict}`. `confirmatory_block` keeps its exact output.

### Block 1: `## Tier (c) validation status (Addendum 6)`

- **Header lines:**
  - the results file's name and sha256, `rule`, `stopped` and the stop kind;
  - `inputs.measured.sha256` and the committed measured file's sha256;
  - the calibration and profile sha256 values.
- **Per-GPU lines.** One line per GPU in `claims.gpus` or in any scored task's `gpus`, in sorted order, also written to `tierc_status.csv`. Each line gives the label, then for each load: `outcome3`, mean log r and its 90% interval (null cases as in the table above), `k_uuid` and `stopped_short`. Labels:
  - **established**: `claims.gpus[g] == "established"`.
  - **inconclusive (counted as not established)**: not established, and every condition of g whose claim is `not_established` has `outcome3 == "inconclusive"` and `stopped_short` false. The line adds "unresolved, not a failure of the mechanism".
  - **not established: fail | not testable | stopped short**: every other case. The reasons are listed per load.
  - **not established: not in tier (c)**: a GPU in the tasks but absent from `claims.gpus`.
- **Closing line:** `Secondary excludes oracle GPUs: <list>; <n> tasks excluded (<profile>: <n> for each profile, in sorted order): <ids>`. The per-profile counts show how much of the secondary's change comes from tasks whose table tier (c) did not test (I1).

### Block 2: `## Headlines: tierc_secondary (<n> tasks in <k> cells); pre-registered secondary (Addendum 5 G2), never the headline`

**The subset.** Every task whose `oracle.config.gpu` is labelled `established`, whatever its profile. The same set applies to every model, mode and baseline.
- Its estimand: *tasks whose oracle GPU type passed tier (c) on rerank-std*.
- Ruling (a) (I1): the exclusion crosses profiles because doubt about a GPU transfers across profiles. A failure on that GPU type (fresh-container drift, host variation, or the shared simulator mechanism) is a reason to doubt any table on it.
- Ruling (a) is also the plain wording of G2, of controller ruling G2 and of D5 ("scores on tasks whose oracle uses that GPU").
- The narrower reading, excluding only `rerank-std` tasks, is rejected. Choosing it now, with the run under way, would read as discretionary narrowing.
- Tasks of other profiles that stay in the secondary are not validated by tier (c) either. Block 1's per-profile counts disclose this.

**Floor (I5).** The secondary is computed only if its tasks cover at least 24 of the 48 design cells, a cell counting when it holds at least 1 task. Below the floor, the block prints `not computed (<n> tasks in <k> cells, below the floor of 24 cells)`, and every robustness entry for it is `not evaluated`. Why 24:
- it is half the v2b design, so at least half the (scenario, profile, tightness) cells are represented, and the subset still describes the scored population rather than a corner of it.

It is a design-coverage floor, not a power guarantee. Section 4's power figures assumed 24 clusters of 4 tasks (96 tasks), but a secondary at the floor may hold as few as 24 tasks, so its power can be well below section 4's. That is why a loss of significance in the secondary is labelled `attenuated`, never `not robust` (Block 4).

**How it is computed.**
- `build_headlines` runs on the subset (via `_subset`) with `variant="tierc_secondary"`.
- `arm3`, `full_set`, `fam_scores` and `gate["fstar"]` come from the primary, as for the weak-oracle block. The V3 comparator therefore stays the one chosen once on the whole `--tasks` set.
- **Labels in a variant block:**
  - the confirmatory-family header reads `Confirmatory family (Holm across V3-V5) (variant; not a confirmatory result)`;
  - Family 2 (W3/W4) lines are prefixed `(descriptive in this variant; not in the robustness rule)` (I3).
- **When nothing is excluded:** the block prints `Every oracle GPU is established: the secondary equals the primary.` and does not recompute.

### Block 3: rescale variants (report-only)

There are two blocks: `## Headlines: tierc_rescale_s1 (<n> tasks in <k> cells); report-only sensitivity (R15), fixed oracle`, then the same shape for `tierc_rescale_s2 … re-solved oracle`.

**Which tables are rescaled.** Ruling (b) (I1): only `rerank-std` tables change, because a measured magnitude does not transfer across profiles. The factor was measured on one table at B = 16 and W = 20, and applying it to another table would be extrapolation.
- (a) and (b) rest on deliberately different transfer assumptions: doubt transfers across profiles, a magnitude does not.
- **Affected task:** a task whose profile is `rerank-std` and whose `gpus` include any GPU g (not only the oracle GPU) that is not established and has a non-null `factor_g = sensitivity_rescale.gpus[g].factor`.
- For every affected task, each such g gets `latency_ms[b] × factor_g` for every key b, in memory.
- **Unchanged:** `gap_model`, `rearm_ms`, `nonblocking_overhead_ms`, targets, seeds, prices and cold starts (R15: gap and nb fixed).
- **Not rescaled:** tasks of other profiles, established GPUs, and not-established GPUs with a null factor (listed as `no factor (no testable load)`).
- Each block opens with one line per rescaled GPU: the factor, the per-load elasticity and factor, and the number of affected tasks.

**Re-grading.** A re-grade calls `grade.grade` and replaces these record fields from its `GradeResult`:
- `score`, `passed`, `valid`, `efficiency`, `mean_cost_usd`;
- `viol_<k>` for every k in `report.VIOLS`, from `violations`;
- `overclaim`;
- in S2 only, `oracle_cost_usd` (the re-solved oracle's `heldout_cost_usd`).

Which answer is graded:
- LLM records use their logged `answer` string. Errored samples and samples with no answer score 0 with `valid` false (ruling R25), as in `sensitivity.regrade`.
- Baseline rows use `json.dumps({"config": json.loads(row["config"])})`. An empty `config` scores 0.

Results are cached by (task, answer). Records on unaffected tasks keep their logged values.

**Variant S1 (fixed oracle), always run.**
- Every LLM record and baseline row on an affected task is re-graded on the rescaled task. The task keeps its frozen `oracle`, so the denominator is the frozen `heldout_cost_usd`.
- **Factor-1 check (R8):** before `out.mkdir`, every affected record is re-graded on the unrescaled task, and each score must equal the logged score within 1e-9. This is the drift guard that `analysis/sensitivity.py` applies at δ = 0.

**Variant S2 (re-solved oracle), run as well because it is practical.**
- **Re-solve:** each affected task is re-solved with `capacitybench.oracle.solve(task', workers=1)`, one task per process in a `multiprocessing.Pool(--workers)`.
  - It falls back to `exhaustive=True` when `sensitivity.per_item_non_increasing(task')` is false. A pure rescale preserves per-item monotonicity, so this is not expected to fire.
  - The re-solved oracle is checked on the task's validation seeds, as in `sensitivity._solve_one(validate=True)`.
- **Dropped tasks:** a task with no passing config, or with fewer than 4 of 5 validation passes (`sensitivity.MIN_VALIDATION_PASSES`), is dropped from S2 for every arm, so the S2 task set is still a task property. The block lists them: `S2 dropped <n> tasks (no passing config or < 4 of 5 validation passes): <ids>`.
  - **Direction of the drop (M3):** the dropped tasks are the ones most sensitive to the rescale. Dropping them pulls S2 towards agreeing with the primary, and the drop combines two changes in one variant (ICH E9(R1) A.5.2.2).
  - S1 keeps those tasks. The robustness row prints S2's task and cell counts so readers can weigh this.
- **Re-grade:** every record and baseline row on the remaining affected tasks is re-graded against the re-solved oracle (`sensitivity.with_oracle`).

**In both variants:**
- Configs are held fixed. The estimand is how scores change for the same answers, not what agents would answer under other tables.
- `arm3`, `fam_scores` and `fstar` come from the primary.
- V1 and V2 are not recomputed: `build_headlines` gets `slack_rows=[]` and `sens=None`, so they print `n/a`.
- The descriptive N1/W1 rows are not printed in the rescale blocks. The shortcut-family scores are not re-graded, so those rows would compare rescaled scores with unrescaled ones.
- The Holm and Family 2 labels are as in Block 2.
- The floor of Block 2 applies to S2 after its drops.
- **When nothing is affected:** the block prints `No affected task (every GPU established, or no factor): the rescale variants equal the primary.` and does not recompute.

### Block 4: `## Tier (c) robustness (Addendum 6); the headline is the primary verdict in every case`

**Per-variant labels.** For each claim and each variant (secondary, S1, S2), the label is decided in this order. The first matching row wins.

| Label | Rule |
|---|---|
| `not evaluated` | The primary verdict is `missing input` or `not evaluated (family incomplete)`. Every variant label is then `not evaluated`, whatever the variant shows. |
| `not evaluated` | The variant was not computed (below the floor), or its verdict is `missing input` or `not evaluated (family incomplete)`. |
| `= primary` | The variant equals the primary by construction (nothing excluded, nothing rescaled). It counts as `robust`. |
| `not robust` | **Only when the primary verdict is significant:** the variant's point estimate has the opposite sign to the primary's, or the variant's verdict is significant in the direction opposite to the primary estimate. |
| `attenuated` | The primary verdict is significant, the variant's is not, and the sign is the same. It is reported with the variant's task and cell counts. Loss of significance alone is never "not robust". |
| `robust` | The primary verdict is significant, and the variant's is significant in the same direction. |
| `variant-only` | The primary verdict is not significant and the variant's is significant, in either direction. It never changes the headline verdict and is never cited as support for the claim. |
| `robust (primary not significant)` | Neither verdict is significant, whatever the signs. A claim that never held is not called "not robust" because a near-zero estimate changed sign. |

**Labels per claim:**
- **Confirmatory (V3, V4, V5).** "Significant" means `confirmed` or `significant against prediction` from `confirmatory_verdicts` on the variant's own Holm family. The variant-level Holm is a concordance check and is labelled non-confirmatory (Block 2). Each row prints, per variant, its estimate, raw and Holm p, verdict and label.
- **Model orderings.**
  - The claims are, per mode, the pairs in the primary's (`all`) `pairwise_maxt` rows whose interval excludes 0. They are taken in that direction, over the registered models only (`split_family`).
  - For a variant, the estimate is that pair's `diff`, and "significant" means its interval excludes 0.
  - Pairs not significant in the primary are not claims and are not listed.
- **Claim label:** the worst over the variants, in the order `not robust` > `attenuated` > `variant-only` > `robust` = `= primary` = `robust (primary not significant)`. When the primary is significant, the claim label is `robust` at best; when it is not, it is `robust (primary not significant)` at best. `not evaluated` variants are listed but do not enter the order. A claim whose variants are all `not evaluated`, including every claim whose primary is `missing input` or `family incomplete`, is `not evaluated`.
- **Descriptive, decides nothing.** Per mode and variant:
  - Kendall τ-a between the primary and variant orderings by mean score (`v2_report.kendall_tau`; tied pairs count 0, as in `analysis/variant_compare.py`);
  - the largest absolute rank shift, from the `rank` column of `ranking`.
- **Summary line:** `Tier (c) robustness: <counts per label> over 3 confirmatory verdicts and <J> primary orderings; not robust: <list or none>; attenuated: <list or none>`.
- **CSV:** `tierc_robustness.csv` has the columns `kind, claim, mode, primary_estimate, primary_verdict`, then, for each of `secondary`, `s1` and `s2`: `<v>_estimate, <v>_verdict, <v>_label, <v>_n_tasks, <v>_n_cells`, then `label`.

### Block 5: `## Tier (c) GPU exposure (descriptive, exploratory; no between-agent inference)`

- **Rows:** one per (model, mode) of the registered records, plus one per baseline. Columns of `tierc_exposure.csv`: `model, mode, n_answers, n_valid, n_not_established, share_not_established, mean_score_not_established, mean_score_established`.
- **The GPU:** the chosen GPU is `grade.parse_answer(answer, task).config.gpu`. For baselines it is the `config` JSON's `gpu`.
- **Invalid answers:** errored, missing and unparseable answers count in `n_answers` only.
- **Share:** over `n_valid`.
- **Scores:** primary scores, a mean over answers, with no intervals.
- **Header text:** the block's header line says that this table is not a subset analysis, enters no test and supports no comparison between agents.

## Cost of the two variants (measured 2026-12-30, CPU only)

**S2 is practical, so both variants are specified.**

- **Measurement.** `capacitybench.oracle.solve(task, workers=8)` was timed on three rerank-std tasks from the development draw `results/v2/tuning/dev8/tasks.jsonl`: the fastest, the median and the slowest of its 23 accepted rerank-std tasks by generation-log oracle time.
  - Each was converted in memory to v2b form: the rebuilt `rerank-std` tables, the rebuilt `gap_model`, `rearm_ms` = 61.3, gap hashes recomputed, and p95 target + 71.3 ms so that a config still passes.
  - Each was then re-solved with the oracle GPU's table × 1.05.
- **Results.** Solve times were 5.7, 28.0 and 48.4 s, with nearly identical times at × 1.05 (5.8, 27.6, 49.4 s). Mean 27.5 s per solve, 5,184 to 7,488 configs evaluated of 11,520. The machine has 14 cores and a load average of 6–10 at the time, which includes the other agents.
- **Estimate for S2.**
  - About 27.5 × 8 / 6 ≈ 37 s per affected task at the report's cap of 6 workers.
  - Only `rerank-std` tasks are ever affected (ruling (b)). Every one carries all 5 GPUs, so once any not-established GPU has a factor, every `rerank-std` task is affected.
  - With the redesign's 24 `rerank-std` tasks (4 profiles × 12 cells × 2 replicates), that is ≈ 15 min.
  - The cost scales at ≈ 37 s per `rerank-std` task if the scored set holds a different number.
- **S1 cost:** two passes of re-grades (factor 1, then the factor), a few thousand `grade` calls at most. One `grade.grade` call (5 held-out simulations) took 0.05 s on the median task in its pre-rebuild form, so this is minutes at most.
- **Precedent.** S2 costs the same order as the registered V2 step, which re-solves the oracle on every scored task with `analysis/sensitivity.py`.
- **Caveat.** The dev8 tasks in v2b form are a proxy: their traffic and targets are not the frozen-v2 draw. The ≈ 15 min figure is an estimate, not a measurement on the scored set.

## Tests

The new file `tests/test_v2_report_tierc.py` holds all of them. `tests/test_v2_report.py` is not edited.

**The `main` fixture `tierc_main_fixture(tmp_path, monkeypatch)` (I7).** It is self-contained and does not read `data/v2/tasks.jsonl`.
- **Base tasks.** Four synthetic base tasks are built from `conftest.tiny_task`, crossing two profiles with two traffic rates:
  - profiles: `rerank-std` and `hand`;
  - rates: `base_rps` low and high.
- **GPUs.** Each base task has two GPU options:
  - `T4` = `hand_gpu`;
  - `L4` = `hand_gpu` with every latency × 0.5 and twice the price.
- **Oracle mix.** The rates are chosen so that the low-rate oracles pick T4 and the high-rate ones pick L4. The fixture asserts that both GPUs occur as an oracle GPU within each profile.
- **v2b form.** The `rerank-std` base tasks are in v2b form: a synthetic `GapModel` (median 5 ms, lo 2, cap 10, scale 0.1, df 8), `rearm_ms` = `V2_REARM_MS`, `nonblocking_overhead_ms` = 1.0, and `trace_sha256` and `gap_sha256` filled for every seed. The `hand` tasks are v1 form.
- **Solving.** Each base task is solved once with `oracle.solve`. The result is cached for the module.
- **The 96 tasks** are copies of the base tasks with new ids. The copies keep the stored seeds and hashes. Each cell of a 48-cell v2b slot log holds one task of each rate.
- **Records:** synthetic records for the two `report.DEFAULT_H5` models in both modes, 3 epochs each. Answers are configs from the tiny space and use both GPUs.
- **Baselines:** a synthetic baselines CSV with `plan_probe`, `template_probe` and `queueing_v2` rows.
- **Profiles file:** a synthetic profiles file whose `rerank-std` entry carries the tasks' T4 and L4 tables, gap model and nb.
- **Stubs:** `check_logs`, `load_token_rows` and `_logs.load_samples` are monkeypatched as in `test_main_on_a_v2b_log_reports_48_clusters`.
- **Speed:** `main` runs with `--reps 10`. The fixture monkeypatches `v2_report.SIGN_FLIP_EXACT_MAX = 8` and `v2_report.SIGN_FLIP_MC_REPS = 200`, so no exact enumeration runs. The byte-identity constants are recorded under the same patches.
- **No temporary paths in the output:** the fixture `chdir`s into `tmp_path` and passes relative paths. Every test that reads `report_output.txt` asserts that `str(tmp_path)` does not occur in it.
- **Not patched here:** the fixture does **not** patch `tierc_registered_inputs`. Flagged tests patch it themselves, through the helper `use_fake_registered(monkeypatch, profiles_path, measured_path, ...)`, so the fixture runs unchanged at BASE (I8).

**The results builder `fake_tierc(status, factors, sha, measured_sha, ...)`.** It returns a results dict with every required path, the optional ones shaped as `tierc_analysis.py` shapes them, and `"_fixture": "SYNTHETIC: not tier (c) data"`. Before writing the dict to disk, the flagged tests remove the `_fixture` key (otherwise R9 fires). Only `test_tierc_refuses_a_fixture_or_foreign_results_file` keeps it.

| Test | Asserts |
|---|---|
| `test_main_without_flag_is_byte_identical` | The fixture is run without the flag. The sha256 of `report_output.txt` and of every CSV equal constants recorded **at BASE, before `v2_report.py` is edited** (plan step 1). No `tierc_*` file is written. `str(tmp_path)` does not occur in the report. |
| `test_flag_keeps_existing_outputs_identical` | With the flag and every GPU established: `report_output.txt` starts with the exact unflagged text, and every existing CSV is byte-identical to the unflagged run. The text contains `the secondary equals the primary` and `the rescale variants equal the primary`. Every `tierc_robustness.csv` row is labelled `robust`, with `= primary` in each variant's verdict. |
| `test_tierc_loads_optional_fields` | C1. The file has one established GPU with no `sensitivity_rescale` entry, and one not-testable GPU: k = 2, `interval` null, `mean_log_ratio` non-null at one load and null at the other (so its `loads` entry is absent), GPU `factor` null. A third not-established GPU has one load `factor` null (elasticity −0.1). The file loads without refusal. Block 1 prints `interval n/a (not testable: …)`, `load 0.8: no estimate` and `factor n/a (elasticity -0.1 ≤ 0)`. The not-testable GPU is listed `no factor (no testable load)` and is not rescaled. |
| `test_tierc_refuses_profile_sha_mismatch` | `inputs.profiles.sha256 = "0"*64` raises `SystemExit` with `refusing --tierc-results:` and both hashes (R2). `tmp_path/out` does not exist or is empty. |
| `test_tierc_refuses_profile_file_mismatch` | One byte of the synthetic profiles file is changed: refused (R3). Nothing is written. |
| `test_tierc_refuses_task_mismatch` | One `rerank-std` task's `latency_ms[16]` is changed by +0.001: refused, naming that task id and GPU (R5). A changed `gap_model`, `nonblocking_overhead_ms` or `rearm_ms` is refused the same way. |
| `test_tierc_refuses_without_a_validated_profile_task` | Every task has profile `hand`: refused with `no scored task carries the rerank-std table` (R4). |
| `test_tierc_refuses_inconsistent_headline` | `secondary_excludes_oracle_gpus` omits a not-established GPU: refused (R6). |
| `test_tierc_refuses_malformed_file` | Each of these is refused (R1, R7): a missing path; a file that is not JSON; `rule = "x"`; no `claims`; a not-established GPU without a `sensitivity_rescale` entry; `factor = -1.0`. |
| `test_tierc_refuses_a_fixture_or_foreign_results_file` | Each of these is refused, with nothing written: a file still holding `_fixture` (R9); `inputs.calibration.sha256` changed (R10); the measured file missing, or `inputs.measured.sha256` not its sha256 (R11); `inputs.replay.wait_ms = 10` (R12). |
| `test_gpu_status_labels` | Synthetic claims give five GPUs: G1 established; G2 inconclusive at both loads (`inconclusive (counted as not established)`); G3 fail at one load (`not established: fail`); G4 stopped short (`not established: stopped short`); G5 in the tasks but absent from claims (`not established: not in tier (c)`). G2–G5 are excluded from the secondary. |
| `test_secondary_excludes_by_oracle_gpu_only` | With L4 not established, the secondary holds exactly the T4-oracle tasks of both profiles, even where answers chose L4. The secondary's task set is identical for every (model, mode) and baseline. The closing line of Block 1 gives the excluded counts per profile (`hand: 24, rerank-std: 24`). |
| `test_secondary_floor` | When the kept tasks cover 23 cells, the block prints `not computed (… in 23 cells, below the floor of 24 cells)` and every secondary robustness entry is `not evaluated`. At 24 cells the block is computed. This is tested on `secondary_ids` plus the floor helper with a synthetic slot map, not through `main`. |
| `test_robustness_labels` | `robustness_rows` gets synthetic primary and variant entries. Primary `confirmed` with est +0.2 against: variant `not confirmed` +0.1 → `attenuated`; variant est −0.05 → `not robust`; variant `significant against prediction` → `not robust`; variant `missing input` → `not evaluated`. Primary `not confirmed` with a variant `confirmed` and the same sign → `variant-only`. Primary `not confirmed` at +0.01 with a variant `not confirmed` at −0.01 → `robust (primary not significant)`, never `not robust`. Primary `missing input` or `family incomplete` → every variant `not evaluated`, even a `confirmed` one. All equal → `robust`. The claim label is the worst over variants. The primary confirmatory lines are unchanged. |
| `test_variant_blocks_are_labelled` | In a flagged run with a non-empty secondary, the variant blocks contain `(variant; not a confirmatory result)` and prefix every W3/W4 line with `(descriptive in this variant; not in the robustness rule)`. The rescale blocks contain no N1/W1 row. W3/W4 never appear in `tierc_robustness.csv`. |
| `test_ordering_robustness_rule` | Primary pair A>B is significant. A variant interval excluding 0 in the same direction → `robust`. A variant interval spanning 0 with the same sign → `attenuated`. A variant diff < 0 → `not robust`. A primary pair whose interval spans 0 is not listed. For means ordering A,B,C against B,A,C: τ-a = 1/3 and the largest rank shift is 1. |
| `test_rescale_changes_only_in_memory_tables` | `rescale_tasks` multiplies `latency_ms` of not-established GPUs with a factor on `rerank-std` tasks only. It leaves untouched: established GPUs, GPUs with a null factor, `hand` tasks, `gap_model`, `gap_sha256`, `rearm_ms`, targets and `oracle`. `grade.grade` accepts a rescaled v2b-form task (its gap-hash check passes). The input `TaskSpec` objects are unchanged. After a flagged `main` run, the tasks file, profiles file and measured file have the same sha256 as before, and nothing was written outside `out`. |
| `test_rescale_s1_factor_one_reproduces_logged_scores` | With every factor 1.0, S1's records equal the input records. A record whose logged score is changed by 0.01 makes `main` refuse (R8), naming task, arm and epoch, and `tmp_path/out` does not exist or is empty. |
| `test_rescale_s1_regrade_fields` | At factor 1.25 on L4: the re-graded `efficiency` equals `min(1, frozen heldout_cost_usd / new mean cost)`, computed with `grade.grade` on the rescaled task and the frozen oracle. `score`, `passed`, `valid`, `mean_cost_usd`, `viol_*` and `overclaim` come from the same `GradeResult`. Records on unaffected (`hand`) tasks are unchanged. |
| `test_rescale_s2_factor_one_reproduces_the_frozen_oracle` | At factor 1.0, S2's re-solved oracles have the frozen configs and `heldout_cost_usd`, and S2's scores equal the logged scores. |
| `test_rescale_s2_drops_infeasible_tasks_for_every_arm` | Factor 50.0 on both T4 and L4 (every GPU an oracle could use): every affected task is dropped from S2 for every (model, mode) and baseline, and the block lists them in `S2 dropped <n> tasks`. The `hand` tasks remain. |
| `test_exposure_table_is_descriptive` | Model M picks a not-established GPU on 1 of 4 valid answers: `share_not_established = 0.25`, and the split mean scores match by hand. Invalid answers count in `n_answers` only. The header contains `no between-agent inference`. |
| `test_tierc_outputs_are_deterministic` | Two flagged runs of the fixture give byte-identical `report_output.txt` and CSVs. |

## Plan, in order

1. **At BASE, before editing `v2_report.py`:**
   - write `tierc_main_fixture` (without any `tierc_registered_inputs` patch) and `test_main_without_flag_is_byte_identical`;
   - record the sha256 constants from a run at BASE under the fixture's patches;
   - commit: `test(v2): characterise v2_report output before tier (c) reporting`. This is the **step-1 commit**.
2. Write the remaining tests. Watch them fail.
3. Implement the following in `analysis/v2_report.py`:
   - `tierc_registered_inputs`, `load_tierc` (R1–R7, R9–R12), `gpu_status`, `secondary_ids`, the floor helper `secondary_floor_ok`, `rescale_tasks`, `regrade_rows`, `factor_one_check` (R8), `resolve_rescaled` (S2), `confirmatory_verdicts`, `robustness_rows`, `ordering_rows`, `exposure_rows`;
   - the `variant` keyword and the `confirm` key in `build_headlines`;
   - in `main`: the checks before `out = Path(a.out)`, and the variant computation and its blocks after the existing subsets loop.
4. Run the full suite. Commit: `feat(v2): tier (c) blocks in v2_report (Addendum 6)`. A choice not fixed here goes in a `Ruling:` line that says whether the tier (c) results existed when it was made; it also needs a Deviations row (Registration, above).
5. Run `/code-review`, open a PR against `v2-integrate`, and stop. Committing Addendum 6 with this spec, and registering the code's hash, are owner steps.

## Acceptance criteria

Each criterion names the command that checks it and the output that passes.

| ID | Criterion | Command | Pass |
|---|---|---|---|
| AC-1 | Full suite green | `$PT` | 0 failed, 0 errors |
| AC-2 | The new tests pass | `$PT tests/test_v2_report_tierc.py` | 23 passed |
| AC-3 | The byte-identity test passes at the step-1 commit (unedited `v2_report.py`) | `git worktree add --detach ../cb-t02-ac3 <step-1 sha> && (cd ../cb-t02-ac3 && env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider tests/test_v2_report_tierc.py::test_main_without_flag_is_byte_identical); git worktree remove --force ../cb-t02-ac3` | `1 passed` |
| AC-3b | The golden constants did not change after step 1 | `git diff <step-1 sha> HEAD -- tests/test_v2_report_tierc.py \| grep -E '^[-+].*GOLDEN'` | prints nothing |
| AC-4 | Existing v2_report tests unchanged and green | `git diff --name-only BASE -- tests/test_v2_report.py` and `$PT tests/test_v2_report.py` | prints nothing; 0 failed |
| AC-5 | No locked file changed | `git diff --name-only 57742bb \| grep -Fx -f <(grep -E '^  [0-9a-f]{64}  ' docs/tasks/01-v2-review-fixes.md \| awk '{print $2}')` | prints nothing |
| AC-6 | Locked hashes intact | `grep -E '^  [0-9a-f]{64}  ' docs/tasks/01-v2-review-fixes.md \| awk '{print $1"  "$2}' \| shasum -a 256 -c -` | 25 lines, each `OK` |
| AC-7 | No data file changed by this task | `git diff --name-only BASE -- data/` | prints nothing |
| AC-8 | Only the intended files changed by this task, whether the Addendum 6 commit lands before or after BASE | `git diff --name-only BASE -- . ':(exclude)docs/v2/preregistration.md' ':(exclude)docs/tasks/02-tierc-reporting.md' ':(exclude)docs/research/2026-12-29-tierc-downstream-reporting'` | a subset of `analysis/v2_report.py`, `tests/test_v2_report_tierc.py`. The excluded paths are exactly the Addendum 6 commit's files; that commit is checked by its own Deviations row, not here. |
| AC-9 | No local absolute paths (public repo) | `grep -rnE '/(Users/\|private/tmp)' $(git diff --name-only BASE) docs/tasks/02-tierc-reporting.md` | prints nothing |
| AC-10 | Nothing imported from `modal_profiling` without the flag | `$PY -c "import sys, analysis.v2_report; print(any(m.startswith('modal_profiling') for m in sys.modules))"` | `False` |
| AC-11 | Tests never touch the real results path, and fixtures are marked | `grep -n 'tierc_results.json' tests/test_v2_report_tierc.py` and `grep -c '_fixture' tests/test_v2_report_tierc.py` | prints nothing; ≥ 1 |

## Conflicts and ambiguities with the registered text

1. **Scope of the secondary across profiles.**
   - The problem: G2 says "excludes tasks whose oracle GPU is not established", but tier (c) validates only the `rerank-std` table.
   - **Ruling (a):** exclude by oracle GPU across all profiles. Doubt about a GPU transfers across profiles. It is also G2's and D5's plain wording.
   - Block 1 discloses the excluded counts per profile.
   - The rejected reading: exclude only `rerank-std` tasks.
2. **Scope of the rescale.** G2 says "a not-established GPU's table".
   - **Ruling (b):** only `rerank-std` tables change. A measured magnitude does not transfer across profiles.
   - (a) and (b) rest on deliberately different transfer assumptions, stated in Blocks 2 and 3.
3. **The committed scored file cannot be used.** `data/v2/tasks.jsonl` at 57742bb (Amendment A) has no `rerank-std` task, so R4 refuses it. The step needs the v2b draw from `profiles_rebuilt.json` (redesign plan Task 7; D7; ruling R7). This is a sequencing fact, not a change to the registered text.
4. **D5 against Addendum 5 on the headline.**
   - D5 says the headline claim "excludes them or is labelled as resting on an unvalidated table".
   - Addendum 5 G2 makes the all-task primary the headline, with the exclusion as a secondary.
   - Addendum 5 governs tier (c). This spec follows it, and also D5's "labelled" option: Block 1 labels every GPU.
5. **Task 01 may not touch `v2_report.py`.** The current Task 01 text (Finding 5) decides "no change". This spec is sequenced after Task 01 either way, and BASE absorbs whatever Task 01 lands.
6. **Labels as an extension.** Addendum 5 makes the rescale report-only. Here the rescale variants also enter the robustness labels. They still never change a verdict. Addendum 6 registers this.
7. **Timing.** Addendum 6 and this spec must be committed before `analysis.tierc_analysis` runs. The code may land later. Its hash is registered as Addendum 6 item 9 says.

## Draft: Addendum 6 (for `docs/v2/preregistration.md` section 3.2, after Addendum 5)

Commit it, verbatim or edited by the owner, **in the same commit as this spec and the literature notes**, with a Deviations row. Fill in and check the bracketed facts at commit time.

> **Addendum 6 ([date], before any tier (c) result): reporting the tier (c) claims with the v2 scores.**
> - **Status at commit.** Written and committed before `data/v2/tierc_results.json` exists. The tier (c) analysis CLI has not run, and no r of the rebuilt table on a fresh container has been computed or read. No v2 scored-task model output was seen [check at commit].
> - **What it registers.** It is the "later, separately registered step" of Addendum 5 item 3 (G2). It governs only the tier (c) blocks of `analysis/v2_report.py`. The following are unchanged:
>   - V3–V5 and their Holm family, the floor/ceiling rule and the V3 comparator rule;
>   - the 96-task headline and the 91-task weak-oracle block;
>   - Family 2.
> - **Sources.** `docs/research/2026-12-29-tierc-downstream-reporting/notes.md`, committed with this addendum: ICH E9(R1) A.5.2–A.6, CONSORT 2010 items 13b and 18, Montgomery, Nyhan & Torres 2018, and Lakens 2017.
>
> 0. **The rules are items 1–8 below together with `docs/tasks/02-tierc-reporting.md` at sha256 [sha256 of the spec as committed here].** This committed text governs. The spec, registered by sha256, supplies the detail: the exact refusals, labels, floor, variant definitions, re-graded fields and tests. Owner edits to this text at commit time are mirrored into the spec before its sha256 is taken. Any difference found later between this text and the spec is resolved by a Deviations row, never silently. Any later change to either, and any later implementation ruling, needs a Deviations row that says whether the tier (c) results existed when it was written.
> 1. **Input.** `v2_report --tierc-results data/v2/tierc_results.json`, the file the registered CLI writes (Addendum 5 item 13). Without the flag, every output is byte-identical to the code at [BASE sha]. With it, the existing outputs are unchanged, and the tier (c) section and `tierc_*` CSVs are added.
> 2. **Refusals.** Nothing is written, and the deviation process applies, when any of these holds:
>    - a required field is missing; the spec lists the fields that may be absent or null, which are not refused;
>    - the file carries a test-fixture marker;
>    - its profile, calibration or measured-file sha256 differs from the registered profile and calibration files and from the committed measured file;
>    - its replay settings differ from the registered ones;
>    - no scored task has profile `rerank-std`, or a `rerank-std` task's tables, gap model, non-blocking overhead or re-arm differ from the registered profile;
>    - its headline list disagrees with its GPU claims;
>    - a factor is not a positive finite number;
>    - re-grading at factor 1 does not reproduce a logged score within 1e-9.
>
>    The report prints the sha256 of the results file and of the measured file. The Deviations row of Addendum 5 item 13 pins both.
> 3. **GPU labels.**
>    - **established:** as in Addendum 5 G2.
>    - **inconclusive (counted as not established):** every not-established condition of the GPU is inconclusive and none is stopped short. It is described as unresolved, never as a failure.
>    - **not established:** fail, not testable or stopped short, with the reason per load. A GPU with no tier (c) claim is not established.
> 4. **Secondary (pre-registered in Addendum 5).**
>    - **Subset:** every scored task, whatever its profile, whose oracle GPU is not established is excluded. The rationale is that doubt about a GPU transfers across profiles. The estimand is the tasks whose oracle GPU type passed tier (c) on rerank-std. The excluded counts per profile are printed.
>    - **Same tasks for every arm:** every model, mode and baseline is compared on the same tasks. Tasks are never excluded by the GPU an agent chose.
>    - **Floor:** the secondary is computed only if its tasks cover at least 24 of the 48 cells; otherwise it is reported as not computed. This is a design-coverage floor, not a power guarantee: a secondary at the floor may hold as few as 24 tasks, below the 96 that section 4's power figures assumed.
>    - **Analysis:** the full headline analysis, with V3–V5 under the same Holm procedure, labelled non-confirmatory. Family 2 lines are descriptive. The V3 comparator is the one chosen on the full set.
>    - **Status:** it never replaces the headline.
> 5. **Rescale sensitivity (report-only, never refit, never promoted).**
>    - **Tables:** for each not-established GPU with a factor, the `rerank-std` latency table of every `rerank-std` task is multiplied by the factor, in memory. A measured magnitude does not transfer across profiles, so other profiles are unchanged.
>    - **Unchanged:** the gap model, re-arm, non-blocking overhead, targets, seeds and prices.
>    - **Fixed answers:** logged answers and baseline configs are held fixed. The V3 comparator and the shortcut-family scores come from the primary. V1, V2 and the N1/W1 rows are not recomputed.
>    - **S1:** re-graded against the frozen oracle cost.
>    - **S2:** the oracle re-solved as `analysis/sensitivity.py` re-solves it. A task with no passing config, or with fewer than 4 of 5 validation passes, is dropped from S2 for every arm and listed. These are the tasks most sensitive to the rescale, which S1 keeps.
> 6. **Robustness rule.** Per claim and variant, the label is one of these:
>    - **not evaluated:** the primary's input is missing or its family is incomplete (then every variant is not evaluated), or the variant was not computed, its input is missing or its family is incomplete;
>    - **not robust** (only when the primary verdict is significant): the variant's estimate changes sign, or its verdict is significant in the opposite direction;
>    - **attenuated:** the primary is significant and the variant loses significance with the same sign; it is reported with the variant's task and cell counts;
>    - **robust:** the primary is significant and the variant is significant in the same direction, or the variant equals the primary by construction;
>    - **variant-only:** the claim is significant only in the variant, in either direction; it never changes the headline verdict and is never cited as support;
>    - **robust (primary not significant):** neither verdict is significant, whatever the signs.
>
>    The claims are V3–V5 and the model pairs whose primary pairwise max-T interval (registered models, per mode) excludes 0. A claim's label is the worst over the secondary, S1 and S2. The headline is always the primary verdict. Kendall τ-a and the largest rank shift are descriptive.
> 7. **Exposure (descriptive, exploratory).** Per model, mode and baseline: the share of valid answers whose chosen GPU is not established, and the mean primary score split by that indicator. It has no interval, enters no test and supports no comparison between agents.
> 8. **Cost.** S2 re-solves only `rerank-std` tasks: about 15 min at 6 workers for 24 tasks, measured on proxy tasks.
> 9. **Code.** `analysis/v2_report.py` and `tests/test_v2_report_tierc.py` at the commit implementing the spec are registered by sha256 in a Deviations row when they land. If they land after `data/v2/tierc_results.json` exists, the row says so, and the code may implement only the registered rules.

# 12: measure bge-m3 at larger passage counts, so an embedding profile can enter the scored set

**Who:** Leo and Claude (decided 2026-12-31). **Cost:** one Modal sweep, estimate **$4.16** (stop at 1.5 x = $6.24; no cap raise needed). **Size:** about half a day of wall time, mostly the sweep.

## The problem

Spec 10 (the frozen-v2 scored set) needs four measured profiles. The embedder profile `embed-bge-m3` is degenerate on the 2026-12-25 sweep (`data/measured/bge-m3.json`):

- k = 1 passage per request clips the rate range: one passage is too fast for any task to need batching.
- k >= 2 cannot reach batch 32. Container 1 swept P <= 64 (`plan.EMBED_MAX_P` was 64), and the other containers swept only P in {10, 20, 40, 50}, the rerankers' B x k points. The largest P every container measured is 50, and the converter never extrapolates, so k = 2 reaches B = 16 at best (P = 32) and k = 8 reaches B = 4.

The owner chose (2026-12-31), verbatim: **"Measure bge-m3 bigger (Recommended)"**. The other option, dropping the embedder for a second Qwen3 profile, is spec 10's fallback (below), not this spec's.

## What to build

1. **Grid.** Embedder sweep at 512 tokens, P up to 256 on every container (`plan.EMBED_EXT_MAX_P = 256`, used only by `--embed-ext`; `plan.EMBED_MAX_P` stays 64 and every other plan keeps the 2026-12-25 grid, with the same estimates):
   - container 1 (full grid): every point of `plan.p_grid()` with P <= 256: 1, 2, 4, 8, 10, 16, 20, 32, 40, 50, 64, 80, 100, 128, 160, 200, 256;
   - containers 2..n (`keys_only`): the embedder's own table points, B x k for B in {1, 2, 4, 8, 16, 32} and k in {1, 2, 4, 8}: 1, 2, 4, 8, 16, 32, 64, 128, 256.
   - Unchanged: model `BAAI/bge-m3` at revision `5617a9f61b028005a4858fdac845db406aefb181`, fp16, SDPA, torch 2.6.0, transformers 4.51.3 (`specs.MODELS`, `specs.SOFTWARE`), 2 cores and 8 GiB, default region, an ascent stop at OOM or a 90 s median, 60 s cap per point, every Modal function with `timeout=`.
   - The 2026-12-25 run keeps its description: container 1 swept P <= 64 and the others the rerankers' B x k points. The README says so.
2. **Run.** `run_plan --embed-ext`: only the bge-m3 sweep, on T4, L4, A10, L40S and A100-40GB, with the 2026-12-25 container counts (T4 3, L4 3, A10 3, L40S 5, A100-40GB 5). It goes through `run_plan`, so the estimate, budget guard, spend ledger (shared `data/measured/spend_ledger.json`) and teardown apply, and `--resume` skips finished GPUs. No O3, cold-start or validation items: the overhead (O1/O3 on the primary model) and the bge-m3 cold starts of the 2026-12-25 run stay valid because model, revision, image and software are unchanged.
3. **Where the data goes.** `data/measured/bge_m3_ext/bge-m3.json` (new). `data/measured/bge-m3.json` is never edited.
4. **Candidate tables.** `python -m modal_profiling.build_profiles --embed-ext` writes `data/v2/profiles_embed_ext.json` with `embed-bge-m3-k1`, `-k2`, `-k4`, `-k8` (512 tokens, k passages per call), in the per-profile schema of `data/v2/profiles_rebuilt.json`. It uses the same code as the shipped `embed-bge-m3` entry: `build_profile`, `--fold-overhead auto`, the primary model's O1/O3 and the same pooled non-blocking constant. Cold starts are copied from the 2026-12-25 bge-m3 run (the extension does not measure them). `data/v2/profiles_rebuilt.json` is never edited.
5. **Choosing among the candidates is spec 10's rule, applied by spec 10, not here.** The rule: the smallest k in {1, 2, 4, 8} whose candidate passes spec 10's non-degeneracy criteria N1-N5; if none does, the fourth profile is `rerank-qwen3-deep` with T4 removed from its GPU menu (the owner's other answer of 2026-12-31: "Remove T4 for Qwen3 (Recommended)"). This task builds all four candidates and picks none. No scored draw and no dev10 draw reads them before spec 10 fixes the choice.

## Money

- Estimate from `python -m modal_profiling.run_plan --embed-ext --budget-usd 15 --dry-run`: **$4.16** (T4 $0.37, L4 $0.44, A10 $0.56, L40S $1.31, A100-40GB $1.47), one session. Estimator inputs are those of the harness README (22% of fp16 peak, 60 s boot per container, 60 s cap per point).
- Stop at 1.5 x the estimate: run with `--budget-usd 6.5` (6.24 rounded up). Each GPU's step is also capped at 1.5 x its estimate + $0.05 (they sum to $6.49), cut to what the session has left.
- Project spend before this run: $171.13 (`data/measured/spend_ledger.json`) against `specs.TOTAL_CAP_USD` = $210. $171.13 + $6.24 = $177.37 fits, so **the cap is not raised** (the owner's 2026-12-31 approval to raise it is not used here; the scored-run raise is a later spec).
- Retries are not in the estimate. If the ledger passes $177.62 for any reason, stop and report.

## Branch and gate

- Branch `task-12-bge-m3-sweep`, from `v2-integrate` (5f4351d). The controller reviews, pushes and runs the sweep; the task's code does not run Modal in tests (a fake stands in).
- Not touched: `data/measured/bge-m3.json`, `data/v2/profiles_rebuilt.json`, `analysis/v2_report.py`, and anything under `results/` for the `devg2`, `devg3` and `q09*` namespaces. Registered by hash and **unchanged**: `modal_profiling/specs.py`, `runner.py`, `profile_modal.py` (Addendum 5 item 10; the new constants live in `plan.py`, and the grid reaches the sweep entrypoint through the `CB_EMBED_EXT` environment variable that only `--embed-ext` sets). Registered by hash and **edited, additively**: `modal_profiling/plan.py`, `run_plan.py` and `build_profiles.py` (Addendum 5 item 10; `build_profiles.py` also Addendum 4). Their old and new sha256 are in the Deviations row, and AC-14 shows the tier (c), B1.8a and default plans are unchanged.
- One Deviations row in `docs/v2/preregistration.md` (append only), dated 2026-12-31, decided before dev10 and before any scored draw.
- **Gate: not before spec 10's rule is registered.** Spec 10 (`docs/tasks/10-frozen-v2.md`) fixes the rule that chooses among the candidates, and its rule code `analysis/profile_settings.py`, in a docs-and-rule PR (branch `task-10-spec`). That PR's merge commit S10 must be on `origin/v2-integrate` and pushed before the sweep starts. With `S10` set to that commit's sha, this must succeed: `git fetch origin && test -n "$S10" && git merge-base --is-ancestor "$S10" origin/v2-integrate && git cat-file -e origin/v2-integrate:docs/tasks/10-frozen-v2.md`. Spec 10 compares the sweep's own time stamps (the Modal container IDs and the spend-ledger session start) with S10's push time. If any predates it, spec 10 takes its fallback fourth profile (rerank-qwen3-deep without T4), whatever the data shows.
- If the sweep stops early, the controller runs `python -m modal_profiling.run_plan --embed-ext --budget-usd 6.5 --resume` once, within this budget. Whatever exists after that is final. `--resume` asks for only the missing containers of each GPU (planned count minus the containers stored without `aborted`; an aborted one is replaced), and the session's earlier spend in the ledger comes off the budget. The sweep numbers its containers from 0 on every call, so the first resumed container of a GPU runs the full grid again, a superset of what any container needs; the builder uses only the P that every container measured (`aggregate_curve`, `common_pmax`), so the extra points change nothing (`test_a_resumed_full_grid_container_leaves_the_common_p_table_intact`).
- `--embed-ext` is a single session: `--session` defaults to 1, and any other value is refused.
- The command the controller runs, once, after review and after the gate: `python -m modal_profiling.run_plan --embed-ext --budget-usd 6.5`, then `bash scripts/modal_teardown.sh && modal app list`.

## Acceptance criteria

Set `PY` to the project venv's Python and define `PT` as a function (a quoted variable would not expand; this works in bash and zsh), run from the worktree root:

```bash
PT() { env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$PY" -m pytest -q -o addopts="" -p no:cacheprovider "$@"; }
```

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-1 | Container 1 sweeps the full grid to 256, the others the 9 powers of two 1..256; the default embedder grid and the rerankers are unchanged | `PT tests/test_embed_ext.py::test_grids_reach_256_on_every_container_and_container_0_is_the_full_grid tests/test_modal_profiling.py::test_embedder_sweep_is_one_512_token_passage_per_call` | 2 passed |
| AC-2 | The plan is bge-m3 sweeps only, on 5 GPUs, with counts 3, 3, 3, 5, 5 equal to the 2026-12-25 file's | `PT tests/test_embed_ext.py::test_embed_ext_plan_matches_the_2026_12_25_container_counts` | 1 passed |
| AC-3 | The dry run prints the estimate and 5 `modal run` commands, all with `--out-dir` ending `bge_m3_ext`, `CB_LEDGER` and `CB_EMBED_EXT=1` set, and leaves `data/measured/bge-m3.json` byte-identical | `PT tests/test_embed_ext.py::test_embed_ext_dry_run_writes_to_its_own_dir_and_never_the_old_file` | 1 passed |
| AC-4 | The estimate is $4.16 | `$PY -m modal_profiling.run_plan --embed-ext --budget-usd 15 --dry-run \| head -1` | `plan embed-ext: $4.16 ...` |
| AC-5 | `--embed-ext` refuses every other mode (`--tierc`, `--b18a`, `--topup`, `--pilot`, `--gpus`, ...) before they run, defaults to its single session (no `--session` needed) and refuses `--session 2` | `PT tests/test_embed_ext.py::test_embed_ext_runs_alone tests/test_embed_ext.py::test_embed_ext_defaults_to_its_single_session_and_refuses_another` | 2 passed |
| AC-6 | The builder on the 2026-12-25 file at k = 1 reproduces the shipped `embed-bge-m3` entry exactly; at k = 8 that file reaches only B = 1, 2, 4 | `PT tests/test_embed_ext.py::test_builder_on_the_old_file_at_k1_reproduces_the_shipped_entry tests/test_embed_ext.py::test_old_file_cannot_reach_batch_32_at_k_8` | 2 passed |
| AC-7 | On a synthetic file with P <= 256 measured on every container, k = 1, 2, 4, 8 each give keys 1, 2, 4, 8, 16, 32 and the same non-blocking constant; one container stopping at 128 limits k = 8 to B <= 16; the CLI never writes the default profiles file | `PT tests/test_embed_ext.py::test_k8_reaches_batch_32_when_every_container_measured_256 tests/test_embed_ext.py::test_a_container_stopped_at_128_limits_k8 tests/test_embed_ext.py::test_builder_cli_never_writes_the_default_profiles_file` | 3 passed |
| AC-14 | Default plans and the registered tier (c) and B1.8a plans equal the merge base's (grids, estimates); a default dry run sets no extension variable; `--embed-ext` refuses `--tierc`, `--b18a`, `--topup` | `PT tests/test_embed_ext.py::test_default_plans_keep_the_2026_12_25_embedder_grids_and_estimates tests/test_embed_ext.py::test_registered_plans_and_every_default_grid_equal_the_merge_base tests/test_embed_ext.py::test_default_dry_run_sets_no_extension_grid tests/test_embed_ext.py::test_embed_ext_runs_alone` | 4 passed |
| AC-8 | The total cap is unchanged | `grep -c '^SESSION_CAP_USD, TOTAL_CAP_USD = 15.0, 210.0' modal_profiling/specs.py` | `1` |
| AC-9 | Registered: one Deviations row added, none edited | `git diff origin/v2-integrate -- docs/v2/preregistration.md \| grep -c '^+\| '` and `git diff origin/v2-integrate -- docs/v2/preregistration.md \| grep -c '^-\| '` | `1` and `0` |
| AC-10 | Frozen files untouched | `git diff --name-only origin/v2-integrate -- data/measured/bge-m3.json data/v2/profiles_rebuilt.json analysis/v2_report.py modal_profiling/specs.py modal_profiling/runner.py modal_profiling/profile_modal.py` | empty |
| AC-15 | `--resume` runs only the missing containers (planned minus stored non-aborted; an aborted one is replaced), books the session's earlier spend off the budget, runs nothing when complete; a resumed full-grid container leaves the common-P table intact | `PT tests/test_embed_ext.py::test_resume_runs_only_the_missing_containers_of_a_partly_finished_gpu tests/test_embed_ext.py::test_resume_of_a_complete_run_runs_nothing tests/test_embed_ext.py::test_a_resumed_full_grid_container_leaves_the_common_p_table_intact tests/test_embed_ext.py::test_embed_ext_resume_skips_finished_gpus` | 4 passed |
| AC-16 | The candidate file's `_meta` records the real source file and its sha256 (`source_dir`, `source_sha256`) | `PT tests/test_embed_ext.py::test_meta_records_the_actual_file_and_its_sha256` | 1 passed |
| AC-11 | Full suite | `PT` | 0 failed; name the command and the counts in the PR |
| AC-12 | After the sweep (controller): all five GPUs hold their planned containers, none flagged `aborted`, each reaching P = 256 | `$PY -c "import json;d=json.load(open('data/measured/bge_m3_ext/bge-m3.json'));print({g:(len(v['containers']),sum(bool(c.get('aborted')) for c in v['containers']),min(max(map(int,c['shapes']['512']['points'])) for c in v['containers'])) for g,v in d['gpus'].items()})"` | `{'T4': (3, 0, 256), 'L4': (3, 0, 256), 'A10': (3, 0, 256), 'L40S': (5, 0, 256), 'A100-40GB': (5, 0, 256)}`; a replaced aborted container makes a count above the planned one: report it; a GPU whose slowest point passes the 90 s ascent stop is reported, not hidden |
| AC-13 | After the sweep (controller): candidates built, all four with 5 GPUs | `$PY -m modal_profiling.build_profiles --embed-ext && $PY -c "import json;d=json.load(open('data/v2/profiles_embed_ext.json'));print({k:(len(v['gpus']),sorted(v['skipped_gpus'])) for k,v in d.items() if k!='_meta'})"` | five GPUs per candidate, no skipped GPU, or the skips named in the report |

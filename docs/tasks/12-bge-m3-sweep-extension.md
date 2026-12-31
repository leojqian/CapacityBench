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
- **Gate: not before spec 10's rule is registered.** Spec 10 (`docs/tasks/10-frozen-v2.md`) fixes the rule that chooses among the candidates, and its rule code `analysis/profile_settings.py`, in a docs-and-rule PR (branch `task-10-spec`). That PR's merge commit S10 must be on `origin/v2-integrate` and pushed before the sweep starts: `git fetch origin && git merge-base --is-ancestor "$S10" origin/v2-integrate && test -f <(git show origin/v2-integrate:docs/tasks/10-frozen-v2.md)` must succeed. Spec 10 compares the sweep's own time stamps (the Modal container IDs and the spend-ledger session start) with S10's push time. If any predates it, spec 10 takes its fallback fourth profile (rerank-qwen3-deep without T4), whatever the data shows.
- If the sweep stops early, the controller runs `python -m modal_profiling.run_plan --embed-ext --budget-usd 6.5 --resume` once, within this budget. Whatever exists after that is final.
- The command the controller runs, once, after review and after the gate: `python -m modal_profiling.run_plan --embed-ext --budget-usd 6.5 --session 1`, then `bash scripts/modal_teardown.sh && modal app list`.

## Acceptance criteria

`PT='env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider'`, with `PY` the project venv's Python.

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-1 | Container 1 sweeps the full grid to 256, the others the 9 powers of two 1..256; rerankers unchanged | `$PT tests/test_embed_ext.py -k grids` and `$PT tests/test_modal_profiling.py -k embedder_sweep` | 2 passed, 0 failed |
| AC-2 | The plan is bge-m3 sweeps only, on 5 GPUs, with counts 3, 3, 3, 5, 5 equal to the 2026-12-25 file's | `$PT tests/test_embed_ext.py -k plan_matches` | 1 passed |
| AC-3 | The dry run prints the estimate and 5 `modal run` commands, all with `--out-dir` ending `bge_m3_ext` and `CB_LEDGER` set, and leaves `data/measured/bge-m3.json` byte-identical | `$PT tests/test_embed_ext.py -k dry_run` | 1 passed |
| AC-4 | The estimate is $4.16 | `$PY -m modal_profiling.run_plan --embed-ext --budget-usd 15 --dry-run \| head -1` | `plan embed-ext: $4.16 ...` |
| AC-5 | `--embed-ext` refuses other modes; `--resume` skips finished GPUs | `$PT tests/test_embed_ext.py -k "runs_alone or resume"` | 2 passed |
| AC-6 | The builder on the 2026-12-25 file at k = 1 reproduces the shipped `embed-bge-m3` entry exactly; at k = 8 that file reaches only B = 1, 2, 4 | `$PT tests/test_embed_ext.py -k "builder_on_the_old or old_file_cannot"` | 2 passed |
| AC-7 | On a synthetic file with P <= 256 measured on every container, k = 1, 2, 4, 8 each give keys 1, 2, 4, 8, 16, 32 and the same non-blocking constant; one container stopping at 128 limits k = 8 to B <= 16 | `$PT tests/test_embed_ext.py -k "k8 or 128 or cli"` | 3 passed |
| AC-14 | Default plans and the registered tier (c) and B1.8a plans equal the merge base's (grids, estimates); `--embed-ext` refuses `--tierc`, `--b18a`, `--topup` | `$PT tests/test_embed_ext.py -k "default or registered or runs_alone"` | 5 passed |
| AC-8 | The total cap is unchanged | `grep -c '^SESSION_CAP_USD, TOTAL_CAP_USD = 15.0, 210.0' modal_profiling/specs.py` | `1` |
| AC-9 | Registered: one Deviations row added, none edited | `git diff origin/v2-integrate -- docs/v2/preregistration.md \| grep -c '^+| '` and `... \| grep -c '^-| '` | `1` and `0` |
| AC-10 | Frozen files untouched | `git diff --name-only origin/v2-integrate -- data/measured/bge-m3.json data/v2/profiles_rebuilt.json analysis/v2_report.py modal_profiling/specs.py` | empty |
| AC-11 | Full suite | `$PT` | 0 failed; name the command and the counts in the PR |
| AC-12 | After the sweep (controller): all five GPUs hold their planned containers, none flagged `aborted`, each reaching P = 256 | `$PY -c "import json;d=json.load(open('data/measured/bge_m3_ext/bge-m3.json'));print({g:(len(v['containers']),sum(bool(c.get('aborted')) for c in v['containers']),min(max(map(int,c['shapes']['512']['points'])) for c in v['containers'])) for g,v in d['gpus'].items()})"` | `{'T4': (3, 0, 256), 'L4': (3, 0, 256), 'A10': (3, 0, 256), 'L40S': (5, 0, 256), 'A100-40GB': (5, 0, 256)}`; a GPU whose slowest point passes the 90 s ascent stop is reported, not hidden |
| AC-13 | After the sweep (controller): candidates built, all four with 5 GPUs | `$PY -m modal_profiling.build_profiles --embed-ext && $PY -c "import json;d=json.load(open('data/v2/profiles_embed_ext.json'));print({k:(len(v['gpus']),sorted(v['skipped_gpus'])) for k,v in d.items() if k!='_meta'})"` | five GPUs per candidate, no skipped GPU, or the skips named in the report |

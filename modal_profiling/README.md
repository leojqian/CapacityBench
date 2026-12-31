# Modal profile-measurement harness

Measures real latency-vs-batch curves, per-call overhead, O3 overhead overlap and cold starts for the v2 service
profiles, then builds `data/v2/profiles_measured.json`. **Nothing here has been run on Modal.** Every command
below spends money; the owner approves that separately.

## Files

| File | Role |
|---|---|
| `specs.py` | Models (pinned HF revisions), GPUs, list prices, protocol constants. Also mounted into the container. |
| `plan.py` | Plan, cost estimator, `BudgetGuard` (session $15 / total $210), O3 verdict. No Modal import. |
| `abort.py` | The mechanical abort rules (O1 range, container spread, validation, A100 scheduling, teardown). |
| `validate.py` | Tier-1 validation: Poisson arrivals, one-container batching simulation, B1.8 checks (TOST, PIT), the paired log-ratio test over k runs, probe statistics. Pure numpy. |
| `profile_modal.py` | Modal app: `Sweeper` (latency sweep), `Cold`, `Overlap` (O1/O2/O3), `Fixed` (validation target); entrypoints `sweep`, `cold`, `o3`, `validate`. One process per (GPU, model) via `CB_GPU` / `CB_MODEL`. |
| `runner.py`, `run_plan.py` | Driver: estimate, budget guard, runs the `modal run` commands, always calls `scripts/modal_teardown.sh`. |
| `build_profiles.py` | Converter: `data/measured/<model>.json` to `data/v2/profiles_measured.json`. |
| `measure_gpus.py` | The old bge-small harness, unchanged. |

Resources are explicit: `cpu=2, memory=8192` on every measurement function, default region (not pinned). The task
text must state the same request. Billed price per second = GPU list + 2 cores x 0.0000131 + 8 GiB x 0.00000222.

## Setup

```bash
uv pip install --python .venv/bin/python -e '.[modal]'   # modal>=1.0
modal token set ...                                        # owner's workspace; never commit tokens
```

## Commands

Always dry-run first. `--budget-usd` is mandatory and capped at 15 (the session rule). Every spending path writes to
`data/measured/spend_ledger.json` under a file lock (the driver once per session, a hand-run entrypoint itself), and the
$110 total is checked against it. Each item's budget is cut to what the session has left.

```bash
python -m modal_profiling.run_plan --pilot --budget-usd 6 --dry-run     # prints estimate + exact modal commands
python -m modal_profiling.run_plan --budget-usd 15 --dry-run            # lists the packed sessions

# 1. pilot: T4 + A100-40GB, primary model, 2 containers each (first with the dense pass), 5 cold starts, O1-O3,
#    validation. O3 runs first for each GPU. Estimate $5.15; run it with --budget-usd 6 (a cap, not the estimate)
python -m modal_profiling.run_plan --pilot --budget-usd 6

# 2. full run: estimate $36.55, packed into 3 sessions of <= $15 (the project total is $110)
python -m modal_profiling.run_plan --budget-usd 15 --session 1          # T4, L4, A10, start of L40S ($11.95)
python -m modal_profiling.run_plan --budget-usd 15 --session 2          # rest of L40S, start of A100-40GB ($11.74)
python -m modal_profiling.run_plan --budget-usd 15 --session 3          # rest of A100-40GB ($12.67)

# bge-m3 extension (spec 12): only the bge-m3 sweep at P <= 256 on all 5 GPUs (T4, L4, A10 3 containers; L40S, A100-40GB 5),
# written to data/measured/bge_m3_ext/bge-m3.json (never data/measured/bge-m3.json); estimate $4.16, one session
python -m modal_profiling.run_plan --embed-ext --budget-usd 15 --dry-run
python -m modal_profiling.build_profiles --embed-ext      # candidates embed-bge-m3-k1/2/4/8 -> data/v2/profiles_embed_ext.json

# optional extras (off by default)
python -m modal_profiling.run_plan --budget-usd 15 --h100 --session 4   # adds H100, about +$14.2 (counts toward the $110 total)
python -m modal_profiling.run_plan --budget-usd 15 --pinned-control     # one us-east control (T4 sweep + O1/O3, 1.75x), about +$1.0
```

Before each `validate` step the driver builds the profile file in-process from the measured records. If that cannot be
built (for example an unsaturated O3 left no blocking estimate), the step is skipped, the reason is appended to
`data/measured/skipped_steps.json`, and the run continues so the next GPU still gets measured.

Each plan item is one `modal run` process. You may run one by hand (it logs its own spend to the ledger); do not run two
sessions in parallel, because `scripts/modal_teardown.sh` stops every `capacitybench*` app:

```bash
CB_GPU=L4 CB_MODEL=bge-reranker-v2-m3 modal run modal_profiling/profile_modal.py::sweep --budget-usd 4 --containers 3 --dense
CB_GPU=L4 CB_MODEL=bge-reranker-v2-m3 modal run modal_profiling/profile_modal.py::cold --budget-usd 1 --samples 5 --session 1   # run again later with --session 2
CB_GPU=L4 CB_MODEL=bge-reranker-v2-m3 modal run modal_profiling/profile_modal.py::o3 --budget-usd 1        # O1 + O2 + O3

bash scripts/modal_teardown.sh && modal app list   # the driver does this itself, then checks `modal app list --json`
```

Build the profiles (offline, no Modal):

```bash
python -m modal_profiling.build_profiles --fold-overhead auto   # auto | always | never
```

Output `data/v2/profiles_measured.json` has `rerank-std` (k=20 x 256), `rerank-deep` (k=50 x 512), the same two for
Qwen3-Reranker, and `embed-bge-m3` (one 512-token passage per call). `data/profiles.json` and `data/v2/profiles.json` are not touched.

## Protocol as implemented

- fp16, SDPA attention, no `torch.compile`; weights baked into the image at the pinned revision; torch 2.6.0, transformers 4.51.3.
- Test text is about tokens+16 tokens per passage (asserted against the tokenizer), not thousands of words, so tokenisation costs what real text costs.
- Settings reach containers through `modal.Secret.from_dict` (model, GPU, O3 shape) and the sweep spec; each container reports `model_key`/`hf_id`/`revision` and the driver rejects a record for the wrong model.
- Handler micro-batching: pairs are processed in micro-batches of the largest power of two within `2048 tokens per GiB of GPU memory`, so B=32 never runs out of memory and `max_batch` stays 32 (recorded per container as `micro_batch_pairs`). Ruling: sized from GPU memory, not from a measured saturation point (no extra calibration run).
- Time per point: the whole handler (tokenise, micro-batched forward, CUDA sync, copy back) and, on every 10th repetition, GPU-only on pre-tokenised inputs. Warm-up: at least 20 iterations and 2 s. Timed: at least 300 repetitions and 10 s. Each point is capped at 60 s (slow points get fewer reps; n is stored). Median, p90, p99, IQR, n stored, plus raw handler samples. A container that hits its deadline keeps its measured points, flagged `aborted`.
- Latency is a function of pairs per forward pass P = B x k, measured at 256 and 512 padded tokens (20-token query). Container 1: powers of two to 256 plus every B x k, plus the dense B=1..32 at k=20, 256 tokens (primary model; matches rerank-std so interpolation error is checked). Other containers: only the B x k points behind the table keys. Points are shuffled per container; an ascent probe stops at OOM or a 90 s median. bge-m3 is swept at 512 tokens. The 2026-12-25 run (`data/measured/bge-m3.json`) used P <= 64 on container 1 and only the rerankers' B x k points on the others (common maximum 50 pairs); the extension run (`--embed-ext`, spec 12) uses P <= 256 on every container (`plan.EMBED_EXT_MAX_P`; `plan.EMBED_MAX_P` stays 64 for every other plan): container 1 the full grid up to 256, the others the embedder's own table points B x k, k in 1, 2, 4, 8 (powers of two 1..256).
- Containers: 5 on A100-40GB and L40S (likely oracle GPUs), 3 elsewhere; `nvidia-smi` identity, clocks, power limit before and after.
- Cold start: `min_containers=0`, `scaledown_window=2`, 30 s wait before each sample, new container id asserted, snapshots off; `cold_ms = t_loaded - t0`.
- O1: no-op round trip with realistic payloads (0, 40 KB, 100 KB), 50 warm-up + 500 calls each, from the local client (sequential, under 1 Mbit/s; the client location is recorded as `client_o1`). O2 (per-request overhead at batch 1, 4, 16, 32) and the O3 saturation phase need 30-130 Mbit/s of upload with 40 KB bodies, so they run inside Modal: a CPU-only function (`o2_o3_driver`, 4 cores, 4 GiB, `timeout=1800`, `min_containers=0`) calls the GPU classes of the same app and returns the measurements (`client_o2_o3` provenance: Modal region/cloud). The tier-1 validation load runs the same way (`validation_driver`). The CPU function's cost is booked in the ledger (CPU price x duration) and included in the estimate. The achieved `upload_mbit_s` is stored with O3. O3: `max_containers=1`, batch 32, 128 threads, 60 s, k=1 (Ruling: at k=20 the handler is seconds long and 90 ms of overhead is below the noise), each call carrying a realistic 40 KB request body. Throughput counts only completions inside the window (first 5 s and the drain tail excluded); `blocking_ms` is the median idle gap between consecutive full batches measured inside the container (needs >= 90% full batches, else verdict `unsaturated` and no table).
- Converter: median across containers per P (only P measured by all containers), PAV to non-decreasing, linear interpolation in P at B x k, `overhead_blocking_ms` added to the table, `overhead_nonblocking_ms` NOT added but exposed on each GPU entry and in provenance (render and generator are unchanged here; a later change subtracts it from the graded p95 target). Price = GPU + 2 cores + 8 GiB. p90 and slowest-container tables in `sensitivity`. Interpolation error from the dense pass in provenance.
- Tier-1 validation (not run): one fixed container, `max_batch_size=16`, `wait_ms=10`, rerank-std shape, open-loop Poisson at 50% and 80% of capacity for 120 s each; simulated p95 (this folder's one-container simulation over the built table) must be within +-10% of the measured client p95.

## Abort rules (enforced in code)

$15 per session and $210 in total (ledger; the B1.8a validation's own $60 cap, planned runs, replacements and any top-up, bounds the top-up decision in `validate.topup_plan`); stop if O1 median is outside 50-150 ms or its IQR exceeds 30 ms; if the spread across containers (B=16, k=20) exceeds 25%; if validation conditions on 2 or more GPUs are NONEQUIV (B1.8a; legacy records: the old point rule); if A100-40GB cannot be scheduled (the container does not report `started` within 15 min, twice; the entrypoint prints `CB_SCHEDULE_TIMEOUT=1`, and any other failure is reported with its real output; record the A100-80GB substitution); if teardown fails: the script fails, or our own `modal app list --json` still shows a running `capacitybench*` app.

## Cost estimate (Modal list prices; GPU-seconds x price, includes cpu/memory)

Estimator inputs: 60 s boot per container, analytic forward time at 22% of fp16 peak, points above the 90 s ceiling skipped, 60 s cap per point. With the spec timing (at least 300 reps and 10 s per point) every point costs at least 12 s, so the full plan is far above the design report's about $23. It is an estimate; the guard enforces the real cap from measured container seconds. Retries are not included.

| GPU | containers | billed $/s | sweeps | cold starts (10 x 3 models) | O1-O3 | validation | total |
|---|---|---|---|---|---|---|---|
| T4 | 3 | 0.00019396 | $2.69 | $0.15 | $0.12 | $0.09 | $3.04 |
| L4 | 3 | 0.00024996 | $3.33 | $0.19 | $0.15 | $0.11 | $3.78 |
| A10 | 3 | 0.00031896 | $4.24 | $0.24 | $0.19 | $0.13 | $4.80 |
| L40S | 5 | 0.00059696 | $10.70 | $0.45 | $0.33 | $0.22 | $11.71 |
| A100-40GB | 5 | 0.00065196 | $11.94 | $0.49 | $0.36 | $0.24 | $13.03 |
| **Full plan** | | | $32.90 | $1.51 | $1.16 | $0.79 | **$36.35** (3 sessions: $11.95 + $11.74 + $12.67) |
| **Pilot (T4 + A100-40GB, 2 containers each)** | | | | | | | **$5.15** (run with `--budget-usd 6`) |
| H100 (optional `--h100`) | 3 | 0.00123596 | | | | | +$14.2 |
| Pinned us-east control (optional) | 1 | 1.75x | | | | | +$1.02 |

Ways to bring the full plan down if needed: 3 instead of 5 containers on L40S/A100 (about -$7), or fewer models on the non-primary sweeps.

## Pilot findings (2026-12-23, first partial run; ledger $1.6244, session "pilot")

- T4 O3, sweep (2 containers) and cold starts completed; the A100 O3 completed (verdict `blocks`, 247 rps). The run then
  aborted on the O1 IQR rule: the local-client O1 IQR was 81 ms on the A100 (17.6 ms on the T4), which is home-network
  jitter. O1 is now measured from inside Modal (`o2_o3_driver`, 500 sequential no-op calls with the 40 KB body) and that value
  drives the abort rule, the blocking clip and the converter. The spec asks for a co-located (us-east) client, which the
  in-Modal driver approximates, so the in-Modal O1 is the end-to-end overhead we want; the local O1 is stored as `o1_local`
  for information. Because the earlier T4 O3 record has only a local O1, `--resume` re-runs it.
- T4 container 1 (region eu-west) hit its in-container deadline at 3314 s and is flagged `aborted` (its measured points are
  kept); container 2 ran in ap-southeast and finished in 1881 s. Containers land in different regions (default region is not
  pinned). The first container carries the full grid plus the dense pass, which is what takes too long on a T4. Options for
  the full plan, none applied yet: put the dense pass in its own container, shrink the T4 grid (fewer points above 160 pairs,
  where latency is multiple seconds), or raise the item budget and Modal timeout for slow GPUs.

Resume: `python -m modal_profiling.run_plan --pilot --budget-usd 6 --resume` skips items whose records are complete (the
session total carries over from the ledger: a $6 cap includes the $1.6244 already spent).

## Known limits

- The harness is untested against real Modal: unit tests mock Modal entirely. Expect to fix small API details in the pilot (notably `Dict.ephemeral()` passed to a spawned call, the module being imported by the image-build step, and `single_use_containers` giving a fresh container per call). Each batched class has exactly one batched method, per the Modal docs.
- Container identity relies on `MODAL_TASK_ID` / `MODAL_REGION` / `MODAL_CLOUD_PROVIDER`; sequential single-use containers may share a host (GPU UUIDs are recorded).
- Billing start for a cold start (boot vs `@modal.enter`) is not documented; the estimate assumes it all bills.
- The client for O1-O3 and validation is wherever `modal run` executes; overhead is for that client location (the pinned control only pins the container).

### Round 5 additions

- **Hard session cap.** `o3`, `cold` and `validate` steps whose estimate exceeds what is left of the session are skipped and recorded in `data/measured/skipped_steps.json` (they spend their full cost whatever budget they are given). Each sweep's budget has 2 x 300 s of GPU time held back for deadline overrun, so ledger + new spend stays under the cap.
- **O1 source.** O1 is measured in the same driver call sequence as O3, on a separate no-op container (`O1Noop`). A no-op through `O3Score` itself would add its 100 ms `wait_ms` and a batched class cannot hold a second method. `container_id` and `region` are recorded for every O1, O2, O3 and validation response, and the O3 record carries `region_mismatch` (O1 region differs from the scorer's region). Read the O1 number with that flag.
- **Converter.** Blocking overhead is the unclipped in-container gap between full batches. Non-blocking is `max(0, O1 - gap)`.
- **`--pin-overhead-region REGION`** (default off). Pins the O1/O2/O3 GPU classes, the CPU drivers and the validation classes to REGION, never the sweep or cold-start classes. Billed at Modal's regional multiplier (docs: broad region such as `us` 1.15x, narrow such as `us-east` 1.75x). With it, the O1 abort uses IQR > 30 ms or median outside 5-300 ms; unpinned keeps 50-150 ms.
- **Known gap (T4 dense container).** The aborted dense T4 container (deadline hit at 3,314 s) lacks the rerank-std points at B = 2, 4 and 32 (P = 40, 80, 640); 23 of 32 dense points. Those keys are interpolated from points both containers share, and `interp_error` is `None`. The spread between the two T4 containers is 16%, under the 25% limit. Accepted for the pilot.

### Round 6: region experiment (owner cap $1, ledger session "region-exp")

```
python -m modal_profiling.run_plan --region-exp --budget-usd 1 --dry-run   # estimate and commands, runs nothing
python -m modal_profiling.run_plan --region-exp --budget-usd 1             # after review; teardown runs at the end
```

- **Gap probe (`::gap`, CPU only, about $0.09).** Four `@modal.batched` no-op classes (us-east / us-west x wait_ms 10 / 100), driver in us-east, payload about 100 B or 40 KB: 8 cells, 60 s each, 192 closed-loop callers. The in-container gap between consecutive full batches (median, IQR, `full_frac`, saturated flag), container ids and regions are written to `data/measured/gap_probe.json`. A cell the driver cannot saturate is flagged, not hidden.
- **T4 in us-east (about $0.26 + $0.23).** `o3` and `validate` with every overhead, driver and validation class pinned to `us-east` (1.75x booked). Sweep and cold-start classes are never pinned.
- **Per-host validation.** The `Fixed` container times the table keys B = 1, 2, 4, 8, 16 (k = 20, 256 tokens) on its own GPU at start-up and returns per-batch timestamps. The simulation uses that host's table plus the blocking overhead and loads of 50% / 80% of that host's capacity; `ok` and `rel_error` refer to it. The same arrivals are also simulated against the median table (`median_table`) and `host_vs_median_ratio` gives the host variance.
- **Converter fix.** `build_validation_profiles` no longer rebuilds `data/v2/profiles_measured.json` for the GPU being validated only; it merges every measured GPU, and a GPU with an unusable overhead is listed under `skipped_gpus` instead of dropping the others.
- Validation abort checks read the family verdict per GPU (`validate.gpu_verdicts`, see below); point-rule runs stay in the file as evidence.

Round 7 changes to the region experiment: the probe handler sleeps 150 ms (`GAP_HANDLER_MS`) so one driver can saturate a co-located class; each cell stores `capacity_rps` = batch / (handler + gap), `achieved_over_capacity` and `client_limited` (not saturated, or below 90% of capacity). The gap classes use `cpu=2`. `--region-exp` writes to `data/measured/region_exp/` (seeded with a copy of the baseline measurement files) and builds its own `region_exp/profiles_measured.json`; the tracked baseline `bge-reranker-v2-m3.json` and `data/v2/profiles_measured.json` are not touched. The spend ledger stays the shared `data/measured/spend_ledger.json` (passed to the entrypoints as `CB_LEDGER`).

### Round H: schedule limits, billing clocks, wall limits, logs, validate-only

- **Schedule limit (600 s)** on the first call to every GPU container (O1Noop warm-up, O2 and O3 servers, Fixed, Cold) via `first_call`, with the same `CB_SCHEDULE_TIMEOUT=1` marker as the sweep rule. A timeout books only the CPU driver time actually used.
- **Queue time is not billed:** GPU clocks start when the first call returns (o3) or from the container's own start (`Fixed.t_enter`, validate). `BOOT_S` allowances stay.
- **Wall limit per step** (`runner.item_wall_limit_s`): queue allowance + step budget at the worst-case rate; a child that exceeds it is killed and the step budget is booked (worst case).
- **Logs:** every child's stdout+stderr goes to `<out_dir>/logs/<plan>-<kind>-<gpu>-<n>.log`.
- **`--validate-only GPU`:** one validate step (GPU classes in the broad region `us`, 1.15x). The entrypoint first calls the GPU container to learn its region, then runs the CPU driver in that region (`validation_driver_east` / `_west`, otherwise the pinned default); `gpu_region`, `driver_region` and `gpu_driver_mismatch` are recorded. Writes to `data/measured/region_exp/`, shared ledger.

```
python -m modal_profiling.run_plan --validate-only T4 --budget-usd 0.5 --dry-run
```

### B1.8 validation, the paired test over k runs, and the probes

- **Offline B1.8 report (read only, $0).** `python -m modal_profiling.validate --b18 data/measured/bge-reranker-v2-m3.json` re-judges every us-west validation entry that kept its batch records: the mechanism check (TOST), the PIT values and their family KS rule, the old point rule, and the out-of-sample gap report.
- **Paired log ratio per run** (`validate.paired_log_ratio`). The simulator replays the run's own arrival trace (the stored `requests`, else the seeded schedule rebuilt from the record's own rate, seed and `duration_s`; records without `duration_s` are 120 s runs, labelled `reconstructed`). It uses the host's in-run handler table and gap after the 60 s warm-up, and the mean p95 over 200 jitter replications. The result is log(sim p95 / measured p95) over the requests arriving after warm-up, with a within-run SE from a paired 10 s block bootstrap (2000 resamples, seed 0). A window under 60 s after warm-up raises; a FIFO reconstruction infeasible by more than 2 ms is flagged `excluded` with a reason.
- **Family verdict per GPU** (`validate.equivalence_over_runs`, `validate.gpu_verdicts`). TOST on the mean log ratio over k runs: a 90% t interval on k - 1 df inside [log 0.90, log 1.10]. Fewer than 3 usable runs is `not_testable`. The result also gives the between-run SD and the P(pass) curve at true ratios 0.85 to 1.15. The test runs per condition (GPU, load, host region; `validate.condition_verdicts`), with one value per host (entries of the same container are averaged). A GPU fails if any condition fails and passes only if every condition passes; otherwise it is `None`. A single run's `ok` is `None` (not decided per run) and `ok_point` keeps the old point check. The validation abort rule fires on GPUs whose verdict is a fail (`None` never aborts), and when the latest run has a `b18_error` or was excluded from the paired test. Each new run draws a fresh arrival seed, `derive_seed("validate", "run", run_index)`, and stores `run_index` and `duration_s`; the earlier runs used seed 7.
- **Probes (CPU only, need the owner's go-ahead).** `--probe inputplane` (about $0.02) logs in-container arrival times under a 50 req/s Poisson client and writes `region_exp/inputplane_probe.json`; `--probe wait` (about $0.05) alternates wait_ms 10 / 100 blocks and writes `region_exp/wait_probe.json`. Both use the shared ledger.

```
python -m modal_profiling.run_plan --probe inputplane --budget-usd 0.1 --dry-run
python -m modal_profiling.run_plan --probe wait --budget-usd 0.1 --dry-run
```

### B1.8a validation run: the owner's run sheet

`specs.B18A_READY` is True since 2026-12-26 (the owner's step, in a reviewed commit that names the commits closing
each prerequisite; preregistration item 7). The dry runs only read files and cost nothing; a real run spends. Running the planned design then needs the owner's
go-ahead at $37.40. That go-ahead also covers the planned stage's replacements, each at its booked price-sheet cost
(1700 billed seconds), within the $60 cap (owner decision, 2026-12-26). Sessions do not pause before a replacement.

**Restart (B1.8a addendum 3, 2026-12-26).** The first 13 containers are a pilot. Their records live in
`data/measured/b18a_pilot.json`, outside every verdict, and their $11.66 still counts against the $60 cap. The restart
runs the planned count again with exact attribution (each row names its batch) and new seeds (round tag `r2`). It
needs the owner's go-ahead at $37.40. The runner refuses a pending B1.8a record without exact attribution in the
measured file.

- **Every validation run goes through `run_plan --b18a`.** The manual
  `modal run modal_profiling/profile_modal.py::validate --container-index N` entrypoint is for debugging only. A manual
  run whose probe finds the wrong GPU records no exclusion, so `run_plan` would retry that index instead of replacing it.
- **The per-session budget to pass is 15** (the $15 session cap). There is no `--session N`: a session runs items in the
  registered order (T4, L4, L40S, A100-40GB, A10 in each round) and ends at the first item it cannot afford. Run it
  again for the next session.
- **After each session, run `bash scripts/modal_teardown.sh && modal app list`.** `run_plan` also does this itself
  and checks `modal app list --json`. Only one B1.8a session may run at a time on a measured dir (a session lock next
  to the measured file).
- **Each top-up needs its own owner go-ahead,** at the cost the stored decision shows. That go-ahead covers the
  top-up's replacements, within the $60 cap.

```bash
# 0. dry run ($0): the items left (replacements included), their estimate, the B1.8a spend so far and the headroom
#    under the $60 cap. It exits 1 and prints the reason when a stop is stored.
python -m modal_profiling.run_plan --b18a --budget-usd 15 --dry-run

# 1. the planned stage: run once per session until it prints "B1.8a queue empty"
python -m modal_profiling.run_plan --b18a --budget-usd 15
bash scripts/modal_teardown.sh && modal app list

# 2. read the stored top-up decision and its cost ($0). The session that empties the queue stores it once and logs
#    "B1.8a top-up decided: $X". A stored decision that does not run means there is no top-up and the run is
#    complete. No stored decision once the queue is empty means the decision is not due yet: topup_plan returned
#    decided False because conditions are still pending. The run is not finished, so check the dry run and the
#    stored conditions before going on.
python -m modal_profiling.run_plan --b18a --topup --budget-usd 15 --dry-run
python -c "import json; print(json.dumps(json.load(open('data/measured/bge-reranker-v2-m3.json')).get('b18a_topup'), indent=1))"

# 3. only after the owner's go-ahead at that cost: run once per session until it prints "B1.8a queue empty"
python -m modal_profiling.run_plan --b18a --topup --budget-usd 15
bash scripts/modal_teardown.sh && modal app list
```

**Expected cost.** The planned design costs $37.40 at the price sheet: 32 containers (T4 13, L4 6, A10 5, L40S 4,
A100-40GB 4) of 1700 billed seconds each. The total is at most $60 including replacements and the top-up, and the
planned stage takes at least 3 sessions. The rehearsal (`tests/test_b18a_rehearsal.py`) ran the planned stage in 3
sessions and an 8-container L40S top-up in 2 more.

Before each item the $60 cap check adds two amounts: the B1.8a spend so far and the next item's booked price-sheet cost (`Item.cost_usd()`, 1700 billed seconds). The B1.8a spend so far is the larger of the billed amount in the ledger and
the booked cost of every container with stored phase records, plus this session's spend; each charge reaches the
ledger as it is made. Only the next item is counted at its booked cost. That item may bill up to its own budget, min(15, 1.5 x cost + $0.05), so the last item can push billed
spend past $60 by about 0.5 x its cost + $0.05 (A100-40GB: about $1.11). With the ledger at $46.50, the $110 project total leaves $63.50, so the $60 cap binds first if no other Modal spend happens first (the echo
probe's $2.61 would bring the total cap into play).

**What a session can print.**
- `END of session at validate <GPU> container <n> ... run again for the next session`: that item did not fit what the
  session had left, so the next session starts with it.
- `... the project total cap binds`: no further session can run.
- A stop ends the B1.8a run for good: a `budget` stop at the $60 cap, two containers with analysis errors, NONEQUIV on
  2 or more GPUs, or 2 runtime failures in a session. The stop is stored in the measured file under `b18a_stop`, and
  every later command, the dry run included, refuses and prints it.
- After an exception, Ctrl-C, SIGTERM or SIGHUP (a closed terminal), the interrupted item's whole budget is booked as
  the worst case, the ledger is written and the teardown runs, with SIGTERM and SIGHUP ignored until it finishes.
  Every earlier item's charge is already in the ledger, and each ledger write is atomic.
  SIGKILL or a power loss skips all of that. The next session still counts every stored container at its booked
  cost, but the item in flight is counted only if its records were stored. The next run analyses whatever the child
  stored and runs the stop checks before it buys anything. It never buys a finished container again.

**Operating note.** Run each session inside `tmux` or `screen`, so a closed terminal does not end it. If a session ends
without printing "reported spend":
- check Modal's billing page;
- run `bash scripts/modal_teardown.sh` and `modal app list`.

The next session also counts stored containers at their booked cost.

### Tier (c) confirmatory run: the owner's run sheet

**Preconditions.**
- `TIERC_READY` is True only after Addendum 5 and its reviewed flip commit.
- The owner's go-ahead is at the exact dry-run cost.
- It runs on a later day than the calibration (B1.8a ran 2026-12-26 to 2026-12-28).

**Commands.**
```bash
# dry run ($0; works while not READY)
python -m modal_profiling.run_plan --tierc --budget-usd 15 --dry-run
# each session (the command starts caffeinate itself on macOS; keep AC power and the lid open)
caffeinate -dimsu python -m modal_profiling.run_plan --tierc --budget-usd 15
# after each session
bash scripts/modal_teardown.sh && modal app list
# only if the run is abandoned, or ended on an error that recorded no stop (see below)
python -m modal_profiling.runner --tierc-owner-stop "NOTE saying why"
```
Repeat the session until it prints `tier (c) queue empty` or a stop. Then run
`python -m analysis.tierc_analysis data/measured/tierc/bge-reranker-v2-m3.json --out data/v2/tierc_results.json`.
It refuses (exit 2, nothing written) until every GPU's pair containers are exhausted and all 8 B = 4 items have a
stored record, or a stop is stored. Always run through `run_plan`, never `modal run ... ::tierc` by hand.

**The owner stop (ruling R7).** If the run is abandoned, or ends on an error that recorded no stop and will not be fixed
and resumed (for example a model record mismatch, or "failed with no probe, region or GPU evidence"), the analysis
keeps refusing. Record an `owner` stop with `python -m modal_profiling.runner --tierc-owner-stop "NOTE"`. The note must say why. The stop is written to
the tier (c) measured file and is final. The command refuses if a stop is already stored. The analysis can then run, and
it marks each GPU not exhausted at the stop `stopped_short`, so none of that GPU's conditions is established.

**Session rules.**
- At least 5 sessions at $15, round-robin in the order T4, L4, L40S, A100-40GB, A10. The 8 B = 4 items run last.
- Aim for 04:00-12:40 UTC (the run prints a warning outside it). Run inside `tmux`.
- No other Modal spend from the first tier (c) session until the tier (c) analysis has run, including echo probe
  session 2 (ruling R23). Other spend could end tier (c) at the total cap, and a teardown from another session would
  kill a tier (c) child.
- If the preflight refuses (a live capacitybench app): check `modal app list` and make sure no other session is
  running. Only then run `bash scripts/modal_teardown.sh` by hand.
- The first session after the flip rebuilds the image layer that mounts `specs.py`, inside the first child's wall
  limit. The slack is enough; a slow first item is expected.

**What a session can print.**
- `END of session ...` (the session cap: run again).
- The stops, which are final: `budget` at the $110 tier (c) cap, `total_cap` at the $210 project cap, two
  `analysis_errors`, two `runtime_failures` in a session, or `owner` (recorded by the owner stop above). There is no
  NONEQUIV abort and no top-up.
- Exclusions are printed. No ratio, r or p95 comparison is printed during the run, and nobody reads the measured file
  for r before the analysis CLI.

**Expected cost.**
- Planned: $66.54 at the price sheet: 48 pair containers of 1700 s ($58.28), plus 8 B = 4 containers of 860 s ($8.26).
- The tier (c) cap is $110; the project cap is $210 (both raised from $77 and $180 by the owner on 2026-12-30, before any result; Deviations table).
- The last item may book past the cap by its item budget minus its cost: at most about $1.11 (an A100-40GB pair) or
  $1.10 (an A100-40GB B = 4 item).

**Files.** The tier (c) measured file is `data/measured/tierc/bge-reranker-v2-m3.json`, separate from the B1.8a file;
the ledger is shared under the session `tierc`. Lock, tmp and log files there are git-ignored.

**Known limits.**
- A manual Ctrl-C while a container's driver is running books nothing in the child entrypoint: its failure booking
  catches `Exception`, not `KeyboardInterrupt`. Under `run_plan` the parent books the item budget (the worst case) on
  interrupt, so always run through `run_plan`.
- The `budget`, `analysis_errors` and `runtime_failures` stops end the run that records them with a traceback. The
  next run prints `tier (c) is stopped: reason <reason>`. Only `total_cap` prints that line on the run that records it.
- If the model check fails after a driver returns, that run's records are lost (as in B1.8a), and the run stops.
- The session-lock and interrupt messages still say "B1.8a" during a tier (c) session. This is cosmetic.

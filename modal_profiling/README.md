# Modal profile-measurement harness

Measures real latency-vs-batch curves, per-call overhead, O3 overhead overlap and cold starts for the v2 service
profiles, then builds `data/v2/profiles_measured.json`. **Nothing here has been run on Modal.** Every command
below spends money; the owner approves that separately.

## Files

| File | Role |
|---|---|
| `specs.py` | Models (pinned HF revisions), GPUs, list prices, protocol constants. Also mounted into the container. |
| `plan.py` | Plan, cost estimator, `BudgetGuard` (session $15 / total $50), O3 verdict. No Modal import. |
| `abort.py` | The mechanical abort rules (O1 range, container spread, validation, A100 scheduling, teardown). |
| `validate.py` | Tier-1 validation helpers: Poisson arrivals, one-container batching simulation, p95 compare. |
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

Always dry-run first. `--budget-usd` is mandatory and capped at 15 (the session rule); the $50 total is enforced from
`data/measured/spend_ledger.json`, which every session appends to.

```bash
python -m modal_profiling.run_plan --pilot --budget-usd 4 --dry-run     # prints estimate + exact modal commands
python -m modal_profiling.run_plan --budget-usd 15 --dry-run            # lists the packed sessions

# 1. pilot: T4 + A100-40GB, primary model, 1 container + dense B=1..32 pass, 5 cold starts, O1-O3, validation. Estimate $2.30
python -m modal_profiling.run_plan --pilot --budget-usd 4

# 2. full run: the estimate ($20.68) exceeds one session, so it is packed into sessions of <= $15 each
python -m modal_profiling.run_plan --budget-usd 15 --session 1          # T4, L4, A10, part of L40S ($13.6)
python -m modal_profiling.run_plan --budget-usd 15 --session 2          # the rest ($7.1)

# optional extras (off by default)
python -m modal_profiling.run_plan --budget-usd 15 --h100 --session 3   # adds H100, about +$8.2
python -m modal_profiling.run_plan --budget-usd 15 --pinned-control     # one us-east control (T4 sweep + O1/O3, 1.75x), about +$0.6
```

Each plan item is one `modal run` process, so any piece can run alone, one GPU at a time or several GPUs in parallel
(results merge into `data/measured/<model>.json` under a file lock; pinned-control results go to `data/measured/pinned/`):

```bash
CB_GPU=L4 CB_MODEL=bge-reranker-v2-m3 modal run modal_profiling/profile_modal.py::sweep --budget-usd 4 --containers 3 --dense
CB_GPU=L4 CB_MODEL=bge-reranker-v2-m3 modal run modal_profiling/profile_modal.py::cold --budget-usd 1 --samples 5 --session 1   # run again later with --session 2
CB_GPU=L4 CB_MODEL=bge-reranker-v2-m3 modal run modal_profiling/profile_modal.py::o3 --budget-usd 1        # O1 + O2 + O3
# tier-1 validation needs the built profile file first (python -m modal_profiling.build_profiles)
CB_GPU=L4 CB_MODEL=bge-reranker-v2-m3 modal run modal_profiling/profile_modal.py::validate --budget-usd 1

bash scripts/modal_teardown.sh && modal app list   # the driver does this itself and aborts if it fails
```

Build the profiles (offline, no Modal):

```bash
python -m modal_profiling.build_profiles --fold-overhead auto   # auto | always | never
```

Output `data/v2/profiles_measured.json` has `rerank-std` (k=20 x 256), `rerank-deep` (k=50 x 512), the same two for
Qwen3-Reranker, and `embed-bge-m3` (one 512-token passage per call). `data/profiles.json` and `data/v2/profiles.json` are not touched.

## Protocol as implemented

- fp16, SDPA attention, no `torch.compile`; weights baked into the image at the pinned revision; torch 2.6.0, transformers 4.51.3.
- Handler micro-batching: pairs are processed in micro-batches of the largest power of two within `2048 tokens per GiB of GPU memory`, so B=32 never runs out of memory and `max_batch` stays 32 (recorded per container as `micro_batch_pairs`). Ruling: sized from GPU memory, not from a measured saturation point (no extra calibration run).
- Time per point: the whole handler (tokenise, micro-batched forward, CUDA sync, copy back) and, separately, GPU-only on pre-tokenised inputs. Warm-up: 20 iterations or 2 s. Timed: 300 repetitions or 10 s, whichever first (at least 3). Each point is capped at 60 s. Median, p90, p99, IQR, n stored, plus raw handler samples.
- Latency is a function of pairs per forward pass P = B x k, measured at 256 and 512 padded tokens (20-token query). Container 1: powers of two to 2048 plus every B x k, plus the dense B=1..32 at k=20, 512 tokens (primary model). Other containers: only the B x k points behind the table keys. Points are shuffled per container; an ascent probe stops at OOM or a 30 s median. bge-m3 is swept at 512 tokens, P <= 64.
- Containers: 5 on A100-40GB and L40S (likely oracle GPUs), 3 elsewhere; `nvidia-smi` identity, clocks, power limit before and after.
- Cold start: `min_containers=0`, `scaledown_window=2`, 30 s wait before each sample, new container id asserted, snapshots off; `cold_ms = t_loaded - t0`.
- O1: no-op round trip with realistic payloads (0, 40 KB, 100 KB). O2: per-request overhead at batch 1, 4, 16, 32. O3: `max_containers=1`, batch 32, 128 threads, 60 s; throughput vs 32/handler and 32/(handler+overhead). The O3 result gives a continuous `blocking_ms` (cycle time minus handler time, clipped to [0, O1]).
- Converter: median across containers per P (only P measured by all containers), PAV to non-decreasing, linear interpolation in P at B x k, `overhead_blocking_ms` added to the table, `overhead_nonblocking_ms` NOT added but exposed on each GPU entry and in provenance (render and generator are unchanged here; a later change subtracts it from the graded p95 target). Price = GPU + 2 cores + 8 GiB. p90 and slowest-container tables in `sensitivity`. Interpolation error from the dense pass in provenance.
- Tier-1 validation (script only, not run): one fixed container, `max_batch_size=16`, `wait_ms=10`, rerank-std shape, open-loop Poisson at 50% and 80% of capacity for 120 s each; simulated p95 (this folder's one-container simulation over the built table) must be within +-10% of the measured client p95.

## Abort rules (enforced in code)

$15 per session and $50 in total (ledger); stop if O1 median is outside 50-150 ms or its IQR exceeds 30 ms; if the spread across containers (B=16, k=20) exceeds 25%; if validation misses on 2 or more GPUs; if A100-40GB cannot be scheduled (command fails or exceeds its 15 min + run timeout; record the A100-80GB substitution); if `scripts/modal_teardown.sh` fails.

## Cost estimate (Modal list prices; GPU-seconds x price, includes cpu/memory)

Estimator inputs: 60 s boot per container, analytic forward time at 22% of fp16 peak, points above the 30 s ceiling skipped, 60 s cap per point. It is an estimate; the guard enforces the real cap from measured container seconds. The design report's about $23 includes more validation than tier 1; retries are not included.

| GPU | containers | billed $/s | sweeps | cold starts (10 x 3 models) | O1-O3 | validation | total |
|---|---|---|---|---|---|---|---|
| T4 | 3 | 0.00019396 | $1.70 | $0.15 | $0.06 | $0.07 | $1.97 |
| L4 | 3 | 0.00024996 | $1.99 | $0.19 | $0.07 | $0.08 | $2.34 |
| A10 | 3 | 0.00031896 | $2.52 | $0.24 | $0.10 | $0.11 | $2.96 |
| L40S | 5 | 0.00059696 | $5.50 | $0.45 | $0.18 | $0.20 | $6.33 |
| A100-40GB | 5 | 0.00065196 | $6.18 | $0.49 | $0.20 | $0.22 | $7.09 |
| **Full plan** | | | $17.89 | $1.51 | $0.60 | $0.68 | **$20.68** (two sessions: $13.6 + $7.1) |
| **Pilot (T4 + A100-40GB)** | | | | | | | **$2.30** |
| H100 (optional `--h100`) | 3 | 0.00123596 | | | | | +$8.2 |
| Pinned us-east control (optional) | 1 | 1.75x | | | | | +$0.64 |

## Known limits

- The harness is untested against real Modal: unit tests mock Modal entirely. Expect to fix small API details in the pilot (notably two `@modal.batched` methods on one class, `add_local_python_source("specs")`, and `single_use_containers` giving a fresh container per call).
- Container identity relies on `MODAL_TASK_ID` / `MODAL_REGION` / `MODAL_CLOUD_PROVIDER`; sequential single-use containers may share a host (GPU UUIDs are recorded).
- Billing start for a cold start (boot vs `@modal.enter`) is not documented; the estimate assumes it all bills.
- The client for O1-O3 and validation is wherever `modal run` executes; overhead is for that client location (the pinned control only pins the container).

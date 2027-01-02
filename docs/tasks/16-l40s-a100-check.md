# 16: L40S/A100 folded-profile hardware check (rerank-deep at the oracles' operating points)

**Who:** Leo and Claude (owner's decision of 2027-01-02). **Cost:** planned **$36.96** at the price sheet, hard cap **$60** (replacements and preemptions included). **Size:** one measurement session of about 3–4 hours (up to 4 containers at a time), then an offline analysis.

This spec, its Deviations row "spec 16 row (a)" and its thesis A8 paragraph are committed and pushed **before any Modal measurement**. Everything below the heading "Outcome" is written after the run; nothing above it changes after the first container starts (a correction would be a new Deviations row, not an edit).

## The problem

The soundness report of 2027-01-02 (`reports/CapacityBench v2 soundness and publishability.md` in the owner's notes; evidence in its `empirical_external_validity.md`, computed on `frozen-v2` with no Modal or LLM spend) found:

- 98 of the 129 scored tasks (76%) use folded profiles (`rerank-deep`, `rerank-qwen3-std`, `embed-bge-m3-k8`) that were never validated end to end on real hardware.
- 75 of the 129 oracles (58%) sit on L40S (38) or A100-40GB (37). Tier (c) did not establish either GPU (`data/v2/tierc_results.json`: L40S load 0.5 and A100 load 0.8 inconclusive).
- Slowing every GPU's service time by 5% turns 37 of the 102 passing frozen oracles (36%) into failures; 10% turns 71. Half the passing oracles have held-out p95 within 10% of their target. Faster service barely moves the labels: slower is the failure mode that matters.
- Tier (c)'s report-only B = 4 phase found the simulator about 14% too fast on A100 (mean ratio 0.860, all 4 hosts between −0.14 and −0.17 in log r).
- No oracle runs at tier (c)'s operating point: every oracle uses `wait_ms` 0 (tier (c): 20), and 49 use `max_batch_size` 4.

If real L40S/A100 hardware is more than about 5% slower than the folded tables at the oracles' operating points, frozen-v2's pass/fail labels are wrong for a large share of the set, and the paid scored run should not be spent on it.

**Owner's decision (2027-01-02), verbatim:** "Measure first (Recommended)" — spend about $30–60 of Modal credit measuring one unvalidated profile on L40S and A100 at the settings the oracles use, before the paid scored run. A bad result means a v3 task draw instead of a scored run on frozen-v2.

## What is measured

### Profile: `rerank-deep`

The two candidate folded profiles host the same number of L40S/A100 oracles (census of `data/v2/tasks.jsonl`, sha256 `24717be8…1ac7`):

| Profile | L40S/A100 oracles | at (GPU, B) | passing (≥ 4 of 5 held-out) |
|---|---|---|---|
| `rerank-deep` | 26 | A100 B4 10, A100 B16 8, L40S B4 3, L40S B16 2, L40S B1 3 | 23 |
| `rerank-qwen3-std` | 26 | L40S B4 9, L40S B16 9, A100 B16 8 | 22 |

All 52 use `wait_ms` 0. **Ruling: `rerank-deep`.** The count ties at 26, so the tie is broken by (1) the A100 B = 4 cell: `rerank-deep` has 10 oracles there and `rerank-qwen3-std` none, and that is the one place tier (c) saw the dangerous sign (0.860); (2) `rerank-deep` is served by the same model as tier (c) (bge-reranker-v2-m3 at its pinned revision, same image and handler), so its B = 4 reading can be set next to 0.860 with only the shape and W changed; (3) it has one more passing L40S/A100 oracle (23 against 22). The cost of the choice: only 5 `rerank-deep` L40S oracles sit at B ∈ {4, 16}, so L40S is checked mainly as a GPU, not at its own oracles; `rerank-qwen3-std` and `embed-bge-m3-k8` stay unmeasured.

The graded profile is `rerank-deep` in `data/v2/profiles_v2b.json` (sha256 `903036d157d980cfd31d00f36f87cab20aaf10ba2faed752a74726628ea5af8f`, frozen): `latency_ms` is folded (it already holds the blocking overhead, about 130 ms), there is no gap model, and the non-blocking overhead the grader takes off every p95 target is `nonblocking_overhead_ms` = 4.2 ms.

### Design

- **Shape:** k = 50 pairs × 512 tokens per request (`specs.SHAPES["rerank-deep"]`), fp16, SDPA, torch 2.6.0, transformers 4.51.3, 2 cores and 8 GiB; the tier (c) `Scorer`, start-up warm-up and per-host calibration (`profile_modal.Scorer`, `profile_modal.calibrate`) at this shape.
- **GPUs:** L40S and A100-40GB.
- **Operating points (the oracles'):** `wait_ms` 0, `max_batch_size` ∈ {4, 16}: one `@modal.batched` class per B (ruling R3 of tier (c): static classes), one container per plan item (`max_containers=1`, `min_containers=0`).
- **Loads:** tier (c)'s, 0.5 and 0.8 of the full-batch capacity of the graded table: rate = 1000 × load × B / `latency_ms[B]`. Each container runs both loads, 660 s each (60 s warm-up + 600 s measured, `specs.B18A_PHASE_S`), open-loop Poisson from a CPU driver inside Modal; the first load alternates with the container index (even: 0.5 first; tier (c) ruling R9). Rates (req/s): A100 B4 3.524 / 5.639, A100 B16 4.281 / 6.850, L40S B4 2.768 / 4.429, L40S B16 3.326 / 5.322.
- **Hosts:** k = 5 fresh containers per (GPU, B) cell, 20 in all, so 10 per GPU and 5 at the A100 small-batch point (at least 4, as the owner asked, to confirm or refute 0.860).
- **Region:** every GPU class and the CPU driver pinned to us-west (billed 1.75×), as tier (c), so the driver is co-located with the GPU and the readings are comparable with tier (c)'s. A GPU that reports another region is excluded (reason `region`).
- **Seeds:** `derive_seed(f"check16:r1:{gpu}:B{B}:{load}", "run", container_index)`; replacements take the next container index.
- **Order and parallelism:** items round-robin over the four cells by container index (A100 B4, A100 B16, L40S B4, L40S B16, then index 1, ...), at most 4 running at once, each its own ephemeral Modal app `cb16-<gpu>-b<B>-c<index>` (a name other agents' `capacitybench*` teardown cannot stop).
- **Pilot:** the first item (A100 B4, index 0) runs alone. If it is usable and its booked cost is at most 1.3× its estimate ($1.92), the rest follows with the design above, and its record counts. If its cost is higher, the plan is re-estimated from it (× 1.12, tier (c)'s overrun); if 20 containers no longer fit in $50, k drops to 4 per cell (16 containers), and if that does not fit either, the chain stops for the owner. If the pilot is unusable for a harness reason (not a host exclusion), the harness is fixed, the fix is disclosed in row (b), and the pilot is repeated once.
- **What is recorded:** tier (c)'s records exactly (`profile_modal._validation_body`, unchanged): per request `[t_sched, latency, batch id, t_send, request id]`, per batch `[start, end, n, id]`, the host fingerprint (`nvidia-smi` name, UUID, clocks) before and after, the host calibration, container ids and regions. Stamped `protocol: "check16"`, `container_index`, `max_batch`, `wait_ms`, `load_order`, `profiles_sha256`. No simulated-versus-measured number is computed or printed during the run (tier (c) ruling R21).

### Exclusions and replacements (decided before any ratio is read)

Tier (c)'s run-time step, unchanged (`runner.analyse_b18a` with the tier (c) protocol, on a relabelled temporary copy): `container_change` (a phase or the probe served by more than one container), `count_mismatch`, `wrong_gpu`, `region` (not us-west), and the clock check (`validate.exact_line`, reason `clock`). A container that never produced records is excluded with its cause (`schedule_timeout`, `did_not_start`, `loadgen_error`, or `container_change` for a Modal preemption, which kills the item). Each excluded planned container is replaced once, at the next index of its cell, while the cap allows; replacements are not replaced.

## The statistic

For each usable container and load, tier (c)'s end-to-end paired log ratio with the **graded** profile, so nothing is fitted on this run:

r = log(simulated p95 / measured p95) over the requests arriving after the 60 s warm-up.

- The simulation replays the run's own arrival trace through the one-container batching simulator (`validate.simulate_many`, `rearm=True`, `rearm_ms` = `generate_v2.V2_REARM_MS` = 61.3, which at W = 0 has no effect, exactly as `capacitybench/sim.py` at W = 0), with the folded `latency_ms` table as the batch time and the grader's 4.2 ms non-blocking overhead added to every request. This is `validate.end_to_end_check(accounting="v2b")` with a folded table and no gap (a new function, `analysis.check16_analysis.folded_replay`, tested to equal `end_to_end_check` on the same record when the table is split into handler plus a constant gap).
- The record is read on its fitted clock line (`validate.clock_line`); its within-run SE comes from the paired 10 s block bootstrap (`validate._paired_boot`).
- **Host clusters:** as tier (c)'s primary, containers are grouped by GPU UUID (`host.fp_before.uuid`; a missing one is its own unit), each unit is the mean of its containers' r, and the interval is a t interval over the units at α = 0.05 per side (90%), `validate.equivalence_over_runs`.
- **Cells:** (GPU, B, load), 8 in all, each with the units of that cell.
- **Pooled per GPU:** each container's value is the mean of its two loads' r; each unit (UUID) the mean of its containers; the 90% t interval over the units (about 10 per GPU).
- **Slowdown** s = measured / simulated = exp(−mean r); its 90% interval is exp(−interval), so s_hi = exp(−lower end of r's interval).

## Decision rule (written before any data)

A GPU's labels are **unreliable** if any of these holds:

1. **a cell's point slowdown s > 1.05** (at any B ∈ {4, 16} and load ∈ {0.5, 0.8});
2. **the pooled point slowdown s > 1.05**;
3. **the pooled upper end s_hi > 1.10**;
4. **not enough data:** a cell with fewer than 2 usable containers, or a GPU with fewer than 3 usable units pooled.

**Verdict.** If either GPU is unreliable, frozen-v2's labels are declared unreliable for that GPU and the chain **stops for the owner's v3 decision** (no scored run is started on frozen-v2 by this chain). Otherwise the scored run proceeds on frozen-v2, and every ratio, interval and per-host value below is disclosed with it (prereg row (b), thesis A9). A simulator that is conservative (s < 1, reality faster than the tables) never stops the chain; it is disclosed.

**Why these thresholds.**
- **5% on the point estimate.** 5% is the level at which the labels stop being usable: scaling every GPU's service time by 1.05 turns 37 of the 102 passing frozen oracles (36%) into failures, against 0–3 net for the null arm's noise (fresh traces: 22 labels move, net +6). The p95 ratio is the right scale for that question: the label is p95 against the target, so a p95 that runs 5% above the simulated one flips every oracle within 5% of its target (the median passing oracle sits at 0.903 of its target). A service-time factor of 1.05 moves p95 by at least 5% at these loads (queueing amplifies it), so the p95 rule is the stricter of the two readings; the service-time equivalent is reported (below).
- **10% on the upper end.** 10% is tier (c)'s equivalence margin (±10%) and the registered L40S+A100 × 1.1 arm (43 of 102 passing oracles lost, V4's comparator gap losing its sign). If the data cannot exclude a 10% slowdown on a GPU, its labels are not shown to be reliable.
- **Cells as well as the pool.** A slowdown confined to one operating point (as tier (c)'s A100 B = 4 reading) is diluted in the pool; rule 1 catches it.
- **Not the stricter "upper end above 1.05".** With 5 hosts per cell and tier (c)'s between-host SD on these GPUs (0.015–0.05 in log r, outliers aside), a 90% upper end below 1.05 in all 4 cells of a GPU needs luck even when the simulator is exact. Simulated operating characteristic per GPU (between-host SD 0.045, loads correlated 0.5 within a host; script in the PR): the rule above stops with probability 0.03 at a true slowdown of 1.00, 0.47 at 1.03, 0.89 at 1.05 and 1.00 at 1.08, and 0.98 for an 8% slowdown at B = 4 only; "any cell's upper end above 1.05" would stop with probability 0.78 at a true slowdown of 1.00, a rule the data could hardly pass. At SD 0.06 the rule's false-stop probability per GPU rises to 0.12; that is accepted, since a false stop costs a v3 draw and a false pass costs a scored run on wrong labels.
- **One host can stop it.** Tier (c) had one A100 host with measured p95 about 3× the simulated value (1 run in 94). Such a host makes its cell fail rule 1. Hosts are not trimmed (tier (c) did not trim either); a leave-one-unit-out reading is reported so the owner can see whether a stop rests on one host.

## Report-only (decides nothing)

- Per cell and pooled: k (containers, units), mean r, s, the 90% interval, between-unit SD, measured and simulated p95, per-host values with their UUIDs.
- **The 0.860 comparison:** the A100 B = 4 cells next to tier (c)'s B = 4 reading (rerank-std, W = 20, load 0.8, ratio 0.860 [0.845, 0.875]). Read as "consistent with 0.860" if 0.860 lies inside the load-0.8 cell's 90% interval, "refuted" if the interval lies above it, and "stronger" if it lies below. Shape (k 50 × 512 against 20 × 256) and W (0 against 20) differ, so this is descriptive.
- **Service-time equivalent:** tier (c)'s R15 rescale on the folded table (central difference at × 0.98 and × 1.02 through the same replay): the table factor that would centre each GPU and cell.
- **Leave-one-unit-out:** whether any single unit's removal changes a GPU's verdict.
- The host calibration (start-up handler times at B 1–16) against the graded table, the measured full-batch share and batch-size distribution.
- The stricter reading "any cell's upper end above 1.05", stated, not applied.

## Money

- **Basis.** Tier (c) booked $74.32 for 56 items (48 pair containers of 1700 billed s and 8 B = 4 containers of 860 s at the us-west 1.75× price), against $66.54 planned: an overrun of 1.12 from preemptions and replacements.
- **Per item** (billed GPU seconds by the tier (c) formula without O1: 90 s calibration + 30 s driver boot + 2 × (660 + 20) s phases + 60 s boot = 1540 s, and the CPU driver for as long, all at 1.75×): L40S $1.774, A100-40GB $1.922.
- **Planned:** 10 × $1.774 + 10 × $1.922 = **$36.96**; with tier (c)'s overrun about $41.
- **Hard cap: $60** for spec 16, counted on what the runner books in `data/measured/spend_ledger.json` under session `check16` (each item's measured container and driver time at the price sheet, a failed item at its worst case 1.5 × estimate + $0.05). No item starts unless booked spend, plus the worst case of every item in flight, plus its own worst case, stays within $60. The Modal billing report (`modal billing report --for today --resolution h --json`) is read before the run, after the pilot and after the run, and the difference is reported next to the booked figure (it is workspace-wide, so other work in the same hours is included).
- **Project total.** The ledger stood at $175.07 before this spec, against `specs.TOTAL_CAP_USD` = $210, which would leave only $34.93. **Ruling:** the owner's go-ahead of "about $30–60" for this check is read as allowing the project total to reach $175.07 + $60 = $235.07 for spec 16 only. `specs.TOTAL_CAP_USD` is not edited (specs.py is registered by hash and is mounted into the tier (c) image); spec 16's runner enforces its own cap and never calls the registered harness's budget guard.

## Code (new files only)

- `modal_profiling/check16.py`: pure helpers (no Modal import): the plan, seeds, rates, driver spec, item cost and worst case, the measured-file status (usable, excluded, failed per cell) and the replacement queue.
- `modal_profiling/check16_modal.py`: the Modal app. It imports `profile_modal` (the tier (c) harness) and reuses its image (same pinned software and baked weights, plus `profile_modal` added as a local source), `Scorer`, `calibrate`, `fingerprint`, `first_call`, `_fixed_score` and the driver body `_validation_body`, unchanged. New: two batched classes at W = 0 and the rerank-deep shape (`DeepB4W0`, `DeepB16W0`), a us-west CPU driver (`timeout=specs.B18A_DRIVER_TIMEOUT_S`), and the local entrypoint `check16`. Every Modal function and class sets `timeout=`.
- `modal_profiling/run_check16.py`: the session runner (pilot, parallel items, cap, ledger, wall limit, preemption kill, replacements, teardown of its own apps).
- `analysis/check16_analysis.py`: the run-time step, the replay, the statistics, the decision rule and the report-only items; writes `results/v2/check16/check16_results.json` and `results/v2/check16/check16_cells.csv`.
- `tests/test_check16.py`: tests for all of the above, Modal mocked.
- **Untouched:** every file on the frozen lists (AGENTS.md rule 10, prereg), and the files registered by hash in Addendum 5 and spec 04: `modal_profiling/{specs,runner,profile_modal,validate,plan,tierc}.py`, `analysis/tierc_analysis.py`, `scripts/modal_teardown.sh`, `.gitignore`.
- **Data:** `data/measured/check16/bge-reranker-v2-m3.json` (the records), `data/measured/check16/session.json` (items, UTC times, booked cost, outcome); logs under `data/measured/logs/check16/` (git-ignored, not committed).

## Run procedure

```bash
python -m modal_profiling.run_check16 --dry-run                 # the plan, the estimate, the commands; $0
python -m modal_profiling.run_check16 --pilot                   # item A100-40GB B4 c0 alone
python -m modal_profiling.run_check16 --parallel 4              # the rest, then replacements; stops at the cap
python -m analysis.check16_analysis data/measured/check16/bge-reranker-v2-m3.json --out results/v2/check16
```

The runner refuses to start while a `cb16-*` app is live, stops its own apps at the end and lists the apps; then `scripts/modal_teardown.sh` and `modal app list` are run as the project rule asks, unless another session's `capacitybench*` app is live (the teardown would stop it), in which case only the `cb16-*` apps are stopped and the reason is reported. The analysis refuses (exit 2, nothing written) while any planned item is neither usable nor excluded-and-replaced (or the cap stopped the run).

## Acceptance criteria

`PT` is `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts= -p no:cacheprovider` with `PY` the project venv's Python.

| ID | Check | Command | Expected |
|---|---|---|---|
| AC-1 | Plan: 2 GPUs × B {4, 16} × 5 containers, W 0, loads 0.5/0.8, seeds and rates as above, estimate $36.96 | `PT tests/test_check16.py -k plan` | passed |
| AC-2 | The folded replay equals `end_to_end_check(accounting="v2b")` on the same record when the table is split into handler + constant gap; W 0 ignores `rearm_ms` | `PT tests/test_check16.py -k replay` | passed |
| AC-3 | Host clusters, pooled and cell statistics, and the decision rule on synthetic records (each of rules 1–4 firing alone; a conservative simulator never stops) | `PT tests/test_check16.py -k rule` | passed |
| AC-4 | Cap: no item starts past $60 with in-flight worst cases counted; a child without a cost line books its worst case; a preempted child is killed and replaced | `PT tests/test_check16.py -k runner` | passed |
| AC-5 | The Modal app's classes run (B, W) = (4, 0) and (16, 0) at the rerank-deep shape, pinned to us-west, every function with `timeout=` | `PT tests/test_check16.py -k modal` | passed |
| AC-6 | No frozen or registered file changed | `git diff --name-only origin/v2-integrate -- modal_profiling/specs.py modal_profiling/runner.py modal_profiling/profile_modal.py modal_profiling/validate.py modal_profiling/plan.py modal_profiling/tierc.py analysis/tierc_analysis.py analysis/robustness_arms.py scripts/modal_teardown.sh .gitignore data/v2 capacitybench` | empty |
| AC-7 | Deviations: rows "spec 16 row (a)" and "(b)" appended, no row edited | `git diff origin/v2-integrate -- docs/v2/preregistration.md \| grep -c '^-| '` | `0` |
| AC-8 | Full suite | `PT` | 0 failed |
| AC-9 | After the run: booked spend ≤ $60 and no `cb16-*` app live | `python -c "import json;print(sum(s['usd'] for s in json.load(open('data/measured/spend_ledger.json'))['sessions'] if s['session']=='check16'))"` and `modal app list --json` | ≤ 60; none running |
| AC-10 | The analysis ran once on the complete run and its verdict is copied unedited into "Outcome", row (b) and thesis A9 | `python -m analysis.check16_analysis data/measured/check16/bge-reranker-v2-m3.json --out results/v2/check16` | exit 0; verdict printed |

## Outcome

Run on 2027-01-02, 08:58–13:52 UTC; analysed once afterwards (`python -m analysis.check16_analysis data/measured/check16/bge-reranker-v2-m3.json --out results/v2/check16`, exit 0; measured file sha256 `ea98df97…43fb96`).

**Verdict: proceed.** Both GPUs are **reliable** under the registered rule: no rule fired on either GPU. The simulator is **conservative** on both: its p95 is about 34% *above* the measured p95 (slowdown s = measured / simulated about 0.75), in every cell and on every host. By the rule's last sentence this never stops the chain; it is disclosed (prereg row (b), thesis A9).

| Cell (GPU, B, load) | containers | units (UUIDs) | ratio sim/meas | slowdown s | ratio 90% interval | between-unit SD (log r) |
|---|---|---|---|---|---|---|
| A100-40GB B4 0.5 | 5 | 5 | 1.260 | 0.793 | [1.246, 1.275] | 0.012 |
| A100-40GB B4 0.8 | 5 | 5 | 1.435 | 0.697 | [1.410, 1.461] | 0.018 |
| A100-40GB B16 0.5 | 3 | 2 | 1.349 | 0.741 | none (< 3 units) | 0.005 |
| A100-40GB B16 0.8 | 3 | 2 | 1.302 | 0.768 | none (< 3 units) | 0.015 |
| L40S B4 0.5 | 5 | 2 | 1.291 | 0.775 | none (< 3 units) | 0.025 |
| L40S B4 0.8 | 5 | 2 | 1.583 | 0.632 | none (< 3 units) | 0.185 |
| L40S B16 0.5 | 5 | 3 | 1.307 | 0.765 | [1.241, 1.375] | 0.030 |
| L40S B16 0.8 | 5 | 3 | 1.327 | 0.753 | [1.256, 1.403] | 0.033 |
| **A100-40GB pooled** | 8 | 7 | **1.339** | **0.747** [0.740, 0.754] | [1.327, 1.352] | 0.013 |
| **L40S pooled** | 10 | 4 | **1.344** | **0.744** [0.722, 0.767] | [1.304, 1.386] | 0.026 |

Against the rule: (1) largest cell point slowdown 0.793 (A100) and 0.775 (L40S), against 1.05; (2) pooled s 0.747 and 0.744, against 1.05; (3) pooled s_hi 0.754 and 0.767, against 1.10; (4) every cell has at least 3 usable containers, and the GPUs pool 7 and 4 units (minimum 3).

**Report-only.**
- **0.860 comparison: refuted** by the registered reading. The A100 B4 load-0.8 interval [1.410, 1.461] lies above 0.860. The operating point differs (rerank-deep, W 0, against rerank-std, W 20), so this says only that tier (c)'s optimistic A100 B = 4 reading does not carry over to `rerank-deep` at W = 0.
- **Service-time equivalent (R15 rescale):** the folded table would have to shrink to 0.890 × (A100) and 0.900 × (L40S) to centre the replay (cells 0.850–0.940).
- **Host calibration:** each host's start-up handler times at B 1, 4 and 16 are 0.92–1.07 × the graded handler (table minus its 129.5 / 130.1 ms blocking overhead); medians 0.98–1.00 on A100 and 0.95–0.99 on L40S. *Inference (not tested here):* the GPUs run the model as fast as the table says, so the gap comes from the per-batch overhead folded into the table (129.5 ms of A100's 240.6 ms at B = 1). At these loads batches are small (mean 1.2–2.5, full-batch share at most 0.09), so that overhead is paid nearly once per request.
- **Leave-one-unit-out:** no single unit changes the L40S verdict. On A100, removing unit `…f6bf140e0775`, which served A100 B16 c0 and c2, leaves the B16 cells with 1 container each. The verdict then reads "unreliable" through rule 4 (not enough data), not through a slowdown; every other removal keeps "reliable".
- **The stricter "any cell's upper end above 1.05"** would not stop either GPU.

**What happened during the run (operational, no change to plan items, seeds, exclusions or the statistic).**
- **Pilot:** A100 B4 c0 was usable and booked $1.80 (estimate $1.92; limit 1.3 × = $2.50), so the plan went ahead unchanged at k = 5.
- **One L40S at a time.** In the first hour, 4 of 6 L40S attempts waited out the 600 s schedule limit (`schedule_timeout`: L40S B16 c0, c1, c2 and L40S B4 c1). Each time, the other L40S item got its GPU as soon as the waiting app stopped. **Ruling:** the runner now keeps at most one L40S item in flight (`run_check16.PER_GPU_MAX`; commit "runner keeps at most one L40S item in flight"). The run was drained (SIGINT to the runner only: the four items in flight finished and were booked) and restarted. After that, every L40S item was scheduled at once. The four drained items' attempt lines were rebuilt in `session.json` from their logs; the ledger had booked them.
- **A100-40GB requests served by "NVIDIA A100 80GB PCIe".** 4 A100 attempts (B16 c1, c4, c5, c6) landed on an 80 GB PCIe card and were excluded as `wrong_gpu` at the probe. Modal's GPU guide says `gpu="A100-40GB"` requests the 40 GB card specifically. Under replace-once, the A100 B16 cells end with 3 containers (c0, c2, c3).
- **Host reuse.** Modal reused GPUs across containers. The 10 usable L40S containers ran on 4 GPUs (one GPU served 5 containers across both B), and the 8 usable A100 containers ran on 7. The pooled intervals therefore rest on 4 and 7 units, not the planned "about 10". Clustering by UUID, as registered, accounts for this.
- **Known gap (teardown):** `scripts/modal_teardown.sh` stops only `capacitybench*` apps, so it does not stop this spec's `cb16-*` apps. It is registered by hash and was not changed; `run_check16` stops its own `cb16-*` apps, and `modal app list` was checked by hand.

**Outcome per item.** 26 attempts: 18 usable (A100 B4 5, A100 B16 3, L40S B4 5, L40S B16 5) and 8 excluded (4 `schedule_timeout` on L40S, 4 `wrong_gpu` on A100 B16); every excluded planned container was replaced once. By cell: A100 B4 c0–c4; A100 B16 c0, c2, c3 (c1 and c4 excluded, and their replacements c5 and c6 excluded too); L40S B4 c0, c2–c5 (c5 replacing c1); L40S B16 c3–c7 (c5–c7 replacing c0–c2).

**Money.** Booked in the ledger under `check16`: **$32.31** (planned $36.96, cap $60); the project ledger now stands at $207.38. The Modal billing report for the day shows $30.30 on `cb16-*` apps and nothing else (read at 13:53 UTC; the last hour may lag).

**Teardown.** The runner stopped its own apps; `scripts/modal_teardown.sh` found no live `capacitybench*` app; `modal app list` shows no live or deployed app.

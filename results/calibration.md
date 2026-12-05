# A6 calibration against real Modal

Plan Task 9 (calibration part) and thesis A6, run on 2026-12-05 while the full scored run was in progress.
It checks the simulator's queueing, autoscaling and billing dynamics against a real Modal deployment. GPU speed is out of scope.

## Summary for the write-up

- **Per-target verdicts matched on 11 of 12** (4 configs × p95, served fraction, idle). The one config near the p95 boundary, the `fail` config (the oracle's settings with max_batch_size 1), disagreed on p95: real 1,841 ms fails the 1,465.7 ms target, simulated 1,185 ms passes. The simulator's p95 was lower than the real p95 on all 4 configs, by 10–36%.
- **The pre-committed A6 criterion held:** overall verdicts 4 of 4 (oracle pass, three fails) and the same cost order on both sides (oracle < buffer < fail < over). It discriminates little: the three fails are all driven by idle spend far over budget, and the oracle's real p95 margin was 6%, which depends on subtracting the 178.6 ms no-op round trip.
- **Scope: one trace, one run,** with CPU sleep containers. A consistency check, not an error-rate estimate.
- **Other observations from this trace:**
  - Only the two configs whose container count changes test billing; there the simulated cost was 9.3% and 6.8% below the measured cost.
  - Modal spread post-burst work across containers rather than dispatching LIFO, as A5 assumes (this trace).
  - Modal kept buffer containers up through the gaps between requests (this trace).

## Criterion (committed in A6 before running)

The simulator's pass/fail verdict matches the measured verdict on all 4 configs, and the cost order matches.

## Setup

- **Deviations from A6's text:**
  - The task is built in its own module, not by the generator, because the generator's default output is the frozen `data/tasks.jsonl`.
  - Batch latencies are 500–1,500 ms, not 200–1,500 ms. With 200 ms at batch 1, the reference p95 was 335 ms, and the target would have fallen below 1 s.
- **Calibration task** (`data/calibration/calib_task.json`, built by `modal_calibration/calib_task.py`; not part of the scored set, and nothing in `data/tasks.jsonl` or `data/profiles.json` was touched):
  - one CPU "GPU" option, `calib-slow`, with batch latencies 500 / 550 / 650 / 800 / 1,100 / 1,500 ms at batch 1 / 2 / 4 / 8 / 16 / 32 (per-item latency non-increasing). The price is a nominal $0.0001/s; both sides use the same price, so it cancels out.
  - burst traffic: base 0.1 rps, peak 5 rps in bursts at [40, 80) s and [180, 220) s, horizon 300 s after a 60 s warm-up.
  - targets set the generator's way from the reference config on the dev trace: p95 = 1.5 × reference p95, served fraction ≥ 0.995, idle budget = 1.0 × reference idle spend.
  - The oracle comes from `capacitybench.oracle.solve` (exhaustive-equivalent branch-and-bound over the full A5 grid with one GPU option). The cold start used to build the task was a guess (3,000 ms); the measured cold start was folded in afterwards and the 4 configs re-simulated (see below).
- **Configs** (each its own app, `capacitybench-calib-<key>`, all four replayed at the same time):
  1. `oracle`: the task's oracle.
  2. `over`: the over-provision baseline (`generate.over_config`).
  3. `fail`: a config the simulator says fails, fixed by rule before running: the oracle with `max_batch_size = 1`.
  4. `buffer`: the oracle with `min_containers = 0`, `buffer_containers = 2` (buffer > min, tests the A5 buffer rule).
- **Trace:** the first held-out seed of the calibration task on which the simulator passes the oracle and fails the fail config (seed 5731122614, 421 arrivals including warm-up).
- **Deployment:** CPU-only Modal classes (default 0.125-core request), `timeout=600`; the batch body is `time.sleep(latency(b))` with the same linear interpolation as `schema.interp_latency`. Each container logs its process start (module import), `@modal.enter` and `@modal.exit` wall times to a `modal.Dict`; each batch returns its container id and execution start and end.
- **Replay:** a Modal function in the ephemeral app `capacitybench-calib-replay` replays the trace open-loop (one asyncio task per request, released at its arrival time, regardless of earlier completions) to all four apps at once. In the same session, before the replay, it made 3 cold no-op calls (`scaledown_window=2`, 20 s apart) and 50 back-to-back warm no-op round trips. The median warm round trip is subtracted from every measured latency.
- **Measured cold start** = median of the clearly cold no-op calls (over 3× the warm round-trip median) − median warm no-op round trip.
- **Real metrics:** p95 is `sim.p95` (nearest rank) over requests arriving at t ≥ 0. Cost is container-seconds from each container's process start to its `@modal.exit`, clipped to [0, end], with end = max(300 s, last batch completion), as in the simulator; containers still up when the apps were stopped count as live to the end. Idle = billed − executing time (cold-start time before the process starts is not observable from inside a container, so it is neither billed nor subtracted on the real side; the simulator bills it and subtracts it from idle).

## Result

**Per-target verdicts: 11 of 12 match.** The one config that sits near the p95 boundary (`fail`) disagreed on p95: real 1,841 ms fails, simulated 1,185 ms passes.

**The pre-committed criterion held.**
- Overall verdicts (real / simulated): oracle pass / pass, over-provision fail / fail, fail config fail / fail, buffer config fail / fail.
- Cost order: oracle < buffer < fail < over on both sides.

**The criterion has low discriminating power here.**
- Three of the four overall matches are fails driven by idle spend far over budget: 731–1,023 real idle container-s, against a budget of 451. That says little about queueing.
- The fail config matches overall only because both sides fail it on idle.
- The only pass, the oracle, had a real p95 margin of 6%: 1,377 ms against 1,465.7. That margin depends on subtracting the 178.6 ms no-op round trip. Without the subtraction, its p95 would be 1,555.6 ms, a fail.

**One trace, one run:** the verdicts could differ on another seed. This is a consistency check, not a measurement of error rates.

### Measured in the same session

- **No-op round trip** (50 warm calls from the replay function): median **178.6 ms** (min 175.5, max 188.2). Subtracted from every measured latency.
- **Cold no-op calls:** 2,954.8 ms, 183.6 ms, 2,170.7 ms. The second found a warm container (Modal had not scaled the `scaledown_window=2` container down within the 20 s gap), so it is excluded. **Measured cold start = median(2,954.8, 2,170.7) − 178.6 = 2,384 ms.** The task was built with a 3,000 ms guess; the table below re-simulates with 2,384 ms. The 4 overall verdicts are the same with either value.
  - **This estimate is thin.** The 3× filter was chosen after seeing the samples. Only 2 samples qualify. They were measured on the bare no-op function, not on the calibration classes, whose `@modal.enter` writes to a Dict.
- **Replay fidelity:** 415 measured requests per config (t ≥ 0) plus 6 warm-up requests; 0 failed calls; every request released within 35.1 ms of its scheduled time.
- **Sleep accuracy:** measured batch execution exceeded the table latency by a median of 0.5–0.6 ms.

### p95, cost and idle, per config

Targets: p95 <= 1465.7 ms, served fraction >= 0.995, idle spend <= $0.045094 (= 451 idle container-s at the nominal price).

| Config | Real verdict | Sim verdict (measured cold start) | Match | Real p95 (ms) | Sim p95 (ms) | p95 rel. error | Real cost (container-s) | Sim cost (container-s) | Cost rel. error | Real idle (s) | Sim idle (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | pass | pass | yes | 1377 | 1239 | -10.1% | 300.0 | 300.0 | +0.0% | 220.9 | 210.8 |
| over | fail (idle) | fail (idle) | yes | 802 | 626 | -22.0% | 1200.0 | 1200.0 | +0.0% | 1023.3 | 1012.8 |
| fail | fail (idle, p95) | fail (idle) | yes | 1841 | 1185 | -35.6% | 986.0 | 893.9 | -9.3% | 778.3 | 672.1 |
| buffer | fail (idle) | fail (idle) | yes | 971 | 819 | -15.6% | 900.0 | 838.6 | -6.8% | 731.0 | 643.3 |

Rel. error = (sim - real) / real. Cost and idle are container-seconds from t = 0 to the run end times the same nominal price, so the comparison does not depend on the price.

The 0.0% cost errors of the oracle and over-provision configs hold by construction, not as evidence: both hold a constant container count over [0, 300] s (see "Cost" below).

| Config | Sim verdict with the pre-measurement cold-start guess | Sim p95 (ms) | Sim cost (container-s) | Real containers started | Sim containers started | Failed calls | Max send lag (ms) |
|---|---|---|---|---|---|---|---|
| oracle | pass | 1239 | 300.0 | 1 | 1 | 0 | 26.6 |
| over | fail | 626 | 1200.0 | 4 | 4 | 0 | 17.3 |
| fail | fail | 1640 | 893.9 | 7 | 7 | 0 | 16.8 |
| buffer | fail | 819 | 839.8 | 3 | 9 | 0 | 35.1 |

Cost order, real: oracle < buffer < fail < over; simulated: oracle < buffer < fail < over; match: yes.

### What agrees and what does not

- **Per-target verdicts: 11 of 12 match (overall verdicts: 4 of 4).** The exception is the fail config's p95: real 1,841 ms fails the 1,465.7 ms target, while the simulator with the measured cold start gives 1,185 ms (pass) and fails it on idle only. With the 3,000 ms pre-measurement guess, the simulator gives 1,640 ms and fails it on p95 as well. This config's simulated p95 is sensitive to the cold start: it scales from 0 to 4 containers with batch size 1.
- **The simulator's p95 is lower than the real p95 on all 4 configs,** by 10% (oracle), 16% (buffer), 22% (over) and 36% (fail). One measured cause: a batched call costs more than a no-op call. On the three configs with little queueing (over, fail, buffer), the client-observed time not spent executing, minus the no-op round-trip median, has a median of 73–105 ms. Send-to-execution-start medians are 127–195 ms, against about 90 ms for half a no-op round trip. The simulator does not model this per-request overhead. It is about 7% of the 1,465.7 ms target here; on the oracle, the real margin to the target was 6% (1,377 ms) against 15% simulated (1,239 ms).
- **Cost:**
  - **The 0.0% for the oracle and over-provision configs does not validate the billing model.** Both hold a constant container count over [0, 300] s: 1 and 4 containers. Both sides therefore bill count × 300 s by construction.
  - **Only the fail and buffer configs test billing and autoscaling,** because their container counts change. On both, the simulated cost is below the measured cost: −9.3% for fail and −6.8% for buffer. The two sections below describe the differences this trace shows.
  - **The sign is not purely model error.** The real side omits platform boot time before the container process starts (see Limitations), which pushes the real cost down.
  - **Idle errors:** −4.5% oracle, −1.0% over, −13.6% fail, −12.0% buffer.

### The buffer rule (A5: buffer containers count only while a request is outstanding)

- **Real Modal:** the buffer config (min 0, buffer 2) had no containers until the first warm-up request (t ≈ −58 s). It then started 3 (1 + buffer 2) and kept all 3 for the whole run (900.0 container-s = 3 × 300 s), through the 10 s average gaps of the 0.1 rps base traffic. After the last request (t ≈ 294.6 s), they stopped at 410–416 s, 121–133 s after their last batch, about twice the 60 s window.
- **Simulator:** with "active" = at least one request outstanding, the two buffer containers idle out 60 s after each base-rate gap starts and are cold-started again at the next arrival: 9 container starts against 3 real. Cost is 838.6 against 900.0 container-s (−6.8%).
- **Reading (one trace):** here Modal's "active" held across gaps between requests. It behaved more like "an input arrived within roughly the last scaledown window" than "an input is outstanding". Here the difference did not change any verdict: both sides are far over the idle budget (643 and 731 idle container-s against 451).

### Post-burst routing (the A6 routing question)

What this one trace shows:

- **After a burst, the extra containers kept getting work.** Modal spread the base-rate requests across all live containers instead of sending each to the most recently idle one, as A5's LIFO assumption does.
- **They did not stay up indefinitely.** The fail config's 6 burst-started containers stopped 12–48 s after their last batch, sooner than the 60 s window.
- **The containers left after traffic ended stayed longer than the window:** the fail config's first container 96.8 s after its last batch, the 3 buffer containers 121–133 s, and the oracle's container 108.9 s. Modal's scale-down timing was therefore not a fixed window after the last batch, in either direction.
- **On the fail config, the fleet fell back from 4 containers to 1 later than simulated:** 13–18 s later after the first burst, 21–24 s later after the second. That points the same way as its −9.3% cost error, but this run cannot apportion the error:
  - we ran no counterfactual, such as a simulation with FIFO dispatch;
  - the real side omits boot time, which pushes the other way.

Fail config (batch 1, min 0, buffer 0, max 4, scaledown 60 s); bursts end at 80 s and 220 s; times in seconds from t = 0:

| Real container start | Real stop | Batches | Batches after 220 s | Last batch end | Idle before stop |
|---|---|---|---|---|---|
| −54.4 | 391.4 | 122 | 2 | 294.6 | 96.8 |
| 43.2 | 153.2 | 49 | 0 | 104.7 | 48.4 |
| 43.4 | 158.4 | 41 | 0 | 121.5 | 37.0 |
| 44.0 | 155.1 | 54 | 0 | 119.0 | 36.1 |
| 182.8 | 300.7 | 52 | 1 | 276.4 | 24.3 |
| 183.0 | 301.6 | 52 | 2 | 277.3 | 24.3 |
| 184.2 | 303.8 | 51 | 3 | 291.6 | 12.2 |

Simulated containers (start, stop), measured cold start: (−57.7, 139.6), (41.1, 280.1), (41.1, 139.9), (41.2, 140.3), (180.5, live at end), (180.8, 279.9), (181.1, 279.8).

- **First burst:** in the simulator, LIFO leaves 3 of the 4 containers without work after the burst, and they stop at about 140 s (80 + 60). The real extras kept receiving base-rate requests until 104.7–121.5 s, then stopped at 153–158 s.
- **Second burst:** batches after 220 s went to all 4 real containers (2, 1, 2, 3). The 3 newest stopped at 300.7–303.8 s; in the simulator, 3 containers stop at about 280 s.
- **Other configs:** the same spreading shows on the over-provision config (2, 2, 1, 3 batches after 220 s across its 4 min containers; no cost effect, since min 4 keeps them up) and the buffer config (3, 3, 3 across its 3 containers).
- **The oracle's single container** stopped 108.9 s after its last batch (window 60 s). That was after the end of the run, so billing is unaffected.

### Spend

**$0.0113** for the five calibration apps (oracle $0.00088, over $0.00451, fail $0.00219, buffer $0.00269, replay $0.00102). Source: `modal billing report --for today --resolution h`, read at about 15:45 EST for the 20:00 UTC hour; the interval may not have been final. The cap is $10. Default 0.125-core CPU containers, no GPUs.

### Limitations

- One trace, one run, 4 configs: a consistency check, not an error-rate estimate.
- Container and replay timestamps come from different hosts' clocks (NTP); skew was not measured.
- Real billing starts at the container's Python process start. Platform boot time before that is not observable from inside the container, so the real cost is a lower bound on Modal's billed time; the simulator bills its cold start. The sign of the cost errors is therefore not purely model error.
- Only CPU sleep containers: GPU speed is not checked (A6 scope).

### Files and commands

- `modal_calibration/calib_task.py`: task, configs, plan, measurement arithmetic. `modal_calibration/calibrate.py`: Modal apps and replay. `modal_calibration/analyze.py`: comparison. `tests/test_calibration.py`.
- `data/calibration/calib_task.json` (task with oracle), `data/calibration/plan.json` (configs and trace), `data/calibration/run.json` (raw replay records and container events), `results/calibration_numbers.json` (all computed numbers).
- Commands:

  ```bash
  PYTHONPATH=. .venv/bin/python -m modal_calibration.calib_task      # task, oracle, configs, trace -> data/calibration/
  python modal_calibration/calibrate.py                               # Python with the Modal client; deploys, replays, stops its own apps
  PYTHONPATH=. .venv/bin/python -m modal_calibration.analyze          # -> results/calibration_numbers.json, calibration_tables.md
  ```
- Apps deployed: `capacitybench-calib-{oracle,over,fail,buffer}` and the ephemeral `capacitybench-calib-replay`. All five showed `stopped` with 0 tasks in `modal app list` afterwards.
- **Teardown:** `scripts/modal_teardown.sh` was deliberately not run, because it stops every CapacityBench app, including the vLLM endpoints the full run was using. Instead, the calibration apps were stopped by name.
- **Left in place:** the named Dict `capacitybench-calib-events-1`, which holds the raw event log and has no compute cost.

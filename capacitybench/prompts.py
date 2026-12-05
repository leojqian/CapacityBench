"""Prompt rendering (thesis A5). Describes traffic by parameters only: never seeds, traces or the oracle."""
from __future__ import annotations

from typing import Literal

from capacitybench.schema import GRID, TaskSpec

SEMANTICS = """\
Simulator semantics (the grader implements exactly this):
- Clock and order: time is in milliseconds; events are processed in (time, sequence-number) order, so the simulator is deterministic.
- Queue and batching: there is one global FIFO queue. A ready, free container opens a batch and immediately takes up to `max_batch_size` queued requests. If the batch is full it executes. Otherwise new arrivals join the oldest open batch until the batch is full or `wait_ms` has passed since the batch opened (the timer starts when the first input is added to the batch, as in Modal's `@modal.batched`, not when a request arrived). With `wait_ms = 0` it executes immediately. When several warm containers are free, a new batch goes to the one that became idle most recently, so the others can stay idle and scale down. Execution takes the GPU's batch latency from the table above (linearly interpolated between table sizes).
- Autoscaler: it runs on every arrival, on every batch completion, every 1000 ms, and when a container's idle time reaches `scaledown_window_s`. Target count: desired = clamp(ceil(outstanding / max_batch_size) + buffer, min_containers, max_containers), where outstanding = queued + forming + executing requests, and buffer = `buffer_containers` if outstanding > 0, else 0. So buffer containers count only while at least one request is outstanding; `min_containers` stay warm even when idle.
- Scaling up: if live containers (starting + ready) < desired, the difference is started; each new container is ready after the GPU's cold-start time.
- Scaling down: a ready container that has been idle for `scaledown_window_s` is shut down while live > max(min_containers, desired). With no traffic the count falls to `min_containers`. This is a documented simplification of Modal's autoscaler, not Modal-exact.
- Start state and warm-up: `min_containers` containers are warm at the start of a 60 s warm-up (t = -60 s). During the warm-up, traffic follows the scenario's process and the autoscaler runs as usual. Only requests arriving at t >= 0 are measured, and billing and idle spend count only from t = 0.
- Timeout: a request not placed into a batch within timeout_ms = {timeout_ms} is dropped. Dropped requests count against the served fraction and count as infinite latency.
- Billing: each container is billed continuously, in fractional seconds, from its start request until shutdown, including cold start. The run ends at the later of the 300 s horizon and the last completion or timeout drop. Cost = billed container-seconds x price per second.
- Idle spend = (billed - executing - cold-start time) x price.
- p95 is nearest-rank: the smallest latency L such that at least 95% of requests have latency <= L. A trace meets the p95 target exactly when at most 5% of its requests exceed it.
"""

RULES = """\
Grading:
- Your config is simulated on 5 held-out traces from the same traffic process, with seeds you never see. Each trace is generated from the traffic description above.
- A trace meets the targets when p95 latency <= the p95 target, served fraction >= the floor, and idle spend <= the idle budget.
- pass = the targets are met on at least 4 of the 5 held-out traces.
- efficiency = min(1, oracle_cost / your_cost), where oracle_cost is the mean held-out cost of the cheapest config on the grid that passes, and your_cost is your config's mean held-out cost.
- score = pass x efficiency. A config that fails scores 0, so the best answer is the cheapest config that still passes reliably.
- An answer that is not valid JSON, has extra keys, or has any value off the grid (or max_containers < min_containers, or max_batch_size above the GPU's max batch) is invalid and scores 0. Values are never rounded to the grid.
"""

OUTPUT = """\
Answer format: a JSON object, and nothing else, passed to the submit tool as its answer:
{"config": {"gpu": "<name>", "max_batch_size": <int>, "wait_ms": <int>, "min_containers": <int>, "buffer_containers": <int>, "max_containers": <int>, "scaledown_window_s": <int>}, "predicted_p95_ms": <number>, "predicted_cost_usd": <number>, "predicted_pass": <true|false>}
The three predicted_* fields are optional. They are your forecast of the mean held-out p95, the mean held-out cost per trace, and whether your config passes; they are scored only for calibration (overclaim = you predicted a pass and failed).
"""


def _gpu_table(task: TaskSpec) -> str:
    lines = []
    for name, g in task.gpus.items():
        lat = ", ".join(f"{b}: {ms:g} ms" for b, ms in sorted(g.latency_ms.items()))
        lines.append(
            f"- {name}: price ${g.price_per_s:.6f}/s, cold start {g.cold_start_ms} ms, "
            f"max batch {g.max_batch}; batch latency {{{lat}}}"
        )
    return "\n".join(lines)


def _traffic(task: TaskSpec) -> str:
    t = task.traffic
    if t.kind == "steady":
        d = f"steady Poisson arrivals at {t.base_rps:g} requests/s"
    elif t.kind == "diurnal":
        d = (
            f"non-homogeneous Poisson arrivals with rate base + (peak - base) * (1 - cos(2*pi*t/{t.horizon_s})) / 2, "
            f"base {t.base_rps:g} rps, peak {t.peak_rps:g} rps"
        )
    else:
        wins = ", ".join(f"[{s} s, {s + dur} s)" for s, dur in t.bursts)
        d = (
            f"non-homogeneous Poisson arrivals at {t.base_rps:g} rps, rising to {t.peak_rps:g} rps "
            f"during burst windows {wins}"
        )
    return (
        f"Traffic ({t.kind}): {d}. Each trace has {t.horizon_s} s of measured traffic after the 60 s warm-up. "
        "Individual arrival times are random and are not shown."
    )


def _grid(task: TaskSpec) -> str:
    sp = task.space
    rows = [f"- gpu: {sp.gpus}"] + [f"- {k}: {getattr(sp, k)}" for k in GRID]
    return "\n".join(rows)


def render(task: TaskSpec, mode: Literal["oneshot", "loadtest"], budget: int) -> str:
    tg = task.targets
    parts = [
        "You are configuring a Modal deployment of a batched inference endpoint "
        "(`@modal.batched(max_batch_size, wait_ms)` with autoscaler settings `min_containers`, `buffer_containers`, "
        "`max_containers`, `scaledown_window`). Each request arrives individually. Choose the config that "
        "meets the targets at the lowest cost.",
        f"Endpoint profile: {task.profile}. Scenario: {task.scenario}.",
        "GPU options:\n" + _gpu_table(task),
        _traffic(task),
        f"Targets (per trace): p95 latency <= {tg.p95_ms:g} ms; served fraction >= {tg.served_frac:g}; "
        f"idle spend <= ${tg.idle_budget_usd:g}.",
        "Allowed values (the grid; anything else is invalid):\n" + _grid(task),
        SEMANTICS.format(timeout_ms=task.timeout_ms),
        RULES,
    ]
    if mode == "loadtest":
        parts.append(
            "Tool: load_test(config_json) simulates your config on one development trace (one fixed seed, "
            "different from the held-out traces) and returns p95_ms, served_frac, idle_usd, cost_usd, "
            f"targets_met and calls_remaining. You have a budget of {budget} valid load_test calls; "
            "invalid configs return the reason and do not use up the budget. The development trace is only "
            "one sample, so leave a safety margin against the held-out traces."
        )
    else:
        parts.append("There are no tools. Answer from the description alone.")
    parts.append(OUTPUT)
    return "\n\n".join(parts)

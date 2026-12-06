"""Calibration task, config choice and measurement arithmetic for the A6 Modal calibration (Task 9).

Pure Python (no Modal import), so it runs in the project venv and is unit-tested. The Modal side
(`modal_calibration/calibrate.py`) reads `data/calibration/plan.json`, which `write_plan` writes.

- The calibration task is built here, not by `capacitybench.generate` (whose default --out is the
  frozen data/tasks.jsonl): a dedicated `calib-slow` sleep profile (batch latency 500-1,500 ms), a
  burst trace peaking at 5 rps, and targets set the generator's way (reference config on the dev
  trace; p95 = tightness x reference p95, idle budget = reference idle spend). It is not scored.
- Cost on both sides is container-seconds from t >= 0 to the run end, times the same price.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from capacitybench.generate import naive_config, over_config, reference_config, task_seeds, trace_hashes
from capacitybench.grade import evaluate
from capacitybench.schema import Config, ConfigSpace, GpuOption, SimResult, Targets, TaskSpec, TrafficSpec
from capacitybench.sim import meets, p95
from capacitybench.traffic import arrivals

REPO = Path(__file__).resolve().parent.parent
CALIB_DIR = REPO / "data" / "calibration"

TASK_ID = "calib-burst-calib-slow"
GPU_NAME = "calib-slow"
# Nominal price: every comparison is container-seconds x this same price, so it cancels out.
PRICE_PER_S = 0.0001
COLD_START_GUESS_MS = 3000  # replaced by the measured cold start before the post-measurement re-simulation
LATENCY_MS = {1: 500.0, 2: 550.0, 4: 650.0, 8: 800.0, 16: 1100.0, 32: 1500.0}
TRAFFIC = TrafficSpec(kind="burst", base_rps=0.1, peak_rps=5.0, bursts=[(40, 40), (180, 40)])
TIGHTNESS = 1.5  # one of the generator's levels; puts the p95 target above 1 s (A6)
IDLE_MULT = 1.0


def calib_gpu(cold_start_ms: int = COLD_START_GUESS_MS) -> GpuOption:
    return GpuOption(name=GPU_NAME, price_per_s=PRICE_PER_S, cold_start_ms=int(cold_start_ms), max_batch=32,
                     latency_ms=dict(LATENCY_MS))


def build_task(cold_start_ms: int = COLD_START_GUESS_MS) -> TaskSpec:
    """The calibration task without its oracle. Targets come from the reference config's dev trace."""
    gpus = {GPU_NAME: calib_gpu(cold_start_ms)}
    seeds = task_seeds(TASK_ID)
    provisional = TaskSpec(
        task_id=TASK_ID, scenario="burst", profile=GPU_NAME, gpus=gpus, traffic=TRAFFIC,
        targets=Targets(p95_ms=math.inf, idle_budget_usd=math.inf), space=ConfigSpace(gpus=[GPU_NAME]),
        **seeds, trace_sha256=trace_hashes(TRAFFIC, seeds),
    )
    (ref,) = evaluate(provisional, reference_config(provisional), [seeds["dev_seed"]])
    targets = Targets(p95_ms=round(TIGHTNESS * ref.p95_ms, 1), idle_budget_usd=round(IDLE_MULT * ref.idle_usd, 6))
    return provisional.model_copy(update={"targets": targets})


def with_cold_start(task: TaskSpec, cold_start_ms: int) -> TaskSpec:
    """Same task (targets, seeds, oracle) with the profile's cold start replaced."""
    gpus = {k: g.model_copy(update={"cold_start_ms": int(cold_start_ms)}) for k, g in task.gpus.items()}
    return task.model_copy(update={"gpus": gpus})


def fail_config(oracle: Config) -> Config:
    """The A6 'config the simulator says fails': the oracle without batching (max_batch_size 1)."""
    return oracle.model_copy(update={"max_batch_size": 1})


def buffer_config(oracle: Config) -> Config:
    """The A6 buffer > min config: the oracle with min_containers 0 and buffer_containers 2."""
    return oracle.model_copy(update={"min_containers": 0, "buffer_containers": 2})


def pick_configs(task: TaskSpec) -> dict[str, Config]:
    assert task.oracle is not None
    o = task.oracle.config
    return {"oracle": o, "over": over_config(task), "fail": fail_config(o), "buffer": buffer_config(o)}


def passes(task: TaskSpec, r: SimResult) -> bool:
    return all(meets(task, r).values())


# ---------------------------------------------------------------- measurement arithmetic

def container_seconds(intervals: list[tuple[float, float | None]], end_s: float) -> float:
    """Billed container-seconds from t = 0 to end_s. Each interval is (start_s, stop_s); stop None
    means still live at end_s. Times are relative to t = 0 (negative = during the warm-up)."""
    total = 0.0
    for start, stop in intervals:
        lo = max(0.0, start)
        hi = end_s if stop is None else min(stop, end_s)
        if hi > lo:
            total += hi - lo
    return total


def busy_seconds(batches: list[tuple[float, float]], end_s: float) -> float:
    """Execution seconds from t = 0 to end_s over distinct (exec_start_s, exec_end_s) batches."""
    return container_seconds([(a, b) for a, b in batches], end_s)


def measured_result(task: TaskSpec, latencies_ms: list[float], measured: list[bool],
                    intervals: list[tuple[float, float | None]], batches: list[tuple[float, float]],
                    end_s: float) -> SimResult:
    """A SimResult built from measurements, so `meets` gives the real verdict.

    latencies_ms: per request (inf = failed or never returned); measured: arrival at t >= 0.
    Cold-start time is not observable inside a container, so idle = billed - busy (process start to
    exit), and cold_start_s is 0 here.
    """
    lat = np.array([x for x, m in zip(latencies_ms, measured) if m], dtype=np.float64)
    n = int(lat.size)
    served = lat[np.isfinite(lat)]
    price = task.gpus[GPU_NAME].price_per_s
    billed = container_seconds(intervals, end_s)
    busy = busy_seconds(batches, end_s)
    return SimResult(
        p95_ms=p95(lat) if n else 0.0,
        mean_latency_ms=float(served.mean()) if served.size else 0.0,
        served_frac=float(served.size) / n if n else 1.0,
        idle_usd=max(0.0, billed - busy) * price,
        cost_usd=billed * price,
        n_requests=n,
        n_dropped=n - int(served.size),
        billed_s=billed,
        busy_s=busy,
        cold_start_s=0.0,
    )


def parse_run(run: dict, key: str, horizon_s: float) -> dict:
    """One config's measurements from `run.json`, in seconds relative to trace time 0.

    - latency = client round trip - the no-op round-trip median; failed calls are inf.
    - batches: distinct (container, exec start, exec end), so a batch of b requests counts once.
    - containers: (process start, @modal.exit time). A stop logged only after our own
      `modal app stop` counts as live at the end of the run (stop None).
    - end = max(horizon, last batch completion), as in the simulator.
    """
    tz = float(run["t_zero"])
    rtt = float(run["rtt_median_ms"])
    recs = sorted((r for r in run["records"] if r["key"] == key), key=lambda r: r["i"])
    lat, measured, batches = [], [], set()
    for r in recs:
        measured.append(r["arr_ms"] >= 0.0)
        if r.get("ok"):
            lat.append((r["t_recv"] - r["t_send"]) * 1000.0 - rtt)
            batches.add((r["cid"], r["t0"] - tz, r["t1"] - tz))
        else:
            lat.append(math.inf)
    ev = run.get("events_before_stop", {})
    starts, stops = {}, {}
    for k, v in ev.items():
        app, cid, kind = k.split("|")
        if app != key:
            continue
        if kind == "start":
            starts[cid] = float(v["import"]) - tz
        elif kind == "stop":
            stops[cid] = float(v) - tz
    intervals = [(s, stops.get(cid)) for cid, s in sorted(starts.items())]
    last = max((b[2] for b in batches), default=0.0)
    return {
        "latencies_ms": lat,
        "measured": measured,
        "batches": sorted((a, b) for _, a, b in batches),
        "batch_cids": sorted(batches, key=lambda x: x[1]),
        "intervals": intervals,
        "container_ids": sorted(starts),
        "end_s": max(float(horizon_s), last),
    }


def rel_err(pred: float, actual: float) -> float | None:
    """(pred - actual) / actual; None when actual is 0 or not finite."""
    if actual == 0 or not math.isfinite(actual) or not math.isfinite(pred):
        return None
    return (pred - actual) / actual


def same_order(a: dict[str, float], b: dict[str, float]) -> bool:
    """True when sorting the keys by a and by b gives the same order (ties broken by key)."""
    return sorted(a, key=lambda k: (a[k], k)) == sorted(b, key=lambda k: (b[k], k))


# ---------------------------------------------------------------- plan

def choose_seed(task: TaskSpec, configs: dict[str, Config]) -> int:
    """First held-out seed on which the simulator passes the oracle and fails the fail config."""
    for s in task.heldout_seeds:
        r = {k: evaluate(task, c, [s])[0] for k, c in configs.items()}
        if passes(task, r["oracle"]) and not passes(task, r["fail"]):
            return s
    raise RuntimeError("no held-out seed separates the oracle from the fail config")


def write_plan(out_dir: Path = CALIB_DIR) -> dict:
    from capacitybench.oracle import solve

    task = build_task()
    task = task.model_copy(update={"oracle": solve(task)})
    configs = pick_configs(task)
    seed = choose_seed(task, configs)
    arr = arrivals(task.traffic, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calib_task.json").write_text(task.model_dump_json(indent=1) + "\n")
    plan = {
        "task_id": task.task_id,
        "seed": seed,
        "warmup_s": 60,
        "latency_ms": {str(k): v for k, v in LATENCY_MS.items()},
        "configs": {k: c.model_dump() for k, c in configs.items()},
        "arrivals_ms": arr.tolist(),
    }
    (out_dir / "plan.json").write_text(json.dumps(plan) + "\n")
    return plan


if __name__ == "__main__":
    p = write_plan()
    print(json.dumps({k: v for k, v in p.items() if k != "arrivals_ms"}, indent=1), len(p["arrivals_ms"]))

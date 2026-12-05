"""A6 calibration against real Modal (Task 9): deploy 4 configs, replay one burst trace open-loop.

Run with the Python that has the Modal client (not the project venv):
    python modal_calibration/calibrate.py            # deploy, measure, replay, collect, stop own apps
Reads data/calibration/plan.json (written by `python -m modal_calibration.calib_task`) and writes
data/calibration/run.json. Analysis: `python -m modal_calibration.analyze` (project venv).

- Each config is its own app `capacitybench-calib-<key>` (the batching knobs live in the decorator).
  CPU only; the batch body sleeps the calib-slow latency for its batch size.
- Each container logs its start (module import and @modal.enter) and stop (@modal.exit) wall times
  to a named modal.Dict; every batch returns its container id and execution start/end.
- The replay runs as a Modal function in the ephemeral app `capacitybench-calib-replay`: 3 cold
  no-op calls (scaledown_window=2, so each one is cold), then 50 warm no-op round trips, then all
  4 configs replayed open-loop from the same schedule.
- At the end this script stops only its own apps (`modal app stop capacitybench-calib-<key>`).
"""
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import modal

T_IMPORT = time.time()

_LOCAL_PLAN = Path(__file__).resolve().parent.parent / "data" / "calibration" / "plan.json"
_REMOTE_PLAN = Path("/root/calib_plan.json")
PLAN = json.loads((_LOCAL_PLAN if _LOCAL_PLAN.exists() else _REMOTE_PLAN).read_text())
CFG = PLAN["configs"]
LAT = {int(k): float(v) for k, v in PLAN["latency_ms"].items()}
EVENTS = "capacitybench-calib-events-1"
PREFIX = "capacitybench-calib-"
KEYS = ("oracle", "over", "fail", "buffer")

image = modal.Image.debian_slim(python_version="3.11").add_local_file(_LOCAL_PLAN, str(_REMOTE_PLAN))


def lat_ms(b: int) -> float:
    """Same linear interpolation as capacitybench.schema.interp_latency."""
    sizes = sorted(LAT)
    if b in LAT:
        return LAT[b]
    hi = next(s for s in sizes if s > b)
    lo = max(s for s in sizes if s < b)
    return LAT[lo] + (LAT[hi] - LAT[lo]) * (b - lo) / (hi - lo)


def _cls_kw(key: str) -> dict:
    c = CFG[key]
    return dict(image=image, timeout=600, min_containers=c["min_containers"],
                buffer_containers=c["buffer_containers"], max_containers=c["max_containers"],
                scaledown_window=c["scaledown_window_s"])


def _batch_kw(key: str) -> dict:
    c = CFG[key]
    return dict(max_batch_size=c["max_batch_size"], wait_ms=c["wait_ms"])


def _log(key: str, cid: str, event: str, value) -> None:
    try:
        modal.Dict.from_name(EVENTS, create_if_missing=True).put(f"{key}|{cid}|{event}", value)
    except Exception as e:  # logging must never break serving
        print(f"event log failed: {e!r}")


def _enter(self, key: str) -> None:
    self.cid = os.environ.get("MODAL_TASK_ID", f"pid{os.getpid()}")
    self.key = key
    _log(key, self.cid, "start", {"import": T_IMPORT, "enter": time.time()})


def _run(self, xs: list) -> list:
    t0 = time.time()
    time.sleep(lat_ms(len(xs)) / 1000.0)
    t1 = time.time()
    return [{"cid": self.cid, "b": len(xs), "t0": t0, "t1": t1} for _ in xs]


def _exit(self) -> None:
    _log(self.key, self.cid, "stop", time.time())


app_oracle = modal.App(PREFIX + "oracle")
app_over = modal.App(PREFIX + "over")
app_fail = modal.App(PREFIX + "fail")
app_buffer = modal.App(PREFIX + "buffer")


@app_oracle.cls(**_cls_kw("oracle"))
class CalibOracle:
    @modal.enter()
    def start(self):
        _enter(self, "oracle")

    @modal.batched(**_batch_kw("oracle"))
    def run(self, xs: list[int]) -> list[dict]:
        return _run(self, xs)

    @modal.exit()
    def stop(self):
        _exit(self)


@app_over.cls(**_cls_kw("over"))
class CalibOver:
    @modal.enter()
    def start(self):
        _enter(self, "over")

    @modal.batched(**_batch_kw("over"))
    def run(self, xs: list[int]) -> list[dict]:
        return _run(self, xs)

    @modal.exit()
    def stop(self):
        _exit(self)


@app_fail.cls(**_cls_kw("fail"))
class CalibFail:
    @modal.enter()
    def start(self):
        _enter(self, "fail")

    @modal.batched(**_batch_kw("fail"))
    def run(self, xs: list[int]) -> list[dict]:
        return _run(self, xs)

    @modal.exit()
    def stop(self):
        _exit(self)


@app_buffer.cls(**_cls_kw("buffer"))
class CalibBuffer:
    @modal.enter()
    def start(self):
        _enter(self, "buffer")

    @modal.batched(**_batch_kw("buffer"))
    def run(self, xs: list[int]) -> list[dict]:
        return _run(self, xs)

    @modal.exit()
    def stop(self):
        _exit(self)


APPS = {"oracle": (app_oracle, "CalibOracle"), "over": (app_over, "CalibOver"),
        "fail": (app_fail, "CalibFail"), "buffer": (app_buffer, "CalibBuffer")}

replay_app = modal.App(PREFIX + "replay")


@replay_app.function(image=image, timeout=60, scaledown_window=2, min_containers=0)
def noop(x: int = 0) -> int:
    return x


@replay_app.function(image=image, timeout=1500)
async def replay(arrivals_ms: list[float], warmup_s: int, keys: list[str], n_cold: int = 3,
                 n_rtt: int = 50, cold_gap_s: float = 20.0) -> dict:
    out: dict = {"cold_ms": [], "rtt_ms": []}
    # Cold no-op calls: scaledown_window=2, so after cold_gap_s idle the next call needs a new container.
    for k in range(n_cold):
        if k:
            await asyncio.sleep(cold_gap_s)
        t = time.time()
        await noop.remote.aio(0)
        out["cold_ms"].append((time.time() - t) * 1000.0)
    # Warm no-op round trips, sequential, back to back.
    await noop.remote.aio(0)
    for _ in range(n_rtt):
        t = time.time()
        await noop.remote.aio(0)
        out["rtt_ms"].append((time.time() - t) * 1000.0)
    out["rtt_median_ms"] = statistics.median(out["rtt_ms"])

    handles = {}
    for key in keys:
        app_name, cls_name = PREFIX + key, {"oracle": "CalibOracle", "over": "CalibOver",
                                            "fail": "CalibFail", "buffer": "CalibBuffer"}[key]
        handles[key] = modal.Cls.from_name(app_name, cls_name)()
    t_start = time.time() + 3.0  # wall time of trace time -warmup_s
    out["t_zero"] = t_start + warmup_s  # wall time of trace time 0

    async def one(key: str, i: int, a_ms: float) -> dict:
        target = t_start + (a_ms / 1000.0 + warmup_s)
        delay = target - time.time()
        if delay > 0:
            await asyncio.sleep(delay)
        ts = time.time()
        rec = {"key": key, "i": i, "arr_ms": a_ms, "t_target": target, "t_send": ts}
        try:
            r = await handles[key].run.remote.aio(i)
            rec.update(ok=True, **r)
        except Exception as e:
            rec.update(ok=False, err=repr(e)[:300])
        rec["t_recv"] = time.time()
        return rec

    jobs = [one(key, i, a) for key in keys for i, a in enumerate(arrivals_ms)]
    out["records"] = await asyncio.gather(*jobs)
    out["t_replay_done"] = time.time()
    return out


def _read_events() -> dict:
    d = modal.Dict.from_name(EVENTS, create_if_missing=True)
    return {k: v for k, v in d.items()}


def main() -> None:
    out_path = _LOCAL_PLAN.parent / "run.json"
    keys = list(KEYS)
    with modal.enable_output():
        for key in keys:
            APPS[key][0].deploy()
    t_deployed = time.time()
    print(f"deployed {keys} at {t_deployed:.1f}", flush=True)
    with modal.enable_output():
        with replay_app.run():
            res = replay.remote(PLAN["arrivals_ms"], PLAN["warmup_s"], keys)
    print(f"replay done; rtt median {res['rtt_median_ms']:.1f} ms; cold {res['cold_ms']}", flush=True)
    res["t_deployed"] = t_deployed
    res["plan_seed"] = PLAN["seed"]
    out_path.write_text(json.dumps(res) + "\n")
    # Watch scale-down after the trace: keep the apps up until trace time `observe_until_s`.
    observe_until = res["t_zero"] + float(os.environ.get("CB_OBSERVE_UNTIL_S", "420"))
    while time.time() < observe_until:
        time.sleep(5)
    res["events_before_stop"] = _read_events()
    res["t_events_read"] = time.time()
    out_path.write_text(json.dumps(res) + "\n")
    for key in keys:
        subprocess.run(["modal", "app", "stop", "-y", PREFIX + key], check=False)
    time.sleep(40)  # exit handlers of stopped containers have a 30 s grace period
    res["events_after_stop"] = _read_events()
    res["t_stopped"] = time.time()
    out_path.write_text(json.dumps(res) + "\n")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

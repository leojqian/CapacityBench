"""Spec 16 (docs/tasks/16-l40s-a100-check.md): the session runner of the L40S/A100 folded-profile hardware check.

    python -m modal_profiling.run_check16 --dry-run           # plan, estimate and commands; $0
    python -m modal_profiling.run_check16 --pilot             # the first item alone
    python -m modal_profiling.run_check16 --parallel 4        # the rest, then the replacements; stops at the cap

Each item is one `modal run modal_profiling/check16_modal.py::check16` child with its own app name (cb16-...). The
runner books each child's printed cost (or its worst case) in data/measured/spend_ledger.json under session "check16",
never starts an item unless booked spend + the worst case of every item in flight + its own stays within $60, kills a
child Modal preempts (booking its elapsed time) or one past its wall limit (booking its worst case), records a stub
exclusion for every item that stored no records, queues one replacement per excluded planned container, and stops
its own apps at the end."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from modal_profiling import check16 as C
from modal_profiling import runner
from modal_profiling import specs as S

ROOT = C.ROOT
LEDGER = runner.LEDGER_PATH
OUT_DIR = runner.MEASURED_DIR / C.DIR
LOG_DIR = runner.MEASURED_DIR / "logs" / C.DIR  # git-ignored (data/measured/logs/)
PREEMPT = "Container terminated due to preemption"
# Ruling (run time, 2027-01-02): Modal gave this workspace one us-west L40S at a time; a second L40S item waited out the
# 600 s schedule limit and was excluded. So at most one L40S item is in flight; other GPUs are limited by --parallel only.
PER_GPU_MAX = {"L40S": 1}
WALL_S = 3300  # schedule limit 600 + driver start 120 + driver timeout 2200 + margins
_lock = threading.Lock()


def measured_path() -> Path:
    return runner.measurement_path(S.PRIMARY_MODEL, OUT_DIR)


def booked_usd() -> float:
    if not Path(LEDGER).exists():
        return 0.0
    return round(sum(s["usd"] for s in json.loads(Path(LEDGER).read_text())["sessions"] if s["session"] == C.SESSION), 4)


def fits(booked: float, in_flight: list, item: C.Item) -> bool:
    return booked + sum(i.budget_usd() for i in in_flight) + item.budget_usd() <= C.CAP_USD + 1e-9


def pick(q: list, in_flight: list, parallel: int, per_gpu: dict = PER_GPU_MAX) -> list:
    """The queue items to launch now, in queue order: up to `parallel` in flight, and at most per_gpu[gpu] per GPU."""
    n = {g: sum(1 for i in in_flight if i.gpu == g) for g in C.GPUS}
    out = []
    for it in q:
        if len(in_flight) + len(out) >= parallel:
            break
        if n.get(it.gpu, 0) >= per_gpu.get(it.gpu, parallel):
            continue
        out.append(it)
        n[it.gpu] = n.get(it.gpu, 0) + 1
    return out


def status() -> dict:
    from analysis import check16_analysis as A

    p = measured_path()
    if not p.exists():
        return {}
    return A.cell_status(A.prepare(json.loads(p.read_text())))


def _has_records(it: C.Item) -> bool:
    p = measured_path()
    if not p.exists():
        return False
    doc = json.loads(p.read_text())
    return any(e.get("protocol") == C.PROTOCOL and e.get("container_index") == it.index
               and e.get("max_batch") == it.batch for e in doc.get("gpus", {}).get(it.gpu, {}).get("validation", []))


def _stub(it: C.Item, reason: str, detail: str) -> None:
    runner.merge_measurement(measured_path(), S.PRIMARY_MODEL, it.gpu, "validation", [{
        "protocol": C.PROTOCOL, "container_index": it.index, "max_batch": it.batch, "wait_ms": C.WAIT_MS,
        "load": None, "excluded": True, "reason": reason, "detail": detail, "app_name": it.app_name,
        "stub": True, "t_unix": time.time()}])


def _spawn(it: C.Item, log):
    env = {**os.environ, "CB_GPU": it.gpu, "CB16_APP": it.app_name, "PYTHONUNBUFFERED": "1",
           "CB_SESSION_ID": "check16-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}
    env.pop("CB_OVERHEAD_REGION", None)
    argv = ["modal", "run", "modal_profiling/check16_modal.py::check16", "--batch", str(it.batch),
            "--container-index", str(it.index), "--out-dir", str(OUT_DIR)]
    log.write("$ " + " ".join(argv) + "\n")
    return subprocess.Popen(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)


def _kill(proc) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _apps() -> list[dict]:
    r = subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True, cwd=ROOT, timeout=60)
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else []


def _name(a: dict) -> str:
    return a.get("description") or a.get("Description") or a.get("name") or ""


def _live(a: dict) -> bool:
    return "stopped" not in str(a.get("State") or a.get("state") or "").lower()


def stop_app(name: str) -> bool:
    """Stop every live app with this exact name; True when none is left live."""
    for a in _apps():
        if _name(a) == name and _live(a):
            subprocess.run(["modal", "app", "stop", "-y", a.get("App ID") or a.get("app_id")], cwd=ROOT, timeout=60,
                           capture_output=True)
    return not any(_name(a) == name and _live(a) for a in _apps())


def stop_own_apps() -> list[str]:
    left = []
    for a in _apps():
        if _name(a).startswith("cb16-") and _live(a):
            stop_app(_name(a))
    for a in _apps():
        if _name(a).startswith("cb16-") and _live(a):
            left.append(_name(a))
    return left


def run_item(it: C.Item, wall_s: float = WALL_S) -> dict:
    """One child, its booking and, if it stored no records, its stub exclusion."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))
    seen = {"cost": None, "preempt": False, "wall": False, "schedule": False, "wrong_gpu": False, "probe": False,
            "model": False}
    with open(LOG_DIR / f"{it.app_name}.log", "a") as log:
        proc = _spawn(it, log)

        def on_wall():
            seen["wall"] = True
            _kill(proc)

        timer = threading.Timer(wall_s, on_wall)
        timer.daemon = True
        timer.start()
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith(PREEMPT):
                    seen["preempt"] = True
                    _kill(proc)
                    break
                if "CB_COST_USD=" in line:
                    seen["cost"] = float(line.split("CB_COST_USD=")[1].split()[0])
                seen["schedule"] |= S.SCHEDULE_MSG in line
                seen["wrong_gpu"] |= S.B18A_WRONG_GPU_MARKER in line
                seen["probe"] |= S.B18A_PROBE_MARKER in line
                seen["model"] |= S.B18A_MODEL_MARKER in line
            rc = proc.wait()
        finally:
            timer.cancel()
    elapsed = time.time() - t0
    if seen["preempt"]:
        stop_app(it.app_name)
        usd = min(it.budget_usd(), (time.time() - t0) * C.rate_per_s_usd(it.gpu))
        outcome = "preempted"
    elif seen["wall"]:
        stop_app(it.app_name)
        usd, outcome = it.budget_usd(), "wall_limit"
    elif seen["cost"] is not None:
        usd, outcome = seen["cost"], "ran" if rc == 0 else "failed"
    else:
        usd, outcome = it.budget_usd(), "no_cost_line"
    usd = round(usd, 4)
    with _lock:
        runner.ledger_add(C.SESSION, usd, LEDGER)
        reason = None
        if not _has_records(it):
            if seen["preempt"]:
                reason = "container_change"
            elif seen["wrong_gpu"]:
                reason = "wrong_gpu"
            elif seen["schedule"]:
                reason = "schedule_timeout"
            elif seen["wall"]:
                reason = "incomplete_trace"
            elif seen["probe"]:
                reason = "loadgen_error"
            else:
                reason = "did_not_start"
            _stub(it, reason, f"runner outcome {outcome}, exit {rc}, {elapsed:.0f} s; see {it.app_name}.log")
    return {"gpu": it.gpu, "batch": it.batch, "index": it.index, "app": it.app_name, "outcome": outcome, "rc": rc,
            "booked_usd": usd, "date": time.strftime("%Y-%m-%d"), "started_utc": started,
            "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(elapsed, 1),
            "stub_reason": reason, "model_mismatch": seen["model"]}


def _session_path() -> Path:
    return OUT_DIR / "session.json"


def _session() -> dict:
    p = _session_path()
    return json.loads(p.read_text()) if p.exists() else {"k": C.K, "cap_usd": C.CAP_USD, "runs": [], "stop": None}


def _save_session(s: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _session_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1) + "\n")
    os.replace(tmp, _session_path())


def session(parallel: int, pilot: bool, wall_s: float = WALL_S) -> dict:
    sess = _session()
    k = int(sess.get("k", C.K))
    if sess.get("stop"):
        raise RuntimeError(f"spec 16 is stopped ({sess['stop']}); nothing was run")
    run = {"mode": "pilot" if pilot else f"parallel-{parallel}", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                              time.gmtime()),
           "booked_before_usd": booked_usd(), "attempts": []}
    sess["runs"].append(run)
    _save_session(sess)
    tried: set = set()
    in_flight: dict = {}
    stop = None
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
        while True:
            q = [i for i in C.queue(status(), k) if i not in tried and i not in in_flight.values()]
            if pilot:
                q = q[:1] if not tried else []
            launched = False
            for it in pick(q, list(in_flight.values()), parallel):
                if not fits(booked_usd(), list(in_flight.values()), it):
                    if not in_flight:
                        stop = "cap"
                    break
                tried.add(it)
                in_flight[ex.submit(run_item, it, wall_s)] = it
                launched = True
                time.sleep(2)  # stagger the modal run starts
            if stop or (not in_flight and not launched):
                break
            done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for f in done:
                in_flight.pop(f)
                res = f.result()
                run["attempts"].append(res)
                _save_session(sess)
                print(json.dumps(res), flush=True)
                if res["model_mismatch"]:
                    stop = "model_mismatch"
            if stop:
                for f in list(in_flight):  # let the running items finish and book
                    res = f.result()
                    run["attempts"].append(res)
                break
    run["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["booked_after_usd"] = booked_usd()
    if stop and not pilot:
        sess["stop"] = stop
    run["stop"] = stop
    _save_session(sess)
    return run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--wall-s", type=float, default=WALL_S)
    a = ap.parse_args(argv)
    sess = _session()
    k = int(sess.get("k", C.K))
    st = status()
    q = C.queue(st, k)
    print(f"spec 16: plan ${sum(i.cost_usd() for i in C.plan_items(k)):.2f} ({len(C.plan_items(k))} items), "
          f"booked ${booked_usd():.4f} of the ${C.CAP_USD:.0f} cap; queue {len(q)} items; status {st}")
    if a.dry_run:
        for it in q:
            print(f"CB_GPU={it.gpu} CB16_APP={it.app_name} modal run modal_profiling/check16_modal.py::check16 "
                  f"--batch {it.batch} --container-index {it.index}   # ${it.cost_usd():.3f} "
                  f"(worst ${it.budget_usd():.3f})")
        return 0
    live = [_name(x) for x in _apps() if _name(x).startswith("cb16-") and _live(x)]
    if live:
        print(f"refused: live spec 16 apps {live}; nothing was run", file=sys.stderr)
        return 2
    try:
        run = session(a.parallel, a.pilot, a.wall_s)
    finally:
        left = stop_own_apps()
        print(f"own apps left live: {left}")
        subprocess.run(["modal", "app", "list"], cwd=ROOT)
    print(f"run ended: stop {run['stop']}, booked ${run['booked_after_usd']:.4f} (session {C.SESSION})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

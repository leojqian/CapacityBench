"""Planner queue model check (docs/tasks/09-planner-queue-model.md): the bulk-service chain for planner v2's queue
term (unit Q) and its busy / slot-trigger inputs (unit I), against the base planner.

Modes (one per invocation):
- `--preconditions`: P1, P2 and P4 on synthetic tasks, namespace `q09dev`, 20 seeds per case, pooled nearest-rank
  p95. At most 3 runs in total (the spec's stopping rule); every run is appended to `dev_log.jsonl`.
- `--timing LABEL`: `predict_v2` on every config of the 86 secondary tasks, one task per process, for this checkout
  and for the base (this checkout with `capacitybench/analytic.py` taken from c2b8e36). Wall time only.
- `--pred-hash` / `--speedup BEFORE_REV`: the bit-identity check for speed-ups (sha256 over `predict_v2`'s outputs on
  every config of two dev8 tasks); `--speedup` logs the before and after hashes.
- `--smoke N`: the gate's pipeline on N slots of namespace `q09smoke` (seed 3010) with `q09smokecheck` traces, written
  to `smoke/`. Never the gate's namespaces.
- `--gate`: the decisive run, after the freeze. Refuses unless the run guard holds; writes `gate.json` and `gate.md`.
- `--verify GATE_JSON`: recomputes the summary, the decisions and the hash rule from the stored rows.

Analysis only: never simulates the held-out seeds of v2 tasks, namespace devg3 or rng seed 3003.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if "--side" not in sys.argv and str(REPO) not in sys.path:   # a side imports its own checkout (PYTHONPATH)
    sys.path.insert(0, str(REPO))

OUT_REL = "results/v2/planner_queue"
OUT = REPO / OUT_REL
DEV_LOG = OUT / "dev_log.jsonl"
SPEC = "docs/tasks/09-planner-queue-model.md"
BASE_COMMIT = "c2b8e36"
SHA_BASE = "0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811"
HASHED = ("analytic", "sim", "grade", "search", "generate", "schema", "slots", "traffic")
GATE_SCRIPT = ("analysis/planner_queue_check.py", "tests/test_planner_queue_check.py")
DEV8 = "results/v2/tuning/dev8/tasks.jsonl"
GAP = "results/v2/planner_gap_check/tasks_gap.jsonl"
V1 = "data/tasks.jsonl"
PROFILES = "data/v2/profiles_rebuilt.json"
N_DEV8 = {"rerank-std": 23, "rerank-deep": 22}
N_GAP = 41
MARGIN = 1.1
HEAD_N = 20
DRAW_N = 10
DRAW_B = (1, 4, 16, 32)
N_TRACES = 5
JUDGE_MIN = 20
WORSEN_MAX = 0.05
BAND = 0.20
Z90 = NormalDist().inv_cdf(0.95)
MAX_PRECOND_RUNS = 3
BUDGET_MEDIAN_S, BUDGET_MAX_S = 120.0, 900.0
GATE = {"namespace": "q09g", "seed": 3009, "trace_role": "q09check", "sample_role": "q09sample", "replicates": 4,
        "profiles": ("rerank-std", "rerank-deep")}
SMOKE = {"namespace": "q09smoke", "seed": 3010, "trace_role": "q09smokecheck", "sample_role": "q09sample",
         "replicates": 4, "profiles": ("rerank-std", "rerank-deep")}
INF = float("inf")


# ---------------------------------------------------------------- small helpers

def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha(p: Path) -> str:
    return _sha_bytes(Path(p).read_bytes())


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hashes(root: Path) -> dict[str, str]:
    return {f"capacitybench/{m}.py": _sha(root / "capacitybench" / f"{m}.py") for m in HASHED}


def _append_log(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(DEV_LOG, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def _log_lines(kind: str | None = None) -> list[dict]:
    if not DEV_LOG.exists():
        return []
    recs = [json.loads(x) for x in DEV_LOG.read_text().splitlines() if x.strip()]
    return [r for r in recs if kind is None or r.get("kind") == kind]


def _require_clean_analytic(root: Path) -> None:
    dirty = _git(root, "status", "--porcelain", "--", "capacitybench")
    if dirty:
        raise SystemExit(f"capacitybench/ has uncommitted changes; commit first so the log names the code:\n{dirty}")


def _machine() -> dict:
    brand = platform.processor()
    try:
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                               check=True).stdout.strip() or brand
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"machine": f"{platform.system()} {platform.machine()} {brand} ({os.cpu_count()} cpus)",
            "python": platform.python_version(), "numpy": np.__version__}


def jsonable(x):
    """Infinities as the string "inf" (gate.json, spec 'Output files'); NaN refused."""
    if isinstance(x, float):
        if math.isnan(x):
            raise ValueError("NaN in output")
        return "inf" if math.isinf(x) else x
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return jsonable(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def unjson(x):
    if x == "inf":
        return INF
    if isinstance(x, dict):
        return {k: unjson(v) for k, v in x.items()}
    if isinstance(x, list):
        return [unjson(v) for v in x]
    return x


# ---------------------------------------------------------------- task sets

def _read(root: Path, rel: str) -> list:
    from capacitybench.generate import read_jsonl
    return list(read_jsonl(root / rel))


def secondary_tasks(root: Path) -> list[tuple[str, object]]:
    """The 86 secondary tasks as (set source, task): dev8 rerank-std and rerank-deep, and spec 07's devg2 gap tasks.
    The counts are asserted."""
    dev8 = [t for t in _read(root, DEV8) if t.profile in N_DEV8]
    gap = _read(root, GAP)
    got = dict(Counter(t.profile for t in dev8))
    if got != N_DEV8 or len(gap) != N_GAP:
        raise SystemExit(f"secondary task counts {got} + {len(gap)}; the spec fixes {N_DEV8} + {N_GAP}")
    return [(f"dev8-{t.profile}", t) for t in dev8] + [(f"devg2-{t.profile}", t) for t in gap]


def pred_hash_tasks(root: Path) -> list:
    """The first steady (task.scenario) rerank-std and the first burst rerank-deep task of dev8, in file order."""
    dev8 = _read(root, DEV8)
    a = next(t for t in dev8 if t.profile == "rerank-std" and t.scenario == "steady")
    b = next(t for t in dev8 if t.profile == "rerank-deep" and t.scenario == "burst")
    return [a, b]


# ---------------------------------------------------------------- speed-up bit identity

def _task_pred_lines(task) -> bytes:
    from capacitybench import analytic
    clear = getattr(analytic, "_cache_clear", None)
    if clear:
        clear()
    out = []
    for c in task.space.enumerate(task.gpus):
        p = analytic.predict_v2(task, c)
        out.append(f"{task.task_id}|{c.model_dump_json()}|{float(p.p95_ms)!r}|{float(p.idle_usd)!r}|"
                   f"{float(p.cost_usd)!r}\n")
    return "".join(out).encode()


def pred_hash(root: Path, workers: int = 2) -> str:
    """sha256 over predict_v2's outputs (repr of the floats), every config of the two pred-hash tasks, in order."""
    tasks = pred_hash_tasks(root)
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        parts = list(ex.map(_task_pred_lines, tasks))
    return _sha_bytes(b"".join(parts))


# ---------------------------------------------------------------- side runner (a checkout's own capacitybench)

def _side(checkout: Path, mode: str, out: Path, extra: list[str]) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--side", mode, "--checkout", str(checkout),
           "--out", str(out), *extra]
    env = {**os.environ, "PYTHONPATH": str(checkout), "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run(cmd, cwd=checkout, env=env, check=True)
    return json.loads(out.read_text())


def _check_imports(root: Path) -> None:
    import capacitybench
    if Path(root).resolve() not in Path(capacitybench.__file__).resolve().parents:
        raise SystemExit(f"capacitybench resolves to {capacitybench.__file__}, not inside {root}")


def make_base_worktree(dest: Path, src_commit: str) -> dict:
    """The base worktree (I-5): src_commit with capacitybench/analytic.py replaced by c2b8e36's, sha asserted."""
    _git(REPO, "worktree", "add", "-q", "--detach", str(dest), src_commit)
    content = subprocess.run(["git", "show", f"{BASE_COMMIT}:capacitybench/analytic.py"], cwd=REPO,
                             capture_output=True, check=True).stdout
    if _sha_bytes(content) != SHA_BASE:
        raise SystemExit(f"{BASE_COMMIT}:capacitybench/analytic.py is not the pinned base")
    (dest / "capacitybench" / "analytic.py").write_bytes(content)
    return {"commit": _git(REPO, "rev-parse", f"{src_commit}^{{commit}}"),
            "analytic_from": f"git show {BASE_COMMIT}:capacitybench/analytic.py", "analytic_sha": SHA_BASE}


def _remove_worktrees(paths) -> None:
    for w in paths:
        if Path(w).exists():
            subprocess.run(["git", "worktree", "remove", "--force", str(w)], cwd=REPO, check=False,
                           capture_output=True)
    subprocess.run(["git", "worktree", "prune"], cwd=REPO, check=False)


# ---------------------------------------------------------------- preconditions

def precondition_cases() -> list[dict]:
    """The spec's cases, ids verbatim. gpu None = the dev8 task's cheapest GPU; "fast16" = its smallest s(16)."""
    cases = []
    for B in (1, 4, 16, 32):
        for rho in (0.3, 0.6, 0.9):
            cases.append(dict(group="P1", case=f"p1-B{B}-rho{rho}", gpu=None, B=B, wait=0, rho=rho,
                              band=[-0.10, 0.10] if rho <= 0.6 else [-0.20, 0.20]))
    for W in (20, 50, 100):
        cases.append(dict(group="P2", case=f"p2-w{W}", gpu=None, B=16, wait=W, rho=0.6, band=[-0.15, 0.15]))
    cases.append(dict(group="P2", case="p2-rearm", gpu=None, B=16, wait=50, rho=0.6, rearm="devg2",
                      band=[-0.15, 0.15]))
    cases.append(dict(group="P2", case="p2-fill", gpu="fast16", B=16, wait=100, rho=0.9, band=[-0.15, 0.15]))
    for name, rps, buf in (("p4-hand60", 60.0, 0), ("p4-hand150", 150.0, 0), ("p4-hand60-buf", 60.0, 1)):
        cases.append(dict(group="P4", case=name, gpu="HAND", B=16, wait=0, rps=rps, mn=1, buf=buf, mx=8,
                          band=[-0.15, 0.40]))
    cases.append(dict(group="P4", case="p4-t4w50", gpu="T4", B=16, wait=50, rho=0.6, mn=4, buf=0, mx=4,
                      band=[-0.15, 0.40]))
    return cases


HAND = dict(name="HAND", price_per_s=0.0002, cold_start_ms=8000, max_batch=32,
            latency_ms={1: 100, 2: 110, 4: 130, 8: 160, 16: 220, 32: 340})   # tests/conftest.py hand_gpu


def build_case(root: Path, case: dict):
    """(task, config) for a precondition case: the first rerank-std dev8 task, gap model removed, steady traffic at
    the case's rate (horizon kept), one container pinned unless the case says otherwise; scaledown 60 s."""
    from capacitybench.schema import Config, GpuOption, TrafficSpec, interp_latency
    base = next(t for t in _read(root, DEV8) if t.profile == "rerank-std")
    upd = {"gap_model": None, "gap_sha256": {}, "rearm_ms": None, "trace_sha256": {}}
    if case.get("rearm") == "devg2":
        upd["rearm_ms"] = _read(root, GAP)[0].rearm_ms
    gpus = base.gpus
    if case["gpu"] == "HAND":
        gpus = {"HAND": GpuOption(**HAND)}
        upd["gpus"] = gpus
        gname = "HAND"
    elif case["gpu"] == "fast16":
        gname = min(gpus, key=lambda n: (interp_latency(gpus[n], 16), n))
    elif case["gpu"] is None:
        gname = min(gpus, key=lambda n: (gpus[n].price_per_s, n))
    else:
        gname = case["gpu"]
    B = case["B"]
    mn, buf, mx = case.get("mn", 1), case.get("buf", 0), case.get("mx", 1)
    if "rps" in case:
        lam = case["rps"]
    else:
        lam = case["rho"] * 1000.0 * B / interp_latency(gpus[gname], B) * mx   # rho per pinned container
    upd["traffic"] = TrafficSpec(kind="steady", horizon_s=base.traffic.horizon_s, base_rps=lam)
    task = base.model_copy(update=upd)
    c = Config(gpu=gname, max_batch_size=B, wait_ms=case["wait"], min_containers=mn, buffer_containers=buf,
               max_containers=mx, scaledown_window_s=60)
    return task, c


def _precond_sim(job) -> np.ndarray:
    root, case, i = job
    from capacitybench import sim, traffic
    from capacitybench.schema import derive_seed
    task, c = build_case(Path(root), case)
    seed = derive_seed(f"{case['case']}", "q09dev", i)
    return sim._simulate_run(task, c, traffic.arrivals(task.traffic, seed), trace_seed=seed).latencies


def run_preconditions(root: Path, workers: int, n_seeds: int = 20) -> dict:
    from capacitybench import analytic, sim
    cases = precondition_cases()
    jobs = [(str(root), cs, i) for cs in cases for i in range(n_seeds)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        lats = list(ex.map(_precond_sim, jobs, chunksize=4))
    out = {"P1": [], "P2": [], "P4": []}
    for k, cs in enumerate(cases):
        task, c = build_case(root, cs)
        pred = float(analytic.predict_v2(task, c).p95_ms)
        simv = float(sim.p95(np.concatenate(lats[k * n_seeds:(k + 1) * n_seeds])))
        ok_vals = math.isfinite(pred) and math.isfinite(simv) and simv > 0
        rel = pred / simv - 1.0 if ok_vals else None
        out[cs["group"]].append({"case": cs["case"], "pred": pred if math.isfinite(pred) else None,
                                 "sim": simv if math.isfinite(simv) else None, "band": cs["band"],
                                 "rel": rel, "in_band": bool(ok_vals and cs["band"][0] <= rel <= cs["band"][1])})
    out["ok"] = all(x["in_band"] for g in ("P1", "P2", "P4") for x in out[g])
    return out


def preconditions_main(a) -> int:
    _require_clean_analytic(REPO)
    runs = _log_lines("preconditions")
    if len(runs) >= MAX_PRECOND_RUNS:
        raise SystemExit(f"{len(runs)} precondition runs already logged; the stopping rule allows {MAX_PRECOND_RUNS}")
    t0 = time.perf_counter()
    res = run_preconditions(REPO, a.workers)
    rec = {"kind": "preconditions", "run": len(runs) + 1, "utc": _utc(), "commit": _git(REPO, "rev-parse", "HEAD"),
           "analytic_sha": _sha(REPO / "capacitybench/analytic.py"), "wall_s": round(time.perf_counter() - t0, 1),
           **res}
    _append_log(rec)
    (OUT / "preconditions.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    for g in ("P1", "P2", "P4"):
        for x in res[g]:
            rel = "n/a" if x["rel"] is None else f"{x['rel']:+.3f}"
            print(f"{x['case']:<16} pred {x['pred']} sim {x['sim']} rel {rel} band {x['band']} "
                  f"{'ok' if x['in_band'] else 'OUT'}")
    print(f"preconditions run {rec['run']}: {'pass' if res['ok'] else 'FAIL'}")
    return 0


# ---------------------------------------------------------------- timing

def _time_task(task) -> dict:
    from capacitybench import analytic
    clear = getattr(analytic, "_cache_clear", None)
    if clear:
        clear()
    cs = list(task.space.enumerate(task.gpus))
    t0 = time.perf_counter()
    for c in cs:
        analytic.predict_v2(task, c)
    return {"task_id": task.task_id, "kind": task.traffic.kind, "scenario": task.scenario,
            "n_configs": len(cs), "wall_s": round(time.perf_counter() - t0, 2)}


def timing_side(a) -> int:
    root = Path(a.checkout).resolve()
    _check_imports(root)
    tasks = [t for _, t in secondary_tasks(root)]
    if a.task_ids:
        want = a.task_ids.split(",")
        tasks = [t for t in tasks if t.task_id in want]
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        per = list(ex.map(_time_task, tasks))
    Path(a.out).write_text(json.dumps({"analytic_sha": _sha(root / "capacitybench/analytic.py"), "per_task": per}))
    return 0


def _summ_times(per: list[dict]) -> tuple[float, float]:
    w = [x["wall_s"] for x in per]
    return float(np.median(w)), float(max(w))


def timing_main(a) -> int:
    _require_clean_analytic(REPO)
    label = a.timing
    tmp = Path(tempfile.mkdtemp(prefix="q09timing-"))
    wt = tmp / "base"
    extra = ["--workers", str(a.workers)] + (["--task-ids", a.task_ids] if a.task_ids else [])
    try:
        cand = _side(REPO, "timing", tmp / "cand.json", extra)
        base = None
        if not a.no_base:
            make_base_worktree(wt, "HEAD")
            base = _side(wt, "timing", tmp / "base.json", extra)
    finally:
        _remove_worktrees([wt])
        shutil.rmtree(tmp, ignore_errors=True)
    med, mx = _summ_times(cand["per_task"])
    bmed, bmx = _summ_times(base["per_task"]) if base else (None, None)
    rec = {"kind": "timing", "label": label, "utc": _utc(), "commit": _git(REPO, "rev-parse", "HEAD"),
           "analytic_sha": cand["analytic_sha"], "workers": a.workers, "task_ids": a.task_ids,
           "median_s": med, "max_s": mx, "base_median_s": bmed, "base_max_s": bmx,
           "met_budget": med <= BUDGET_MEDIAN_S and mx <= BUDGET_MAX_S, **_machine(),
           "per_task": cand["per_task"], "base_per_task": base["per_task"] if base else None}
    _append_log(rec)
    if not a.task_ids:
        (OUT / f"timing_{label}.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    by = defaultdict(list)
    for x in cand["per_task"]:
        by[x["kind"]].append(x["wall_s"])
    print(f"timing {label}: median {med:.1f}s max {mx:.1f}s (base {bmed} / {bmx}); "
          + "; ".join(f"{k}: median {np.median(v):.1f} max {max(v):.1f} (n={len(v)})" for k, v in sorted(by.items()))
          + f"; budget {'met' if rec['met_budget'] else 'MISSED'}")
    return 0


def pred_hash_main(a) -> int:
    h = pred_hash(REPO)
    rec = {"kind": "pred_hash", "utc": _utc(), "commit": _git(REPO, "rev-parse", "HEAD"),
           "analytic_sha": _sha(REPO / "capacitybench/analytic.py"),
           "analytic_dirty": bool(_git(REPO, "status", "--porcelain", "--", "capacitybench/analytic.py")),
           "pred_hash": h, "tasks": [t.task_id for t in pred_hash_tasks(REPO)]}
    _append_log(rec)
    print(f"pred_hash {h}")
    return 0


def pred_hash_side(a) -> int:
    root = Path(a.checkout).resolve()
    _check_imports(root)
    Path(a.out).write_text(json.dumps({"pred_hash": pred_hash(root), "analytic_sha":
                                       _sha(root / "capacitybench/analytic.py")}))
    return 0


def speedup_main(a) -> int:
    """Log a speed-up: the pred hash at BEFORE_REV and at HEAD (both committed), and whether they are identical."""
    _require_clean_analytic(REPO)
    tmp = Path(tempfile.mkdtemp(prefix="q09speed-"))
    wt = tmp / "before"
    try:
        _git(REPO, "worktree", "add", "-q", "--detach", str(wt), a.speedup)
        before = _side(wt, "pred_hash", tmp / "before.json", [])
    finally:
        _remove_worktrees([wt])
        shutil.rmtree(tmp, ignore_errors=True)
    after = pred_hash(REPO)
    rec = {"kind": "speedup", "utc": _utc(), "before_commit": _git(REPO, "rev-parse", f"{a.speedup}^{{commit}}"),
           "before_analytic_sha": before["analytic_sha"], "before_hash": before["pred_hash"],
           "after_commit": _git(REPO, "rev-parse", "HEAD"), "after_analytic_sha": _sha(REPO / "capacitybench/analytic.py"),
           "after_hash": after, "identical": before["pred_hash"] == after, "note": a.note,
           "tasks": [t.task_id for t in pred_hash_tasks(REPO)]}
    _append_log(rec)
    print(f"speedup: before {rec['before_hash']} after {after} identical {rec['identical']}")
    return 0 if rec["identical"] else 1


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--preconditions", action="store_true")
    g.add_argument("--timing", metavar="LABEL", choices=("chain", "candidate", "I", "dev"))
    g.add_argument("--pred-hash", action="store_true")
    g.add_argument("--speedup", metavar="BEFORE_REV")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--task-ids", default=None, help="timing: only these secondary tasks (comma-separated); not saved")
    ap.add_argument("--no-base", action="store_true", help="timing: skip the base side")
    ap.add_argument("--note", default="")
    ap.add_argument("--side", help=argparse.SUPPRESS)
    ap.add_argument("--checkout", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.side:
        return {"timing": timing_side, "pred_hash": pred_hash_side}[a.side](a)
    if a.preconditions:
        return preconditions_main(a)
    if a.timing:
        return timing_main(a)
    if a.pred_hash:
        return pred_hash_main(a)
    if a.speedup:
        return speedup_main(a)
    ap.error("choose a mode")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

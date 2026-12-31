"""Planner queue model check (docs/tasks/09-planner-queue-model.md): the bulk-service chain for planner v2's queue
term (unit Q) and its busy / slot-trigger inputs (unit I), against the base planner.

Modes (one per invocation):
- `--preconditions`: P1, P2, P4 and P5 on synthetic tasks, namespace `q09dev`, 20 seeds per case, pooled nearest-rank
  p95. At most 3 counted runs (lines with "revision" >= 7; the spec's stopping rule); every run is appended to
  `dev_log.jsonl`.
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
PRECOND_REVISION = 7          # every precondition line from revision 7 on carries it; only those count (V-11, W-5)
PRECOND_GROUPS = ("P1", "P2", "P4", "P5")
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
                          band=[-0.25, 0.60]))
    cases.append(dict(group="P4", case="p4-t4w50", gpu="T4", B=16, wait=50, rho=0.6, mn=4, buf=0, mx=4,
                      band=[-0.25, 0.60]))
    for k in (3, 6, 12):                 # P5 (revision 6): k pinned, per-container load 0.5 on the raw table
        for B in (2, 24):
            for v, wait, gap in (("w0", 0, None), ("w20g", 20, "devg2")):
                cases.append(dict(group="P5", case=f"p5-k{k}-B{B}-{v}", gpu=None, B=B, wait=wait, rho=0.5, mn=k,
                                  buf=0, mx=k, gap=gap, band=[-0.25, 1.50]))
    return cases


HAND = dict(name="HAND", price_per_s=0.0002, cold_start_ms=8000, max_batch=32,
            latency_ms={1: 100, 2: 110, 4: 130, 8: 160, 16: 220, 32: 340})   # tests/conftest.py hand_gpu


def build_case(root: Path, case: dict):
    """(task, config) for a precondition case: the first rerank-std dev8 task, gap model removed, steady traffic at
    the case's rate (horizon kept), one container pinned unless the case says otherwise; scaledown 60 s. The rate
    uses the raw profile table; a P5 `w20g` case then gets the first devg2 gap task's gap_model (rearm_ms None,
    shas empty)."""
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
    if case.get("gap") == "devg2":
        upd["gap_model"] = _read(root, GAP)[0].gap_model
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
    out = {g: [] for g in PRECOND_GROUPS}
    for k, cs in enumerate(cases):
        task, c = build_case(root, cs)
        pred = float(analytic.predict_v2(task, c).p95_ms)
        simv = float(sim.p95(np.concatenate(lats[k * n_seeds:(k + 1) * n_seeds])))
        ok_vals = math.isfinite(pred) and math.isfinite(simv) and simv > 0
        rel = pred / simv - 1.0 if ok_vals else None
        out[cs["group"]].append({"case": cs["case"], "pred": pred if math.isfinite(pred) else None,
                                 "sim": simv if math.isfinite(simv) else None, "band": cs["band"],
                                 "rel": rel, "in_band": bool(ok_vals and cs["band"][0] <= rel <= cs["band"][1])})
    out["ok"] = all(x["in_band"] for g in PRECOND_GROUPS for x in out[g])
    return out


def counted_runs(lines: list[dict]) -> list[dict]:
    """The precondition runs that count toward the limit: lines with "revision" >= 7 (revision 5's do not). A run
    counts from its "started" line, so a killed run still counts (N6); its "completed" line is not a second run. A
    revision-7 line without a status (written before start lines existed) is one completed run."""
    return [r for r in lines if r.get("kind") == "preconditions" and r.get("revision", 0) >= PRECOND_REVISION
            and r.get("status", "started") == "started"]


def preconditions_main(a) -> int:
    _require_clean_analytic(REPO)
    runs = counted_runs(_log_lines("preconditions"))
    if len(runs) >= MAX_PRECOND_RUNS:
        raise SystemExit(f"{len(runs)} precondition runs already logged; the stopping rule allows {MAX_PRECOND_RUNS}")
    head = {"kind": "preconditions", "revision": PRECOND_REVISION, "run": len(runs) + 1,
            "commit": _git(REPO, "rev-parse", "HEAD"), "analytic_sha": _sha(REPO / "capacitybench/analytic.py")}
    _append_log({**head, "status": "started", "utc": _utc()})       # counted before anything is computed (M-1)
    t0 = time.perf_counter()
    res = run_preconditions(REPO, a.workers)
    rec = {**head, "status": "completed", "utc": _utc(), "wall_s": round(time.perf_counter() - t0, 1), **res}
    _append_log(rec)
    (OUT / "preconditions.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    for g in PRECOND_GROUPS:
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


# ---------------------------------------------------------------- the gate's rules (pure; --verify reuses them)

def median_inf(xs) -> float | None:
    """Median with inf as +inf (an even count averages the middle two; inf if either is inf). None if empty."""
    v = sorted(float(x) for x in xs)
    n = len(v)
    if n == 0:
        return None
    if n % 2:
        return v[n // 2]
    a, b = v[n // 2 - 1], v[n // 2]
    return INF if math.isinf(a) or math.isinf(b) else (a + b) / 2.0


def err_p95(sim_p95: list[float], pred: float) -> float:
    """e = |log(sim / pred)|, sim the median of the simulated p95s (drops: +inf). 0 if both are infinite, +inf if one
    is. A non-positive value (no measured request) counts as a miss: +inf."""
    s = median_inf(sim_p95)
    if math.isinf(s) and math.isinf(pred):
        return 0.0
    if math.isinf(s) or math.isinf(pred) or s <= 0 or pred <= 0:
        return INF
    return abs(math.log(s / pred))


def err_idle(sim_idle: list[float], pred_idle: float, budget: float) -> float:
    """|sim idle - pred idle| / idle budget, sim idle the median over the traces; +inf if the prediction is."""
    s = median_inf(sim_idle)
    if math.isinf(pred_idle) or math.isinf(s):
        return 0.0 if math.isinf(pred_idle) and math.isinf(s) else INF
    return abs(s - pred_idle) / budget


def worsening(cand: float | None, base: float | None) -> float | None:
    """Candidate median minus base median, with inf - inf = 0 and inf - finite = +inf."""
    if cand is None or base is None:
        return None
    if math.isinf(cand) and math.isinf(base):
        return 0.0
    if math.isinf(cand):
        return INF
    if math.isinf(base):
        return -INF
    return cand - base


def wilson(k: int, n: int, z: float = Z90) -> list[float] | None:
    """90% Wilson score interval for k of n; None when n = 0."""
    if n == 0:
        return None
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def _rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": (k / n) if n else None, "wilson90": wilson(k, n)}


def p95_feasible(pred: float, target: float) -> bool:
    return MARGIN * pred <= target


def p95_passes(sim_p95: list[float], target: float) -> bool:
    """Meets the p95 target (sim.meets: p95 <= target) on at least 4 of 5 traces."""
    return sum(s <= target for s in sim_p95) >= 4


def in_band(pred: float, target: float) -> bool:
    """The planner's own boundary band: 1.1 x its predicted p95 within +-20% of the target."""
    return math.isfinite(pred) and abs(MARGIN * pred - target) <= BAND * target


def fp_p95(rows: list[dict], key: str, band: bool = False) -> dict:
    """False passes on p95 over the planner's own predicted-feasible configs (in its own band if band)."""
    sel = [r for r in rows if p95_feasible(r[key]["p95"], r["target_p95"])
           and (not band or in_band(r[key]["p95"], r["target_p95"]))]
    return _rate(sum(not p95_passes(r["sim_p95"], r["target_p95"]) for r in sel), len(sel))


def ff_p95(rows: list[dict], key: str) -> dict:
    """False fails (reported, never judged): predicted infeasible on p95, passes p95 in simulation."""
    sel = [r for r in rows if not p95_feasible(r[key]["p95"], r["target_p95"])]
    return _rate(sum(p95_passes(r["sim_p95"], r["target_p95"]) for r in sel), len(sel))


def fp_idle(rows: list[dict], key: str) -> dict:
    """False passes on idle: predicted idle <= budget, simulated idle over budget on 2 or more of 5 traces."""
    sel = [r for r in rows if r[key]["idle"] <= r["idle_budget"]]
    return _rate(sum(sum(s > r["idle_budget"] for s in r["sim_idle"]) >= 2 for r in sel), len(sel))


def crit3(cand: dict, base: dict) -> bool:
    """'No higher', with N4's rules for undefined rates."""
    if base["rate"] is None:
        return True
    if cand["rate"] is None:
        return False
    return cand["rate"] <= base["rate"]


UNITS = {"Q": ("in_sample_Q", "pred_Q", "pred_base"), "I": ("in_sample_I", "pred_I", "pred_Q")}


def _err(unit: str, r: dict, key: str) -> float:
    if unit == "Q":
        return err_p95(r["sim_p95"], r[key]["p95"])
    return err_idle(r["sim_idle"], r[key]["idle"], r["idle_budget"])


def summarize_unit(rows: list[dict], unit: str) -> dict | None:
    """One set's numbers for one unit, from its rows. None when the unit has no rows (unit I absent)."""
    flag, ck, bk = UNITS[unit]
    rs = [r for r in rows if r.get(flag)]
    if not rs:
        return None
    ec = [_err(unit, r, ck) for r in rs]
    eb = [_err(unit, r, bk) for r in rs]
    cells = {}
    for cell in sorted({r["cell"] for r in rs}):
        idx = [i for i, r in enumerate(rs) if r["cell"] == cell]
        mc, mb = median_inf(ec[i] for i in idx), median_inf(eb[i] for i in idx)
        cells[cell] = {"n": len(idx), "judged": len(idx) >= JUDGE_MIN, "median_e_cand": mc, "median_e_base": mb,
                       "worsening": worsening(mc, mb)}
    judged = [c["worsening"] for c in cells.values() if c["judged"]]
    out = {"n": len(rs), "median_e_cand": median_inf(ec), "median_e_base": median_inf(eb),
           "max_cell_worsening": max(judged) if judged else None, "cells": cells}
    if unit == "Q":
        out.update(fp_cand=fp_p95(rs, ck), fp_base=fp_p95(rs, bk), fp_band_cand=fp_p95(rs, ck, True),
                   fp_band_base=fp_p95(rs, bk, True), ff_cand=ff_p95(rs, ck), ff_base=ff_p95(rs, bk))
    else:
        out.update(fp_cand=fp_idle(rs, ck), fp_base=fp_idle(rs, bk), fp_band_cand=None, fp_band_base=None)
    c1 = out["median_e_cand"] is not None and out["median_e_cand"] < out["median_e_base"]
    c2 = out["max_cell_worsening"] is None or out["max_cell_worsening"] <= WORSEN_MAX
    c3 = crit3(out["fp_cand"], out["fp_base"]) and (unit == "I" or crit3(out["fp_band_cand"], out["fp_band_base"]))
    out["criteria"] = {"1_median_lower": c1, "2_no_cell_worse": c2, "3_false_pass_no_higher": c3}
    return out


def summarize(rows: list[dict]) -> dict:
    return {s: {u: summarize_unit([r for r in rows if r["set"] == s], u) for u in UNITS}
            for s in ("confirmatory", "secondary")}


def decide(summary: dict, timing_ok: bool, unit_i: str) -> dict:
    """The adoption rules on the confirmatory set. I is not_tested exactly when Q is rejected or unit I not frozen."""
    sq = summary["confirmatory"]["Q"]
    q_ok = sq is not None and all(sq["criteria"].values()) and bool(timing_ok)
    d = {"Q": "adopt" if q_ok else "reject"}
    si = summary["confirmatory"]["I"]
    if not q_ok or unit_i != "frozen":
        d["I"] = "not_tested"
    else:
        d["I"] = "adopt" if si is not None and all(si["criteria"].values()) else "reject"
    return d


def timing_met(t: dict | None) -> bool:
    return t is not None and t["median_s"] <= BUDGET_MEDIAN_S and t["max_s"] <= BUDGET_MAX_S


def freeze_checks(freeze: dict) -> list[str]:
    """freeze.json's timing records must be measured on the frozen code (W-7): timing_candidate's analytic_sha is
    sha_Q, and timing_I's is sha_I when unit I is frozen. Returns the failures."""
    out = []
    t = freeze.get("timing_candidate")
    if not t or t.get("analytic_sha") != freeze.get("sha_Q"):
        out.append("timing_candidate's analytic_sha is not sha_Q")
    if freeze.get("unit_I") == "frozen":
        ti = freeze.get("timing_I")
        if not ti or ti.get("analytic_sha") != freeze.get("sha_I"):
            out.append("timing_I's analytic_sha is not sha_I")
    return out


def timing_ok_from(freeze: dict | None) -> bool:
    """Criterion 4 from freeze.json: timing_candidate met the budget and was measured on sha_Q."""
    if not freeze:
        return False
    t = freeze.get("timing_candidate")
    return bool(timing_met(t) and t.get("analytic_sha") == freeze.get("sha_Q"))


FREEZE_TIMING_KEYS = ("median_s", "max_s", "base_median_s", "base_max_s", "analytic_sha", "machine", "python", "numpy")


def freeze_timing(rec: dict | None) -> dict | None:
    """A timing record cut to freeze.json's schema keys (M-6); for whoever writes freeze.json."""
    return None if rec is None else {k: rec[k] for k in FREEZE_TIMING_KEYS}


def freeze_preconditions(rec: dict) -> dict:
    """A precondition run's results cut to freeze.json's schema: per group, {case, pred, sim, band} (M-6)."""
    return {g: [{k: x[k] for k in ("case", "pred", "sim", "band")} for x in rec[g]] for g in PRECOND_GROUPS}


def hash_rule(hashes: dict, freeze: dict) -> bool:
    """Only analytic.py differs between base, Q and I; base is the pinned base, Q is sha_Q, I is sha_I; the I entry
    is present exactly when unit I is frozen (N-6)."""
    want = {"base": freeze["sha_base"], "Q": freeze["sha_Q"]}
    if freeze["unit_I"] == "frozen":
        want["I"] = freeze["sha_I"]
    if set(hashes) != set(want) or freeze["sha_base"] != SHA_BASE:
        return False
    a = "capacitybench/analytic.py"
    if any(hashes[v].get(a) != s for v, s in want.items()):
        return False
    files = set(hashes["base"])
    if any(set(h) != files for h in hashes.values()) or files != {f"capacitybench/{m}.py" for m in HASHED}:
        return False
    return all(hashes[v][f] == hashes["base"][f] for v in hashes for f in files if f != a)


# ---------------------------------------------------------------- sampling

def ranked_from(task, cfgs: list, preds: np.ndarray, margin: float = MARGIN) -> list[int]:
    """Indices of cfgs in analytic.ranked_v2's order, from stored predictions [p95, idle, cost]: predicted feasible
    (margin x p95 <= target and idle <= budget) cheapest first, then the rest by p95, then cost; ties: grid rank."""
    from capacitybench.search import config_rank
    tg = task.targets
    rank = [config_rank(task, c) for c in cfgs]
    ok = [i for i in range(len(cfgs)) if margin * preds[i, 0] <= tg.p95_ms and preds[i, 1] <= tg.idle_budget_usd]
    oks = set(ok)
    rest = [i for i in range(len(cfgs)) if i not in oks]
    ok.sort(key=lambda i: (preds[i, 2], rank[i]))
    rest.sort(key=lambda i: (preds[i, 0], preds[i, 2], rank[i]))
    return ok + rest


def feasible_head(task, cfgs: list, preds: np.ndarray, k: int = HEAD_N) -> list[int]:
    tg = task.targets
    out = []
    for i in ranked_from(task, cfgs, preds):
        if not (MARGIN * preds[i, 0] <= tg.p95_ms and preds[i, 1] <= tg.idle_budget_usd):
            break
        out.append(i)
    return out[:k]


def random_draw(task, cfgs: list, role: str) -> list[int]:
    """One generator per task, consumed in B order 1, 4, 16, 32: rng.choice(len(L_B), size=min(10, len(L_B)),
    replace=False) over the configs with that B, in enumeration order."""
    from capacitybench.schema import derive_seed
    rng = np.random.default_rng(derive_seed(task.task_id, role, 0))
    out = []
    for B in DRAW_B:
        L = [i for i, c in enumerate(cfgs) if c.max_batch_size == B]
        out += [L[j] for j in rng.choice(len(L), size=min(DRAW_N, len(L)), replace=False)]
    return out


def union(*lists) -> list[int]:
    seen, out = set(), []
    for lst in lists:
        for i in lst:
            if i not in seen:
                seen.add(i)
                out.append(i)
    return out


def is_wait0(c) -> bool:
    """The diagnostics' "wait 0" group: not windowed in the chain's sense (B = 1 executes at once whatever its wait)."""
    return not (c.wait_ms > 0 and c.max_batch_size > 1)


def cell_of(src: str, task, c) -> str:
    return f"{src}/{task.scenario}/{'B1' if c.max_batch_size == 1 else 'B>1'}"


# ---------------------------------------------------------------- the run guard

def guard_checks(tree_clean: bool, head_analytic_sha: str, freeze: dict | None, gate_exists: bool,
                 script_shas: dict) -> list[str]:
    """The five conditions under which the gate runs (N-2). Returns the failures (empty: the gate may run)."""
    if freeze is None:
        return ["freeze.json does not exist"]
    out = []
    if not tree_clean:
        out.append("the tree is not clean")
    if head_analytic_sha != freeze.get("last_sha"):
        out.append("HEAD's analytic.py is not freeze.json's last_sha")
    if freeze.get("sha_base") != SHA_BASE:
        out.append("freeze.json's sha_base is not the pinned base")
    if gate_exists:
        out.append("gate.json already exists")
    if not freeze.get("sha_gate_script") or script_shas != freeze.get("sha_gate_script"):
        out.append("the gate script or its tests differ from sha_gate_script")
    return out


def _guard_state(root: Path) -> tuple:
    fz = root / OUT_REL / "freeze.json"
    freeze = json.loads(fz.read_text()) if fz.exists() else None
    clean = _git(root, "status", "--porcelain") == ""
    return (clean, _sha(root / "capacitybench/analytic.py"), freeze, (root / OUT_REL / "gate.json").exists(),
            {f: _sha(root / f) for f in GATE_SCRIPT})


def _freeze_commits(root: Path, freeze: dict) -> dict:
    """The Q and I freeze commits: the oldest commits touching freeze.json whose analytic.py is sha_Q / sha_I."""
    commits = _git(root, "log", "--reverse", "--format=%H", "--", f"{OUT_REL}/freeze.json").split()
    out = {}
    for c in commits:
        content = subprocess.run(["git", "show", f"{c}:capacitybench/analytic.py"], cwd=root, capture_output=True,
                                 check=True).stdout
        s = _sha_bytes(content)
        if s == freeze["sha_Q"] and "Q" not in out:
            out["Q"] = c
        if freeze["unit_I"] == "frozen" and s == freeze.get("sha_I") and "I" not in out:
            out["I"] = c
    if "Q" not in out or (freeze["unit_I"] == "frozen" and "I" not in out):
        raise SystemExit(f"cannot find the freeze commits for {freeze['sha_Q']} / {freeze.get('sha_I')}")
    return out


# ---------------------------------------------------------------- sides: predictions and details in a checkout

def _predict_job(job) -> dict:
    path, task_id, out_dir = job
    from capacitybench import analytic
    task = next(t for t in _read_abs(path) if t.task_id == task_id)
    clear = getattr(analytic, "_cache_clear", None)
    if clear:
        clear()
    cfgs = list(task.space.enumerate(task.gpus))
    t0 = time.perf_counter()
    arr = np.array([[p.p95_ms, p.idle_usd, p.cost_usd] for p in (analytic.predict_v2(task, c) for c in cfgs)],
                   dtype=np.float64)
    wall = time.perf_counter() - t0
    f = Path(out_dir) / f"{task_id}.npy"
    np.save(f, arr)
    return {"task_id": task_id, "npy": str(f), "wall_s": round(wall, 2), "n": len(cfgs)}


def _read_abs(path: str) -> list:
    from capacitybench.generate import read_jsonl
    return list(read_jsonl(Path(path)))


def _v1_job(job) -> dict:
    """Diagnostic 3 on one v1 task: one prediction pass; queueing_v2 at every calibrate_v1 margin; plan_probe at
    margin 1.1 and delta* (0.0); graded as calibrate_v1 grades them (search.grade_config, held-out seeds)."""
    path, task_id = job
    from analysis.calibrate_v1 import BUDGET, MARGINS
    from capacitybench import analytic, search
    task = next(t for t in _read_abs(path) if t.task_id == task_id)
    cfgs = list(task.space.enumerate(task.gpus))
    preds = np.array([[p.p95_ms, p.idle_usd, p.cost_usd] for p in (analytic.predict_v2(task, c) for c in cfgs)])
    pmap = {c: analytic.Prediction(*map(float, preds[i])) for i, c in enumerate(cfgs)}
    out = {"task_id": task_id, "queueing_v2": {}}
    for m in MARGINS:
        c = cfgs[ranked_from(task, cfgs, preds, m)[0]]
        g = search.grade_config(task, c)
        out["queueing_v2"][str(m)] = {"config": c.model_dump(), "passed": g.passed, "score": g.score}
    real = analytic.ranked_v2
    analytic.ranked_v2 = lambda t, mg: [(cfgs[i], pmap[cfgs[i]]) for i in ranked_from(t, cfgs, preds, mg)]
    try:
        hist = search.plan_probe_search(task, search.dev_probe(task), BUDGET, MARGIN)
    finally:
        analytic.ranked_v2 = real
    c = search.choose(task, hist, search.DELTA_STAR)
    g = search.grade_config(task, c)
    out["plan_probe"] = {"config": c.model_dump(), "passed": g.passed, "score": g.score}
    return out


def predict_side(a) -> int:
    root = Path(a.checkout).resolve()
    _check_imports(root)
    from capacitybench import search
    if search.DELTA_STAR != 0.0:
        raise SystemExit(f"DELTA_STAR is {search.DELTA_STAR}; the spec fixes 0.0")
    man = json.loads(Path(a.manifest).read_text())
    jobs = [(x["path"], x["task_id"], man["npy_dir"]) for x in man["tasks"]]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(_predict_job, jobs))
        v1 = list(ex.map(_v1_job, [(man["v1_path"], tid) for tid in man["v1_ids"]])) if man["v1_ids"] else []
    Path(a.out).write_text(json.dumps({"checkout_commit": _git(root, "rev-parse", "HEAD"), "hashes": _hashes(root),
                                       "tasks": res, "v1": v1, "wall_s": round(time.perf_counter() - t0, 1)}))
    return 0


def _detail_job(job) -> list[dict]:
    """Per sampled config: the predicted serving count per segment (chain versions), and predicted billed, busy and
    cold container-seconds (busy from unit I's chain when the version has it, else the base formula)."""
    path, task_id, cfg_dicts = job
    from capacitybench import analytic
    from capacitybench.generate import traffic_rates
    from capacitybench.schema import Config, interp_latency
    task = next(t for t in _read_abs(path) if t.task_id == task_id)
    out = []
    for d in cfg_dicts:
        c = Config(**d)
        p = analytic.predict_v2(task, c)
        rec = {"serving": analytic._serving(task, c) if hasattr(analytic, "_serving") else None}
        if math.isfinite(p.cost_usd):
            g = analytic._gpu(task, c)
            n = analytic._containers_needed(task, c)
            if hasattr(analytic, "_busy_chain"):
                busy = analytic._busy_chain(task, c)
            else:
                mean = traffic_rates(task.traffic)[0]
                be = analytic.effective_batch(task, c)
                busy = mean * task.traffic.horizon_s * interp_latency(g, max(1, round(be))) / (1000.0 * be)
            rec.update(billed_s=p.cost_usd / g.price_per_s, busy_s=busy, cold_s=analytic._on_demand(task, c, n)[1])
        out.append(rec)
    return out


def detail_side(a) -> int:
    root = Path(a.checkout).resolve()
    _check_imports(root)
    man = json.loads(Path(a.manifest).read_text())
    jobs = [(x["path"], x["task_id"], x["configs"]) for x in man["tasks"]]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(_detail_job, jobs))
    Path(a.out).write_text(json.dumps({"checkout_commit": _git(root, "rev-parse", "HEAD"),
                                       "details": {x["task_id"]: r for x, r in zip(man["tasks"], res)}}))
    return 0


# ---------------------------------------------------------------- simulations (version-independent, driver side)

def _ready_by_segment(containers, segs, H_ms: float) -> list[float]:
    """Time-averaged ready (not cold) container count per segment [a, b) of [0, H)."""
    out, t0 = [], 0.0
    for dur, _ in segs:
        a, b = t0, t0 + dur * 1000.0
        t0 = b
        tot = 0.0
        for _, ready, stop in containers:
            if ready is None:
                continue
            lo, hi = max(ready, a), min(H_ms if stop is None else stop, b)
            if hi > lo:
                tot += hi - lo
        out.append(tot / (b - a) if b > a else 0.0)
    return out


def _sim_job(job) -> dict:
    path, task_id, cfg_dicts, role, with_containers = job
    from capacitybench import analytic, grade, sim
    from capacitybench.schema import Config, derive_seed
    task = next(t for t in _read_abs(path) if t.task_id == task_id)
    seeds = [derive_seed(task.task_id, role, i) for i in range(N_TRACES)]
    segs = analytic._segments(task.traffic)
    H_ms = task.traffic.horizon_s * 1000.0
    arrs = {s: grade._trace(task, s) for s in seeds}
    for s in seeds:
        grade._check_tables(task, s)
    out = []
    for d in cfg_dicts:
        c = Config(**d)
        rec = {k: [] for k in ("p95", "idle", "billed_s", "busy_s", "cold_s", "cost", "meets_all")}
        ready, stops = [], []
        for s in seeds:
            run = sim._simulate_run(task, c, arrs[s], trace_seed=s)       # full simulation, as grade.evaluate
            r = run.result
            rec["p95"].append(float(r.p95_ms))
            rec["idle"].append(float(r.idle_usd))
            rec["billed_s"].append(float(r.billed_s))
            rec["busy_s"].append(float(r.busy_s))
            rec["cold_s"].append(float(r.cold_start_s))
            rec["cost"].append(float(r.cost_usd))
            rec["meets_all"].append(all(sim.meets(task, r).values()))
            if with_containers:
                ready.append(_ready_by_segment(run.containers, segs, H_ms))
                if c.buffer_containers > 0:
                    stops.append([round(st / 1000.0, 1) for _, _, st in run.containers if st is not None])
        if with_containers:
            rec["ready_by_segment"] = [float(np.mean(col)) for col in zip(*ready)]
            rec["segment_s"] = [float(dur) for dur, _ in segs]
            if c.buffer_containers > 0:
                rec["stop_times_s"] = stops
        out.append(rec)
    return out


def _score(choice: dict, oracle: dict) -> float:
    passed = sum(choice["meets_all"]) >= 4
    if not passed:
        return 0.0
    cc, oc = float(np.mean(choice["cost"])), float(np.mean(oracle["cost"]))
    return 1.0 if cc <= 0 else min(1.0, oc / cc)


# ---------------------------------------------------------------- the gate pipeline

def _generate(out_dir: Path, recipe: dict, limit: int | None, workers: int) -> tuple[Path, dict]:
    from capacitybench import generate, generate_v2, tune_v2
    main = generate_v2.main_slots_v2b(replicates=recipe["replicates"], namespace=recipe["namespace"],
                                      profiles=tuple(recipe["profiles"]))
    if limit is not None:
        main = main[:limit]
    out = out_dir / "tasks_confirmatory.jsonl"
    t0 = time.perf_counter()
    res = generate.generate(main, [], seed=recipe["seed"], out=out, log_path=out_dir / "generation_log.jsonl",
                            workers=workers, sampler=tune_v2.sampler_for(None, REPO / PROFILES))
    wall = time.perf_counter() - t0
    by_index = {st.slot.index: st for st in res["states"]}
    cells = defaultdict(lambda: {"slots": 0, "accepted": 0})
    for s in main:
        cell = f"{s.scenario}-{s.profile}-t{s.tightness}"
        cells[cell]["slots"] += 1
        cells[cell]["accepted"] += by_index[s.index].task is not None
    gen = {"wall_s": round(wall, 1), "n_slots": len(main), "n_accepted": sum(v["accepted"] for v in cells.values()),
           "acceptance_by_cell": dict(sorted(cells.items())),
           "tasks_sha256": _sha(out)}
    return out, gen


def run_pipeline(out_dir: Path, recipe: dict, versions: dict[str, str], base_src: str, limit: int | None,
                 workers: int, n_secondary: int | None, n_v1: int | None, freeze: dict | None,
                 timing_ok: bool | None, unit_i: str, gate_meta: dict) -> dict:
    """Generate the confirmatory set, predict with every version in its own worktree, sample, simulate, and write
    gate.json / gate.md into out_dir. versions: {"Q": commit[, "I": commit]}; the base is base_src with the pinned
    base analytic.py. n_secondary / n_v1: how many secondary / v1 tasks (None: all; smoke runs take a few). Every
    simulation uses recipe["trace_role"]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    conf_path, gen = _generate(out_dir, recipe, limit, workers)
    from capacitybench.generate import read_jsonl
    sets = [("confirmatory", t.profile, str(conf_path), t) for t in read_jsonl(conf_path)]
    for src, t in secondary_tasks(REPO)[:n_secondary]:
        sets.append(("secondary", src, str(REPO / (DEV8 if src.startswith("dev8") else GAP)), t))
    v1_ids = [t.task_id for t in _read(REPO, V1)][:n_v1]
    tmp = Path(tempfile.mkdtemp(prefix="q09gate-"))
    wts = {"base": tmp / "base", **{v: tmp / v for v in versions}}
    sides, details = {}, {}
    try:
        base_info = make_base_worktree(wts["base"], base_src)
        for v, c in versions.items():
            _git(REPO, "worktree", "add", "-q", "--detach", str(wts[v]), c)
        for v in wts:
            (tmp / f"npy-{v}").mkdir()
            man = {"tasks": [{"path": p, "task_id": t.task_id} for _, _, p, t in sets], "npy_dir": str(tmp / f"npy-{v}"),
                   "v1_path": str(REPO / V1), "v1_ids": v1_ids}
            (tmp / f"man-{v}.json").write_text(json.dumps(man))
            print(f"[{v}] predicting in its worktree", file=sys.stderr, flush=True)
            sides[v] = _side(wts[v], "predict", tmp / f"side-{v}.json",
                             ["--manifest", str(tmp / f"man-{v}.json"), "--workers", str(workers)])
        preds = {v: {x["task_id"]: np.load(x["npy"]) for x in sides[v]["tasks"]} for v in wts}
        # samples
        samp = {}
        for set_name, src, path, t in sets:
            cfgs = list(t.space.enumerate(t.gpus))
            draw = random_draw(t, cfgs, recipe["sample_role"])
            hb = feasible_head(t, cfgs, preds["base"][t.task_id])
            hq = feasible_head(t, cfgs, preds["Q"][t.task_id])
            sq = union(hb, hq, draw)
            si = union(hq, feasible_head(t, cfgs, preds["I"][t.task_id]), draw) if "I" in preds else []
            samp[t.task_id] = (cfgs, sq, si, union(sq, si))
        for v in wts:
            man = {"tasks": [{"path": p, "task_id": t.task_id,
                              "configs": [samp[t.task_id][0][i].model_dump() for i in samp[t.task_id][3]]}
                             for _, _, p, t in sets]}
            (tmp / f"det-{v}.json").write_text(json.dumps(man))
            details[v] = _side(wts[v], "detail", tmp / f"detail-{v}.json",
                               ["--manifest", str(tmp / f"det-{v}.json"), "--workers", str(workers)])["details"]
    finally:
        _remove_worktrees(wts.values())
        shutil.rmtree(tmp, ignore_errors=True)
    hashes = {v: sides[v]["hashes"] for v in sides}
    a = "capacitybench/analytic.py"
    if hashes["base"][a] != SHA_BASE:
        raise SystemExit("the base worktree's analytic.py is not the pinned base")
    if any(hashes[v][f] != hashes["base"][f] for v in hashes for f in hashes["base"] if f != a):
        raise SystemExit(f"the versions differ beyond analytic.py: {hashes}")
    if any(_hashes(REPO)[f] != hashes["base"][f] for f in hashes["base"] if f != a):
        raise SystemExit("the driver's simulator files differ from the versions'")
    # simulations: every sampled config, plus diagnostic 4's choices and the oracle on the secondary set
    print("simulating", file=sys.stderr, flush=True)
    jobs, extra = [], []
    for set_name, src, path, t in sets:
        cfgs, _, _, allidx = samp[t.task_id]
        jobs.append((path, t.task_id, [cfgs[i].model_dump() for i in allidx], recipe["trace_role"], True))
        if set_name == "secondary":
            ch = {v: cfgs[ranked_from(t, cfgs, preds[v][t.task_id])[0]] for v in preds}
            extra.append((t, ch))
            jobs.append((path, t.task_id, [t.oracle.config.model_dump()] + [ch[v].model_dump() for v in preds],
                         recipe["trace_role"], False))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        sims = list(ex.map(_sim_job, jobs))
    rows, diag4, k = [], [], 0
    for set_name, src, path, t in sets:
        cfgs, sq, si, allidx = samp[t.task_id]
        simres = sims[k]
        k += 1
        sqs, sis = set(sq), set(si)
        for j, i in enumerate(allidx):
            c, s = cfgs[i], simres[j]
            row = {"set": set_name, "task_id": t.task_id, "config": c.model_dump(), "cell": cell_of(src, t, c),
                   "target_p95": t.targets.p95_ms, "idle_budget": t.targets.idle_budget_usd,
                   "in_sample_Q": i in sqs, "in_sample_I": i in sis,
                   "sim_p95": s["p95"], "sim_idle": s["idle"],
                   "sim_billed_s": s["billed_s"], "sim_busy_s": s["busy_s"], "sim_cold_s": s["cold_s"],
                   "sim_ready_by_segment": s["ready_by_segment"], "segment_s": s["segment_s"],
                   "wait0": is_wait0(c), "buffer": c.buffer_containers}
            if "stop_times_s" in s:
                row["sim_stop_times_s"] = s["stop_times_s"]
            for v, key in (("base", "pred_base"), ("Q", "pred_Q"), ("I", "pred_I")):
                if v in preds:
                    p = preds[v][t.task_id][i]
                    row[key] = {"p95": float(p[0]), "idle": float(p[1])}
                    det = details[v][t.task_id][j]
                    row[f"{key}_detail"] = det
                else:
                    row[key] = None
            rows.append(row)
        if set_name == "secondary":
            ch = dict(extra[len(diag4)][1])
            o = sims[k]
            k += 1
            d = {"task_id": t.task_id, "src": src, "scenario": t.scenario, "oracle_passed": sum(o[0]["meets_all"]) >= 4}
            for n_, v in enumerate(preds):
                d[v] = {"config": ch[v].model_dump(), "passed": sum(o[1 + n_]["meets_all"]) >= 4,
                        "score": _score(o[1 + n_], o[0])}
            diag4.append(d)
    summary = summarize(rows)
    decisions = decide(summary, bool(timing_ok), unit_i)
    side_v1 = {v: sides[v]["v1"] for v in sides}
    d = {**gate_meta, "spec": SPEC, "recipe": {**recipe, "profiles": list(recipe["profiles"]), "limit": limit,
                                               "generate_call": "generate_v2.main_slots_v2b + generate.generate",
                                               "sampler": f"tune_v2.sampler_for(None, {PROFILES})"},
         "generation": gen, "base_source": base_info, "commits": {"base": sides["base"]["checkout_commit"],
                                                                 **{v: sides[v]["checkout_commit"] for v in versions}},
         "hashes": hashes, "freeze": freeze, "timing_ok": timing_ok, "unit_I": unit_i,
         "planner_wall_s": {v: {x["task_id"]: x["wall_s"] for x in sides[v]["tasks"]} for v in sides},
         "rows": rows, "summary": summary, "decisions": decisions,
         "diagnostics": {"serving_vs_ready": diag_serving(rows), "e_by_wait_and_serving": diag_e_by_serving(rows),
                         "e_by_serving_vs_ready": diag_e_by_ready(rows), "v1": side_v1,
                         "queueing_v2_secondary": diag4},
         "wall_s": round(time.perf_counter() - t_start, 1), "workers": workers}
    (out_dir / "gate.json").write_text(json.dumps(jsonable(d), indent=1, sort_keys=True) + "\n")
    (out_dir / "gate.md").write_text(render_md(d))
    return d


def diag_serving(rows: list[dict]) -> dict:
    """Diagnostic 2: predicted serving count per segment against the simulated time-averaged ready count, for wait 0
    and windowed configs separately (unit Q's serving; time-weighted by segment, segments with rate > 0)."""
    out = {}
    for name, sel in (("wait0", True), ("windowed", False)):
        ratios, over, n = [], 0, 0
        for r in rows:
            if r["wait0"] != sel or not r.get("pred_Q_detail") or r["pred_Q_detail"]["serving"] is None:
                continue
            for pv, sv in zip(r["pred_Q_detail"]["serving"], r["sim_ready_by_segment"]):
                if pv is None or sv <= 0:
                    continue
                ratios.append(pv / sv)
                over += pv > sv
                n += 1
        out[name] = {"segments": n, "median_pred_over_ready": median_inf(ratios),
                     "share_pred_above_ready": (over / n) if n else None}
    return out


SERVING_BANDS = (("1", 1, 1), ("2-4", 2, 4), ("5-8", 5, 8), ("9+", 9, 10 ** 9))


def serving_band(serving: list | None) -> str:
    """Diagnostic 1's band of a config's serving count: the largest predicted serving count over its positive-rate
    segments, in 1, 2-4, 5-8 or 9+; "none" when unit Q gave no serving count (unstable)."""
    pos = [x for x in (serving or []) if x]
    if not pos:
        return "none"
    m = max(pos)
    return next(name for name, lo, hi in SERVING_BANDS if lo <= m <= hi)


def ready_relation(serving: list | None, ready: list[float], durs: list[float]) -> str | None:
    """Diagnostic 2's split: the duration-weighted mean predicted serving count over the positive-rate segments
    against the simulated time-averaged ready count over the same segments: "above" or "below" when they differ by
    more than 0.5 containers, else "equal". None when there is no predicted serving count."""
    if not serving:
        return None
    idx = [i for i, x in enumerate(serving) if x]
    tot = sum(durs[i] for i in idx)
    if not idx or tot <= 0:
        return None
    diff = sum((serving[i] - ready[i]) * durs[i] for i in idx) / tot
    return "above" if diff > 0.5 else "below" if diff < -0.5 else "equal"


def _e_groups(rows: list[dict], key) -> dict:
    g = defaultdict(list)
    for r in rows:
        k = key(r)
        if k is not None:
            g[k].append(r)
    return {k: {"n": len(rs), "median_e_cand": median_inf(_err("Q", r, "pred_Q") for r in rs),
                "median_e_base": median_inf(_err("Q", r, "pred_base") for r in rs)} for k, rs in sorted(g.items())}


def diag_e_by_serving(rows: list[dict]) -> dict:
    """Diagnostic 1 addition (V-2, W-6): unit Q's e on its sample, wait 0 against windowed, crossed with serving
    count bands, per set."""
    out = {}
    for st in ("confirmatory", "secondary"):
        rs = [r for r in rows if r["set"] == st and r.get("in_sample_Q") and r.get("pred_Q_detail")]
        out[st] = _e_groups(rs, lambda r: f"{'wait0' if r['wait0'] else 'windowed'}/"
                                          f"{serving_band(r['pred_Q_detail']['serving'])}")
    return out


def diag_e_by_ready(rows: list[dict]) -> dict:
    """Diagnostic 2 addition (V-8): unit Q's e split by predicted serving count above, equal to and below the
    simulated ready count, per set."""
    out = {}
    for st in ("confirmatory", "secondary"):
        rs = [r for r in rows if r["set"] == st and r.get("in_sample_Q") and r.get("pred_Q_detail")]
        out[st] = _e_groups(rs, lambda r: ready_relation(r["pred_Q_detail"]["serving"], r["sim_ready_by_segment"],
                                                         r["segment_s"]))
    return out


def _f(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _fr(r: dict | None) -> str:
    if r is None:
        return "n/a"
    w = r["wilson90"]
    return f"{_f(r['rate'])} ({r['k']}/{r['n']}; 90% [{_f(w[0]) if w else 'n/a'}, {_f(w[1]) if w else 'n/a'}])"


def render_md(d: dict) -> str:
    L = ["# Planner queue model gate (spec 09)", "",
         f"Freeze commit `{d.get('freeze_commit')}`; started {d.get('started_utc')}; base source {d['base_source']}.",
         f"Commits: {d['commits']}. Timing met: {d['timing_ok']}. Unit I: {d['unit_I']}.", "",
         f"**Decisions: Q {d['decisions']['Q']}, I {d['decisions']['I']}.**", "",
         f"Generation: {d['generation']['n_accepted']} of {d['generation']['n_slots']} slots accepted in "
         f"{d['generation']['wall_s']} s; recipe {d['recipe']}.", ""]
    for s, units in d["summary"].items():
        for u, x in units.items():
            if x is None:
                continue
            what = "|log(sim/pred)| on p95" if u == "Q" else "|sim idle - pred idle| / idle budget"
            L += [f"## {s} set, unit {u} ({what}; {x['n']} configs)", "",
                  f"- Median error: candidate {_f(x['median_e_cand'], 4)}, base {_f(x['median_e_base'], 4)}.",
                  f"- Largest judged cell worsening: {_f(x['max_cell_worsening'], 4)} (limit {WORSEN_MAX}).",
                  f"- False-pass rate: candidate {_fr(x['fp_cand'])}; base {_fr(x['fp_base'])}."]
            if u == "Q":
                L += [f"- False-pass rate in the boundary band: candidate {_fr(x['fp_band_cand'])}; "
                      f"base {_fr(x['fp_band_base'])}.",
                      f"- False-fail rate (reported only): candidate {_fr(x['ff_cand'])}; base {_fr(x['ff_base'])}."]
            L += [f"- Criteria: {x['criteria']}.", "", "| cell | n | judged | median e cand | median e base | worsening |",
                  "| --- | --- | --- | --- | --- | --- |"]
            L += [f"| {c} | {y['n']} | {y['judged']} | {_f(y['median_e_cand'], 4)} | {_f(y['median_e_base'], 4)} | "
                  f"{_f(y['worsening'], 4)} |" for c, y in x["cells"].items()]
            L.append("")
    L += ["## Billed, busy and cold time per cell (container-seconds, medians)", "",
          "| set | cell | n | sim billed | sim busy | sim cold | " + " | ".join(
              f"{v} billed | {v} busy | {v} cold" for v in ("base", "Q", "I")) + " |",
          "| --- | --- | --- | --- | --- | --- |" + " --- | --- | --- |" * 3]
    groups = defaultdict(list)
    for r in d["rows"]:
        groups[(r["set"], r["cell"])].append(r)
    for (s, c), rs in sorted(groups.items()):
        cols = [median_inf(median_inf(r[k]) for r in rs) for k in ("sim_billed_s", "sim_busy_s", "sim_cold_s")]
        for v in ("pred_base", "pred_Q", "pred_I"):
            ds = [r.get(f"{v}_detail") for r in rs if r.get(f"{v}_detail") and "billed_s" in r[f"{v}_detail"]]
            cols += [median_inf(x[k] for x in ds) for k in ("billed_s", "busy_s", "cold_s")]
        L.append(f"| {s} | {c} | {len(rs)} | " + " | ".join(_f(x, 1) for x in cols) + " |")
    dg = d["diagnostics"]
    for title, name in (("Diagnostic 1 addition: unit Q's e by wait and serving count band", "e_by_wait_and_serving"),
                        ("Diagnostic 2 addition: unit Q's e by predicted serving against simulated ready",
                         "e_by_serving_vs_ready")):
        L += ["", f"## {title}", "", "| set | group | n | median e cand | median e base |",
              "| --- | --- | --- | --- | --- |"]
        L += [f"| {st} | {g} | {y['n']} | {_f(y['median_e_cand'], 4)} | {_f(y['median_e_base'], 4)} |"
              for st, gs in dg.get(name, {}).items() for g, y in gs.items()]
    L += ["", "## Diagnostic 2: predicted serving count against simulated ready count", "",
          f"{dg['serving_vs_ready']}", "", "## Diagnostic 3: v1 tasks (calibrate_v1 grading)", "",
          "| version | " + " | ".join(f"queueing_v2 m={m}" for m in ("1.0", "1.1", "1.25", "1.5", "2.0"))
          + " | plan_probe (1.1, delta* 0) |", "| --- |" + " --- |" * 6]
    for v, rs in dg["v1"].items():
        if not rs:
            continue
        cells = [f"{np.mean([r['queueing_v2'][m]['score'] for r in rs]):.4f} "
                 f"({sum(r['queueing_v2'][m]['passed'] for r in rs)}/{len(rs)})" for m in rs[0]["queueing_v2"]]
        pp = f"{np.mean([r['plan_probe']['score'] for r in rs]):.4f} ({sum(r['plan_probe']['passed'] for r in rs)}/{len(rs)})"
        L.append(f"| {v} | " + " | ".join(cells) + f" | {pp} |")
    q4 = dg["queueing_v2_secondary"]
    if q4:
        vs = [v for v in ("base", "Q", "I") if v in q4[0]]
        L += ["", "## Diagnostic 4: queueing_v2 on the secondary set (q09check traces, oracle re-simulated)", "",
              "| version | mean score | passed |", "| --- | --- | --- |"]
        L += [f"| {v} | {np.mean([x[v]['score'] for x in q4]):.4f} | {sum(x[v]['passed'] for x in q4)}/{len(q4)} |"
              for v in vs]
    L += ["", "## Hashes", "", "```", json.dumps(d["hashes"], indent=1, sort_keys=True), "```"]
    return "\n".join(L) + "\n"


def gate_main(a) -> int:
    fails = guard_checks(*_guard_state(REPO))
    if fails:
        raise SystemExit("the gate refuses to run: " + "; ".join(fails))
    freeze = json.loads((OUT / "freeze.json").read_text())
    fails = freeze_checks(freeze)
    if fails:
        raise SystemExit("the gate refuses to run: " + "; ".join(fails))
    fc = _freeze_commits(REPO, freeze)
    versions = {"Q": fc["Q"], **({"I": fc["I"]} if freeze["unit_I"] == "frozen" else {})}
    meta = {"freeze_commit": _git(REPO, "log", "-1", "--format=%H", "--", f"{OUT_REL}/freeze.json"),
            "started_utc": _utc()}
    d = run_pipeline(OUT, GATE, versions, fc["Q"], None, a.workers, None, None, freeze,
                     timing_ok_from(freeze), freeze["unit_I"], meta)
    print(f"decisions: {d['decisions']}")
    return 0


def smoke_main(a) -> int:
    """The gate's pipeline on N q09smoke slots with q09smokecheck traces: Q = --q (default HEAD), I = --i if given;
    the first --extra secondary and v1 tasks only (default none); written to smoke/."""
    q = _git(REPO, "rev-parse", f"{a.q}^{{commit}}")
    versions = {"Q": q, **({"I": _git(REPO, "rev-parse", f"{a.i}^{{commit}}")} if a.i else {})}
    meta = {"freeze_commit": None, "started_utc": _utc(), "smoke": a.smoke}
    t0 = time.perf_counter()
    d = run_pipeline(OUT / "smoke", SMOKE, versions, q, a.smoke, a.workers, a.extra, a.extra, None, None,
                     "frozen" if a.i else "absent", meta)
    _append_log({"kind": "smoke", "utc": _utc(), "commit": _git(REPO, "rev-parse", "HEAD"),
                 "analytic_sha": _sha(REPO / "capacitybench/analytic.py"), "versions": versions, "n_slots": a.smoke,
                 "n_extra": a.extra,
                 "n_tasks": d["generation"]["n_accepted"], "wall_s": round(time.perf_counter() - t0, 1),
                 "summary_conf_Q": {k: d["summary"]["confirmatory"]["Q"][k] for k in ("n", "median_e_cand",
                                                                                     "median_e_base")}
                 if d["summary"]["confirmatory"]["Q"] else None})
    print(f"smoke decisions (not decisive): {d['decisions']}")
    return 0


def verify_main(path: str) -> int:
    d = unjson(json.loads(Path(path).read_text()))
    s = summarize(d["rows"])
    a = jsonable(s) == jsonable(d["summary"])
    fz_path = REPO / OUT_REL / "freeze.json"
    freeze = json.loads(fz_path.read_text()) if fz_path.exists() else d["freeze"]
    if freeze is not None:            # criterion 4 and the unit I state come from freeze.json, not gate.json (I-1)
        timing_ok, unit_i = timing_ok_from(freeze), freeze["unit_I"]
        inputs = d["timing_ok"] == timing_ok and d["unit_I"] == unit_i
    else:                             # a smoke run: no freeze.json; its stored timing_ok is None
        timing_ok, unit_i = False, d["unit_I"]
        inputs = not d["timing_ok"]
    b = inputs and decide(s, timing_ok, unit_i) == d["decisions"]
    c = freeze is not None and d["freeze"] == freeze and hash_rule(d["hashes"], freeze)
    print(f"verify: {a} {b} {c}")
    print(f"decisions: Q {d['decisions']['Q']}, I {d['decisions']['I']}")
    return 0 if (a and b and c) else 1


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--preconditions", action="store_true")
    g.add_argument("--timing", metavar="LABEL", choices=("chain", "candidate", "I", "dev"))
    g.add_argument("--pred-hash", action="store_true")
    g.add_argument("--speedup", metavar="BEFORE_REV")
    g.add_argument("--smoke", type=int, metavar="N", help="the gate's pipeline on the first N q09smoke slots")
    g.add_argument("--gate", action="store_true", help="the decisive run (refuses unless the run guard holds)")
    g.add_argument("--verify", metavar="GATE_JSON")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--task-ids", default=None, help="timing: only these secondary tasks (comma-separated); not saved")
    ap.add_argument("--no-base", action="store_true", help="timing: skip the base side")
    ap.add_argument("--note", default="")
    ap.add_argument("--q", default="HEAD", help="smoke: the unit Q commit")
    ap.add_argument("--i", default=None, help="smoke: the unit I commit, if any")
    ap.add_argument("--extra", type=int, default=0, help="smoke: also the first N secondary and v1 tasks")
    ap.add_argument("--manifest", help=argparse.SUPPRESS)
    ap.add_argument("--side", help=argparse.SUPPRESS)
    ap.add_argument("--checkout", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.side:
        return {"timing": timing_side, "pred_hash": pred_hash_side, "predict": predict_side,
                "detail": detail_side}[a.side](a)
    if a.preconditions:
        return preconditions_main(a)
    if a.timing:
        return timing_main(a)
    if a.pred_hash:
        return pred_hash_main(a)
    if a.speedup:
        return speedup_main(a)
    if a.smoke:
        return smoke_main(a)
    if a.gate:
        return gate_main(a)
    if a.verify:
        return verify_main(a.verify)
    ap.error("choose a mode")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

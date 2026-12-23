"""Traffic realism check, layers 1 and 5 of the realism validation plan
(docs/research/2026-12-23-traffic-realism-validation/report.md).

Layer 1 (envelopes): per-window arrival statistics of each task's development trace, compared per rate class
with the pooled real p5-p95 committed in data/v2/realism_reference.json. Those are derived numbers copied from
the notes; no trace data is committed or read here. Layer 5 (rate x gap plausibility): labels each task
realistic, stress (a gap >= 12 s at a rate where no real window has one), extrapolated (above the fastest
real window) or time-compressed (a diurnal swing above the real p95).

Layers 3 (coverage) and 4 (decision equivalence) need the downloaded public traces. They stay as the documented
scripts in docs/research/2026-12-23-traffic-realism-validation/scripts/ and are not part of pytest.

Only development seeds are read (derive_seed(task_id, "dev", 0), checked against the task's dev_seed). The
statistic definitions match scripts/extract.py exactly.

    python -m capacitybench.realism --tasks results/v2/tuning/devr1/tasks.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from capacitybench.schema import TaskSpec, derive_seed
from capacitybench.traffic import arrivals

REFERENCE_PATH = Path(__file__).resolve().parent.parent / "data" / "v2" / "realism_reference.json"
STATS = ("iat_cv", "idc_1", "idc_10", "idc_60", "share_ge12", "share_ge30", "share_ge60", "n_ge12",
         "idle_ge12_frac", "peak1", "peak10", "peak60", "trough60", "lag1")
CLASSES = ("<1", "1-10", "10-100", ">100")
INSIDE, PARTLY = 0.8, 0.2  # verdict thresholds on the inside share (as scripts/report.py)
GAP_FREE_RATE_RPS = 10.0  # no real window at >= 10 req/s has an internal gap >= 12 s (0 of 293)
REAL_MAX_RATE_RPS = 87.0  # the fastest real 600-s window
DIURNAL_PEAK60_P95 = 1.21  # real p95 of peak-60s / mean at 10-100 req/s
MIN_REAL_WINDOWS = 10  # fewer real windows in a class -> "not represented" (as scripts/report.py)


def rate_class(rate: float) -> str:
    return "<1" if rate < 1 else "1-10" if rate < 10 else "10-100" if rate < 100 else ">100"


def window_stats(x: np.ndarray, W: int) -> dict:
    """The per-window statistics of scripts/extract.py (x: arrival times in [0, W) seconds)."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    iat = np.diff(x)
    nan = float("nan")
    r: dict = {"n": n, "rate": n / W}
    r["iat_cv"] = float(iat.std() / iat.mean()) if n >= 3 and iat.mean() > 0 else nan
    c = {}
    for b in (1, 10, 60):
        nb = W // b
        cb = np.bincount(np.minimum((x // b).astype(np.int64), nb - 1), minlength=nb)[:nb].astype(float)
        c[b] = cb
        r[f"idc_{b}"] = float(cb.var() / cb.mean()) if cb.mean() > 0 else nan
    for g in (12, 30, 60):
        r[f"share_ge{g}"] = float((iat >= g).mean()) if len(iat) else nan
    r["n_ge12"] = int((iat >= 12).sum())
    r["idle_ge12_frac"] = float(iat[iat >= 12].sum() / W)
    mean1, mean10, mean60 = c[1].mean(), c[10].mean(), c[60].mean()
    r["peak1"] = float(c[1].max() / mean1) if mean1 > 0 else nan
    r["peak10"] = float(c[10].max() / mean10) if mean10 > 0 else nan
    r["peak60"] = float(c[60].max() / mean60) if mean60 > 0 else nan
    r["trough60"] = float(c[60].min() / mean60) if mean60 > 0 else nan
    a, b2 = c[1][:-1], c[1][1:]
    r["lag1"] = float(np.corrcoef(a, b2)[0, 1]) if a.std() > 0 and b2.std() > 0 else nan
    return r


def dev_window(task: TaskSpec) -> dict:
    """Statistics of the task's development trace over its horizon (t >= 0; the warm-up is not measured)."""
    seed = derive_seed(task.task_id, "dev", 0)
    if seed != task.dev_seed:
        raise ValueError(f"{task.task_id}: dev_seed does not match derive_seed(task_id, 'dev', 0)")
    H = task.traffic.horizon_s
    a = arrivals(task.traffic, seed, warmup_s=60) / 1000.0
    r = window_stats(a[(a >= 0) & (a < H)], H)
    r.update(task_id=task.task_id, scenario=task.scenario, profile=task.profile, cls=rate_class(r["rate"]))
    return r


def load_reference(path: str | Path = REFERENCE_PATH) -> dict:
    return json.loads(Path(path).read_text())


def plausibility(row: dict) -> str:
    """Layer 5 label, fixed from the trace alone (before any oracle runs)."""
    if row["rate"] > REAL_MAX_RATE_RPS:
        return "extrapolated"
    if row["rate"] >= GAP_FREE_RATE_RPS and row["n_ge12"] > 0:
        return "stress"
    if row["scenario"] == "diurnal" and row["rate"] >= GAP_FREE_RATE_RPS and row["peak60"] > DIURNAL_PEAK60_P95:
        return "time-compressed"
    return "realistic"


def envelope(rows: list[dict], ref: dict) -> dict:
    """{class: {scenario or "all": {stat: {"inside": share, "n": k, "verdict": ...}}}}."""
    out: dict = {}
    groups: dict = defaultdict(list)
    for r in rows:
        groups[(r["cls"], r["scenario"])].append(r)
        groups[(r["cls"], "all")].append(r)
    for (cls, shape), rs in sorted(groups.items()):
        rc = ref["classes"].get(cls)
        cell = {}
        for k in STATS:
            v = np.array([r[k] for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            if rc is None or rc["real_windows"] < MIN_REAL_WINDOWS or k not in rc["stats"]:
                cell[k] = {"inside": None, "n": int(len(v)), "verdict": "not represented"}
                continue
            lo, hi = rc["stats"][k]["p5"], rc["stats"][k]["p95"]
            share = float(((v >= lo - 1e-12) & (v <= hi + 1e-12)).mean())
            verdict = "inside" if share >= INSIDE else "partly outside" if share >= PARTLY else "outside"
            cell[k] = {"inside": round(share, 3), "n": int(len(v)), "verdict": verdict}
        out.setdefault(cls, {})[shape] = cell
    return out


def report(tasks: list[TaskSpec], ref: dict | None = None) -> dict:
    ref = ref or load_reference()
    rows = [dev_window(t) for t in tasks]
    labels = {r["task_id"]: plausibility(r) for r in rows}
    counts: dict = defaultdict(int)
    for v in labels.values():
        counts[v] += 1
    return {"envelope": envelope(rows, ref), "labels": labels, "label_counts": dict(counts),
            "classes": {c: sum(r["cls"] == c for r in rows) for c in CLASSES}, "rows": rows}


def _print(rep: dict) -> None:
    print("tasks per rate class:", rep["classes"])
    print("layer-5 labels:", rep["label_counts"])
    for cls, shapes in rep["envelope"].items():
        for shape, cell in shapes.items():
            n = max((c["n"] for c in cell.values()), default=0)
            print(f"\n[{cls} req/s, {shape}, n={n}]")
            for k, c in cell.items():
                ins = "-" if c["inside"] is None else f"{c['inside']:.2f}"
                print(f"  {k:<15} inside={ins:<5} {c['verdict']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capacitybench.realism")
    ap.add_argument("--tasks", required=True, help="TaskSpec JSONL (dev seeds are read; nothing else)")
    ap.add_argument("--reference", default=str(REFERENCE_PATH))
    ap.add_argument("--json", default=None, help="write the report (without per-task rows) as JSON")
    a = ap.parse_args(argv)
    tasks = [TaskSpec.model_validate_json(line) for line in Path(a.tasks).read_text().splitlines() if line.strip()]
    rep = report(tasks, load_reference(a.reference))
    _print(rep)
    if a.json:
        Path(a.json).write_text(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

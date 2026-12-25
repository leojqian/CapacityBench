"""Traffic realism check, layers 1 and 5 of the realism validation plan
(docs/research/2026-12-23-traffic-realism-validation/report.md).

Layer 1 (envelopes): per-window arrival statistics of each task's development trace, compared per rate class
with the pooled real p5-p95 committed in data/v2/realism_reference.json. Those are derived numbers copied from
the notes; no trace data is committed or read here. Layer 5 (rate x gap plausibility): labels each task
realistic, stress (a gap >= 12 s at a rate where no real window has one), extrapolated (above the fastest
real window) or time-compressed (a diurnal or ramp swing above its class's real p95).

The final label (`final_labels`) combines the two, per the spec's Layer-1 rule: a task Layer 5 calls realistic is
relabelled stress when its shape x class cell has < 0.80 of windows inside on any of the 10 core statistics, or
its class is not represented (>= 100 real windows from >= 2 streams). Disclosed exemption (`LABEL_EXEMPT`):
inter-arrival CV at 10-100 req/s. Searches of integer-second rate modulation (two-level MMPP over contrast, sojourn
and level share at 10-80 req/s; rare deep one-second dips) found no setting inside on every core statistic.
Rare-dip modulation fits CV and IDC-1 near 10-12 req/s but misses IDC-60, nothing came close at 20-80 req/s, and
one-second near-outages are a doubtful traffic model (fix round 1, tuning_log). The exemption does not apply to a task
with sub-second steady traffic (`TrafficSpec.subsecond`, plan 2026-12-24 Task 5): that layer is meant to reach the real
CV, so a miss counts. Disclosed: 10-100 counts as represented through 4 Azure Functions windows as its second stream
(289 of 293 are Azure LLM 2024). Tasks of the stress namespaces are always stress.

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

from capacitybench.generate_v2 import stratum
from capacitybench.schema import TaskSpec, derive_seed
from capacitybench.traffic import arrivals

REFERENCE_PATH = Path(__file__).resolve().parent.parent / "data" / "v2" / "realism_reference.json"
STATS = ("iat_cv", "idc_1", "idc_10", "idc_60", "share_ge12", "share_ge30", "share_ge60", "n_ge12",
         "idle_ge12_frac", "peak1", "peak10", "peak60", "trough60", "lag1")
CLASSES = ("<1", "1-10", "10-100", ">100")
INSIDE, PARTLY = 0.8, 0.2  # verdict thresholds on the inside share (as scripts/report.py)
GAP_FREE_RATE_RPS = 10.0  # no real window at >= 10 req/s has an internal gap >= 12 s (0 of 293)
REAL_MAX_RATE_RPS = 87.0  # the fastest real 600-s window
DIURNAL_PEAK60_P95 = 1.21  # real p95 of peak-60s / mean at 10-100 req/s (fallback; the label reads it per class)
CORE_STATS = ("iat_cv", "idc_1", "idc_10", "idc_60", "peak10", "peak60", "trough60", "lag1", "n_ge12",
              "idle_ge12_frac")  # the spec's ten frozen core statistics
LABEL_EXEMPT = {"10-100": ("iat_cv",)}  # disclosed: unreachable with integer-second windows (see module doc)
REPRESENTED_MIN_WINDOWS, REPRESENTED_MIN_STREAMS = 100, 2


def represented(rc: dict | None) -> bool:
    """The spec's rule: >= 100 real windows from >= 2 independent streams."""
    return bool(rc) and rc["real_windows"] >= REPRESENTED_MIN_WINDOWS and \
        len(rc.get("streams", {})) >= REPRESENTED_MIN_STREAMS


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
    r.update(task_id=task.task_id, scenario=task.scenario, profile=task.profile, cls=rate_class(r["rate"]),
             subsecond=task.traffic.subsecond is not None)
    return r


def load_reference(path: str | Path = REFERENCE_PATH) -> dict:
    return json.loads(Path(path).read_text())


def plausibility(row: dict, ref: dict | None = None) -> str:
    """Layer 5 label, fixed from the trace alone (before any oracle runs). The time-compressed threshold is the
    real peak-60s/mean p95 of the task's rate class (any rate; the 10-100 value 1.21 when the class has none)."""
    if row["rate"] > REAL_MAX_RATE_RPS:
        return "extrapolated"
    if row["rate"] >= GAP_FREE_RATE_RPS and row["n_ge12"] > 0:
        return "stress"
    if row["scenario"] in ("diurnal", "ramp"):
        rc = (ref or load_reference())["classes"].get(row["cls"]) or {}
        thr = rc.get("stats", {}).get("peak60", {}).get("p95", DIURNAL_PEAK60_P95)
        if row["peak60"] > thr:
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
            if not represented(rc) or k not in rc["stats"]:
                cell[k] = {"inside": None, "n": int(len(v)), "verdict": "not represented"}
                continue
            lo, hi = rc["stats"][k]["p5"], rc["stats"][k]["p95"]
            share = float(((v >= lo - 1e-12) & (v <= hi + 1e-12)).mean())
            verdict = "inside" if share >= INSIDE else "partly outside" if share >= PARTLY else "outside"
            cell[k] = {"inside": round(share, 3), "n": int(len(v)), "verdict": verdict}
        out.setdefault(cls, {})[shape] = cell
    return out


def final_labels(rows: list[dict], env: dict, ref: dict) -> tuple[dict, dict]:
    """(task_id -> final label, (class, shape) -> core statistics failing Layer 1, exemptions excluded). A row with
    `subsecond` set is labelled against every core statistic (LABEL_EXEMPT does not apply to it)."""
    fails: dict = {}
    fails_all: dict = {}
    for cls, shapes in env.items():
        for shape, cell in shapes.items():
            if shape == "all":
                continue
            ex = LABEL_EXEMPT.get(cls, ())
            fails_all[(cls, shape)] = [k for k in CORE_STATS
                                       if k not in cell or cell[k]["inside"] is None or cell[k]["inside"] < INSIDE]
            fails[(cls, shape)] = [k for k in fails_all[(cls, shape)] if k not in ex]
    out = {}
    for r in rows:
        lab = plausibility(r, ref)
        cell_fails = (fails_all if r.get("subsecond") else fails).get((r["cls"], r["scenario"]))
        if stratum(r["task_id"]) == "stress":
            lab = "stress"
        elif lab == "realistic" and (not represented(ref["classes"].get(r["cls"])) or cell_fails):
            lab = "stress"
        out[r["task_id"]] = lab
    return out, fails


def report(tasks: list[TaskSpec], ref: dict | None = None) -> dict:
    ref = ref or load_reference()
    rows = [dev_window(t) for t in tasks]
    env = envelope(rows, ref)
    labels, fails = final_labels(rows, env, ref)
    counts: dict = defaultdict(int)
    for v in labels.values():
        counts[v] += 1
    l5 = {r["task_id"]: plausibility(r, ref) for r in rows}
    l5_counts: dict = defaultdict(int)
    for v in l5.values():
        l5_counts[v] += 1
    return {"envelope": env, "labels": labels, "label_counts": dict(counts), "layer5_labels": l5,
            "layer5_counts": dict(l5_counts), "cell_failures": {f"{c} {sh}": v for (c, sh), v in sorted(fails.items())},
            "label_exempt": {c: list(v) for c, v in LABEL_EXEMPT.items()},
            "classes": {c: sum(r["cls"] == c for r in rows) for c in CLASSES}, "rows": rows}


def _print(rep: dict) -> None:
    print("tasks per rate class:", rep["classes"])
    print("final labels (Layer 5 + Layer 1):", rep["label_counts"])
    print("layer-5 labels:", rep["layer5_counts"])
    print("core statistics failing Layer 1 per cell (exempt:", rep["label_exempt"], "):", rep["cell_failures"])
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

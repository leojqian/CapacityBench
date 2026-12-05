"""Free-form probe, part 2: score extracted knobs on the held-out traces (plan Task 9, thesis A6).

    python -m probe.score --raw results/probe_raw.jsonl --tasks data/tasks.jsonl --out results/

writes results/probe.csv and results/probe.md. Off-grid values are allowed: schema.Config takes any
integers, and ConfigSpace.validate_config is deliberately skipped. Pass and mean cost are computed the
way grade.grade() computes them. This is a probe, not a benchmark result.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from capacitybench.grade import PASS_MIN, TARGETS, evaluate
from capacitybench.schema import Config, TaskSpec
from capacitybench.sim import meets

# probe/ is not an installed package (no __init__.py), so load the sibling module by file path. This works
# both for `python -m probe.score` and for tests that load this file by path.
if "probe_extract" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("probe_extract", Path(__file__).with_name("extract.py"))
    sys.modules["probe_extract"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["probe_extract"])
KNOB_ORDER = sys.modules["probe_extract"].KNOB_ORDER
extract = sys.modules["probe_extract"].extract

# The 6 probe tasks: the first 6 lines of data/tasks.jsonl, one per scenario x profile, tightness 0.8.
# They are also the 6 G2 pilot tasks.
PILOT_TASKS = [
    "steady-embed-small-t0.8-a4",
    "steady-rerank-large-t0.8-a0",
    "diurnal-embed-small-t0.8-a0",
    "diurnal-rerank-large-t0.8-a0",
    "burst-embed-small-t0.8-a4",
    "burst-rerank-large-t0.8-a1",
]
STATUSES = ["ok", "no config", "unparsed", "off-menu", "invalid", "off-table", "error"]
CSV_FIELDS = ["task_id", "model", "status", "detail", *KNOB_ORDER, "unsupported", "passes", "passed",
              "violations", "mean_cost_usd", "oracle_heldout_cost_usd", "cost_ratio"]
LABEL = "probe, not a benchmark result"


def score(task: TaskSpec, knobs: dict) -> dict:
    """Simulate `knobs` on the task's held-out seeds (no fail-fast), as grade.grade() does."""
    if task.oracle is None:
        raise ValueError(f"task {task.task_id} has no oracle")
    config = Config(**knobs)  # any integers; no grid check
    results = evaluate(task, config, task.heldout_seeds)
    ok = [meets(task, r) for r in results]
    passes = sum(all(m.values()) for m in ok)
    mean_cost = float(np.mean([r.cost_usd for r in results]))
    return {
        "passes": passes,
        "passed": passes >= PASS_MIN,
        "violations": {k: sum(not m[k] for m in ok) for k in TARGETS},
        "mean_cost_usd": mean_cost,
        "cost_ratio": mean_cost / task.oracle.heldout_cost_usd,
    }


def read_raw(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_tasks(path) -> dict[str, TaskSpec]:
    with open(path) as f:
        return {t.task_id: t for t in (TaskSpec.model_validate_json(l) for l in f if l.strip())}


def probe_row(raw: dict, task: TaskSpec) -> dict:
    """One CSV row for one raw response."""
    row = {k: "" for k in CSV_FIELDS}
    row.update(task_id=raw["task_id"], model=raw["model"], oracle_heldout_cost_usd=task.oracle.heldout_cost_usd)
    if raw.get("error"):
        row.update(status="error", detail=str(raw["error"]))
        return row
    ex = extract(raw.get("response") or "", task)
    row.update(status=ex["status"], detail=ex["detail"] or "", unsupported=";".join(ex["unsupported"]))
    if ex["knobs"] is not None:
        row.update({k: ("" if v is None else v) for k, v in ex["knobs"].items()})
    if ex["status"] == "ok":
        s = score(task, ex["knobs"])
        row.update(passes=s["passes"], passed=s["passed"], violations=json.dumps(s["violations"]),
                   mean_cost_usd=s["mean_cost_usd"], cost_ratio=s["cost_ratio"])
    return row


def _fmt(x, nd=3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_md(rows: list[dict], raw_path: str) -> str:
    models = list(dict.fromkeys(r["model"] for r in rows))
    task_ids = list(dict.fromkeys(r["task_id"] for r in rows))
    out = [
        f"# Free-form probe ({LABEL})",
        "",
        f"**This is a {LABEL}.** Each model was asked, with no menu of settings, to write a Modal app serving "
        "the task's endpoint. The knobs were extracted with the extraction rules committed in thesis A6 and "
        "simulated on the task's 5 held-out traces, off-grid values allowed.",
        "",
        f"- Source: `{raw_path}`, {len(rows)} responses, {len(models)} models, {len(task_ids)} tasks.",
        f"- Pass: every target met on at least {PASS_MIN} of the 5 held-out traces.",
        "- Cost ratio: mean held-out cost / the oracle's mean held-out cost (1.0 = oracle cost; above 1 = dearer).",
        "- Pass rate and cost ratios are over `ok` rows only; every other status is excluded (A6).",
        "",
        "## Per model (`ok` rows)",
        "",
        "| model | responses | ok | passed | pass rate | median cost ratio (ok) | median cost ratio (passing) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in models:
        mr = [r for r in rows if r["model"] == m]
        ok = [r for r in mr if r["status"] == "ok"]
        passing = [r for r in ok if r["passed"] is True]
        rate = len(passing) / len(ok) if ok else None
        med = statistics.median(r["cost_ratio"] for r in ok) if ok else None
        med_p = statistics.median(r["cost_ratio"] for r in passing) if passing else None
        out.append(f"| {m} | {len(mr)} | {len(ok)} | {len(passing)} | {_fmt(rate)} | {_fmt(med)} | {_fmt(med_p)} |")

    out += ["", "## Status counts", "", "| status | " + " | ".join(models) + " | total |",
            "|---|" + "---|" * (len(models) + 1)]
    for s in STATUSES + sorted({r["status"] for r in rows} - set(STATUSES)):
        counts = [sum(r["status"] == s and r["model"] == m for r in rows) for m in models]
        out.append(f"| {s} | " + " | ".join(map(str, counts)) + f" | {sum(counts)} |")
    out += [
        "",
        "Statuses: `ok` scored; `no config` no Modal app found; `unparsed` a knob set to a non-literal value; "
        "`off-menu` a GPU not on the task's menu (or none); `invalid` a config Modal would reject "
        "(e.g. max_containers < min_containers); `off-table` a batch size above the GPU's latency table; "
        "`error` the model call failed.",
    ]

    unsup = [u for r in rows for u in r["unsupported"].split(";") if u]
    out += ["", "## Unsupported settings (recorded, not scored)", ""]
    if unsup:
        out += ["| setting | responses |", "|---|---|"]
        out += [f"| {u} | {unsup.count(u)} |" for u in dict.fromkeys(unsup)]
    else:
        out.append("None.")

    out += ["", "## Tasks", ""]
    if set(task_ids) == set(PILOT_TASKS):
        out.append("The probe ran on these 6 tasks, the first 6 lines of `data/tasks.jsonl`: one per scenario x "
                   "profile, all at tightness 0.8. They are the 6 G2 pilot tasks, seen before the freeze.")
    else:
        out.append(f"**Warning:** these tasks are not the 6 G2 pilot tasks {PILOT_TASKS}.")
    out += [""] + [f"- `{t}`" for t in task_ids] + [""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m probe.score")
    ap.add_argument("--raw", required=True, help="probe_raw.jsonl: {task_id, model, response, error} per line")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True, help="directory for probe.csv and probe.md")
    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks)
    rows = []
    for raw in read_raw(a.raw):
        if raw["task_id"] not in tasks:
            print(f"warning: unknown task {raw['task_id']} ignored", file=sys.stderr)
            continue
        rows.append(probe_row(raw, tasks[raw["task_id"]]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out / "probe.md").write_text(render_md(rows, a.raw))
    n_ok = sum(r["status"] == "ok" for r in rows)
    n_pass = sum(r["passed"] is True for r in rows)
    print(f"n={len(rows)} ok={n_ok} passed={n_pass} -> {out / 'probe.csv'}, {out / 'probe.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

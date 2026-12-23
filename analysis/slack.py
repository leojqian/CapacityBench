"""Per-answer latency slack: how much per-batch latency overhead an answer tolerates before it fails.

An answer's slack is the largest `d` in SLACK_DELTAS such that the config still passes (>= 4 of 5 held-out
traces meet every target) with `d` ms added to every batch latency, targets unchanged, for every delta <= d.
None if it already fails at 0. Descriptive analysis; uses the frozen grader and simulator read-only.

Usage:
  python analysis/slack.py LOGS --tasks data/tasks.jsonl --out DIR [--workers N]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacitybench import grade as G  # noqa: E402
from capacitybench.schema import Config, TaskSpec  # noqa: E402
from capacitybench.sim import meets  # noqa: E402
from sensitivity import perturb  # noqa: E402

SLACK_DELTAS: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)
MAX_WORKERS = 6


def passes_at(task: TaskSpec, c: Config, delta_ms: float) -> bool:
    """Held-out traces with `delta_ms` added to every batch latency, targets unchanged: pass on >= PASS_MIN."""
    p = perturb(task, delta_ms)
    results = G.evaluate(p, c, p.heldout_seeds, fail_fast=False)
    return sum(all(meets(p, r).values()) for r in results) >= G.PASS_MIN


def slack_ms(task: TaskSpec, c: Config) -> float | None:
    best = None
    for d in SLACK_DELTAS:
        if not passes_at(task, c, d):
            break
        best = d
    return best


def _row(rec: dict, slack: float | None) -> dict:
    return dict(model=rec["model"], mode=rec["mode"], task_id=rec["task_id"], epoch=rec["epoch"],
                efficiency=rec.get("efficiency"), passed=bool(rec.get("passed")), slack_ms=slack)


def _slack_group(args) -> list[dict]:
    task, recs = args
    cache: dict = {}
    out = []
    for rec in recs:
        s = None
        ans = rec.get("answer")
        if rec.get("passed") and not rec.get("errored") and ans is not None:
            if ans not in cache:
                try:
                    cache[ans] = slack_ms(task, G.parse_answer(ans, task).config)
                except G.AnswerError:
                    cache[ans] = None
            s = cache[ans]
        out.append(_row(rec, s))
    return out


def slack_rows(records: list[dict], tasks: dict[str, TaskSpec], workers: int = 1) -> list[dict]:
    """One row per record, in input order. Slack only for valid answers that passed (at 0); others None."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        groups.setdefault(r["task_id"], []).append(i)
    items = [(tasks[tid], [records[i] for i in idx]) for tid, idx in sorted(groups.items())]
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(_slack_group, items, chunksize=1)
    else:
        res = [_slack_group(i) for i in items]
    rows: list = [None] * len(records)
    for (tid, idx), grp in zip(sorted(groups.items()), res):
        for i, row in zip(idx, grp):
            rows[i] = row
    return rows


COLS = ["model", "mode", "task_id", "epoch", "efficiency", "passed", "slack_ms"]


def _fmt(v):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, bool):
        return int(v)
    return f"{v:.6g}" if isinstance(v, float) else v


def write_outputs(rows: list[dict], out: Path, wall: float, logs: str) -> list[dict]:
    from _logs import report

    with open(out / "slack.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            w.writerow([_fmt(r[c]) for c in COLS])
    corr = []
    for model, mode in sorted({(r["model"], r["mode"]) for r in rows}):
        rs = [r for r in rows if r["model"] == model and r["mode"] == mode and r["slack_ms"] is not None]
        rho = report.spearman([r["efficiency"] for r in rs], [r["slack_ms"] for r in rs]) if rs else float("nan")
        n_pass = sum(r["passed"] for r in rows if r["model"] == model and r["mode"] == mode)
        corr.append(dict(model=model, mode=mode, n_slack=len(rs), n_passed=n_pass, spearman=rho))
    with open(out / "spearman.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "mode", "n_slack", "n_passed", "spearman"])
        for c in corr:
            w.writerow([c["model"], c["mode"], c["n_slack"], c["n_passed"], _fmt(c["spearman"])])
    L = ["# Latency slack, v1 rehearsal (rehearsal, not a result)", "",
         "Pipeline check on the v1 scored-run logs. Slack = largest overhead in "
         f"{', '.join(f'{d:g}' for d in SLACK_DELTAS)} ms (added to every batch latency, targets unchanged) "
         "up to which the answer still passes on >= 4 of 5 held-out traces; answers that did not pass at 0 have "
         "no slack. These numbers must not be cited as evidence for V1.", "",
         "| model | mode | answers with slack | Spearman(efficiency, slack_ms) |", "|---|---|---|---|"]
    for c in corr:
        L.append(f"| {c['model'].split('/')[-1]} | {c['mode']} | {c['n_slack']} | {_fmt(c['spearman']) or 'n/a'} |")
    L += ["", f"Logs: `{Path(logs).name}` (v1 scored-run logs, local, not in git). Wall time {wall:.0f} s. Per-answer rows are in `slack.csv`."]
    (out / "slack.md").write_text("\n".join(L) + "\n")
    return corr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs")
    ap.add_argument("--tasks", default="data/tasks.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.workers > MAX_WORKERS:
        ap.error(f"at most {MAX_WORKERS} workers (shared machine)")
    from _logs import load_samples

    tasks = {t.task_id: t for t in (TaskSpec.model_validate_json(ln)
                                    for ln in Path(a.tasks).read_text().splitlines() if ln.strip())}
    records = load_samples(a.logs)
    unknown = {r["task_id"] for r in records} - set(tasks)
    if unknown:
        raise SystemExit(f"log samples for unknown tasks: {sorted(unknown)}")
    t0 = time.time()
    rows = slack_rows(records, tasks, a.workers)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in write_outputs(rows, out, time.time() - t0, a.logs):
        print(c, file=sys.stderr)
    print(f"{len(rows)} answers in {time.time() - t0:.0f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

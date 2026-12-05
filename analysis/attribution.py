"""Per-setting loss attribution (Task 10).

For every valid answer scoring < 1, swap one knob at a time to the oracle's value, re-grade with
the grader's own `grade.grade` (held-out seeds, no fail-fast), and record each knob's recovery.

Usage: python analysis/attribution.py logs/ [--tasks data/tasks.jsonl] [--out results/] [--workers N]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacitybench import grade as G  # noqa: E402
from capacitybench.schema import KNOBS, Config, TaskSpec  # noqa: E402

EPS = 1e-12
CAUSES = ("no_submission", "unparseable", "off_grid", "min_gt_max", "grader_exception", "other")
_TASKS: dict[str, TaskSpec] = {}
_CACHE: dict[tuple, G.GradeResult] = {}


def swapped(agent: Config, oracle: Config, knob: str) -> Config:
    return agent.model_copy(update={knob: getattr(oracle, knob)})


def _grade_cfg(task: TaskSpec, cfg: Config):
    key = (task.task_id, cfg.model_dump_json())
    if key not in _CACHE:
        _CACHE[key] = G.grade(task, json.dumps({"config": cfg.model_dump()}))
    return _CACHE[key]


def classify_invalid(error: str | None) -> str:
    """Map a grader error message to a cause. Unrecognised text is "other" (raw text kept by caller)."""
    e = error or ""
    if e == "no submission":
        return "no_submission"
    if e.startswith("grader exception"):
        return "grader_exception"
    if "is not one of" in e or "exceeds" in e:
        return "off_grid"
    if re.fullmatch(r"max_containers=\d+ < min_containers=\d+", e):
        return "min_gt_max"
    if e.startswith("no JSON object") or e.startswith("invalid answer fields"):
        return "unparseable"
    return "other"


def attribute_answer(task: TaskSpec, raw: str | None) -> dict:
    """Attribute one answer. status: ok | not_needed | invalid."""
    if task.oracle is None:
        raise ValueError(f"attribution needs an oracle: task {task.task_id} has none")
    base = dict(status="invalid", cause=None, cause_text=None, old_score=0.0, rows=[], n_skipped_invalid=0,
                best_knob=None, best_recovery=0.0)
    if raw is None:
        return {**base, "cause": "no_submission"}
    try:
        ans = G.parse_answer(raw, task)
    except G.AnswerError as e:
        return {**base, "cause": classify_invalid(str(e)), "cause_text": str(e)}
    old = _grade_cfg(task, ans.config)
    if not old.valid:  # cannot happen after parse_answer; kept defensive
        return {**base, "cause": classify_invalid(old.error)}
    base.update(status="ok", old_score=old.score)
    if old.score >= 1.0:
        return {**base, "status": "not_needed"}
    oracle = task.oracle.config
    rows, skipped = [], 0
    for knob in KNOBS:
        a, o = getattr(ans.config, knob), getattr(oracle, knob)
        if a == o:
            continue
        cand = swapped(ans.config, oracle, knob)
        row = dict(knob=knob, agent_value=a, oracle_value=o, skipped_invalid=False,
                   new_score=None, recovery=None)
        if task.space.validate_config(cand, task.gpus) is not None:
            row["skipped_invalid"] = True
            skipped += 1
        else:
            new = _grade_cfg(task, cand)
            row["new_score"] = new.score
            row["recovery"] = new.score - old.score
        rows.append(row)
    best, best_rec = "none", 0.0
    for r in rows:  # KNOBS order breaks ties
        if r["recovery"] is not None and r["recovery"] > EPS and r["recovery"] > best_rec + EPS:
            best, best_rec = r["knob"], r["recovery"]
    base.update(rows=rows, n_skipped_invalid=skipped, best_knob=best, best_recovery=best_rec)
    return base


def _init(tasks_path: str):
    for ln in Path(tasks_path).read_text().splitlines():
        if ln.strip():
            t = TaskSpec.model_validate_json(ln)
            _TASKS[t.task_id] = t


def _work(rec: dict) -> dict:
    if rec["task_id"] not in _TASKS:
        raise KeyError(f"log sample for unknown task_id {rec['task_id']!r} (not in the tasks file)")
    if rec.get("errored"):  # unscored/errored sample (ruling R25): invalid, counted by its error cause
        out = dict(status="invalid", cause="errored", cause_text=rec["error"], old_score=0.0, rows=[],
                   n_skipped_invalid=0, best_knob=None, best_recovery=0.0)
    else:
        out = attribute_answer(_TASKS[rec["task_id"]], rec["answer"])
    meta = {k: rec[k] for k in ("model", "mode", "task_id", "epoch")}
    out.update(meta, logged_score=rec["score"],
               score_mismatch=abs(out["old_score"] - rec["score"]) > 1e-9 if out["status"] != "invalid" else False)
    return out


def run(records: list[dict], tasks_path: str, workers: int = 1) -> list[dict]:
    if workers > 1:
        with Pool(workers, initializer=_init, initargs=(tasks_path,)) as p:
            res = p.map(_work, records, chunksize=4)
    else:
        _init(tasks_path)
        res = [_work(r) for r in records]
    return sorted(res, key=lambda r: (r["model"], r["mode"], r["task_id"], r["epoch"]))


def summarize(results: list[dict]) -> list[dict]:
    rows = []
    keys = sorted({(r["model"], r["mode"]) for r in results})
    for model, mode in keys:
        rs = [r for r in results if r["model"] == model and r["mode"] == mode]
        att = [r for r in rs if r["status"] == "ok"]
        n = len(att)
        row = dict(model=model, mode=mode, n_answers=len(rs), n_attributed=n,
                   n_not_needed=sum(r["status"] == "not_needed" for r in rs))
        for c in CAUSES:
            row[f"n_invalid_{c}"] = sum(r["status"] == "invalid" and r["cause"] == c for r in rs)
        for k in KNOBS:
            row[f"share_{k}"] = sum(r["best_knob"] == k for r in att) / n if n else None
        row["errored_causes"] = "; ".join(
            f"{c}={n}" for c, n in sorted(Counter(r["cause_text"] for r in rs if r.get("cause") == "errored").items()))
        row["n_invalid_errored"] = sum(r.get("cause") == "errored" for r in rs)
        row["share_none"] = sum(r["best_knob"] == "none" for r in att) / n if n else None
        row["mean_best_recovery"] = sum(r["best_recovery"] for r in att) / n if n else None
        row["n_skipped_invalid_copies"] = sum(r.get("n_skipped_invalid", 0) for r in att)
        rows.append(row)
    return rows


DETAIL_COLS = ["model", "mode", "task_id", "epoch", "knob", "agent_value", "oracle_value",
               "old_score", "new_score", "recovery", "skipped_invalid", "is_best"]


def detail_rows(results: list[dict]) -> list[dict]:
    out = []
    for r in results:
        for x in r["rows"]:
            out.append(dict(model=r["model"], mode=r["mode"], task_id=r["task_id"], epoch=r["epoch"],
                            knob=x["knob"], agent_value=x["agent_value"], oracle_value=x["oracle_value"],
                            old_score=r["old_score"], new_score=x["new_score"], recovery=x["recovery"],
                            skipped_invalid=int(x["skipped_invalid"]), is_best=int(x["knob"] == r["best_knob"])))
    return out


def _fmt(v):
    return "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)


def write_csv(path: Path, cols: list[str], rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])


def write_md(path: Path, summary: list[dict], extra_note: str = ""):
    lines = ["# Per-setting loss attribution", "",
             "Each answer scoring below 1 (failing, or passing but inefficient) was re-graded on the held-out seeds "
             "with one knob at a time set to the oracle's value. A knob's recovery is new score minus old score. "
             "The best knob is the one with the largest positive recovery; \"none\" means no single swap raised the score. "
             "Mean recovery counts \"none\" answers as 0.", "",
             "| model | mode | attributed | " + " | ".join(KNOBS) + " | none | mean best recovery | invalid |",
             "|---|---|---|" + "---|" * (len(KNOBS) + 3)]
    for s in summary:
        inv = sum(s[f"n_invalid_{c}"] for c in CAUSES) + s["n_invalid_errored"]
        pct = lambda v: "-" if v is None else f"{100 * v:.0f}%"
        lines.append(f"| {s['model']} | {s['mode']} | {s['n_attributed']} | "
                     + " | ".join(pct(s[f"share_{k}"]) for k in KNOBS)
                     + f" | {pct(s['share_none'])} | {_fmt(s['mean_best_recovery'])} | {inv} |")
    lines.append("")
    lines.append("Shares are of attributed answers. `invalid` counts answers not attributed "
                 "(errored/unscored sample, no submission, unparseable, off-grid, min>max, other); causes are in attribution_summary.csv.")
    lines += ["", "## Reading the table (generated from the numbers above)", ""]
    for s in summary:
        if not s["n_attributed"]:
            continue
        shares = [(s[f"share_{k}"], k) for k in KNOBS]
        top_share, top = max(shares, key=lambda x: (x[0], -KNOBS.index(x[1])))
        lines.append(f"- {s['model']} {s['mode']}: of {s['n_attributed']} attributed answers, no single knob fixes "
                     f"{100 * s['share_none']:.0f}%; the most frequent best single knob is {top} ({100 * top_share:.0f}%); "
                     f"mean best-knob recovery {s['mean_best_recovery']:.3f}.")
    if extra_note:
        lines += ["", extra_note]
    path.write_text("\n".join(lines) + "\n")


SUMMARY_COLS = (["model", "mode", "n_answers", "n_attributed", "n_not_needed"]
                + [f"n_invalid_{c}" for c in CAUSES] + ["n_invalid_errored", "errored_causes"] + [f"share_{k}" for k in KNOBS]
                + ["share_none", "mean_best_recovery", "n_skipped_invalid_copies"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs")
    ap.add_argument("--tasks", default="data/tasks.jsonl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extra-logs", default=None, help="post-freeze logs; included only if complete")
    a = ap.parse_args(argv)
    from _logs import load_samples

    skipped = []
    recs = load_samples(a.logs, skipped_logs=skipped)
    if a.extra_logs:
        extra = load_samples(a.extra_logs, skipped_logs=skipped)
        for r in extra:
            r["model"] = r["model"] + " (post-freeze)"
        recs += extra
    for s in skipped:
        print("skipped incomplete log:", s, file=sys.stderr)
    res = run(recs, a.tasks, a.workers)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = summarize(res)
    write_csv(out / "attribution.csv", DETAIL_COLS, detail_rows(res))
    write_csv(out / "attribution_summary.csv", SUMMARY_COLS, summ)
    mism = sum(r["score_mismatch"] for r in res)
    print(f"{len(res)} answers; regrade != logged score for {mism}", file=sys.stderr)
    note = f"Sanity check: re-graded base score differed from the logged score for {mism} of {len(res)} answers."
    if skipped:
        note += " Incomplete logs excluded: " + "; ".join(f"{m} {md} ({st})" for m, md, st in skipped) + "."
    write_md(out / "attribution.md", summ, note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

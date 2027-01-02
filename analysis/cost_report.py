"""Cost report (spec 13 item 2, exploratory and descriptive; no model spend).

Per (arm label, model, mode): tokens, dollars in total, per scored sample and per pass, a score-dollar Pareto
table, and a table of every limit that applied (load-test budget, message_limit, max_tokens, reasoning effort).
Two bases, labelled in every output:
- spend (all logs): tokens and dollars summed over every sample of every log in the arm, whatever its status and
  whether or not a rerun replaced it (analysis/v2_report.token_rows applied to one log at a time, so nothing is
  deduplicated). Samples an interrupted log never wrote are not in it and are not counted.
- score (kept samples): analysis/_logs.samples_from_logs over the successful logs, the latest log per
  (model, mode, task, epoch), as v2_report keeps them.
Dollars per scored sample = spend ÷ scored samples; per pass = spend ÷ passing scored samples. v2_report is frozen
and keeps its own tokens.csv.

    python analysis/cost_report.py --logs main=logs-v2 budget-B16=logs-v2-budget-B16 ... \
      [--prices data/v2/prices.json ...] [--models-file models_v2.txt ...] [--gpu-cost FILE] \
      [--allow-extra-log FILE ...] --out DIR

- Prices are merged from every --prices file (default data/v2/prices.json); a model priced in two files is refused.
- --gpu-cost (optional) is {label: {model: {mode: {"gpu_hours": h, "usd": d}}}} from the Modal bill, for the
  open-weight models, which have no token price. A (model, mode) with both a token price and a GPU cost is refused.
- Per pass = total dollars / passing samples (empty when none passed).
- Task set: per row, the number of scored tasks and the first 8 hex digits of the sha256 of the sorted task ids,
  one per line. Pareto: a priced point is on its task set's frontier if no other point of the same task set has
  at least its mean score at no more dollars per scored sample, with one of the two strictly better; a subset arm
  and a full-set arm are never compared.
- Every log must match a line for its model in a --models-file (default models_v2.txt), by v2_report's
  generate-config rule; otherwise it is refused by name. The limits table names the line each log matched.
- Within one arm, a (model, mode) with more than one successful log is refused by v2_report.duplicate_log_refusals
  unless all but one are named with --allow-extra-log (as in v2_report): the later log would silently replace the
  earlier one's samples and tokens, so the earlier spend would go unreported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import budget_curve as bc  # noqa: E402
import v2_report as v  # noqa: E402

SPEND = "spend: all logs"
SCORE = "score: kept samples (latest successful log per sample)"
TOKENS = ("input", "output", "reasoning", "cache_read", "cache_write")
COST_COLS = ["arm", "model", "mode", "task_set", "n_tasks",
             "n_samples", "mean_score", "pass_rate", "n_passed",  # score basis
             "spend_logs", "spend_sample_runs", *[f"spend_{k}_tokens" for k in TOKENS],  # spend basis
             "spend_usd", "spend_usd_per_scored_sample", "spend_usd_per_pass", "gpu_hours", "usd_source"]
PARETO_COLS = ["task_set", "n_tasks", "arm", "model", "mode", "spend_usd_per_scored_sample", "mean_score",
               "on_frontier"]
LIMIT_COLS = ["arm", "log", "model", "mode", "harness", "budget", "message_limit", "max_tokens", "reasoning_effort",
              "models_file_line"]


def parse_labels(items) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items or []:
        lab, sep, path = it.partition("=")
        if not sep or not lab or not path:
            raise SystemExit(f"expected LABEL=DIR, got {it!r}")
        if lab in out:
            raise SystemExit(f"label {lab!r} given twice")
        out[lab] = path
    return out


def load_prices(paths) -> dict:
    out: dict = {}
    for p in paths:
        for model, pr in json.loads(Path(p).read_text()).items():
            if model.startswith("_"):
                continue
            if model in out:
                raise SystemExit(f"{model} is priced in more than one --prices file")
            out[model] = pr
    return out


def read_logs(log_dir) -> tuple[list, list[str]]:
    """(every capacitybench log, whatever its status; names of logs whose status is not success, which count for
    spend but not for scores)."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    logs, skipped = [], []
    for info in list_eval_logs(str(log_dir), formats=["eval", "json"]):
        lg = read_eval_log(info)
        if lg.eval.task != "capacitybench":
            continue
        lg._cb_name = Path(str(info.name)).name  # noqa: SLF001  (for refusals and the limits table)
        logs.append(lg)
        if lg.status != "success":
            skipped.append(lg._cb_name)
    return logs, skipped


def task_set(task_ids) -> str:
    ids = sorted(set(task_ids))
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:8] if ids else ""


def spend(logs, prices: dict) -> dict:
    """{(model, mode): spend totals} over every sample of every log (no deduplication, any status)."""
    out: dict = {}
    for lg in logs:
        for t in v.token_rows([lg], prices):  # one log: each (task, epoch) once, so nothing is replaced
            acc = out.setdefault((t["model"], t["mode"]), dict(
                logs=0, runs=0, usd=0.0, priced=True, **{k: 0 for k in TOKENS}))
            acc["logs"] += 1
            acc["runs"] += t["n_samples"]
            for k in TOKENS:
                acc[k] += t[f"{k}_tokens"]
            if t["cost_usd"] is None:
                acc["priced"] = False
            else:
                acc["usd"] += t["cost_usd"]
    return out


def _name(lg) -> str:
    return getattr(lg, "_cb_name", None) or str(getattr(lg.eval, "eval_id", "log"))


def _cfg(lg):
    return lg.eval.model_generate_config


def refusals(logs, lines: dict, allow_extra=(), label: str = "") -> list[str]:
    """Generate-config refusals per log, then duplicate successful logs per (model, mode) (v2_report's rule)."""
    bad = [why for lg in logs if (why := bc.config_refusal(_name(lg), lg.eval.model, _cfg(lg), lines))]
    entries = [(_name(lg), lg.eval.model, (lg.eval.task_args or {}).get("mode"), lg.status) for lg in logs]
    return bad + [f"{label}: {why}" if label else why for why in v.duplicate_log_refusals(entries, set(allow_extra))]


def arm_rows(label: str, logs, prices: dict, gpu_cost: dict | None = None) -> list[dict]:
    """One cost row per (model, mode) of one arm's logs (every status). Spend: all logs (`spend`); score: kept
    samples of the successful logs (samples_from_logs); dollars per scored sample and per pass divide the spend."""
    sp = spend(logs, prices)
    recs = v._logs_mod.samples_from_logs([lg for lg in logs if lg.status == "success" and lg.samples])
    gpu = (gpu_cost or {}).get(label, {})
    rows = []
    for model, mode in sorted(set(sp) | {(r["model"], r["mode"]) for r in recs}):
        t = sp.get((model, mode)) or dict(logs=0, runs=0, usd=0.0, priced=False, **{k: 0 for k in TOKENS})
        rs = [r for r in recs if r["model"] == model and r["mode"] == mode]
        n = len(rs)
        passed = sum(bool(r["passed"]) for r in rs)
        g = gpu.get(model, {}).get(mode)
        if g is not None and t["priced"]:
            raise SystemExit(f"{label} {model} {mode}: both a token price and a GPU cost")
        usd = t["usd"] if t["priced"] else (float(g["usd"]) if g is not None else None)
        rows.append(dict(
            arm=label, model=model, mode=mode, task_set=task_set(r["task_id"] for r in rs),
            n_tasks=len({r["task_id"] for r in rs}), n_samples=n,
            mean_score=sum(r["score"] for r in rs) / n if n else None, pass_rate=passed / n if n else None,
            n_passed=passed, spend_logs=t["logs"], spend_sample_runs=t["runs"],
            **{f"spend_{k}_tokens": t[k] for k in TOKENS},
            spend_usd=usd, spend_usd_per_scored_sample=None if usd is None or n == 0 else usd / n,
            spend_usd_per_pass=None if usd is None or passed == 0 else usd / passed,
            gpu_hours=None if g is None else g.get("gpu_hours"),
            usd_source="" if usd is None else ("prices" if t["priced"] else "gpu")))
    return rows


def pareto_rows(rows: list[dict]) -> list[dict]:
    """The frontier within each task set only (x = spend per scored sample, y = mean score)."""
    X = "spend_usd_per_scored_sample"
    pts = [r for r in rows if r[X] is not None and r["mean_score"] is not None]

    def dominated(p) -> bool:
        return any(q is not p and q["task_set"] == p["task_set"] and q["mean_score"] >= p["mean_score"]
                   and q[X] <= p[X] and (q["mean_score"] > p["mean_score"] or q[X] < p[X]) for q in pts)

    out = [dict(task_set=p["task_set"], n_tasks=p["n_tasks"], arm=p["arm"], model=p["model"], mode=p["mode"],
                **{X: p[X]}, mean_score=p["mean_score"], on_frontier=not dominated(p)) for p in pts]
    return sorted(out, key=lambda r: (r["n_tasks"], r["task_set"], r[X], -r["mean_score"], r["arm"], r["model"],
                                      r["mode"]))


def limit_rows(label: str, logs, lines: dict) -> list[dict]:
    out = []
    for lg in sorted(logs, key=_name):
        cfg = _cfg(lg)
        cfg = cfg.model_dump(exclude_none=True) if hasattr(cfg, "model_dump") else dict(cfg or {})
        args = lg.eval.task_args or {}
        line = bc.matched_line(lg.eval.model, _cfg(lg), lines)
        out.append(dict(arm=label, log=_name(lg), model=lg.eval.model, mode=args.get("mode"),
                        harness=lg.eval.task_file, budget=args.get("budget") if args.get("mode") == "loadtest" else 0,
                        message_limit=getattr(lg.eval.config, "message_limit", None),
                        max_tokens=cfg.get("max_tokens"), reasoning_effort=cfg.get("reasoning_effort"),
                        models_file_line=None if line is None else " ".join([lg.eval.model, *line])))
    return out


def _f(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{x:.6f}" if isinstance(x, float) else str(x)


def _write(path: Path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_f(r.get(c)) for c in cols])


def markdown(rows, pareto, limits, skipped) -> str:
    def d(x, fmt=".4f"):
        return "n/a" if x is None else format(x, fmt)

    out = ["# Cost report (spec 13; exploratory, descriptive)", "",
           f"Bases: {SPEND} (every sample of every log, any status, reruns included); {SCORE}. "
           "$/scored sample and $/pass divide the spend by the scored samples and by their passes.", "",
           "| arm | model | mode | task set (n tasks) | scored n | mean score | pass rate | spend logs | spend runs "
           "| spend $ | $/scored sample | $/pass | source |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['arm']} | {r['model']} | {r['mode']} | {r['task_set'] or '-'} ({r['n_tasks']}) | {r['n_samples']} | "
            f"{d(r['mean_score'], '.3f')} | {d(r['pass_rate'], '.3f')} | {r['spend_logs']} | {r['spend_sample_runs']} | "
            f"{d(r['spend_usd'])} | {d(r['spend_usd_per_scored_sample'])} | {d(r['spend_usd_per_pass'])} | "
            f"{r['usd_source'] or 'unpriced'} |" for r in rows]
    out += ["", "Pareto frontier per task set (mean score against spend per scored sample; task sets never compared):",
            ""]
    out += [f"- task set {p['task_set']} ({p['n_tasks']} tasks): {p['arm']} {p['model']} {p['mode']}: "
            f"${p['spend_usd_per_scored_sample']:.4f}, {p['mean_score']:.3f}" for p in pareto if p["on_frontier"]]
    out += ["", "| arm | model | mode | budget | message_limit | max_tokens | effort |", "|---|---|---|---|---|---|---|"]
    seen = set()
    for r in limits:
        k = (r["arm"], r["model"], r["mode"], r["budget"], r["message_limit"], r["max_tokens"], r["reasoning_effort"])
        if k not in seen:
            seen.add(k)
            out.append("| " + " | ".join("" if x is None else str(x) for x in k) + " |")
    if skipped:
        out += ["", "Not scored (status not success; their samples count for spend): " + ", ".join(skipped)]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", required=True, metavar="LABEL=DIR")
    ap.add_argument("--prices", action="append", default=None)
    ap.add_argument("--models-file", action="append", default=None)
    ap.add_argument("--gpu-cost", default=None)
    ap.add_argument("--allow-extra-log", action="append", default=[], metavar="FILE",
                    help="a rerun log allowed next to an earlier successful one (as v2_report's)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    prices = load_prices(a.prices or [v._ROOT / "data/v2/prices.json"])
    lines = bc.read_model_lines(a.models_file or [v._ROOT / v.V2_MODELS_FILE])
    gpu = json.loads(Path(a.gpu_cost).read_text()) if a.gpu_cost else None
    rows, limits, refused, skipped = [], [], [], []
    for label, d in parse_labels(a.logs).items():
        logs, sk = read_logs(d)
        skipped += [f"{label}:{s}" for s in sk]
        bad = refusals(logs, lines, a.allow_extra_log, label)
        refused += bad
        if not bad:
            rows += arm_rows(label, logs, prices, gpu)
            limits += limit_rows(label, logs, lines)
    if refused:
        raise SystemExit("refusing logs:\n  " + "\n  ".join(refused))
    pareto = pareto_rows(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "cost.csv", COST_COLS, rows)
    _write(out / "pareto.csv", PARETO_COLS, pareto)
    _write(out / "limits.csv", LIMIT_COLS, limits)
    (out / "cost_report.md").write_text(markdown(rows, pareto, limits, skipped))
    print(f"wrote {len(rows)} cost rows, {len(pareto)} priced points, {len(limits)} logs to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Cost report (spec 13 item 2, exploratory and descriptive; no model spend).

Per (arm label, model, mode): tokens per sample, dollars in total, per sample and per pass, a score-dollar Pareto
table, and a table of every limit that applied (load-test budget, message_limit, max_tokens, reasoning effort).
Tokens and dollars come from analysis/v2_report.token_rows and scores from analysis/_logs.samples_from_logs (both
imported). v2_report is frozen and keeps its own tokens.csv.

    python analysis/cost_report.py --logs main=logs-v2 budget-B16=logs-v2-budget-B16 ... \
      [--prices data/v2/prices.json ...] [--models-file models_v2.txt ...] [--gpu-cost FILE] \
      [--allow-extra-log FILE ...] --out DIR

- Prices are merged from every --prices file (default data/v2/prices.json); a model priced in two files is refused.
- --gpu-cost (optional) is {label: {model: {mode: {"gpu_hours": h, "usd": d}}}} from the Modal bill, for the
  open-weight models, which have no token price. A (model, mode) with both a token price and a GPU cost is refused.
- Per pass = total dollars / passing samples (empty when none passed).
- Pareto: a priced point is on the frontier if no other point has at least its mean score at no more dollars per
  sample, with one of the two strictly better.
- Every log must match a line for its model in a --models-file (default models_v2.txt), by v2_report's
  generate-config rule; otherwise it is refused by name. The limits table names the line each log matched.
- Within one arm, a (model, mode) with more than one successful log is refused by v2_report.duplicate_log_refusals
  unless all but one are named with --allow-extra-log (as in v2_report): the later log would silently replace the
  earlier one's samples and tokens, so the earlier spend would go unreported.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import budget_curve as bc  # noqa: E402
import v2_report as v  # noqa: E402

COST_COLS = ["arm", "model", "mode", "n_samples", "mean_score", "pass_rate", "n_passed", "input_per_sample",
             "output_per_sample", "reasoning_per_sample", "cache_read_per_sample", "cache_write_per_sample",
             "usd_total", "usd_per_sample", "usd_per_pass", "gpu_hours", "usd_source"]
PARETO_COLS = ["arm", "model", "mode", "usd_per_sample", "mean_score", "on_frontier"]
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
    """(complete capacitybench logs, names of logs skipped because their status is not success)."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    logs, skipped = [], []
    for info in list_eval_logs(str(log_dir), formats=["eval", "json"]):
        lg = read_eval_log(info)
        if lg.eval.task != "capacitybench":
            continue
        lg._cb_name = Path(str(info.name)).name  # noqa: SLF001  (for refusals and the limits table)
        if lg.status == "success" and lg.samples:
            logs.append(lg)
        else:
            skipped.append(lg._cb_name)
    return logs, skipped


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
    """One cost row per (model, mode) of one arm's logs."""
    tok = {(r["model"], r["mode"]): r for r in v.token_rows(logs, prices)}
    recs = v._logs_mod.samples_from_logs(logs)
    gpu = (gpu_cost or {}).get(label, {})
    rows = []
    for model, mode in sorted(tok):
        t = tok[(model, mode)]
        rs = [r for r in recs if r["model"] == model and r["mode"] == mode]
        n = len(rs)
        if n != t["n_samples"]:
            raise SystemExit(f"{label} {model} {mode}: {n} scored samples but {t['n_samples']} token rows")
        passed = sum(bool(r["passed"]) for r in rs)
        g = gpu.get(model, {}).get(mode)
        if g is not None and t["cost_usd"] is not None:
            raise SystemExit(f"{label} {model} {mode}: both a token price and a GPU cost")
        usd = t["cost_usd"] if t["cost_usd"] is not None else (float(g["usd"]) if g is not None else None)
        rows.append(dict(
            arm=label, model=model, mode=mode, n_samples=n, mean_score=sum(r["score"] for r in rs) / n,
            pass_rate=passed / n, n_passed=passed,
            input_per_sample=t["input_tokens"] / n, output_per_sample=t["output_tokens"] / n,
            reasoning_per_sample=t["reasoning_tokens"] / n, cache_read_per_sample=t["cache_read_tokens"] / n,
            cache_write_per_sample=t["cache_write_tokens"] / n,
            usd_total=usd, usd_per_sample=None if usd is None else usd / n,
            usd_per_pass=None if usd is None or passed == 0 else usd / passed,
            gpu_hours=None if g is None else g.get("gpu_hours"),
            usd_source="" if usd is None else ("prices" if t["cost_usd"] is not None else "gpu")))
    return rows


def pareto_rows(rows: list[dict]) -> list[dict]:
    pts = [r for r in rows if r["usd_per_sample"] is not None]

    def dominated(p) -> bool:
        return any(q is not p and q["mean_score"] >= p["mean_score"] and q["usd_per_sample"] <= p["usd_per_sample"]
                   and (q["mean_score"] > p["mean_score"] or q["usd_per_sample"] < p["usd_per_sample"]) for q in pts)

    out = [dict(arm=p["arm"], model=p["model"], mode=p["mode"], usd_per_sample=p["usd_per_sample"],
                mean_score=p["mean_score"], on_frontier=not dominated(p)) for p in pts]
    return sorted(out, key=lambda r: (r["usd_per_sample"], -r["mean_score"], r["arm"], r["model"], r["mode"]))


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
           "| arm | model | mode | n | mean score | pass rate | $/sample | $/pass | source |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['arm']} | {r['model']} | {r['mode']} | {r['n_samples']} | {r['mean_score']:.3f} | "
            f"{r['pass_rate']:.3f} | {d(r['usd_per_sample'])} | {d(r['usd_per_pass'])} | {r['usd_source'] or 'unpriced'} |"
            for r in rows]
    out += ["", "Pareto frontier (score against dollars per sample):", ""]
    out += [f"- {p['arm']} {p['model']} {p['mode']}: ${p['usd_per_sample']:.4f}, {p['mean_score']:.3f}"
            for p in pareto if p["on_frontier"]]
    out += ["", "| arm | model | mode | budget | message_limit | max_tokens | effort |", "|---|---|---|---|---|---|---|"]
    seen = set()
    for r in limits:
        k = (r["arm"], r["model"], r["mode"], r["budget"], r["message_limit"], r["max_tokens"], r["reasoning_effort"])
        if k not in seen:
            seen.add(k)
            out.append("| " + " | ".join("" if x is None else str(x) for x in k) + " |")
    if skipped:
        out += ["", "Skipped (status not success): " + ", ".join(skipped)]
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

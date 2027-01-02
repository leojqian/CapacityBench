"""Budget curve (spec 13 item 1, exploratory and descriptive): mean score against log2(load-test budget).

Model series come from Inspect logs, one directory per budget (`--model-logs B=DIR`); baseline series from search
CSVs, one per budget (`--baselines B=CSV`). B = 0 means the `oneshot` records of its directory (no load_test tool
and a different prompt: a caveat, not a point on the same curve); B >= 1 means `loadtest` records. Every point is a
mean over tasks of the epoch (or rep) mean, with the slot-cluster t interval of analysis/v2_report.py (imported),
so at B = 8 a point equals v2_report's per-series mean and interval on the same tasks. Each series is flagged
"still rising at max B (lower bound)" when its mean at the largest B is above its mean at the next smaller B >= 1,
and "not rising at max B" otherwise; the paired difference and its interval are reported with the flag. No test.

    python analysis/budget_curve.py --tasks data/v2/tasks.jsonl --slots data/v2/generation_log.jsonl [--subset] \
      [--model-logs 1=logs-v2-budget-B1 ... 8=logs-v2] [--baselines 8=results/v2/search_baselines.csv ...] \
      [--models-file models_v2.txt ...] [--allow-extra-log FILE ...] --out DIR
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import v2_report as v  # noqa: E402

HARNESS_BUDGET = "capacitybench/inspect_task_v2_budget.py"
HARNESS_REGISTERED = "capacitybench/inspect_task_v2.py"
RISING = "still rising at max B (lower bound)"
NOT_RISING = "not rising at max B"
POINT_COLS = ["series", "kind", "mode", "budget", "log2_budget", "n_tasks", "n_clusters", "mean_score", "ci_lo", "ci_hi"]
FLAG_COLS = ["series", "kind", "mode", "max_budget", "prev_budget", "mean_max", "mean_prev", "diff", "diff_ci_lo",
             "diff_ci_hi", "n_common_tasks", "flag"]


def parse_pairs(items) -> dict[int, str]:
    """["8=logs-v2", ...] -> {8: "logs-v2"}; a budget given twice is refused."""
    out: dict[int, str] = {}
    for it in items or []:
        b, sep, path = it.partition("=")
        if not sep or not path:
            raise SystemExit(f"expected B=PATH, got {it!r}")
        if int(b) in out:
            raise SystemExit(f"budget {b} given twice")
        out[int(b)] = path
    return out


def read_model_lines(paths) -> dict[str, list[list[str]]]:
    """model -> every flag list for it across the models files (split on whitespace, as run_all.sh does). Unlike
    v2_report.load_models_file, two lines for one model (an effort sweep) are both kept."""
    out: dict[str, list[list[str]]] = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            t = line.split()
            if t and not t[0].startswith("#"):
                out.setdefault(t[0], []).append(t[1:])
    return out


def matched_line(model, cfg, lines: dict) -> list[str] | None:
    """The first models-file line for `model` whose generate config the log matches (v2_report's rule), else None."""
    for flags in lines.get(model, []):
        if v.generate_config_refusal("", model, cfg, {"models": {model: flags}}) is None:
            return flags
    return None


def config_refusal(name: str, model, cfg, lines: dict) -> str | None:
    if model not in lines:
        return f"{name}: model {model!r} is not in the models file(s)"
    if matched_line(model, cfg, lines) is None:
        why = v.generate_config_refusal(name, model, cfg, {"models": {model: lines[model][0]}})
        return why if len(lines[model]) == 1 else f"{name}: {model} generate config matches none of its {len(lines[model])} lines"
    return None


def arm_log_refusal(name: str, task_file, args: dict, budget: int, tasks_path=None) -> str | None:
    """Harness, variant, budget and task-file checks for a log read as budget `budget`."""
    allowed = [HARNESS_BUDGET] + ([HARNESS_REGISTERED] if budget in (0, 8) else [])
    tf = Path(str(task_file or "")).as_posix()
    if not any(tf == h or tf.endswith("/" + h) for h in allowed):
        return f"{name}: harness {task_file!r} is not {' or '.join(allowed)} (budget {budget})"
    if int(args.get("variant", 0) or 0) != 0:
        return f"{name}: variant {args.get('variant')!r}, not 0"
    if budget >= 1 and int(args.get("budget", 8)) != budget:
        return f"{name}: task arg budget {args.get('budget')!r} in the directory for budget {budget}"
    why = None if tasks_path is None else v.tasks_compatible(args.get("tasks_path", v.HARNESS_DEFAULT_TASKS), tasks_path)
    return f"{name}: {why}" if why else None


def load_arm(log_dir, budget: int, lines: dict, tasks_path=None,
             allow_extra=()) -> tuple[list[dict], list[str], list[str]]:
    """(records, refusals, skipped logs) for one budget directory: complete capacitybench logs of the budget's
    mode only (oneshot for B = 0, loadtest otherwise). Records come from analysis/_logs.samples_from_logs. A
    (model, mode) with more than one successful log is refused by v2_report.duplicate_log_refusals unless all but
    one are named in `allow_extra` (file names), as v2_report's --allow-extra-log; otherwise the later log would
    silently replace the earlier one's samples."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    mode = "oneshot" if budget == 0 else "loadtest"
    keep, refused, skipped, entries = [], [], [], []
    for info in list_eval_logs(str(log_dir), formats=["eval", "json"]):
        lg = read_eval_log(info)
        name = Path(str(info.name)).name
        args = lg.eval.task_args or {}
        if lg.eval.task != "capacitybench" or args.get("mode") != mode:
            continue
        entries.append((name, lg.eval.model, mode, lg.status))
        if lg.status != "success":
            skipped.append(name)
            continue
        why = (arm_log_refusal(name, lg.eval.task_file, args, budget, tasks_path)
               or config_refusal(name, lg.eval.model, lg.eval.model_generate_config, lines))
        if why:
            refused.append(why)
        elif lg.samples:
            keep.append(lg)
    refused += [f"{log_dir}: {why}" for why in v.duplicate_log_refusals(entries, set(allow_extra))]
    return v._logs_mod.samples_from_logs(keep), refused, skipped


MAIN_RUN_BUDGETS = (0, 8)  # read from the main run's logs-v2 (the registered harness)


def model_values(records_by_budget: dict[int, list[dict]], ids, epochs: int = 3, v2_content: bool = False):
    """({(model, mode, B): {task: mean score on `ids`}}, excluded admission rows). Admission (coverage of every task
    and epoch, the 2% infrastructure-error cap) is v2_report.admission_rows. For B in MAIN_RUN_BUDGETS on v2 task
    content it runs on the full scored set, exactly as v2_report admits variant-0 logs (admission_task_ids), so a
    subset curve's B = 0 and B = 8 points use the (model, mode)s v2_report uses; the arms' own budgets (no
    v2_report analysis reads them) are admitted on the analysed tasks."""
    keep = set(ids)
    vals, excluded = {}, []
    for b in sorted(records_by_budget):
        mode = "oneshot" if b == 0 else "loadtest"
        adm = v.admission_task_ids(ids, 0, True) if (v2_content and b in MAIN_RUN_BUDGETS) else sorted(keep)
        rows = v.admission_rows([r for r in records_by_budget[b] if r["mode"] == mode and r["task_id"] in set(adm)],
                                adm, epochs)
        recs = [r for r in records_by_budget[b] if r["mode"] == mode and r["task_id"] in keep]
        excluded += [dict(budget=b, **r) for r in rows if not r["admitted"]]
        for r in rows:
            if r["admitted"]:
                vals[(r["model"], r["mode"], b)] = v.report.task_means(recs, r["model"], r["mode"], "score")
    return vals, excluded


def baseline_values(csv_by_budget: dict[int, str], ids) -> dict:
    """{("baseline:<name>", "n/a", B): {task: mean score over reps}}, with plan_probe at search.DELTA_STAR and every
    other baseline at delta 0 (v2_report.filter_baseline_delta), on the analysed tasks."""
    from capacitybench import search

    keep = set(ids)
    vals = {}
    for b in sorted(csv_by_budget):
        with open(csv_by_budget[b], newline="") as f:
            rows = [r for r in v.filter_baseline_delta(list(csv.DictReader(f)), search.DELTA_STAR)
                    if r["task_id"] in keep]
        for name in sorted({r["baseline"] for r in rows}):
            acc: dict[str, list[float]] = {}
            for r in rows:
                if r["baseline"] == name:
                    acc.setdefault(r["task_id"], []).append(float(r["score"]))
            vals[(f"baseline:{name}", "n/a", b)] = {t: sum(x) / len(x) for t, x in sorted(acc.items())}
    return vals


def points(vals: dict, clusters: dict[str, str]) -> list[dict]:
    out = []
    for (series, mode, b), d in sorted(vals.items()):
        m, lo, hi = v.cluster_t_ci(d, clusters)
        out.append(dict(series=series, kind="baseline" if series.startswith("baseline:") else "model", mode=mode,
                        budget=b, log2_budget=math.log2(b) if b > 0 else None, n_tasks=len(d),
                        n_clusters=len(v.cluster_means(d, clusters)), mean_score=m, ci_lo=lo, ci_hi=hi))
    return out


def baseline_points(csv_by_budget: dict[int, str], ids, clusters: dict[str, str]) -> list[dict]:
    return points(baseline_values(csv_by_budget, ids), clusters)


def flag_rows(vals: dict, clusters: dict[str, str]) -> list[dict]:
    """Per series with at least two budgets >= 1: its largest budget against the next smaller one."""
    out = []
    for series, mode in sorted({(s, m) for s, m, _ in vals}):
        bs = sorted(b for s, m, b in vals if s == series and m == mode and b >= 1)
        if len(bs) < 2:
            continue
        hi_b, lo_b = bs[-1], bs[-2]
        a, b = vals[(series, mode, hi_b)], vals[(series, mode, lo_b)]
        ma, mb = v.cluster_t_ci(a, clusters)[0], v.cluster_t_ci(b, clusters)[0]
        d = v.paired_diff_dict(a, b)
        dm, dlo, dhi = v.cluster_t_ci(d, clusters)
        out.append(dict(series=series, kind="baseline" if series.startswith("baseline:") else "model", mode=mode,
                        max_budget=hi_b, prev_budget=lo_b, mean_max=ma, mean_prev=mb, diff=dm, diff_ci_lo=dlo,
                        diff_ci_hi=dhi, n_common_tasks=len(d), flag=RISING if ma > mb else NOT_RISING))
    return out


def _f(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.6f}" if isinstance(x, float) else str(x))


def _write(path: Path, cols: list[str], rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_f(r.get(c)) for c in cols])


def _r(x, fmt: str = ".3f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def markdown(pts: list[dict], flags: list[dict], excluded: list[dict], n_tasks: int, subset: bool) -> str:
    lines = ["# Budget curve (spec 13; exploratory, descriptive, no test)", "",
             f"Tasks: {n_tasks} ({'the 24-task prompt-variant subset' if subset else 'all of --tasks'}). "
             "Mean score with a slot-cluster 95% t interval. B = 0 is `oneshot` (no load_test tool, different "
             "prompt), shown for reference only.", "",
             "| series | mode | B | n tasks | mean [95% CI] |", "|---|---|---|---|---|"]
    for p in pts:
        lines.append(f"| {p['series']} | {p['mode']} | {p['budget']} | {p['n_tasks']} | "
                     f"{_r(p['mean_score'])} [{_r(p['ci_lo'])}, {_r(p['ci_hi'])}] |")
    lines += ["", "| series | mode | max B vs prev | diff [95% CI] | flag |", "|---|---|---|---|---|"]
    for r in flags:
        lines.append(f"| {r['series']} | {r['mode']} | {r['max_budget']} vs {r['prev_budget']} | {_r(r['diff'], '+.3f')} "
                     f"[{_r(r['diff_ci_lo'], '+.3f')}, {_r(r['diff_ci_hi'], '+.3f')}] | {r['flag']} |")
    if excluded:
        lines += ["", "Excluded (admission):"] + [f"- {e['model']} {e['mode']} B={e['budget']}: {e['reason']}"
                                                   for e in excluded]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--slots", required=True)
    ap.add_argument("--subset", action="store_true", help="only the 24 tasks of v2_report.subset_ids_v2")
    ap.add_argument("--model-logs", nargs="*", default=[], metavar="B=DIR")
    ap.add_argument("--baselines", nargs="*", default=[], metavar="B=CSV")
    ap.add_argument("--models-file", action="append", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--allow-extra-log", action="append", default=[], metavar="FILE",
                    help="a rerun log allowed next to an earlier successful one (as v2_report's)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from capacitybench.inspect_task import load_tasks

    all_ids = [t.task_id for t in load_tasks(a.tasks)]
    ids = v.subset_ids_v2(a.slots) if a.subset else all_ids
    missing = sorted(set(ids) - set(all_ids))
    if missing:
        raise SystemExit(f"{len(missing)} subset task(s) not in {a.tasks}: {', '.join(missing[:5])}")
    _, clusters, _ = v.v2_cluster_map(a.slots, ids, a.tasks)
    lines = read_model_lines(a.models_file or [v._ROOT / v.V2_MODELS_FILE])
    recs, refused, skipped = {}, [], []
    for b, d in parse_pairs(a.model_logs).items():
        recs[b], r, s = load_arm(d, b, lines, a.tasks, a.allow_extra_log)
        refused += r
        skipped += s
    if refused:
        raise SystemExit("refusing logs:\n  " + "\n  ".join(refused))
    mvals, excluded = model_values(recs, ids, a.epochs, v.is_v2_tasks(a.tasks))
    vals = {**mvals, **baseline_values(parse_pairs(a.baselines), ids)}
    pts, flags = points(vals, clusters), flag_rows(vals, clusters)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "budget_curve.csv", POINT_COLS, pts)
    _write(out / "budget_flags.csv", FLAG_COLS, flags)
    _write(out / "excluded.csv", ["budget", "model", "mode", "n_expected", "n_present", "n_infra_errors",
                                  "n_model_errors", "infra_error_rate", "admitted", "reason"], excluded)
    (out / "budget_curve.md").write_text(markdown(pts, flags, excluded, len(ids), a.subset))
    for s in skipped:
        print(f"skipped (status not success): {s}")
    print(f"wrote {len(pts)} points, {len(flags)} flags, {len(excluded)} excluded to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

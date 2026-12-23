"""CapacityBench v2 analysis: headroom gain, ranking stability, dev-trace position, baseline ladder.

Usage:
  python analysis/v2_report.py LOGS [LOGS ...] --tasks data/v2/tasks.jsonl \
      --baselines results/v2/search_baselines.csv --out results/v2 [--workers N]

Writes summary.csv, paired_diffs.csv, baselines.csv, headroom.csv, stability.csv, dev_percentile.csv,
slack.csv and report_output.txt (named V1-V8 placeholders; the hypothesis wording is finalized later).
Inference unit = task (epochs and baseline reps are averaged within a task first).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from capacitybench import grade as G  # noqa: E402
from capacitybench.schema import Config, TaskSpec  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return sys.modules[name]


report = _load("report")
slack = _load("slack")

KS = (6, 12, 24, 48, 96)
RANDOM_LIKE = ("random", "local", "tpe")


def headroom_gain(oneshot: float, loadtest: float) -> float:
    """Share of the remaining headroom (1 - oneshot) that load testing closes; nan at oneshot == 1."""
    if oneshot == 1:
        return float("nan")
    return (loadtest - oneshot) / (1 - oneshot)


def ranking_stability(task_scores: dict[str, dict[str, float]], ks: Sequence[int],
                      n_draws: int = 1000, seed: int = 0) -> dict[int, float]:
    """Share of draws (k tasks, without replacement) in which every model pair keeps its full-set order."""
    models = sorted(task_scores)
    tasks = sorted(set.intersection(*(set(task_scores[m]) for m in models))) if models else []
    n = len(tasks)
    rng = np.random.default_rng(seed)
    M = np.array([[task_scores[m][t] for t in tasks] for m in models], dtype=float)
    pairs = list(combinations(range(len(models)), 2))
    full = [np.sign(M[i].sum() - M[j].sum()) for i, j in pairs]
    out: dict[int, float] = {}
    for k in ks:
        if k > n or not pairs:
            out[k] = float("nan") if k > n else 1.0
            continue
        ok = 0
        for _ in range(n_draws):
            idx = rng.choice(n, size=k, replace=False)
            sub = M[:, idx].sum(axis=1)
            ok += all(np.sign(sub[i] - sub[j]) == f for (i, j), f in zip(pairs, full))
        out[k] = ok / n_draws
    return out


def dev_percentile(task: TaskSpec, c: Config) -> float:
    """Share of the 5 held-out traces whose p95 under `c` is <= the dev-trace p95 under `c`."""
    dev = G.evaluate(task, c, [task.dev_seed], fail_fast=False)[0].p95_ms
    held = [r.p95_ms for r in G.evaluate(task, c, task.heldout_seeds, fail_fast=False)]
    return float(np.mean([h <= dev for h in held]))


def _b(x) -> bool:
    return x if isinstance(x, bool) else str(x).strip().lower() in ("true", "1")


def baseline_records(rows: list[dict]) -> list[dict]:
    """Search-baseline CSV rows -> report records (model='baseline:<name>', mode='n/a', epoch=rep)."""
    return [dict(model=f"baseline:{r['baseline']}", mode="n/a", task_id=str(r["task_id"]),
                 epoch=int(r.get("rep", 0) or 0), scenario=None, profile=None, tightness=None,
                 score=float(r["score"]), passed=_b(r.get("passed", float(r["score"]) > 0)),
                 valid=_b(r.get("valid", True)), efficiency=float(r.get("efficiency", 0) or 0),
                 mean_cost_usd=None, oracle_cost_usd=None, error=None, overclaim=None,
                 predicted_pass=None, errored=False, config=r.get("config"),
                 **{f"viol_{k}": 0 for k in report.VIOLS}) for r in rows]


def baseline_summary(rows: list[dict]) -> list[dict]:
    """Per baseline: mean score with a task-bootstrap CI (reps averaged within each task first)."""
    out = []
    for name in sorted({r["baseline"] for r in rows}):
        acc: dict[str, list] = {}
        for r in rows:
            if r["baseline"] == name:
                acc.setdefault(str(r["task_id"]), []).append(float(r["score"]))
        v = [float(np.mean(x)) for _, x in sorted(acc.items())]
        m, lo, hi = report.bootstrap_ci(v)
        out.append(dict(baseline=name, n_tasks=len(v), mean_score=m, ci_lo=lo, ci_hi=hi))
    return out


# ------------------------------------------------------------------ derived tables

def _mean(d: dict) -> float:
    return float(np.mean(list(d.values()))) if d else float("nan")


def headroom_rows(records: list[dict]) -> list[dict]:
    llm = [r for r in records if not r["model"].startswith("baseline:")]
    rows = []
    for m in sorted({r["model"] for r in llm}):
        o = report.task_means(llm, m, "oneshot", "score")
        lt = report.task_means(llm, m, "loadtest", "score")
        if o and lt:
            on, ln = _mean(o), _mean(lt)
            rows.append(dict(model=m, oneshot=on, loadtest=ln, gain=ln - on,
                             headroom_gain=headroom_gain(on, ln)))
    return rows


def stability_rows(records: list[dict], ks=KS) -> list[dict]:
    llm = [r for r in records if not r["model"].startswith("baseline:")]
    rows = []
    for mode in sorted({r["mode"] for r in llm}):
        ts = {m: report.task_means(llm, m, mode, "score") for m in sorted({r["model"] for r in llm if r["mode"] == mode})}
        if len(ts) < 2:
            continue
        for k, v in ranking_stability(ts, ks).items():
            rows.append(dict(mode=mode, k=k, stability=v))
    return rows


def dev_percentile_rows(records: list[dict], tasks: dict[str, TaskSpec]) -> list[dict]:
    cache: dict = {}
    rows = []
    for r in records:
        t = tasks.get(r["task_id"])
        if t is None or r.get("errored"):
            continue
        try:
            if r["model"].startswith("baseline:"):
                c = Config(**json.loads(r["config"])) if r.get("config") else None
            else:
                c = G.parse_answer(r["answer"], t).config if r.get("answer") else None
        except (G.AnswerError, ValueError, TypeError):
            c = None
        if c is None:
            continue
        key = (r["task_id"], c)
        if key not in cache:
            cache[key] = dev_percentile(t, c)
        rows.append(dict(model=r["model"], mode=r["mode"], task_id=r["task_id"], epoch=r["epoch"],
                         passed=bool(r["passed"]), dev_percentile=cache[key]))
    return rows


# ------------------------------------------------------------------ verdict placeholders

def _paired_line(label, a: dict, b: dict) -> str:
    res = report._paired(a, b)
    if res is None:
        return f"{label}: n/a (no shared tasks)"
    n, d, lo, hi, p = res
    return f"{label}: diff={d:+.3f} CI [{lo:+.3f}, {hi:+.3f}] n_tasks={n} p={p:.3f}"


def _best(records, models, mode):
    best = max(models, key=lambda m: _mean(report.task_means(records, m, mode, "score")))
    return best, report.task_means(records, best, mode, "score")


def v1_line(slack_rows: list[dict], n_boot: int = report.N_BOOT) -> str:
    rs = [r for r in slack_rows if r["slack_ms"] is not None and r.get("efficiency") is not None]
    if len(rs) < 3:
        return "V1 Spearman(efficiency, slack_ms), pooled: n/a (fewer than 3 answers with slack)"
    eff = np.array([r["efficiency"] for r in rs], float)
    sl = np.array([r["slack_ms"] for r in rs], float)
    tid = np.array([r["task_id"] for r in rs])
    rho = report.spearman(eff, sl)
    tasks = sorted(set(tid))
    groups = [np.flatnonzero(tid == t) for t in tasks]
    rng = np.random.default_rng(report.SEED)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(tasks), size=len(tasks))
        idx = np.concatenate([groups[i] for i in pick])
        b = report.spearman(eff[idx], sl[idx])
        if not math.isnan(b):
            boots.append(b)
    ci = (f"CI [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}] (task-cluster bootstrap)"
          if boots else "CI n/a")
    return f"V1 Spearman(efficiency, slack_ms), pooled over {len(rs)} answers: rho={rho:+.3f} {ci}"


def verdict_lines(records: list[dict], slack_rows: list[dict], stab: list[dict], base_records: list[dict]) -> list[str]:
    llm = [r for r in records if not r["model"].startswith("baseline:")]
    models = sorted({r["model"] for r in llm})
    allr = llm + base_records
    L = [v1_line(slack_rows), "V2 latency sensitivity: see results/v2/sensitivity"]
    # V3
    if "loadtest" in {r["mode"] for r in llm}:
        lm = sorted({r["model"] for r in llm if r["mode"] == "loadtest"})
        b = [x for x in RANDOM_LIKE if report.task_means(base_records, f"baseline:{x}", "n/a", "score")]
        if lm and b:
            bm, bs = _best(llm, lm, "loadtest")
            bb, bbs = _best(base_records, [f"baseline:{x}" for x in b], "n/a")
            L.append(_paired_line(f"V3 best loadtest model ({bm}) - best of random/local/tpe ({bb})", bs, bbs))
        else:
            L.append("V3 best loadtest model - best of random/local/tpe: n/a (no v2 logs or baselines)")
    else:
        L.append("V3 best loadtest model - best of random/local/tpe: n/a (no v2 logs)")
    # V4
    q = report.task_means(base_records, "baseline:queueing", "n/a", "score")
    om = sorted({r["model"] for r in llm if r["mode"] == "oneshot"})
    if q and om:
        bm, bs = _best(llm, om, "oneshot")
        L.append(_paired_line(f"V4 best oneshot model ({bm}) - queueing", bs, q))
    else:
        L.append("V4 best oneshot model - queueing: n/a (no v2 logs or no queueing baseline)")
    # V5
    ma, mb = report._match(om, report.DEFAULT_H5[0]), report._match(om, report.DEFAULT_H5[1])
    if ma and mb:
        L.append(_paired_line(f"V5 oneshot {ma} - {mb}", report.task_means(llm, ma, "oneshot", "score"),
                              report.task_means(llm, mb, "oneshot", "score")))
    else:
        L.append("V5 Opus - Haiku oneshot: n/a (no v2 logs)")
    # V6
    hr = headroom_rows(llm)
    if len(hr) >= 3:
        L.append("V6 Spearman(oneshot score, headroom gain) across models: rho="
                 f"{report.spearman([h['oneshot'] for h in hr], [h['headroom_gain'] for h in hr]):+.3f} n_models={len(hr)}")
    else:
        L.append(f"V6 Spearman(oneshot score, headroom gain) across models: n/a ({len(hr)} models with both modes; need 3)")
    # V7
    s24 = [s for s in stab if s["k"] == 24]
    L.append("V7 ranking_stability at k=24: " + (", ".join(f"{s['mode']}={s['stability']:.3f}" for s in s24)
                                                 if s24 else "n/a (no v2 logs)"))
    # V8
    de = report.task_means(base_records, "baseline:dev_exhaustive", "n/a", "passed")
    L.append(f"V8 dev_exhaustive pass rate: {_mean(de):.3f} over {len(de)} tasks" if de else
             "V8 dev_exhaustive pass rate: n/a (no dev_exhaustive rows)")
    return L


# ------------------------------------------------------------------ output

def _fmt(v):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, bool):
        return int(v)
    return f"{v:.6g}" if isinstance(v, float) else v


def _write(path: Path, cols: list[str], rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--tasks", default="data/v2/tasks.jsonl")
    ap.add_argument("--baselines", default="results/v2/search_baselines.csv")
    ap.add_argument("--out", default="results/v2")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.workers > slack.MAX_WORKERS:
        ap.error(f"at most {slack.MAX_WORKERS} workers (shared machine)")
    from _logs import load_samples

    tasks = {t.task_id: t for t in (TaskSpec.model_validate_json(ln)
                                    for ln in Path(a.tasks).read_text().splitlines() if ln.strip())}
    records = []
    for d in a.logs:
        records += load_samples(d)
    records = [r for r in records if r["task_id"] in tasks]
    with open(a.baselines, newline="") as f:
        brows = [r for r in csv.DictReader(f) if r["task_id"] in tasks]
    base = baseline_records(brows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = report.summarize(records, base)
    _write(out / "summary.csv", report.SUMMARY_COLUMNS, rows)
    diffs = report.paired_diffs(records + base, h5=report.DEFAULT_H5)
    _write(out / "paired_diffs.csv", report.DIFF_COLUMNS, diffs)
    _write(out / "baselines.csv", ["baseline", "n_tasks", "mean_score", "ci_lo", "ci_hi"], baseline_summary(brows))
    hr = headroom_rows(records)
    _write(out / "headroom.csv", ["model", "oneshot", "loadtest", "gain", "headroom_gain"], hr)
    stab = stability_rows(records)
    _write(out / "stability.csv", ["mode", "k", "stability"], stab)
    _write(out / "dev_percentile.csv", ["model", "mode", "task_id", "epoch", "passed", "dev_percentile"],
           dev_percentile_rows(records + base, tasks))
    srows = slack.slack_rows(records, tasks, a.workers)
    _write(out / "slack.csv", slack.COLS, srows)

    L = ["# CapacityBench v2 report (verdict lines are named placeholders; wording finalized later)", ""]
    for r in rows:
        L.append(f"{r['model']} / {r['mode']}: n={r['n']} score={_fmt(r['mean_score'])} "
                 f"[{_fmt(r['score_ci_lo'])}, {_fmt(r['score_ci_hi'])}] pass={_fmt(r['pass_rate'])}")
    L += [""] + verdict_lines(records, srows, stab, base)
    (out / "report_output.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CapacityBench analysis: Inspect logs -> flat records -> summary.csv, paired_diffs.csv, figures.

Usage: python analysis/report.py logs/ [--tasks data/tasks.jsonl] [--models models.txt] [--out results/]

Structure:
  * read_logs()        thin adapter: Inspect EvalLog -> list of flat record dicts.
  * statistics         pure functions on records (bootstrap over tasks, summaries, paired diffs).
  * write_outputs()    CSVs and matplotlib figures.

Bootstrap: epochs are averaged within a task first; then tasks are resampled
(2000 resamples, seed 0). Inference unit = task.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

N_BOOT = 2000
SEED = 0
SCORER = "capacity_scorer"
DEFAULT_H5 = ("anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5")
VIOLS = ("p95", "served", "idle")

SUMMARY_COLUMNS = [
    "model", "mode", "n", "pass_rate", "pass_ci_lo", "pass_ci_hi", "mean_score",
    "score_ci_lo", "score_ci_hi", "median_overspend_on_pass", "overclaim_rate",
    "invalid_rate", "viol_p95", "viol_served", "viol_idle",
]
DIFF_COLUMNS = [
    "hypothesis", "mode", "model_a", "model_b", "n_tasks", "diff", "ci_lo", "ci_hi",
    "ci_excludes_0", "p_value", "p_holm",
]


# ---------------------------------------------------------------- log adapter

def _f(x):
    return None if x is None else float(x)


def sample_to_record(model: str, mode: str, sample) -> dict | None:
    """One Inspect EvalSample -> flat record (None if the sample has no capacity_scorer score)."""
    score = (sample.scores or {}).get(SCORER)
    if score is None:
        return None
    meta = dict(score.metadata or {})
    val = score.value if isinstance(score.value, dict) else {}
    viol = meta.get("violations") or {}
    smeta = sample.metadata or {}
    return dict(
        model=model, mode=mode, task_id=str(sample.id), epoch=sample.epoch,
        scenario=smeta.get("scenario"), profile=smeta.get("profile"), tightness=smeta.get("tightness"),
        score=float(meta.get("score", val.get("score", 0.0))),
        passed=bool(meta.get("passed", val.get("passed", False))),
        valid=bool(meta.get("valid", val.get("valid", True))),
        efficiency=float(meta.get("efficiency", val.get("efficiency", 0.0)) or 0.0),
        mean_cost_usd=_f(meta.get("mean_cost_usd")),
        oracle_cost_usd=_f(meta.get("oracle_cost_usd")),
        error=meta.get("error"),
        overclaim=meta.get("overclaim"),  # keep None: Inspect turns None into 0 in Score.value
        predicted_pass=meta.get("predicted_pass"),
        **{f"viol_{k}": int(viol.get(k, 0) or 0) for k in VIOLS},
    )


def read_logs(log_dir, skipped: dict | None = None) -> list[dict]:
    """Flat records from all capacitybench logs. If `skipped` is given, it is filled with
    (model, mode) -> number of samples with no capacity_scorer score (errored/unscored)."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    infos = list_eval_logs(str(log_dir), formats=["eval", "json"])
    logs = [read_eval_log(i) for i in infos]
    logs = [lg for lg in logs if lg.eval.task == "capacitybench" and lg.samples]
    logs.sort(key=lambda lg: lg.eval.created)  # later logs overwrite earlier ones (reruns)
    out: dict[tuple, dict] = {}
    bad: dict[tuple, set] = {}
    for lg in logs:
        mode = str((lg.eval.task_args or {}).get("mode", "unknown"))
        for s in lg.samples:
            r = sample_to_record(lg.eval.model, mode, s)
            if r is not None:
                out[(r["model"], r["mode"], r["task_id"], r["epoch"])] = r
                bad.get((r["model"], r["mode"]), set()).discard((str(s.id), s.epoch))
            else:
                bad.setdefault((lg.eval.model, mode), set()).add((str(s.id), s.epoch))
    # a sample unscored in an earlier log but scored in a rerun is not missing
    if skipped is not None:
        for k, v in bad.items():
            v = {(t, e) for (t, e) in v if (k[0], k[1], t, e) not in out}
            if v:
                skipped[k] = len(v)
    return list(out.values())


def coverage_warnings(records, skipped=None, expected_tasks=None) -> list[str]:
    """Warn when a (model, mode) has fewer records than tasks x epochs, or had unscored samples."""
    skipped = skipped or {}
    llm = [r for r in records if not r["model"].startswith("baseline:")]
    tasks = set(expected_tasks or ()) | {r["task_id"] for r in llm}
    epochs = max([r["epoch"] for r in llm] or [1])
    msgs = []
    for model, mode in sorted({(r["model"], r["mode"]) for r in llm} | set(skipped)):
        have = sum(1 for r in llm if r["model"] == model and r["mode"] == mode)
        want = len(tasks) * epochs
        if have < want or skipped.get((model, mode)):
            msgs.append(f"WARNING: {model} / {mode}: {have} scored records, expected {want} "
                        f"({len(tasks)} tasks x {epochs} epochs); {skipped.get((model, mode), 0)} "
                        f"unscored/errored samples dropped. Its n and means are over fewer tasks.")
    return msgs


def invalid_causes(records) -> list[dict]:
    """Invalid answers (valid == False) counted by grader error text, per (model, mode)."""
    acc: dict[tuple, int] = {}
    for r in records:
        if not r["valid"]:
            cause = str(r.get("error") or "unknown")[:120]
            acc[(r["model"], r["mode"], cause)] = acc.get((r["model"], r["mode"], cause), 0) + 1
    return [dict(model=m, mode=d, cause=c, count=n) for (m, d, c), n in sorted(acc.items())]


# ---------------------------------------------------------------- statistics

def bootstrap_means(values, n_boot=N_BOOT, seed=SEED) -> np.ndarray:
    """Means of n_boot resamples (with replacement) of the per-task values."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    return values[idx].mean(axis=1)


def bootstrap_ci(values, n_boot=N_BOOT, seed=SEED):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (np.nan,) * 3
    b = bootstrap_means(values, n_boot, seed)
    return float(values.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def task_means(records, model, mode, field) -> dict:
    """task_id -> mean of `field` over that task's epochs (None values skipped)."""
    acc: dict[str, list] = {}
    for r in records:
        if r["model"] == model and r["mode"] == mode and r.get(field) is not None:
            acc.setdefault(r["task_id"], []).append(float(r[field]))
    return {t: float(np.mean(v)) for t, v in sorted(acc.items())}


def holm(pvals) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def overspend(r) -> float | None:
    """mean_cost / oracle_cost - 1; falls back to 1/efficiency - 1."""
    c, o = r.get("mean_cost_usd"), r.get("oracle_cost_usd")
    if c is not None and o:
        return c / o - 1
    e = r.get("efficiency")
    return 1 / e - 1 if e else None


def overclaim_rate(recs) -> float:
    xs = [bool(r["overclaim"]) for r in recs if r.get("overclaim") is not None]
    return float(np.mean(xs)) if xs else float("nan")


def _med(xs):
    return float(np.median(xs)) if xs else float("nan")


def summarize(records, baselines) -> list[dict]:
    allr = list(records) + list(baselines)
    keys = sorted({(r["model"], r["mode"]) for r in allr}, key=lambda k: (k[0].startswith("baseline:"), k))
    rows = []
    for model, mode in keys:
        recs = [r for r in allr if r["model"] == model and r["mode"] == mode]
        sc = list(task_means(allr, model, mode, "score").values())
        pa = list(task_means([dict(r, p=float(r["passed"])) for r in recs], model, mode, "p").values())
        pm, plo, phi = bootstrap_ci(pa)
        sm, slo, shi = bootstrap_ci(sc)
        ovs = [o for r in recs if r["passed"] and (o := overspend(r)) is not None]
        row = dict(
            model=model, mode=mode, n=len(sc), pass_rate=pm, pass_ci_lo=plo, pass_ci_hi=phi,
            mean_score=sm, score_ci_lo=slo, score_ci_hi=shi,
            median_overspend_on_pass=_med(ovs), overclaim_rate=overclaim_rate(recs),
            invalid_rate=float(np.mean([not r["valid"] for r in recs])),
        )
        # viol_*: share of valid answers with >= 1 held-out trace violating that target
        valid = [r for r in recs if r["valid"]]
        for k in VIOLS:
            row[f"viol_{k}"] = float(np.mean([r.get(f"viol_{k}", 0) > 0 for r in valid])) if valid else float("nan")
        rows.append({c: row[c] for c in SUMMARY_COLUMNS})
    return rows


def baseline_records(tasks) -> list[dict]:
    """TaskSpec dicts (data/tasks.jsonl lines) -> records with model='baseline:<name>', mode='n/a'."""
    out = []
    for t in tasks:
        for name, b in (t.get("baselines") or {}).items():
            score = b.get("score", b.get("mean_score"))
            if score is None:
                continue
            out.append(dict(
                model=f"baseline:{name}", mode="n/a", task_id=str(t["task_id"]), epoch=1,
                scenario=t.get("scenario"), profile=t.get("profile"), tightness=None,
                score=float(score), passed=bool(b.get("passed", float(score) > 0)),
                valid=bool(b.get("valid", True)), efficiency=float(b.get("efficiency", 0.0) or 0.0),
                mean_cost_usd=_f(b.get("mean_cost_usd")), oracle_cost_usd=None,
                error=None, overclaim=None, predicted_pass=None,
                **{f"viol_{k}": int((b.get("violations") or {}).get(k, 0) or 0) for k in VIOLS},
            ))
    return out


def _paired(a: dict, b: dict):
    shared = sorted(set(a) & set(b))
    d = np.array([a[t] - b[t] for t in shared])
    if len(d) == 0:
        return None
    boots = bootstrap_means(d)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    p = max(p, 1 / (N_BOOT + 1))
    return len(d), float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float(min(p, 1.0))


def _match(models, name):
    if name in models:
        return name
    c = [m for m in models if m.endswith("/" + name.split("/")[-1])]
    return c[0] if len(c) == 1 else None


def paired_diffs(records, h5=DEFAULT_H5) -> list[dict]:
    """H5 pair (CI), all other model pairs (Holm), H3 (loadtest - oneshot per model), H6."""
    rows = []

    def add(hyp, mode, ma, mb, res):
        if res is None:
            return None
        n, d, lo, hi, p = res
        row = dict(hypothesis=hyp, mode=mode, model_a=ma, model_b=mb, n_tasks=n, diff=d, ci_lo=lo,
                   ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0), p_value=p, p_holm="")
        rows.append(row)
        return row

    llm = [r for r in records if not r["model"].startswith("baseline:")]
    models = sorted({r["model"] for r in llm})
    modes = sorted({r["mode"] for r in llm})
    ma, mb = _match(models, h5[0]), _match(models, h5[1])
    for mode in modes:
        tm = {m: task_means(llm, m, mode, "score") for m in models}
        if ma and mb:
            if add("H5", mode, ma, mb, _paired(tm[ma], tm[mb])) is None:
                print(f"WARNING: H5 pair {h5} has no shared tasks in mode {mode}; H5 not reported.",
                      file=sys.stderr)
        else:
            print(f"WARNING: H5 SKIPPED in mode {mode}: pair {h5} not both present in the logs "
                  f"(found models: {models}). Check for failed runs or fix the '# H5:' line.",
                  file=sys.stderr)
        others = []
        for i, x in enumerate(models):
            for y in models[i + 1:]:
                if {x, y} == {ma, mb}:
                    continue
                r = add("pairs", mode, x, y, _paired(tm[x], tm[y]))
                if r:
                    others.append(r)
        for r, adj in zip(others, holm([r["p_value"] for r in others])):
            r["p_holm"] = adj
    if "oneshot" in modes and "loadtest" in modes:  # H3
        for m in models:
            add("H3", "loadtest-oneshot", m, m,
                _paired(task_means(llm, m, "loadtest", "score"), task_means(llm, m, "oneshot", "score")))
    h = task_means(records, "baseline:heuristic", "n/a", "score")  # H6
    if h and "oneshot" in modes:
        best = max(models, key=lambda m: np.mean(list(task_means(llm, m, "oneshot", "score").values()) or [-1]))
        add("H6", "oneshot", best, "baseline:heuristic", _paired(task_means(llm, best, "oneshot", "score"), h))
    return rows


def hypothesis_rows(records) -> list[dict]:
    """Descriptive numbers for H1, H2, H4 (printed; thresholds from thesis A7)."""
    llm = [r for r in records if not r["model"].startswith("baseline:")]
    out = []
    eff = [r["efficiency"] for r in llm if r["passed"]]
    out.append(("H1 median efficiency among passing (< 0.7 predicted)", _med(eff)))
    for s in sorted({r["scenario"] for r in llm if r["scenario"]}):
        rs = [r for r in llm if r["scenario"] == s]
        out.append((f"H2 pass rate, scenario {s} (burst lowest predicted)", float(np.mean([r["passed"] for r in rs]))))
    pp = [r for r in llm if r.get("predicted_pass")]
    out.append(("H4 share failing among predicted_pass (>= 0.2 predicted)",
                float(np.mean([not r["passed"] for r in pp])) if pp else float("nan")))
    return out


# ---------------------------------------------------------------- models.txt

def read_h5_pair(path) -> tuple[str, str]:
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            m = re.match(r"\s*#\s*H5:\s*(\S+)\s+(?:vs\.?|,)\s+(\S+)", line)
            if m:
                return m.group(1), m.group(2)
    return DEFAULT_H5


# ---------------------------------------------------------------- output

def _write_csv(path, cols, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# Okabe-Ito (colour-blind safe); one hue per mode, grey for baselines.
C_MODE = {"oneshot": "#0072B2", "loadtest": "#E69F00", "n/a": "#7f7f7f"}


def _short(m):
    return m.split("/", 1)[-1]


def fig_score_by_model(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(r["model"] for r in rows if not r["model"].startswith("baseline:")))
    modes = [m for m in ("oneshot", "loadtest") if any(r["mode"] == m for r in rows)]
    base = [r for r in rows if r["model"].startswith("baseline:")]
    labels = [_short(m) for m in models] + [r["model"] for r in base]
    x = np.arange(len(labels))
    w = 0.8 / max(len(modes), 1)
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(labels)), 4.5))
    for j, mode in enumerate(modes):
        xs, ys, lo, hi = [], [], [], []
        for i, m in enumerate(models):
            r = next((r for r in rows if r["model"] == m and r["mode"] == mode), None)
            if r:
                xs.append(i + (j - (len(modes) - 1) / 2) * w)
                ys.append(r["mean_score"])
                lo.append(r["mean_score"] - r["score_ci_lo"])
                hi.append(r["score_ci_hi"] - r["mean_score"])
        ax.bar(xs, ys, w * 0.92, yerr=np.clip([lo, hi], 0, None), capsize=3, color=C_MODE[mode], label=mode,
               error_kw=dict(lw=1, ecolor="#333333"))
    for k, r in enumerate(base):
        ax.bar(len(models) + k, r["mean_score"], 0.5, yerr=[[max(0.0, r["mean_score"] - r["score_ci_lo"])],
               [max(0.0, r["score_ci_hi"] - r["mean_score"])]], capsize=3, color=C_MODE["n/a"], label="baseline" if k == 0 else None,
               error_kw=dict(lw=1, ecolor="#333333"))
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("mean score (95% bootstrap CI over tasks)")
    ax.set_xlabel("model")
    ax.set_ylim(0, 1.05)
    ax.set_title("CapacityBench score by model")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_score_by_scenario(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    llm = [r for r in records if not r["model"].startswith("baseline:")]
    scen = sorted({r["scenario"] for r in llm if r["scenario"]})
    models = sorted({r["model"] for r in llm})
    modes = [m for m in ("oneshot", "loadtest") if any(r["mode"] == m for r in llm)]
    fig, axes = plt.subplots(1, len(modes), figsize=(5.5 * len(modes), 4.5), sharey=True, squeeze=False)
    cmap = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#000000"]
    w = 0.8 / max(len(models), 1)
    for ax, mode in zip(axes[0], modes):
        for j, m in enumerate(models):
            ys, lo, hi, xs = [], [], [], []
            for i, s in enumerate(scen):
                sub = [r for r in llm if r["scenario"] == s]
                v = list(task_means(sub, m, mode, "score").values())
                if v:
                    mean, l, h = bootstrap_ci(v)
                    xs.append(i + (j - (len(models) - 1) / 2) * w)
                    ys.append(mean); lo.append(mean - l); hi.append(h - mean)
            ax.bar(xs, ys, w * 0.92, yerr=np.clip([lo, hi], 0, None), capsize=2, color=cmap[j % len(cmap)],
                   label=_short(m), error_kw=dict(lw=1, ecolor="#333333"))
        ax.set_xticks(range(len(scen)), scen)
        ax.set_xlabel("scenario")
        ax.set_title(mode)
        ax.set_ylim(0, 1.05)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("mean score (95% bootstrap CI over tasks)")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(records, baselines, out_dir, h5=DEFAULT_H5):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = summarize(records, baselines)
    _write_csv(out / "summary.csv", SUMMARY_COLUMNS, rows)
    diffs = paired_diffs(list(records) + list(baselines), h5=h5)
    _write_csv(out / "paired_diffs.csv", DIFF_COLUMNS, diffs)
    _write_csv(out / "invalid_causes.csv", ["model", "mode", "cause", "count"], invalid_causes(records))
    fig_score_by_model(rows, out / "fig_score_by_model.png")
    fig_score_by_scenario(records, out / "fig_score_by_scenario.png")
    return rows, diffs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("--tasks", default="data/tasks.jsonl")
    ap.add_argument("--models", default="models.txt")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    skipped: dict = {}
    records = read_logs(a.log_dir, skipped)
    if not records:
        raise SystemExit(f"no capacitybench samples with a {SCORER} score found in {a.log_dir}")
    tp = Path(a.tasks)
    tasks = [json.loads(l) for l in tp.read_text().splitlines() if l.strip()] if tp.exists() else []
    base = baseline_records(tasks)
    for m in coverage_warnings(records, skipped, [str(t["task_id"]) for t in tasks if not t.get("reserve")]):
        print(m, file=sys.stderr)
    task_ids = {r["task_id"] for r in records}
    base = [b for b in base if b["task_id"] in task_ids]
    rows, diffs = write_outputs(records, base, a.out, h5=read_h5_pair(a.models))
    for r in rows:
        print(f"{r['model']:40s} {r['mode']:9s} n={r['n']:3d} score={r['mean_score']:.3f} "
              f"[{r['score_ci_lo']:.3f},{r['score_ci_hi']:.3f}] pass={r['pass_rate']:.2f}")
    for d in diffs:
        print(f"{d['hypothesis']:5s} {d['mode']:17s} {d['model_a']} - {d['model_b']}: {d['diff']:+.3f} "
              f"[{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}] p={d['p_value']:.3f} holm={d['p_holm']}")
    for name, v in hypothesis_rows(records):
        print(f"{name}: {v:.3f}")


if __name__ == "__main__":
    main()

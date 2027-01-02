"""CapacityBench v2 analysis: slot-clustered inference, headroom gain, ranking, dev-trace position, baseline ladder.

Usage:
  python analysis/v2_report.py LOGS [LOGS ...] --tasks data/v2/tasks.jsonl \
      --baselines results/v2/search_baselines.csv --out results/v2 [--workers N] \
      --slots data/v2/generation_log.jsonl [--sens-pertask results/v2/sensitivity/pertask_shifted.csv] \
      [--variant V] [--allow-v1-logs] [--prices prices.json] [--epochs 3] [--allow-extra-log FILE ...]

Writes summary.csv, paired_diffs.csv, baselines.csv, headroom.csv, stability.csv, ranking.csv, metrics.csv,
tokens.csv, maxt.csv, pairwise_maxt.csv, admission.csv, v1_strata.csv, dev_percentile.csv, slack.csv and report_output.txt (the V1-V8 lines;
the V3-V5 verdicts are computed in code by the registered decision rule, `confirmatory_block`).

Inference unit = slot cluster. Epochs, baseline reps and the replicate tasks of a slot are averaged
(cluster means first) and the interval is a t-interval over the clusters (df = n_clusters - 1). `--slots`
is required. The V2-V5 lines also print the exact slot-cluster sign-flip p; the task-level percentile bootstrap
stays only in the CSV boot_* columns. A task missing from the cluster map is its own cluster; nothing is dropped.
The confirmatory family is V3-V5 (Holm across three); V2 is exploratory (red-team B2) and never enters it. The
V3 comparator is the stronger of template_probe and plan_probe on the full scored set (`v3_comparator`).
Without `--sens-pertask` V2 has no input and is reported n/a; a `--sens-pertask` path that does not exist is an error.

Run forks are closed in code: a second successful log of a (model, mode) is refused by name unless it is named with
`--allow-extra-log`; a (model, mode) enters the analysis only if it covers every task x epoch and loses at most
INFRA_ERROR_CAP of its samples to infrastructure errors (admission.csv); v2 task content must map every task to a
slot cluster, and the full scored set must be 96 tasks in 48 clusters (cells) of 2. V2 with fewer than V2_MIN_CLUSTERS
feasible clusters is reported as "not testable".

Every `capacitybench` log must come from `capacitybench/inspect_task_v2.py` with task arg `variant` equal to
`--variant` (default 0) and a task arg `tasks_path` whose file agrees by content with `--tasks`; any other log is refused by
name. `--allow-v1-logs` also accepts v1-harness logs
(`inspect_task.py`, no variant), for a rehearsal on the v1 logs only (never for a v2 result).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from capacitybench import grade as G  # noqa: E402
from capacitybench import shortcut_gate  # noqa: E402
from capacitybench.schema import Config, TaskSpec  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return sys.modules[name]


report = _load("report")
slack = _load("slack")
_logs_mod = _load("_logs")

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
        if k == n:  # the full set is the reference by definition; a permuted float sum could flip a near-tie
            out[k] = 1.0
            continue
        ok = 0
        for _ in range(n_draws):
            idx = rng.choice(n, size=k, replace=False)
            sub = M[:, idx].sum(axis=1)
            ok += all(np.sign(sub[i] - sub[j]) == f for (i, j), f in zip(pairs, full))
        out[k] = ok / n_draws
    return out


def dev_percentile(task: TaskSpec, c: Config) -> tuple[float, float]:
    """(share_lt, share_eq): the shares of the 5 held-out traces whose p95 under `c` is strictly below, and exactly
    equal to, the dev-trace p95 under `c`. Exact ties are common (latencies take discrete table values), so both
    are reported and the mid-rank is share_lt + share_eq / 2 (red-team D1)."""
    dev = G.evaluate(task, c, [task.dev_seed], fail_fast=False)[0].p95_ms
    held = [r.p95_ms for r in G.evaluate(task, c, task.heldout_seeds, fail_fast=False)]
    return float(np.mean([h < dev for h in held])), float(np.mean([h == dev for h in held]))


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


def baseline_summary(rows: list[dict], clusters: dict[str, str] | None = None) -> list[dict]:
    """Per baseline: mean score (reps averaged within each task first). ci_lo/ci_hi are the slot-cluster
    t-interval (every task its own cluster if `clusters` is None); the task bootstrap is kept as boot_ci_*."""
    out = []
    for name in sorted({r["baseline"] for r in rows}):
        acc: dict[str, list] = {}
        for r in rows:
            if r["baseline"] == name:
                acc.setdefault(str(r["task_id"]), []).append(float(r["score"]))
        d = {t: float(np.mean(x)) for t, x in sorted(acc.items())}
        _, blo, bhi = report.bootstrap_ci(list(d.values()))
        m, lo, hi, _p, g = _cluster_t(d, clusters or {})
        out.append(dict(baseline=name, n_tasks=len(d), n_clusters=g, mean_score=m, ci_lo=lo, ci_hi=hi,
                        boot_ci_lo=blo, boot_ci_hi=bhi))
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
        shared = sorted(set(o) & set(lt))  # pair over tasks present in both modes (incomplete runs)
        if shared:
            on, ln = _mean({t: o[t] for t in shared}), _mean({t: lt[t] for t in shared})
            rows.append(dict(model=m, oneshot=on, loadtest=ln, gain=ln - on,
                             headroom_gain=headroom_gain(on, ln), n_tasks=len(shared)))
    return rows


def stability_ks(n_cells: int) -> tuple[int, ...]:
    """KS, plus G (the number of non-empty cells; V7 runs at k = G) at the end when it is not already in KS, so
    the draws behind the KS values are unchanged."""
    return KS if n_cells in KS else (*KS, n_cells)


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
        lt, eq = cache[key]
        rows.append(dict(model=r["model"], mode=r["mode"], task_id=r["task_id"], epoch=r["epoch"],
                         passed=bool(r["passed"]), dev_lt=lt, dev_eq=eq, dev_midrank=lt + eq / 2))
    return rows


# ------------------------------------------------------------------ slot-clustered inference
# Cluster means first (every cluster counts once, whatever its size), then a t-interval with
# df = n_clusters - 1. No scipy: the Student-t CDF comes from the regularised incomplete beta.

def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """P(|T_df| >= |t|)."""
    if math.isnan(t) or df <= 0:
        return float("nan")
    return float(_betainc(df / 2.0, 0.5, df / (df + t * t)))


def t_crit(df: float, alpha: float = 0.05) -> float:
    """Two-sided critical value of Student's t: P(|T_df| >= crit) = alpha (bisection)."""
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mde(sigma: float, G: int, m: int, rho: float, alpha: float) -> float:
    """Minimum detectable effect (two-sided level `alpha`, power 0.8) of a paired mean difference over G clusters of
    m tasks: task-level SD `sigma`, intra-cluster correlation `rho`, so design effect 1 + (m - 1) * rho; t with
    df = G - 1 (t_crit(df, 0.4) is the one-sided 0.2 quantile)."""
    return (t_crit(G - 1, alpha) + t_crit(G - 1, 0.4)) * sigma * math.sqrt((1 + (m - 1) * rho) / (m * G))


def cluster_means(vals: dict[str, float], clusters: dict[str, str]) -> dict[str, float]:
    """Per-cluster mean of per-task values. A task absent from `clusters` is its own cluster."""
    acc: dict[str, list] = {}
    for t in sorted(vals):
        acc.setdefault(clusters.get(t, t), []).append(float(vals[t]))
    return {c: float(np.mean(v)) for c, v in sorted(acc.items())}


def _cluster_t(vals: dict[str, float], clusters: dict[str, str], alpha: float = 0.05):
    """(mean, lo, hi, p_two_sided, n_clusters) from a t-interval over cluster means."""
    cm = np.array(list(cluster_means(vals, clusters).values()), float)
    g = len(cm)
    if g == 0:
        return (float("nan"),) * 4 + (0,)
    m = float(cm.mean())
    if g < 2:
        return m, float("nan"), float("nan"), float("nan"), g
    se = float(cm.std(ddof=1)) / math.sqrt(g)
    crit = t_crit(g - 1, alpha)
    p = (1.0 if m == 0 else 0.0) if se == 0 else t_two_sided_p(m / se, g - 1)
    return m, m - crit * se, m + crit * se, p, g


def cluster_t_ci(diffs_by_task: dict[str, float], clusters: dict[str, str], alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, lo, hi): cluster means first, t-interval with df = n_clusters - 1."""
    m, lo, hi, _p, _g = _cluster_t(diffs_by_task, clusters, alpha)
    return m, lo, hi


SIGN_FLIP_EXACT_MAX = 48  # exact enumeration (meet in the middle, 2 x 2**24 sums: ~1 GB; seconds per call unloaded, slower under load) up to this many clusters
SIGN_FLIP_MC_REPS = 200_000  # seeded Monte Carlo beyond it (never reached by the registered 48-cluster design)


def _half_sums(x: np.ndarray) -> np.ndarray:
    """All 2**len(x) signed sums of x (each element +x or -x)."""
    s = np.zeros(1)
    for v in x:
        s = np.concatenate([s + v, s - v])
    return s


def sign_flip_p(diffs_by_task: dict[str, float], clusters: dict[str, str], side: str = "two-sided",
                seed: int = report.SEED) -> float:
    """Randomisation test of H0: the paired cluster-mean differences are symmetric about 0. Every cluster's sign
    is flipped independently; p = share of the 2**G sign vectors whose sum is at least as extreme as the observed
    one (side "greater": sum >= observed; "two-sided": |sum| >= |observed|). Exact for G <= SIGN_FLIP_EXACT_MAX,
    so no seed enters; seeded Monte Carlo (with the observed vector counted) beyond it."""
    cm = np.array(list(cluster_means(diffs_by_task, clusters).values()), float)
    g = len(cm)
    if g == 0:
        return float("nan")
    obs = float(cm.sum())
    eps = 1e-12 * max(1.0, float(np.abs(cm).sum()))
    if side == "two-sided" and abs(obs) <= eps:
        return 1.0
    if g > SIGN_FLIP_EXACT_MAX:
        rng = np.random.default_rng(seed)
        sums = (rng.choice((-1.0, 1.0), size=(SIGN_FLIP_MC_REPS, g)) * cm).sum(axis=1)
        hit = (sums >= obs - eps) if side == "greater" else (np.abs(sums) >= abs(obs) - eps)
        return float((1 + hit.sum()) / (1 + SIGN_FLIP_MC_REPS))
    h = g // 2
    a, b = _half_sums(cm[:h]), np.sort(_half_sums(cm[h:]))

    def at_least(thr: float) -> int:  # number of (sa, sb) with sa + sb >= thr
        return int((len(b) - np.searchsorted(b, thr - a - eps, side="left")).sum())

    if side == "greater":
        n = at_least(obs)
    else:
        n = at_least(abs(obs)) + int(np.searchsorted(b, -abs(obs) - a + eps, side="right").sum())
    return n / 2.0 ** g


def at_bound(vals: dict[str, float], clusters: dict[str, str]) -> bool:
    """Floor/ceiling rule: at least half of the arm's cluster means are exactly 0 or exactly 1."""
    cm = list(cluster_means(vals, clusters).values())
    return bool(cm) and 2 * sum(v in (0.0, 1.0) for v in cm) >= len(cm)


def paired_diff_dict(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """a - b over the tasks both have (incomplete runs are paired, never zero-filled)."""
    return {t: a[t] - b[t] for t in sorted(set(a) & set(b))}


def tost(diffs_by_task: dict[str, float], clusters: dict[str, str], margin: float = 0.10) -> tuple[float, bool]:
    """Two one-sided t tests (cluster means) of H0: |mean| >= margin. Returns (p = max of the two
    one-sided p-values, rejected at 0.05). Equivalent to the 90% t-interval lying inside +-margin."""
    cm = np.array(list(cluster_means(diffs_by_task, clusters).values()), float)
    g = len(cm)
    if g < 2:
        return float("nan"), False
    m = float(cm.mean())
    se = float(cm.std(ddof=1)) / math.sqrt(g)
    if se == 0:
        inside = abs(m) < margin
        return (0.0 if inside else 1.0), inside
    df = g - 1
    p_lo = t_two_sided_p((m + margin) / se, df) / 2 if m + margin > 0 else 1 - t_two_sided_p((m + margin) / se, df) / 2
    p_hi = t_two_sided_p((margin - m) / se, df) / 2 if margin - m > 0 else 1 - t_two_sided_p((margin - m) / se, df) / 2
    p = float(max(p_lo, p_hi))
    return p, bool(p < 0.05)


def interaction_v2(a0: dict, b0: dict, a45: dict, b45: dict, clusters: dict[str, str], alpha: float = 0.05,
                   reps: int = report.N_BOOT) -> dict:
    """V2 interaction: gap(delta 0) - gap(delta 45) with gap = a - b (Opus - Haiku), over the tasks
    that have all four scores (feasible at both deltas). Slot-cluster t-interval; the predicted sign is > 0."""
    shared = sorted(set(a0) & set(b0) & set(a45) & set(b45))
    g0 = {t: a0[t] - b0[t] for t in shared}
    g45 = {t: a45[t] - b45[t] for t in shared}
    d = {t: g0[t] - g45[t] for t in shared}
    m, lo, hi, p, g = _cluster_t(d, clusters, alpha)
    p1 = float("nan") if math.isnan(p) else (p / 2 if m > 0 else 1 - p / 2)
    tp, tr = tost(g45, clusters) if shared else (float("nan"), False)
    sf1 = sign_flip_p(d, clusters, "greater") if shared else float("nan")
    bound = any(at_bound({t: arm[t] for t in shared}, clusters) for arm in (a0, b0, a45, b45)) if shared else False
    return dict(n_tasks=len(shared), n_clusters=g, gap0=_mean(g0), gap45=_mean(g45), diff=m, ci_lo=lo, ci_hi=hi,
                p_two_sided=p, p_one_sided=p1, tost_p=tp, tost_equivalent=tr, sign_flip_p_one_sided=sf1,
                at_bound=bound, p_registered=sf1 if bound else p1,
                gap45_ci=cluster_t_ci(g45, clusters, alpha) if shared else (float("nan"),) * 3)


def _cluster_matrix(diffs_by_model: dict[str, dict[str, float]], clusters: dict[str, str]):
    """(models, cluster labels, G x M matrix of cluster means) over clusters every model has."""
    models = sorted(diffs_by_model)
    cms = [cluster_means(diffs_by_model[m], clusters) for m in models]
    labels = sorted(set.intersection(*(set(c) for c in cms))) if cms else []
    return models, labels, np.array([[c[l] for c in cms] for l in labels], float).reshape(len(labels), len(models))


def _studentise(mb: np.ndarray, mean: np.ndarray, sb: np.ndarray, se: np.ndarray) -> np.ndarray:
    """|t*| per replicate (rows) and column. A replicate with zero bootstrap SE is studentised by the full-sample
    SE instead (setting it to 0 would bias the critical value down); a column with zero full-sample SE is
    excluded from the max (returned as 0: its interval is the point, whatever the critical value)."""
    den = np.where(sb > 0, sb, se)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(mb - mean) / den
    return np.where((se > 0) & np.isfinite(t), t, 0.0)


def maxt_intervals(diffs_by_model: dict[str, dict[str, float]], clusters: dict[str, str], alpha: float = 0.05,
                   reps: int = report.N_BOOT, seed: int = report.SEED) -> list[dict]:
    """Simultaneous (max-T) intervals over clusters for several paired differences: bootstrap the clusters
    jointly, studentise each column's mean (`_studentise`), take the (1 - alpha) quantile of max |t*| over the
    columns with nonzero SE as the common critical value."""
    models, labels, C = _cluster_matrix(diffs_by_model, clusters)
    G = len(labels)
    if G < 2 or not models:
        return [dict(model=m, n_clusters=G, diff=float("nan"), ci_lo=float("nan"), ci_hi=float("nan"),
                     crit=float("nan"), single_lo=float("nan"), single_hi=float("nan")) for m in models]
    mean = C.mean(axis=0)
    se = C.std(axis=0, ddof=1) / math.sqrt(G)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(reps, G))
    Cb = C[idx]  # reps x G x M
    tstar = _studentise(Cb.mean(axis=1), mean, Cb.std(axis=1, ddof=1) / math.sqrt(G), se)
    crit = float(np.quantile(tstar.max(axis=1), 1 - alpha)) if (se > 0).any() else float("nan")
    tc = t_crit(G - 1, alpha)
    return [dict(model=m, n_clusters=G, diff=float(mean[j]), ci_lo=float(mean[j] - crit * se[j]),
                 ci_hi=float(mean[j] + crit * se[j]), crit=crit, single_lo=float(mean[j] - tc * se[j]),
                 single_hi=float(mean[j] + tc * se[j])) for j, m in enumerate(models)]


# ------------------------------------------------------------------ ranking

def _score_matrix(task_scores: dict[str, dict[str, float]], clusters: dict[str, str]):
    models = sorted(task_scores)
    tasks = sorted(set.intersection(*(set(task_scores[m]) for m in models))) if models else []
    sub = {m: {t: task_scores[m][t] for t in tasks} for m in models}
    return _cluster_matrix(sub, clusters)


def _ranks(means: np.ndarray) -> np.ndarray:
    """Rank 1 = highest mean; ties share the better rank."""
    return np.array([1 + int((means > x).sum()) for x in means])


def pairwise_maxt(task_scores: dict[str, dict[str, float]], clusters: dict[str, str], alpha: float = 0.05,
                  reps: int = report.N_BOOT, seed: int = report.SEED) -> list[dict]:
    """Simultaneous (max-T) 95% intervals for every pairwise difference model_a - model_b (a < b by name) over
    the tasks every model has, clusters bootstrapped jointly."""
    models = sorted(task_scores)
    tasks = sorted(set.intersection(*(set(task_scores[m]) for m in models))) if models else []
    pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
    diffs = {f"{i:06d}": {t: task_scores[a][t] - task_scores[b][t] for t in tasks} for i, (a, b) in enumerate(pairs)}
    rows = {r["model"]: r for r in maxt_intervals(diffs, clusters, alpha, reps, seed)} if pairs and tasks else {}
    return [dict(model_a=a, model_b=b, n_clusters=rows[k]["n_clusters"], diff=rows[k]["diff"], ci_lo=rows[k]["ci_lo"],
                 ci_hi=rows[k]["ci_hi"], crit=rows[k]["crit"]) for k, (a, b) in zip(sorted(diffs), pairs) if k in rows]


def rank_intervals(task_scores: dict[str, dict[str, float]], clusters: dict[str, str],
                   reps: int = report.N_BOOT, seed: int = report.SEED) -> list[dict]:
    """Per model: point rank and a simultaneous 95% rank set from the pairwise max-T intervals (Mogstad et al.):
    rank_lo = 1 + #models significantly above it, rank_hi = M - #models significantly below it. Joint over all
    models: with probability >= 95% every true rank lies in its set."""
    models, labels, C = _score_matrix(task_scores, clusters)
    G = len(labels)
    if G < 1:
        return []
    above = {m: 0 for m in models}
    below = {m: 0 for m in models}
    for r in pairwise_maxt(task_scores, clusters, reps=reps, seed=seed):
        if r["ci_lo"] > 0:  # a significantly above b
            above[r["model_b"]] += 1
            below[r["model_a"]] += 1
        elif r["ci_hi"] < 0:
            above[r["model_a"]] += 1
            below[r["model_b"]] += 1
    pt = _ranks(C.mean(axis=0))
    M = len(models)
    return [dict(model=m, mean_score=float(C[:, j].mean()), rank=int(pt[j]), rank_lo=1 + above[m],
                 rank_hi=M - below[m], n_clusters=G) for j, m in enumerate(models)]


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    s = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return s / (n * (n - 1) / 2) if n > 1 else float("nan")


def split_half_tau(task_scores: dict[str, dict[str, float]], clusters: dict[str, str], draws: int = 1000,
                   seed: int = report.SEED) -> tuple[float, float, float]:
    """Kendall tau between the model orderings of two random halves of the clusters (floor(G/2) against
    ceil(G/2)): mean and 2.5/97.5."""
    models, labels, C = _score_matrix(task_scores, clusters)
    G = len(labels)
    if len(models) < 2 or G < 2:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    taus = []
    for _ in range(draws):
        perm = rng.permutation(G)
        h = G // 2  # floor(G/2) cells against ceil(G/2) (spec 10: unequal cells; identical for an even G)
        taus.append(kendall_tau(C[perm[:h]].mean(axis=0), C[perm[h:]].mean(axis=0)))
    return float(np.mean(taus)), float(np.percentile(taus, 2.5)), float(np.percentile(taus, 97.5))


# ------------------------------------------------------------------ metrics: pass^3, tiers, validity, tokens

TIERS = (0.6, 0.8, 1.0, 1.5)
HARD = (0.6, 0.8)


def _pass_hat_k(passes: list[bool], k: int = 3) -> float | None:
    """Unbiased pass^k estimator C(c, k) / C(n, k) (tau-bench); equals 'all k epochs pass' at n = k."""
    n, c = len(passes), sum(passes)
    return None if n < k else comb(c, k) / comb(n, k)


def _tier(r: dict) -> float | None:
    return None if r.get("tightness") is None else round(float(r["tightness"]), 2)


def metric_rows(records: list[dict], clusters: dict[str, str], subset: str) -> list[dict]:
    """Per (model, mode): pass^3, score by tightness tier and on the hard split, score conditional on a
    valid answer, valid rate. Value = mean of task values; interval = slot-cluster t over cluster means."""
    llm = [r for r in records if not r["model"].startswith("baseline:")]
    rows = []

    def add(model, mode, metric, vals):
        if not vals:
            return
        m, lo, hi, _p, g = _cluster_t(vals, clusters)
        rows.append(dict(subset=subset, model=model, mode=mode, metric=metric, n_tasks=len(vals), n_clusters=g,
                         value=m, ci_lo=lo, ci_hi=hi))

    for model, mode in sorted({(r["model"], r["mode"]) for r in llm}):
        recs = [r for r in llm if r["model"] == model and r["mode"] == mode]
        by_task: dict[str, list] = {}
        for r in recs:
            by_task.setdefault(r["task_id"], []).append(r)
        add(model, mode, "pass^3", {t: v for t, rs in sorted(by_task.items())
                                    if (v := _pass_hat_k([bool(x["passed"]) for x in sorted(rs, key=lambda x: x["epoch"])])) is not None})
        for tier in TIERS:
            add(model, mode, f"score@tightness={tier:g}", report.task_means([r for r in recs if _tier(r) == tier], model, mode, "score"))
        add(model, mode, "score@hard(0.6+0.8)", report.task_means([r for r in recs if _tier(r) in HARD], model, mode, "score"))
        ok = [r for r in recs if r.get("valid") and not r.get("errored")]
        add(model, mode, "score|valid", report.task_means(ok, model, mode, "score"))
        add(model, mode, "valid_rate", report.task_means([dict(r, v=float(bool(r.get("valid")) and not r.get("errored"))) for r in recs],
                                                         model, mode, "v"))
    return rows


def token_rows(logs, prices: dict | None = None) -> list[dict]:
    """Input/output/reasoning tokens per (model, mode), summed over each sample's `model_usage` in the
    Inspect log (EvalSample.model_usage: model -> ModelUsage). Later logs overwrite earlier ones per
    (model, mode, task, epoch). Dollars only if `prices` = {model: {input_per_mtok, output_per_mtok}}
    is given (optional cache_read_per_mtok / cache_write_per_mtok, default the input price); Inspect's
    input_tokens excludes cache reads/writes, which are reported in their own columns, and output_tokens
    already includes reasoning tokens, so reasoning is not priced twice."""
    acc: dict[tuple, dict] = {}
    for lg in sorted(logs, key=lambda lg: lg.eval.created):
        mode = str((lg.eval.task_args or {}).get("mode", "unknown"))
        for s in lg.samples or []:
            u = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}
            for mu in (getattr(s, "model_usage", None) or {}).values():
                u["input"] += int(getattr(mu, "input_tokens", 0) or 0)
                u["output"] += int(getattr(mu, "output_tokens", 0) or 0)
                u["reasoning"] += int(getattr(mu, "reasoning_tokens", 0) or 0)
                u["cache_read"] += int(getattr(mu, "input_tokens_cache_read", 0) or 0)
                u["cache_write"] += int(getattr(mu, "input_tokens_cache_write", 0) or 0)
            acc[(lg.eval.model, mode, str(s.id), s.epoch)] = u
    rows = []
    for model, mode in sorted({(k[0], k[1]) for k in acc}):
        us = [u for k, u in acc.items() if k[0] == model and k[1] == mode]
        tot = {k: sum(u[k] for u in us) for k in ("input", "output", "reasoning", "cache_read", "cache_write")}
        pr = (prices or {}).get(model)
        cost = None
        if pr:
            pin = float(pr["input_per_mtok"])
            cost = (tot["input"] * pin + tot["output"] * float(pr["output_per_mtok"])
                    + tot["cache_read"] * float(pr.get("cache_read_per_mtok", pin))
                    + tot["cache_write"] * float(pr.get("cache_write_per_mtok", pin))) / 1e6
        rows.append(dict(model=model, mode=mode, n_samples=len(us), input_tokens=tot["input"],
                         output_tokens=tot["output"], reasoning_tokens=tot["reasoning"],
                         cache_read_tokens=tot["cache_read"], cache_write_tokens=tot["cache_write"],
                         mean_input_per_sample=tot["input"] / len(us), mean_output_per_sample=tot["output"] / len(us),
                         cost_usd=cost))
    return rows


def load_token_rows(log_dirs, prices: dict | None = None) -> list[dict]:
    """Read complete Inspect logs (as analysis/_logs.load_samples does) and return token_rows."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    logs = []
    for d in log_dirs:
        for info in list_eval_logs(str(d), formats=["eval", "json"]):
            lg = read_eval_log(info)
            if lg.eval.task == "capacitybench" and lg.status == "success" and lg.samples:
                logs.append(lg)
    return token_rows(logs, prices)


# ------------------------------------------------------------------ baselines by delta

def filter_baseline_delta(rows: list[dict], delta_star: float) -> list[dict]:
    """Keep each baseline's rows at its own delta: plan_probe at `delta_star`, every other baseline at 0.
    A CSV without a `delta` column is all delta 0 (and then plan_probe is kept whatever delta_star is)."""
    out = []
    for r in rows:
        if r.get("delta") in (None, ""):
            out.append(r)
            continue
        want = delta_star if r["baseline"] == "plan_probe" else 0.0
        if abs(float(r["delta"]) - want) < 1e-9:
            out.append(r)
    return out


# ------------------------------------------------------------------ V1: slack vs efficiency

MIN_STRATUM = 20  # minimum answers-with-slack for a (model, mode) stratum to enter the V1 mean


def _bin(eff: float) -> str:
    return "=1" if eff >= 1 - 1e-9 else ("[0.8,1)" if eff >= 0.8 else "<0.8")


def v1_stats(slack_rows: list[dict], clusters: dict[str, str], reps: int = report.N_BOOT, seed: int = report.SEED) -> dict:
    """V1 (exploratory). Per (model, mode) Spearman(efficiency, slack_ms) over answers with a slack value,
    their mean over a FIXED set of strata (>= MIN_STRATUM answers, defined rho), and a slot-cluster bootstrap
    CI for that mean (resample clusters, each carries all its answers; replicates in which any fixed stratum
    is undefined are skipped and counted in `skipped`). Also the pooled Spearman (secondary) and P(slack_ms > 0) by efficiency bin."""
    rs = [r for r in slack_rows if r.get("slack_ms") is not None and r.get("efficiency") is not None]
    out = dict(n=len(rs), strata=[], mean_rho=float("nan"), ci=(float("nan"),) * 2, pooled=float("nan"), bins=[])
    if not rs:
        return out
    cl = np.array([clusters.get(r["task_id"], r["task_id"]) for r in rs])
    labels = sorted(set(cl))
    pos = {l: i for i, l in enumerate(labels)}
    ci = np.array([pos[c] for c in cl])
    eff = np.array([r["efficiency"] for r in rs], float)
    sl = np.array([r["slack_ms"] for r in rs], float)
    key = np.array([f"{r['model']}|{r['mode']}" for r in rs])
    strata = sorted(set(key))
    rows_of = {k: np.flatnonzero(key == k) for k in strata}

    def rhos_of(sel_counts=None):
        res = {}
        for k in strata:
            idx = rows_of[k]
            if sel_counts is not None:  # bootstrap: replicate rows by their cluster's draw count
                idx = np.repeat(idx, sel_counts[ci[idx]])
            res[k] = report.spearman(eff[idx], sl[idx])
        return res

    point = rhos_of()
    # fixed stratum set: strata with >= MIN_STRATUM answers and a defined point-estimate rho
    small = [k for k in strata if len(rows_of[k]) < MIN_STRATUM]
    fixed = [k for k in strata if k not in small and not math.isnan(point[k])]
    out["strata"] = [dict(stratum=k, n=len(rows_of[k]), rho=point[k], used=k in fixed) for k in strata]
    out["excluded_small"] = small
    out["fixed_strata"] = fixed
    out["pooled"] = report.spearman(eff, sl)
    out["skipped"] = 0
    out["reps"] = reps
    if fixed:
        out["mean_rho"] = float(np.mean([point[k] for k in fixed]))
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(reps):
            counts = np.bincount(rng.integers(0, len(labels), size=len(labels)), minlength=len(labels))
            rb = rhos_of(counts)
            if any(math.isnan(rb[k]) for k in fixed):  # undefined stratum: skip, never average over fewer
                out["skipped"] += 1
                continue
            boots.append(float(np.mean([rb[k] for k in fixed])))
        if boots:
            out["ci"] = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    for name in ("=1", "[0.8,1)", "<0.8"):
        sel = np.array([_bin(e) == name for e in eff])
        out["bins"].append(dict(bin=name, n=int(sel.sum()), p_slack_positive=float((sl[sel] > 0).mean()) if sel.any() else float("nan")))
    return out


# ------------------------------------------------------------------ verdict lines (registered decision rule)

def _fmt3(x) -> str:
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.3f}"


def _paired_line(label, a: dict, b: dict, clusters: dict[str, str], reps: int = report.N_BOOT):
    """(report line, estimate, registered two-sided p). The corroborating test is the exact cluster sign-flip;
    under the floor/ceiling rule (either arm `at_bound` on the shared tasks) it is also the registered p."""
    d = paired_diff_dict(a, b)
    if not d:
        return f"{label}: n/a (no shared tasks)", float("nan"), float("nan")
    m, lo, hi, p, g = _cluster_t(d, clusters)
    sf = sign_flip_p(d, clusters)
    bound = at_bound({t: a[t] for t in d}, clusters) or at_bound({t: b[t] for t in d}, clusters)
    reg = sf if bound else p
    which = "exact sign-flip (floor/ceiling rule)" if bound else "t"
    return (f"{label}: diff={m:+.3f} slot-cluster t CI [{_fmt3(lo)}, {_fmt3(hi)}] t p={p:.3f} (two-sided) "
            f"n_tasks={len(d)} n_clusters={g}; exact slot-cluster sign-flip p={sf:.4f}; registered p: {which}"), m, reg


V2_MIN_CLUSTERS = 7  # fewer feasible clusters at +45 ms: V2 (exploratory) is reported as not testable
# V3-V5, all predicted > 0. V2 left the family (red-team B2: its interaction is positive by construction for any
# pair where A is more efficient than B) and is reported as exploratory.
CONFIRMATORY = (("V3", "two-sided"), ("V4", "two-sided"), ("V5", "two-sided"))
V3_ARMS = ("template_probe", "plan_probe")  # the V3 comparator is the stronger of these (v3_comparator)


def confirmatory_block(entries: dict, alpha: float = 0.05) -> list[str]:
    """Holm across V3-V5 as pre-registered. `entries` maps V3..V5 to (estimate, raw p) or None (missing input);
    any other key is ignored. Confirmed: Holm-adjusted p < alpha and estimate > 0; significant against prediction:
    adjusted p < alpha and estimate < 0; otherwise not confirmed. Holm is never run over fewer than three: an
    incomplete family gets a warning and no adjusted p or verdict."""
    ok, complete, adj = _holm_family(entries, CONFIRMATORY)
    verdicts = confirmatory_verdicts(entries, alpha)
    L = ["Confirmatory family (Holm across V3-V5; predicted sign > 0 for all three):"]
    if not complete:
        L.append("WARNING: family incomplete (missing input: " + ", ".join(h for h, _ in CONFIRMATORY if h not in ok)
                 + "); Holm not computed and no verdicts issued.")
    for h, side in CONFIRMATORY:
        if h not in ok:
            L.append(f"  {h}: missing input")
            continue
        est, p = ok[h]
        if not complete:
            L.append(f"  {h}: estimate={est:+.3f} raw p={p:.4f} ({side}) Holm p=n/a verdict=not evaluated (family incomplete)")
            continue
        L.append(f"  {h}: estimate={est:+.3f} raw p={p:.4f} ({side}) Holm p={adj[h]:.4f} predicted > 0 "
                 f"verdict={verdicts[h]}")
    return L


def confirmatory_verdicts(entries: dict, alpha: float = 0.05) -> dict[str, str]:
    """`confirmatory_block`'s verdict per V3-V5: "missing input", "not evaluated (family incomplete)", "confirmed",
    "significant against prediction" or "not confirmed"."""
    ok, complete, adj = _holm_family(entries, CONFIRMATORY)
    out = {}
    for h, _side in CONFIRMATORY:
        if h not in ok:
            out[h] = "missing input"
        elif not complete:
            out[h] = "not evaluated (family incomplete)"
        else:
            est, a = ok[h][0], adj[h]
            out[h] = ("confirmed" if a < alpha and est > 0 else
                      "significant against prediction" if a < alpha and est < 0 else "not confirmed")
    return out


def _v3_means(base_records: list[dict]) -> tuple[float, float, int]:
    """(template_probe mean, plan_probe mean, n shared tasks): cluster-free means of task means over the tasks
    both arms have (nan if none)."""
    tp, pp = (report.task_means(base_records, f"baseline:{a}", "n/a", "score") for a in V3_ARMS)
    shared = sorted(set(tp) & set(pp))
    return _mean({t: tp[t] for t in shared}), _mean({t: pp[t] for t in shared}), len(shared)


def v3_comparator(base_records: list[dict]) -> str:
    """The registered V3 comparator (prereg R4): "template_probe" if its mean of task means, over the tasks both arms
    have, is strictly greater than plan_probe's; otherwise (ties, or either arm missing) "plan_probe". Run it on
    baseline records already filtered by `filter_baseline_delta`; no model result enters it."""
    tp, pp, _n = _v3_means(base_records)
    return "template_probe" if tp > pp else "plan_probe"


def v6_line(hr: list[dict]) -> str:
    """V6 (descriptive): Spearman over the models whose headroom gain is defined. A model at oneshot = 1 has an
    undefined gain; it is dropped and named, never ranked (red-team D4). The raw gain stays in headroom.csv."""
    ok = [h for h in hr if not math.isnan(h["headroom_gain"])]
    dropped = "excluded (undefined headroom gain): " + (", ".join(h["model"] for h in hr if h not in ok) or "none")
    if len(ok) < 3:
        return (f"V6 Spearman(oneshot score, headroom gain) across models: n/a ({len(ok)} models with a defined "
                f"headroom gain; need 3); {dropped}")
    rho = report.spearman([h["oneshot"] for h in ok], [h["headroom_gain"] for h in ok])
    return f"V6 Spearman(oneshot score, headroom gain) across models: rho={rho:+.3f} n_models={len(ok)}; {dropped}"


# ------------------------------------------------------------------ N1-N2 normalised score, W1-W2 net wins, F1-F5 family
# docs/v2/preregistration.md, Amendment C (reports: "CapacityBench normalised scoring design"). Every no-LLM reference
# is deterministic per task (a seeded member uses the mean over its registered reps), so s_R,i is a constant.

TIE = 1e-9  # W1: |s - s_R| <= TIE is a tie
G_UNSTABLE = 0.10  # N1: 1 - mean(s_R) below this flags "unstable denominator"
W_MIN_CELLS = 7  # W2: fewer cells with a non-zero sum enter Holm with p = 1 (2**(1-k) > 0.025 for k < 7)
FAMILY2 = (("W3", "two-sided"), ("W4", "two-sided"))
GATE_LIMIT = shortcut_gate.GATE_LIMIT  # F2: Gamma <= 0.60 (shared with set_diagnostics)
GATE_REPS, GATE_SEED = 2000, 0  # F3: cell bootstrap of Gamma
SHORTCUT_FAMILY = shortcut_gate.SHORTCUT_FAMILY  # F1, defined once in capacitybench/shortcut_gate.py
# Outside S and outside the gate, but reported (F1): (member name, baselines-CSV name, role).
_SEARCH = "comparator ladder (8-probe search)"
OUTSIDE_GATE = (
    ("plan_probe", "plan_probe", "comparator ladder"), ("queueing_v2", "queueing_v2", "comparator ladder"),
    ("queueing", "queueing", "comparator ladder"), ("random_search", "random", _SEARCH), ("local", "local", _SEARCH),
    ("tpe", "tpe", _SEARCH), ("tpe_warm", "tpe_warm", _SEARCH), ("local_rs", "local_rs", _SEARCH),
    ("gpbo", "gpbo", _SEARCH), ("dev_exhaustive", "dev_exhaustive", "reference only (dev-trace search reference)"),
    ("sibling", "sibling", "diagnostic only (copies the same-cell replicate's oracle)"),
)


def epoch_scores(records: list[dict], model: str, mode: str) -> dict[str, list[float]]:
    """task_id -> the (model, mode)'s scores in epoch order (errored samples score 0, as registered)."""
    acc: dict[str, list] = {}
    for r in sorted((r for r in records if r["model"] == model and r["mode"] == mode and r.get("score") is not None),
                    key=lambda r: (r["task_id"], r["epoch"])):
        acc.setdefault(r["task_id"], []).append(float(r["score"]))
    return acc


def _g_interval(d: dict[str, float], D: float, clusters: dict[str, str], alpha: float = 0.05):
    """(G, lo, hi): G = sum(d)/D, the ratio of sums, and the cell-cluster t interval's half-width x n/D centred on
    it. On balanced cells this is exactly the registered interval x n/D; on unbalanced cells (a missing task) the
    registered mean of cell means differs from the ratio of sums, and the interval follows G, not that mean."""
    G = sum(d.values()) / D
    _m, lo, hi, _p, _g = _cluster_t(d, clusters, alpha)
    half = (hi - lo) / 2 * len(d) / D
    return G, G - half, G + half


def g_ratio(a_ep: dict[str, list[float]], ref: dict[str, float], clusters: dict[str, str],
            alpha: float = 0.05) -> dict:
    """N1-N2: G_R = sum_i (mean_e s_A - s_R) / sum_i (1 - s_R) over the shared tasks (no floor, no exclusion), its
    lower bound -S_R/(1 - S_R), the unstable-denominator flag, the cell-cluster t interval x n/D, the linearised
    interval (e_c = n_c - G d_c, V = (C/(C-1)) sum e_c^2 / D^2, t on C-1 df), and the headroom-only G over
    s_R < 1 with the excluded-task count and the agent's per-epoch loss rate on them."""
    ts = sorted(set(a_ep) & set(ref))
    nan = float("nan")
    out = dict(n_tasks=len(ts), n_clusters=len({clusters.get(t, t) for t in ts}), S_R=nan, D=nan, G=nan, ci_lo=nan,
               ci_hi=nan, lin_lo=nan, lin_hi=nan, lower_bound=nan, unstable=False, G_headroom=nan, n_excluded=0,
               loss_rate_excluded=nan)
    if not ts:
        return out
    d = {t: float(np.mean(a_ep[t])) - ref[t] for t in ts}
    head = {t: 1.0 - ref[t] for t in ts}
    D = sum(head.values())
    s_r = float(np.mean([ref[t] for t in ts]))
    out.update(S_R=s_r, D=D, unstable=bool(1 - s_r < G_UNSTABLE),
               lower_bound=-s_r / (1 - s_r) if s_r < 1 else nan)
    excl = [t for t in ts if ref[t] >= 1 - TIE]
    if excl:
        out.update(n_excluded=len(excl),
                   loss_rate_excluded=float(np.mean([s < ref[t] - TIE for t in excl for s in a_ep[t]])))
    if D <= 0:
        return out
    G = sum(d.values()) / D
    _G, glo, ghi = _g_interval(d, D, clusters, alpha)
    nc: dict[str, float] = {}
    dc: dict[str, float] = {}
    for t in ts:
        c = clusters.get(t, t)
        nc[c] = nc.get(c, 0.0) + d[t]
        dc[c] = dc.get(c, 0.0) + head[t]
    C = len(nc)
    if C >= 2:
        se = math.sqrt(C / (C - 1) * sum((nc[c] - G * dc[c]) ** 2 for c in nc) / D ** 2)
        crit = t_crit(C - 1, alpha)
        out.update(lin_lo=G - crit * se, lin_hi=G + crit * se)
    keep = [t for t in ts if t not in set(excl)]
    out.update(G=G, ci_lo=glo, ci_hi=ghi,
               G_headroom=sum(d[t] for t in keep) / D if keep else nan)
    return out


LATTICE = 12  # cluster means of per-task win shares (1, 2 or 3 epochs; 1 or 2 tasks per cell) are multiples of 1/12


def lattice_sign_flip_p(vals: dict[str, float], clusters: dict[str, str]) -> float:
    """The registered two-sided exact cluster sign flip (`sign_flip_p`), computed by convolution when every
    cluster mean lies on the 1/12 lattice (always true for net-win shares); otherwise it calls `sign_flip_p`."""
    cm = np.array(list(cluster_means(vals, clusters).values()), float)
    if len(cm) == 0:
        return float("nan")
    v = cm * LATTICE
    if np.abs(v - np.round(v)).max() > 1e-6:
        return sign_flip_p(vals, clusters)
    k = np.abs(np.round(v).astype(np.int64))
    obs = abs(int(np.round(v).sum()))
    if obs == 0:
        return 1.0
    off = int(k.sum())
    dist = np.zeros(2 * off + 1, dtype=np.int64)
    dist[off] = 1
    for x in k:
        x = int(x)
        if x == 0:
            dist = dist * 2
            continue
        new = np.zeros_like(dist)
        new[x:] += dist[:-x]
        new[:-x] += dist[x:]
        dist = new
    s = np.arange(-off, off + 1)
    return float(int(dist[np.abs(s) >= obs].sum()) / 2.0 ** len(cm))


def net_wins(a_ep: dict[str, list[float]], ref: dict[str, float], clusters: dict[str, str],
             alpha: float = 0.05) -> dict:
    """W1: per epoch, win / tie (|diff| <= TIE) / loss against s_R; omega_i = mean_e (1[win] - 1[loss]);
    NW = mean_i omega_i; PoI = (1 + NW)/2; W/T/L shares over all task x epoch comparisons and by reference stratum
    (fail s_R = 0, partial, optimal s_R = 1) with task counts; the cell-cluster t interval of NW (not the basis of
    any verdict); the exact cell sign-flip p on omega and the number of cells with a non-zero sum."""
    ts = sorted(set(a_ep) & set(ref))
    omega, cnt = {}, {"fail": [0, 0, 0, 0], "partial": [0, 0, 0, 0], "optimal": [0, 0, 0, 0]}
    allc = [0, 0, 0]
    for t in ts:
        r = ref[t]
        st = "fail" if r <= TIE else "optimal" if r >= 1 - TIE else "partial"
        cnt[st][0] += 1
        w = l = 0
        for s in a_ep[t]:
            k = 0 if s > r + TIE else 2 if s < r - TIE else 1
            cnt[st][1 + k] += 1
            allc[k] += 1
            w += k == 0
            l += k == 2
        omega[t] = (w - l) / len(a_ep[t])
    n = sum(allc)
    share = (lambda c, tot: c / tot if tot else float("nan"))
    strata = {k: (v[0], *(share(x, sum(v[1:])) for x in v[1:])) for k, v in cnt.items()}
    nw = float(np.mean(list(omega.values()))) if omega else float("nan")
    _m, lo, hi, _p, _g = _cluster_t(omega, clusters, alpha)
    cm = cluster_means(omega, clusters)
    return dict(n_tasks=len(ts), omega=omega, NW=nw, PoI=(1 + nw) / 2, W=share(allc[0], n), T=share(allc[1], n),
                L=share(allc[2], n), strata=strata, ci_lo=lo, ci_hi=hi, poi_lo=(1 + lo) / 2, poi_hi=(1 + hi) / 2,
                n_nonzero_cells=sum(abs(x) > TIE for x in cm.values()),
                p=lattice_sign_flip_p(omega, clusters) if omega else float("nan"))


def _wtl(w: dict) -> str:
    s = w["strata"]
    return (f"W/T/L={w['W']:.3f}/{w['T']:.3f}/{w['L']:.3f}; by reference status: "
            + "; ".join(f"{k} (n={s[k][0]}) {_wtl3(s[k][1:])}" for k in ("fail", "partial", "optimal")))


def _wtl3(x) -> str:
    return "n/a" if any(math.isnan(v) for v in x) else "/".join(f"{v:.3f}" for v in x)


def _holm_family(entries: dict, family) -> tuple[dict, bool, dict]:
    ok = {h: e for h, e in entries.items() if e is not None and not math.isnan(e[1]) and not math.isnan(e[0])}
    complete = all(h in ok for h, _ in family)
    adj = dict(zip([h for h, _ in family], report.holm([ok[h][1] for h, _ in family]))) if complete else {}
    return ok, complete, adj


def family2_block(entries: dict, gate_open: bool, gate_note: str = "", alpha: float = 0.05) -> list[str]:
    """W2: Holm across W3-W4 at alpha, tested only if the gate is open (V3, V4 and V5 all rejected by the
    registered Holm). `entries` maps W3/W4 to a `net_wins` result (or None). A hypothesis with fewer than
    W_MIN_CELLS non-zero cells enters Holm with p = 1."""
    L = [f"Family 2 (net wins; serial gate: tested only if V3, V4 and V5 are all rejected; Holm across W3-W4 "
         f"at {alpha:g}; exact cell sign-flip p on per-task net-win shares):"]
    if not gate_open:
        return L + [f"  {h}: not tested (gate closed: {gate_note})" for h, _ in FAMILY2]
    p_in = {}
    for h, _ in FAMILY2:
        w = entries.get(h)
        if w is not None:
            low = w["n_nonzero_cells"] < W_MIN_CELLS
            p_in[h] = (w["NW"], 1.0 if low else w["p"])
    ok, complete, adj = _holm_family(p_in, FAMILY2)
    if not complete:
        L.append("WARNING: family 2 incomplete (missing input: " + ", ".join(h for h, _ in FAMILY2 if h not in ok)
                 + "); Holm not computed and no verdicts issued.")
    for h, side in FAMILY2:
        if h not in ok:
            L.append(f"  {h}: missing input")
            continue
        w = entries[h]
        low = w["n_nonzero_cells"] < W_MIN_CELLS
        praw = (f"raw p=1.0000 (minimum support: {w['n_nonzero_cells']} non-zero cells < {W_MIN_CELLS})" if low
                else f"raw p={w['p']:.4f}")
        head = (f"  {h}: NW={w['NW']:+.3f} PoI={(1 + w['NW']) / 2:.3f} {praw} ({side}) "
                f"cell-cluster t CI for NW [{_fmt3(w['ci_lo'])}, {_fmt3(w['ci_hi'])}], PoI [{w['poi_lo']:.3f}, "
                f"{w['poi_hi']:.3f}] (not the basis of the verdict); n_tasks={w['n_tasks']} "
                f"non-zero cells={w['n_nonzero_cells']}")
        if not complete:
            L.append(head + " Holm p=n/a verdict=not evaluated (family incomplete)")
            continue
        a = adj[h]
        verdict = ("confirmed" if a < alpha and w["NW"] > 0 else
                   "significant against prediction" if a < alpha and w["NW"] < 0 else "not confirmed")
        L.append(head + f" Holm p={a:.4f} predicted > 0 verdict={verdict}")
    return L


def taskfile_scores(tasks: dict) -> dict[str, dict[str, float]]:
    """F1 zero-call members graded at generation (TaskSpec.baselines, held-out seeds, the task's oracle):
    naive, over, heuristic (`score`) and random (`mean_score` over its registered draws)."""
    return shortcut_gate.task_baseline_scores(tasks)


def _constant_is_v2b(base_records: list[dict], ids, tasks, cells) -> str | None:
    """None if every task's `constant` config equals constant_guess recomputed with the v2b cell map (base 400 /
    48 cells) over the --tasks pool, as search.main builds it; else the reason. Without --slots constant_guess is
    leave-one-task-out, and with a stale 200/24 map cells j and j + 24 merge; both change the configs."""
    from capacitybench import analytic
    from capacitybench import generate_v2 as g2

    if tasks is None or cells is None:
        return "cannot verify `constant`'s cell map (no task specs or cell map given)"
    why = shortcut_gate.cell_map_problem(ids, cells, g2.N_CELLS)
    if why:
        return f"cannot verify `constant`'s cell map: {why}"
    got = {}
    for r in base_records:
        if r["model"] == "baseline:constant" and r.get("config") and r["task_id"] not in got:
            got[r["task_id"]] = Config(**json.loads(r["config"]))
    others = list(tasks.values())
    bad = [t for t in ids if t not in got or got[t] != analytic.constant_guess(tasks[t], others, cells)]
    if bad:
        return (f"`constant` rows do not match constant_guess under the v2b cell map (base 400 / 48 cells) on "
                f"{len(bad)} of {len(ids)} tasks (e.g. {bad[0]}): the CSV was made with another --slots map "
                "(e.g. 200/24) or without --slots")
    return None


def resolve_family(base_records: list[dict], task_refs: dict, task_ids, tasks: dict | None = None,
                   cells: dict | None = None) -> tuple[dict, dict, dict]:
    """(member -> {task: score}, member -> source, member -> reason skipped) for SHORTCUT_FAMILY over `task_ids`.
    A member must cover every task. `constant` counts as constant_loco only if its configs are the leave-cell-out
    guesses under the v2b cell map (`_constant_is_v2b`; `tasks` are the TaskSpecs, `cells` the v2b cell map)."""
    ids = sorted(task_ids)
    names = {r["model"][len("baseline:"):] for r in base_records if r["model"].startswith("baseline:")}
    scores, sources, missing = {}, {}, {}
    for member, srcs in SHORTCUT_FAMILY:
        why = []
        for kind, name in srcs:
            if kind == "task":
                s, src = task_refs.get(name, {}), f"task file: baselines.{name}"
            else:
                if name not in names:
                    why.append(f"`{name}` not in the baselines CSV")
                    continue
                src = f"baselines CSV: {name}"
                if name == "constant":
                    bad = _constant_is_v2b(base_records, ids, tasks, cells)
                    if bad:
                        why.append(bad)
                        continue
                    src += " (verified leave-cell-out, v2b cells)"
                s = report.task_means(base_records, f"baseline:{name}", "n/a", "score")
            have = [t for t in ids if t in s]
            if len(have) == len(ids) and ids:
                scores[member], sources[member] = {t: s[t] for t in ids}, src
                break
            why.append(f"{src} covers {len(have)} of {len(ids)} tasks")
        else:
            missing[member] = "; ".join(why)
    return scores, sources, missing


def outside_gate_rows(base_records: list[dict], task_ids) -> list[dict]:
    """F1: the comparator ladder, the dev-trace search reference and the sibling diagnostic, reported only."""
    ids = set(task_ids)
    rows = []
    for member, name, role in OUTSIDE_GATE:
        s = {t: v for t, v in report.task_means(base_records, f"baseline:{name}", "n/a", "score").items() if t in ids}
        rows.append(dict(member=member, role=role, source=f"baselines CSV: {name}", in_gate=False,
                         status="ok" if s else "absent", n_tasks=len(s), mean_score=_mean(s)))
    return rows


def gate_report(scores: dict, missing: dict, clusters: dict[str, str], task_ids, reps: int = GATE_REPS,
                seed: int = GATE_SEED, sources: dict | None = None) -> dict:
    """F2-F4: Gamma = max over present members of the set-level mean, the arg-max F*, the portfolio VBS (mean of
    the per-task max; a diagnostic), a selection-aware percentile interval (resample the cells, recompute every
    member's mean and take the max inside each replicate), and the pass / disclosure lines."""
    ids = sorted(task_ids)
    sources = sources or {}
    rows = [dict(member=m, role="shortcut family S", source=sources.get(m, ""), in_gate=True, status="ok",
                 n_tasks=len(scores[m]), mean_score=_mean(scores[m])) for m, _ in SHORTCUT_FAMILY if m in scores]
    rows += [dict(member=m, role="shortcut family S", source="", in_gate=True, status=f"skipped ({missing[m]})",
                  n_tasks=0, mean_score=float("nan")) for m, _ in SHORTCUT_FAMILY if m in missing]
    out = dict(rows=rows, gamma=float("nan"), fstar=None, vbs=float("nan"), ci=(float("nan"), float("nan")))
    L = [f"Shortcut family (F1-F3; gate Gamma <= {GATE_LIMIT:.2f}; members' set-level means over {len(ids)} tasks):"]
    L += [f"  {r['member']}: {r['mean_score']:.3f} ({r['source']})" for r in rows if r["status"] == "ok"]
    L += [f"  {m}: skipped ({missing[m]})" for m, _ in SHORTCUT_FAMILY if m in missing]
    if not scores or not ids:
        return dict(out, lines=L + ["Gamma = n/a (no family member present)"])
    members = [m for m in scores]
    M = np.array([[scores[m][t] for t in ids] for m in members], float)
    gamma, fstar = shortcut_gate.gamma_of(scores, ids)  # F2, the shared definition
    vbs = float(M.max(axis=0).mean())
    cells = sorted({clusters.get(t, t) for t in ids})
    cidx = np.array([cells.index(clusters.get(t, t)) for t in ids])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(cells), size=(reps, len(cells)))
    gmax = np.empty(reps)
    for b in range(reps):
        w = np.bincount(draws[b], minlength=len(cells))[cidx].astype(float)
        gmax[b] = (M @ w / w.sum()).max()
    ci = (float(np.percentile(gmax, 2.5)), float(np.percentile(gmax, 97.5)))
    L.append(f"Gamma = {gamma:.3f} (F* = {fstar}); selection-aware 95% cell-bootstrap interval "
             f"[{ci[0]:.3f}, {ci[1]:.3f}] (B={reps}, seed {seed}; max redone inside each replicate; descriptive); "
             f"portfolio VBS (per-task max over S; diagnostic, never a bar) = {vbs:.3f}")
    if missing:
        L.append("WARNING: family incomplete (skipped: " + ", ".join(m for m, _ in SHORTCUT_FAMILY if m in missing)
                 + "); Gamma is over the present members only, so a pass cannot be claimed.")
    if gamma > GATE_LIMIT:
        L += [f"GATE FAILED: Gamma {gamma:.3f} > {GATE_LIMIT:.2f} (F4: no re-tuning, no re-draw, no task dropped; "
              "Deviations row and thesis A8 entry required).",
              f"Disclosure: a no-LLM shortcut ({fstar}) reaches {gamma:.3f} of the oracle score on this set; no claim may "
              "state or imply that the set requires reasoning beyond that shortcut."]
    elif not missing:
        L.append(f"Gate passed: no member of this pre-registered family exceeds {GATE_LIMIT:.2f} "
                 "(not a claim that the set has no shortcuts).")
    return dict(out, gamma=gamma, fstar=fstar, vbs=vbs, ci=ci, lines=L)


NORM_COLS = ["subset", "model", "mode", "reference", "role", "n_tasks", "n_clusters", "S_R", "D", "G", "ci_lo",
             "ci_hi", "lin_lo", "lin_hi", "lower_bound", "unstable", "G_headroom", "n_excluded", "loss_rate_excluded"]
NW_COLS = ["subset", "model", "mode", "reference", "role", "n_tasks", "NW", "PoI", "ci_lo", "ci_hi", "W", "T", "L",
           "n_fail", "W_fail", "T_fail", "L_fail", "n_partial", "W_partial", "T_partial", "L_partial", "n_optimal",
           "W_optimal", "T_optimal", "L_optimal", "n_nonzero_cells", "p_sign_flip"]


def _g_effect(arm: str, a: dict, b: dict, clusters: dict[str, str]) -> str:
    """N2: G against the V3/V4 comparator, printed on the V3/V4 line as that test's effect size: the ratio of sums
    with the registered t interval's half-width x n/D around it (on balanced cells, the registered mean difference
    and interval x n/D); its p-value is the registered one. Same numbers as normalised.csv."""
    d = paired_diff_dict(a, b)
    D = sum(1 - b[t] for t in d)
    if not d or D <= 0:
        return "; effect size G: n/a (D = 0)"
    G, lo, hi = _g_interval(d, D, clusters)
    s_r = float(np.mean([b[t] for t in d]))
    flag = "; UNSTABLE DENOMINATOR (1 - S_R < 0.10): the raw diff leads" if 1 - s_r < G_UNSTABLE else ""
    lb = -s_r / (1 - s_r) if s_r < 1 else float("nan")
    return (f"; effect size G_{arm}={G:+.3f} [{_fmt3(lo)}, {_fmt3(hi)}] (ratio of sums; = diff x n/D on balanced cells; D={D:.2f}, "
            f"lower bound {_fmt3(lb)}; p as registered above){flag}")


def _normalised_rows(llm, models, base_records, clusters, arm3, family: dict, fstar):
    """Descriptive N1/W1 rows: every (model, mode) against T_k, B*, Q, F* and each shortcut-family member."""
    refs: dict[str, list[str]] = {}
    for name, role in (("fixed_template", "T_oneshot"), ("template_probe", "T_loadtest"), (arm3, "B*"),
                       ("queueing_v2", "Q"), (fstar, "F*")):
        if name:
            refs.setdefault(name, []).append(role)
    for m in family:
        refs.setdefault(m, []).append("member of S")
    ref_scores = {n: family.get(n) or report.task_means(base_records, f"baseline:{n}", "n/a", "score") for n in refs}
    norm_rows, nw_rows = [], []
    for m in models:
        for mode in ("oneshot", "loadtest"):
            ep = epoch_scores(llm, m, mode)
            for n, roles in refs.items():
                rs = ref_scores[n]
                if not ep or not rs or not set(rs) & set(ep):
                    continue
                g, w = g_ratio(ep, rs, clusters), net_wins(ep, rs, clusters)
                row = dict(model=m, mode=mode, reference=n, role=";".join(roles))
                norm_rows.append(dict(row, **{k: g[k] for k in NORM_COLS if k in g}))
                st = w["strata"]
                nw_rows.append(dict(row, n_tasks=w["n_tasks"], NW=w["NW"], PoI=w["PoI"], ci_lo=w["ci_lo"],
                                    ci_hi=w["ci_hi"], W=w["W"], T=w["T"], L=w["L"], n_nonzero_cells=w["n_nonzero_cells"],
                                    p_sign_flip=w["p"], **{f"{x}_{k}": v for k in ("fail", "partial", "optimal")
                                                           for x, v in zip(("n", "W", "T", "L"), st[k])}))
    return norm_rows, nw_rows


def _n1w1_line(m, mode, llm, norm_rows, nw_rows, fstar) -> str | None:
    """Headline row (F4): raw mean, TNS = G vs T_k with its bound, NW and W/T/L vs F*, the beats-every-member flag."""
    ep = epoch_scores(llm, m, mode)
    if not ep:
        return None
    tk = "fixed_template" if mode == "oneshot" else "template_probe"
    pick = lambda rows, ref: next((r for r in rows if r["model"] == m and r["mode"] == mode  # noqa: E731
                                   and r["reference"] == ref), None)
    tns, fs = pick(norm_rows, tk), pick(nw_rows, fstar)
    mem = [r for r in nw_rows if r["model"] == m and r["mode"] == mode and "member of S" in r["role"]]
    raw = _mean({t: float(np.mean(v)) for t, v in ep.items()})
    return (f"N1/W1 (descriptive) {m} {mode}: raw mean={raw:.3f}; "
            + (f"TNS (G vs {tk})={tns['G']:+.3f} [{_fmt3(tns['ci_lo'])}, {_fmt3(tns['ci_hi'])}] lower bound "
               f"{_fmt3(tns['lower_bound'])}" + (" UNSTABLE DENOMINATOR" if tns["unstable"] else "")
               if tns else f"TNS n/a (no {tk} rows)")
            + (f"; NW vs F* ({fstar})={fs['NW']:+.3f} W/T/L={fs['W']:.3f}/{fs['T']:.3f}/{fs['L']:.3f}, by reference "
               "status: " + "; ".join(f"{k} (n={fs['n_' + k]}) " + _wtl3([fs[x + '_' + k] for x in 'WTL'])
                                      for k in ("fail", "partial", "optimal"))
               if fs else "; NW vs F*: n/a")
            + (f"; beats every member of S: {'yes' if all(r['NW'] > 0 and r['p_sign_flip'] < 0.05 for r in mem) else 'no'}"
               f" ({len(mem)} members; each unadjusted sign-flip p < 0.05 with NW > 0)" if mem else ""))


def _model_series(llm, model, mode):
    return report.task_means(llm, model, mode, "score") if model else {}


def build_headlines(records: list[dict], base_records: list[dict], slack_rows: list[dict],
                    clusters: dict[str, str], sens: list[dict] | None, v1_reps: int = report.N_BOOT,
                    maxt_reps: int = report.N_BOOT, boot_reps: int = report.N_BOOT, v3_arm: str | None = None,
                    v3_full_set: bool = False, family: dict | None = None, fstar: str | None = None,
                    variant: str | None = None) -> dict:
    """The V1-V8 lines plus the tables behind them (ranking, max-T, V1 strata, stability) for one task subset.
    `v3_arm` is the V3 comparator main chose on the whole --tasks set and passes to every subset (`v3_full_set`:
    that set is the full scored set); None chooses it with `v3_comparator(base_records)`. `family` maps the
    shortcut-family members to their per-task scores and `fstar` names F* (both from main, on the --tasks set);
    they feed the descriptive N1/W1 rows. `variant` names a tier (c) variant (Addendum 6): its Holm family is
    labelled non-confirmatory, its Family 2 lines descriptive, and a rescale variant has no N1/W1 rows. The
    returned `confirm` maps V3-V5 to (estimate, registered p) or None."""
    from capacitybench import generate_v2 as g2

    llm = [r for r in records if not r["model"].startswith("baseline:")]
    models = sorted({r["model"] for r in llm})
    om = sorted({r["model"] for r in llm if r["mode"] == "oneshot"})
    opus = report._match(models, report.DEFAULT_H5[0])
    haiku = report._match(models, report.DEFAULT_H5[1])
    L: list[str] = []
    tables: dict = {}
    confirm: dict = {"V3": None, "V4": None, "V5": None}  # (estimate, registered p) per hypothesis

    # V1 (exploratory)
    v1 = v1_stats(slack_rows, clusters, reps=v1_reps)
    tables["v1_strata"] = v1["strata"]
    if v1["n"] < 3 or math.isnan(v1["mean_rho"]):
        L.append("V1 (exploratory) mean within-(model, mode) Spearman(efficiency, slack_ms): n/a (fewer than 3 answers with slack)")
    else:
        L.append(f"V1 (exploratory) mean within-(model, mode) Spearman(efficiency, slack_ms) over {len(v1['fixed_strata'])} fixed strata "
                 f"({v1['n']} answers): rho={v1['mean_rho']:+.3f} slot-cluster bootstrap CI "
                 f"[{v1['ci'][0]:+.3f}, {v1['ci'][1]:+.3f}] ({v1['skipped']} of {v1['reps']} replicates skipped for an undefined stratum); "
                 f"pooled (secondary) rho={_fmt3(v1['pooled'])}; strata below {MIN_STRATUM} answers excluded: "
                 + (", ".join(v1["excluded_small"]) or "none"))
        L.append("V1 P(slack_ms > 0) by efficiency bin: " + "; ".join(
            f"{b['bin']} {b['p_slack_positive']:.3f} (n={b['n']})" for b in v1["bins"]))

    # V2 (exploratory, red-team B2): interaction on tasks feasible at both deltas; TOST secondary; never in Holm
    if sens and opus and haiku:
        for mode in ("oneshot", "loadtest"):
            def ser(model, d):
                return {r["task_id"]: float(r["score"]) for r in sens
                        if r["model"] == model and r["mode"] == mode and abs(float(r["delta_ms"]) - d) < 1e-9
                        and r.get("block", "pre-registered") == "pre-registered"}
            a0, b0, a45, b45 = ser(opus, 0.0), ser(haiku, 0.0), ser(opus, 45.0), ser(haiku, 45.0)
            res = interaction_v2(a0, b0, a45, b45, clusters, reps=boot_reps)
            tag = "primary" if mode == "oneshot" else "secondary"
            if res["n_clusters"] < V2_MIN_CLUSTERS:
                L.append(f"V2 (exploratory) {mode} ({tag}): not testable ({res['n_clusters']} feasible clusters < "
                         f"{V2_MIN_CLUSTERS}; n_tasks={res['n_tasks']})")
                continue
            L.append(f"V2 (exploratory) {mode} ({tag}) interaction gap(0)-gap(45) [{opus} - {haiku}]: diff={res['diff']:+.3f} "
                     f"slot-cluster t CI [{_fmt3(res['ci_lo'])}, {_fmt3(res['ci_hi'])}] one-sided p (predicted > 0)={res['p_one_sided']:.3f} "
                     f"gap0={res['gap0']:+.3f} gap45={res['gap45']:+.3f} n_tasks={res['n_tasks']} n_clusters={res['n_clusters']}; "
                     f"exact slot-cluster sign-flip one-sided p={res['sign_flip_p_one_sided']:.4f}; registered p: "
                     + ("exact sign-flip (floor/ceiling rule)" if res["at_bound"] else "t")
                     + f"; TOST gap45 within +-0.10 (descriptive, low power): p={res['tost_p']:.3f} "
                     f"equivalent={res['tost_equivalent']}")
    else:
        L.append("V2 (exploratory) interaction gap(0)-gap(45): n/a (no per-task sensitivity CSV or Opus/Haiku not both present)")

    # V3 / V4: the pre-named model against a named baseline arm; V3's arm is the registered comparator
    delta_star = _delta_star()
    tp_m, pp_m, n_sh = _v3_means(base_records)
    arm3 = v3_arm or v3_comparator(base_records)
    L.append(f"V3 comparator: {arm3} (registered rule: the stronger of template_probe and plan_probe on the scored set"
             + ((", chosen on the full scored set" if v3_full_set else ", chosen on the --tasks set") if v3_arm else "")
             + f"); this subset's means of task means over {n_sh} shared tasks: template_probe={tp_m:.3f} "
             f"plan_probe={pp_m:.3f}")
    for tag, mode, arm, extra in (("V3", "loadtest", arm3, f" at delta*={delta_star:g}" if arm3 == "plan_probe" else ""),
                                  ("V4", "oneshot", "queueing_v2", "")):
        bs = report.task_means(base_records, f"baseline:{arm}", "n/a", "score")
        if opus and bs and report.task_means(llm, opus, mode, "score"):
            line, est, p = _paired_line(f"{tag} {opus} {mode} - {arm}{extra}", _model_series(llm, opus, mode), bs, clusters,
                                        reps=boot_reps)
            L.append(line + _g_effect(arm, _model_series(llm, opus, mode), bs, clusters))
            confirm[tag] = (est, p)
        else:
            L.append(f"{tag} {opus or 'Opus 5.5'} {mode} - {arm}: n/a (no v2 logs or no {arm} baseline rows)")
        mx_models = sorted({r["model"] for r in llm if r["mode"] == mode})
        for_all = {m: paired_diff_dict(report.task_means(llm, m, mode, "score"), bs) for m in mx_models} if bs else {}
        for_all = {m: d for m, d in for_all.items() if d}
        if for_all:
            mt = maxt_intervals(for_all, clusters, reps=maxt_reps)
            tables.setdefault("maxt", []).extend(dict(arm=arm, mode=mode, **r) for r in mt)
            L.append(f"{tag} secondary: {len(mt)} models vs {arm} ({mode}), max-T simultaneous 95% intervals over clusters, "
                     f"crit={mt[0]['crit']:.2f}: " + "; ".join(
                         f"{r['model'].split('/')[-1]} {r['diff']:+.3f} [{_fmt3(r['ci_lo'])}, {_fmt3(r['ci_hi'])}]" for r in mt))

    # V4 reference (descriptive, outside the family): the single fixed template config, oneshot
    fx = report.task_means(base_records, "baseline:fixed_template", "n/a", "score")
    if opus and fx and report.task_means(llm, opus, "oneshot", "score"):
        L.append(_paired_line(f"V4 reference (descriptive): {opus} oneshot - fixed_template",
                              _model_series(llm, opus, "oneshot"), fx, clusters, reps=boot_reps)[0])
    else:
        L.append(f"V4 reference (descriptive): {opus or 'Opus 5.5'} oneshot - fixed_template: n/a "
                 "(no v2 logs or no fixed_template baseline rows)")

    # V5
    if opus and haiku and om and opus in om and haiku in om:
        line, est, p = _paired_line(f"V5 oneshot {opus} - {haiku}", _model_series(llm, opus, "oneshot"),
                                    _model_series(llm, haiku, "oneshot"), clusters, reps=boot_reps)
        L.append(line)
        confirm["V5"] = (est, p)
    else:
        L.append("V5 Opus - Haiku oneshot: n/a (no v2 logs)")

    cb = confirmatory_block(confirm)
    if variant:
        cb[0] = VARIANT_HOLM_HEADER
    L += cb

    # W2: Family 2 (net wins), serial gate behind V3-V5
    _ok, complete, adj = _holm_family(confirm, CONFIRMATORY)
    not_rej = [h for h, _ in CONFIRMATORY if not complete or adj[h] >= 0.05]
    gate_note = "family 1 incomplete" if not complete else ", ".join(not_rej) + " not rejected"
    w_entries: dict = {}
    w_arms = (("W3", "loadtest", arm3), ("W4", "oneshot", "queueing_v2"))
    for h, mode, arm in w_arms:
        rs = report.task_means(base_records, f"baseline:{arm}", "n/a", "score")
        ep = epoch_scores(llm, opus, mode) if opus else {}
        if rs and ep and set(rs) & set(ep):
            w = net_wins(ep, rs, clusters)
            w_entries[h] = dict(w, p=sign_flip_p(w["omega"], clusters))  # the registered exact cell sign flip
    f2 = family2_block(w_entries, gate_open=complete and not not_rej, gate_note=gate_note)
    f2 += [f"  {h} ({opus} {mode} vs {arm}) {_wtl(w_entries[h])}" for h, mode, arm in w_arms if h in w_entries]
    L += [VARIANT_W_PREFIX + x for x in f2] if variant else f2

    # N1 / W1 (descriptive): G and net wins against T_k, B*, Q, F* and every shortcut-family member
    norm_rows, nw_rows = [], []
    if variant not in RESCALE_VARIANTS:  # rescale variants: the shortcut-family scores are not re-graded
        norm_rows, nw_rows = _normalised_rows(llm, models, base_records, clusters, arm3, family or {}, fstar)
        for m in models:
            for mode in ("oneshot", "loadtest"):
                line = _n1w1_line(m, mode, llm, norm_rows, nw_rows, fstar)
                if line:
                    L.append(line)
    tables["normalised"], tables["net_wins"] = norm_rows, nw_rows

    # V6
    L.append(v6_line(headroom_rows(llm)))

    # V7: descriptive stability plus slot-bootstrap ranks and split-half tau
    # G: the non-empty cells of the --tasks set (spec 10), the same for every subset of it
    n_cells = len(set(clusters.values())) if clusters else len({r["task_id"] for r in llm})
    stab = stability_rows(llm, ks=stability_ks(n_cells))
    tables["stability"] = stab
    sk = [s for s in stab if s["k"] == n_cells]
    L.append(f"V7 ranking_stability at k={n_cells} (descriptive): "
             + (", ".join(f"{s['mode']}={s['stability']:.3f}" for s in sk) if sk else "n/a (no v2 logs)"))
    for mode in sorted({r["mode"] for r in llm}):
        ts = {m: report.task_means(llm, m, mode, "score") for m in sorted({r["model"] for r in llm if r["mode"] == mode})}
        if len(ts) < 2:
            continue
        ri = rank_intervals(ts, clusters, reps=maxt_reps)
        tables.setdefault("ranking", []).extend(dict(mode=mode, **r) for r in ri)
        tables.setdefault("pairwise_maxt", []).extend(dict(mode=mode, **r) for r in pairwise_maxt(ts, clusters, reps=maxt_reps))
        tau, tlo, thi = split_half_tau(ts, clusters)
        L.append(f"V7 {mode}: split-half Kendall tau over random halves of the clusters = {tau:.3f} [{tlo:.3f}, {thi:.3f}]; "
                 "simultaneous 95% rank sets (pairwise max-T) " + ", ".join(f"{r['model'].split('/')[-1]} {r['rank']} [{r['rank_lo']}-{r['rank_hi']}]" for r in ri))

    # V8
    de = report.task_means(base_records, "baseline:dev_exhaustive", "n/a", "passed")
    L.append(f"V8 dev_exhaustive (dev-trace search reference) pass rate: {_mean(de):.3f} over {len(de)} tasks" if de else
             "V8 dev_exhaustive (dev-trace search reference) pass rate: n/a (no dev_exhaustive rows)")
    return dict(lines=L, confirm=confirm, **tables)


def _delta_star() -> float:
    from capacitybench import search

    return float(search.DELTA_STAR)


def clustered_summary(rows: list[dict], allr: list[dict], clusters: dict[str, str]) -> list[dict]:
    """report.summarize rows with the slot-cluster t-interval as the primary CI (score and pass rate);
    the task-bootstrap interval moves to *_task_boot_* columns."""
    out = []
    for r in rows:
        recs = [x for x in allr if x["model"] == r["model"] and x["mode"] == r["mode"]]
        sc = report.task_means(allr, r["model"], r["mode"], "score")
        pa = report.task_means([dict(x, p=float(x["passed"])) for x in recs], r["model"], r["mode"], "p")
        _, slo, shi, _, g = _cluster_t(sc, clusters)
        _, plo, phi, _, _ = _cluster_t(pa, clusters)
        out.append(dict(r, score_task_boot_lo=r["score_ci_lo"], score_task_boot_hi=r["score_ci_hi"],
                        pass_task_boot_lo=r["pass_ci_lo"], pass_task_boot_hi=r["pass_ci_hi"],
                        score_ci_lo=slo, score_ci_hi=shi, pass_ci_lo=plo, pass_ci_hi=phi, n_clusters=g))
    return out


SUMMARY_COLS_V2 = report.SUMMARY_COLUMNS + ["score_task_boot_lo", "score_task_boot_hi", "pass_task_boot_lo",
                                            "pass_task_boot_hi", "n_clusters"]
DIFF_COLS_V2 = ["hypothesis", "mode", "model_a", "model_b", "n_tasks", "n_clusters", "diff", "ci_lo", "ci_hi",
                "ci_excludes_0", "p_value", "p_holm", "boot_ci_lo", "boot_ci_hi", "boot_p_value"]


def clustered_paired(records: list[dict], clusters: dict[str, str], h5=report.DEFAULT_H5) -> list[dict]:
    """report.paired_diffs rows re-estimated with slot-cluster t-intervals and p-values (Holm re-applied
    within each mode over the non-H5 model pairs); the task-bootstrap numbers stay as boot_* columns."""
    rows = report.paired_diffs(records, h5=h5)
    out = []
    for r in rows:
        if r["mode"] == "loadtest-oneshot":
            a = report.task_means(records, r["model_a"], "loadtest", "score")
            b = report.task_means(records, r["model_b"], "oneshot", "score")
        else:
            ma = "n/a" if r["model_a"].startswith("baseline:") else r["mode"]
            mb = "n/a" if r["model_b"].startswith("baseline:") else r["mode"]
            a = report.task_means(records, r["model_a"], ma, "score")
            b = report.task_means(records, r["model_b"], mb, "score")
        d = paired_diff_dict(a, b)
        m, lo, hi, p, g = _cluster_t(d, clusters)
        out.append(dict(r, n_clusters=g, diff=m, ci_lo=lo, ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0),
                        p_value=p, boot_ci_lo=r["ci_lo"], boot_ci_hi=r["ci_hi"], boot_p_value=r["p_value"]))
    for r in out:  # drop the task-bootstrap Holm p; rows whose cluster p is NaN keep NaN
        if r["hypothesis"] == "pairs":
            r["p_holm"] = float("nan")
    for mode in sorted({r["mode"] for r in out if r["hypothesis"] == "pairs"}):
        grp = [r for r in out if r["hypothesis"] == "pairs" and r["mode"] == mode and not math.isnan(r["p_value"])]
        for r, adj in zip(grp, report.holm([r["p_value"] for r in grp])):
            r["p_holm"] = adj
    return out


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


def _subset(records, base, srows, sens, keep: set[str]):
    return ([r for r in records if r["task_id"] in keep], [r for r in base if r["task_id"] in keep],
            [r for r in srows if r["task_id"] in keep], None if sens is None else [r for r in sens if r["task_id"] in keep])


# ------------------------------------------------------------------ log provenance

V2_TASK_FILE = "inspect_task_v2.py"
V1_TASK_FILE = "inspect_task.py"


HARNESS_DEFAULT_TASKS = "data/tasks.jsonl"  # inspect_task_v2.py's `tasks_path` default (Inspect records defaults)
V2_TASKS_DIR = Path("data") / "v2"
_ROOT = _HERE.parent


def _candidates(p) -> list[Path]:
    """Absolute readings of a path, in priority order: itself, or, if relative, from the working directory and
    then the repo root (deduplicated, order preserved)."""
    p = Path(str(p))
    cs = [p.resolve()] if p.is_absolute() else [(Path.cwd() / p).resolve(), (_ROOT / p).resolve()]
    return list(dict.fromkeys(cs))


def _locate(p) -> Path | None:
    """The existing file a recorded task path refers to here: the path itself (from the working directory or the
    repo root), else its suffix from the last `data/` component resolved against the repo root (a log recorded
    on another checkout), else None."""
    for c in _candidates(p):
        if c.is_file():
            return c
    parts = Path(str(p)).parts
    if "data" in parts:
        i = len(parts) - 1 - parts[::-1].index("data")
        c = (_ROOT.joinpath(*parts[i:])).resolve()
        if c.is_file():
            return c
    return None


def _task_lines(path: Path, cache: dict | None = None) -> dict[str, str]:
    """{task_id: exact line} of a task file."""
    if cache is not None and path in cache:
        return cache[path]
    out = {}
    for ln in path.read_text().splitlines():
        if ln.strip():
            out[json.loads(ln)["task_id"]] = ln
    if cache is not None:
        cache[path] = out
    return out


def tasks_compatible(recorded, tasks, cache: dict | None = None) -> str | None:
    """None if the task file found here at a log's recorded `tasks_path` covers the report's `tasks` file: every
    task id of `tasks` is in it with an identical line (it may hold more: a 24-line subset analysis of logs run
    on the full file passes). Else the reason. Note this compares the CURRENT local file at that path, not the
    file the log was scored on: it cannot detect an earlier version of the file (the v2 task file is frozen at
    the tag, and the grader checks each task's trace hashes)."""
    rec = _locate(recorded)
    if rec is None:
        return f"task arg tasks_path={str(recorded)!r} was not found here"
    mine = _locate(tasks)
    if mine is None:
        return f"the report's tasks file {str(tasks)!r} was not found"
    a, b = _task_lines(rec, cache), _task_lines(mine, cache)
    if not a.keys() & b.keys():
        return f"task arg tasks_path={str(recorded)!r} shares no task id with the report's tasks file {str(tasks)!r}"
    diff = sorted(t for t in a.keys() & b.keys() if a[t] != b[t])
    if diff:
        return (f"task arg tasks_path={str(recorded)!r} differs from the report's tasks file {str(tasks)!r} "
                f"on {len(diff)} shared task(s), e.g. {diff[0]}")
    missing = sorted(b.keys() - a.keys())
    if missing:
        return (f"task arg tasks_path={str(recorded)!r} lacks {len(missing)} task id(s) of the report's tasks file "
                f"{str(tasks)!r}, e.g. {', '.join(missing[:5])}")
    return None


def is_v2_tasks(tasks, cache: dict | None = None) -> bool:
    """Whether `tasks` is non-empty and every line of it is a line of the committed data/v2/tasks.jsonl."""
    p = _locate(tasks)
    committed = _ROOT / V2_TASKS_DIR / "tasks.jsonl"
    if p is None or not committed.is_file():
        return False
    mine, ref = _task_lines(p, cache), _task_lines(committed, cache)
    return bool(mine) and all(ref.get(t) == ln for t, ln in mine.items())


def log_refusal(name: str, task_file, task_args, variant: int, allow_v1: bool = False, tasks=None,
                cache: dict | None = None) -> str | None:
    """Why a `capacitybench` log must not enter a v2 report, or None if it may. It must come from
    inspect_task_v2.py with task arg `variant` == `variant` (Inspect records defaults, so a v2 log always has
    it). A v1-harness log (inspect_task.py, no variant arg) passes only with `allow_v1` and variant 0. When
    `tasks` is given, the log's task arg `tasks_path` (absent: the harness default) must be that same file,
    for v1-harness logs too: a log scored on other tasks would show its task ids as missing data. The
    comparison is by content (see `tasks_compatible`; it reads the current local file at the recorded path)."""
    tf = Path(str(task_file or "")).name
    args = task_args or {}
    if tf == V1_TASK_FILE and allow_v1 and variant == 0 and "variant" not in args:
        why = None
    elif tf != V2_TASK_FILE:
        return (f"{name}: task file {task_file!r} is not capacitybench/{V2_TASK_FILE}"
                + (" (v1 harness; --allow-v1-logs is for a rehearsal on v1 logs only)" if tf == V1_TASK_FILE else ""))
    else:
        v = args.get("variant")
        try:
            ok = v is not None and int(v) == variant
        except (TypeError, ValueError):
            ok = False
        why = None if ok else f"{name}: task arg variant={v!r}, expected --variant {variant}"
    if why or tasks is None:
        return why
    tp = args.get("tasks_path") or HARNESS_DEFAULT_TASKS
    why = tasks_compatible(tp, tasks, cache)
    return f"{name}: {why}" if why else None


def duplicate_log_refusals(entries, allow: set[str]) -> list[str]:
    """One refusal per (model, mode) with more than one log of status "success" of which more than one is not in
    `allow` (file names). `entries` = (file name, model, mode, status). A rerun of a (model, mode) whose earlier
    log succeeded is a fork: the later log would silently replace every sample, so it must be named explicitly."""
    groups: dict[tuple, list[str]] = {}
    for name, model, mode, status in entries:
        if status == "success":
            groups.setdefault((str(model), str(mode)), []).append(name)
    out = []
    for (model, mode), names in sorted(groups.items()):
        if len(names) > 1 and sum(n not in allow for n in names) > 1:
            out.append(f"{model} {mode}: {len(names)} successful logs ({', '.join(sorted(names))}); a rerun must be "
                       "named with --allow-extra-log (and recorded in the Deviations table), else the later log "
                       "silently replaces the earlier one")
    return out


# ------------------------------------------------------------------ models file: flags, registered family

V2_MODELS_FILE = "models_v2.txt"
GEN_FLAGS = {"--max-tokens": ("max_tokens", int), "--temperature": ("temperature", float),
             "--top-p": ("top_p", float), "--top-k": ("top_k", int), "--reasoning-effort": ("reasoning_effort", str),
             "--reasoning-tokens": ("reasoning_tokens", int), "--extra-body": ("extra_body", json.loads)}


def load_models_file(path) -> dict:
    """{"models": {model: [flags]}, "registered": [models of the `# REGISTERED:` lines, file order], "h5": pair}.
    Lines are split on whitespace exactly as scripts/run_all.sh splits them."""
    models: dict[str, list[str]] = {}
    registered: list[str] = []
    for line in Path(path).read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0].startswith("#"):
            m = re.match(r"\s*#\s*REGISTERED:\s*(\S+)\s*$", line)
            if m:
                registered.append(m.group(1))
            continue
        models[t[0]] = t[1:]
    return dict(models=models, registered=registered, h5=report.read_h5_pair(path))


def expected_generate_config(flags: list[str]) -> dict:
    """The GenerateConfig fields a log must record for a model line: each GEN_FLAGS field, None when its flag is
    absent (the field must then be unset in the log too)."""
    out = {field: None for field, _ in GEN_FLAGS.values()}
    for i, f in enumerate(flags):
        if f in GEN_FLAGS and i + 1 < len(flags):
            field, conv = GEN_FLAGS[f]
            out[field] = conv(flags[i + 1])
    return out


def generate_config_refusal(name: str, model, cfg, models: dict) -> str | None:
    """Refusal naming the log and every GEN_FLAGS field whose recorded value differs from the models-file line
    (or the model's absence from the file); None when they match. `cfg` is the log's model_generate_config."""
    if model not in models["models"]:
        return f"{name}: model {model!r} is not in the models file"
    if cfg is not None and hasattr(cfg, "model_dump"):
        cfg = cfg.model_dump(exclude_none=True)
    cfg = dict(cfg or {})
    bad = []
    for field, want in expected_generate_config(models["models"][model]).items():
        got = cfg.get(field)
        same = (got is None and want is None) or (
            got is not None and want is not None
            and (math.isclose(float(got), float(want)) if isinstance(want, float) else got == want))
        if not same:
            bad.append(f"{field}={got!r} (models file: {want!r})")
    return f"{name}: {model} generate config differs from the models file: {'; '.join(bad)}" if bad else None


def split_family(records: list[dict], registered) -> tuple[list[dict], list[dict]]:
    """(family records: baselines and registered models; secondary model records). Every registered secondary
    family (max-T, all-pairs Holm, V1, V6, V7, stability) is computed on the family records only, so adding a
    secondary model cannot change it. An empty `registered` list puts every model in the family (v1 files)."""
    if not registered:
        return list(records), []
    reg = set(registered)
    fam = [r for r in records if r["model"].startswith("baseline:") or r["model"] in reg]
    return fam, [r for r in records if not r["model"].startswith("baseline:") and r["model"] not in reg]


def secondary_rows(records: list[dict], base_records: list[dict], clusters: dict[str, str]) -> list[dict]:
    """Descriptive table for secondary models: per (model, mode) mean score with a slot-cluster t interval, and
    the unadjusted slot-cluster t difference against the two registered baseline arms. No family, no Holm."""
    arms = {"plan_probe": report.task_means(base_records, "baseline:plan_probe", "n/a", "score"),
            "queueing_v2": report.task_means(base_records, "baseline:queueing_v2", "n/a", "score")}
    rows = []
    for model, mode in sorted({(r["model"], r["mode"]) for r in records}):
        tm = report.task_means(records, model, mode, "score")
        m, lo, hi = cluster_t_ci(tm, clusters)
        row = dict(model=model, mode=mode, n_tasks=len(tm), n_clusters=len(cluster_means(tm, clusters)),
                   mean_score=m, ci_lo=lo, ci_hi=hi)
        for arm, bs in arms.items():
            d = paired_diff_dict(tm, bs)
            dm, dlo, dhi = cluster_t_ci(d, clusters) if d else (float("nan"),) * 3
            row.update({f"diff_{arm}": dm, f"diff_{arm}_lo": dlo, f"diff_{arm}_hi": dhi})
        rows.append(row)
    return rows


SECONDARY_COLS = ["model", "mode", "n_tasks", "n_clusters", "mean_score", "ci_lo", "ci_hi", "diff_plan_probe",
                  "diff_plan_probe_lo", "diff_plan_probe_hi", "diff_queueing_v2", "diff_queueing_v2_lo",
                  "diff_queueing_v2_hi"]


def check_logs(log_dirs, variant: int, allow_v1: bool = False, tasks=None, allow_extra: set[str] | None = None,
               models: dict | None = None) -> list[str]:
    """log_refusal over every `capacitybench` log header in `log_dirs` (complete or not), plus, when `allow_extra`
    is given, duplicate_log_refusals over the successful logs and, when `models` (load_models_file) is given,
    generate_config_refusal for every log."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    bad = []
    cache: dict = {}
    entries = []
    for d in log_dirs:
        for info in list_eval_logs(str(d), formats=["eval", "json"]):
            hdr = read_eval_log(info, header_only=True)
            if hdr.eval.task != "capacitybench":
                continue
            name = Path(info.name).name
            why = log_refusal(name, hdr.eval.task_file, hdr.eval.task_args, variant, allow_v1, tasks, cache)
            if why:
                bad.append(why)
            if models is not None:
                why = generate_config_refusal(name, getattr(hdr.eval, "model", None),
                                              getattr(hdr.eval, "model_generate_config", None), models)
                if why:
                    bad.append(why)
            entries.append((name, getattr(hdr.eval, "model", None), (hdr.eval.task_args or {}).get("mode"),
                            getattr(hdr, "status", None)))
    if allow_extra is not None:
        bad += duplicate_log_refusals(entries, allow_extra)
    return bad


# ------------------------------------------------------------------ admission: coverage and infrastructure errors

INFRA_ERROR_CAP = 0.02  # max share of a (model, mode)'s samples lost to infrastructure errors (prereg section 7)
MODEL_ERRORS = _logs_mod.MODEL_ERRORS  # the model's own failure (R25): an invalid answer, not infrastructure


def admission_rows(records: list[dict], task_ids, epochs: int, cap: float = INFRA_ERROR_CAP) -> list[dict]:
    """Per LLM (model, mode): expected samples (every task x epochs 1..`epochs`), present, infrastructure-errored
    (errored for any cause but MODEL_ERRORS) and model-errored. Admitted only with full coverage and an
    infrastructure-error share of at most `cap`; errored samples still score 0 (R25) when admitted."""
    want = {(t, e) for t in task_ids for e in range(1, epochs + 1)}
    rows = []
    for model, mode in sorted({(r["model"], r["mode"]) for r in records if not r["model"].startswith("baseline:")}):
        recs = {(r["task_id"], r["epoch"]): r for r in records if r["model"] == model and r["mode"] == mode}
        have = [recs[k] for k in sorted(want & set(recs))]
        infra = sum(bool(r.get("errored")) and r.get("error") not in MODEL_ERRORS for r in have)
        merr = sum(bool(r.get("errored")) and r.get("error") in MODEL_ERRORS for r in have)
        rate = infra / len(want) if want else 0.0
        reason = ("" if len(have) == len(want) else f"coverage {len(have)}/{len(want)} samples < 100%")
        if rate > cap:
            reason = "; ".join(x for x in (reason, f"infrastructure errors {infra}/{len(want)} = {rate:.1%} > {cap:.0%}") if x)
        rows.append(dict(model=model, mode=mode, n_expected=len(want), n_present=len(have), n_infra_errors=infra,
                         n_model_errors=merr, infra_error_rate=rate, admitted=not reason, reason=reason))
    return rows


def admit(records: list[dict], rows: list[dict]) -> list[dict]:
    """Records of admitted (model, mode)s plus every baseline record."""
    ok = {(r["model"], r["mode"]) for r in rows if r["admitted"]}
    return [r for r in records if r["model"].startswith("baseline:") or (r["model"], r["mode"]) in ok]


def subset_ids_v2(generation_log=None) -> list[str]:
    """The prompt-variant subset (prereg section 6.2, as edited by spec 10): one accepted task per selected non-empty
    cell, at most 24, in cell order. Order the 12 (traffic shape, profile) pairs lexicographically; pair index i
    keeps its tightness levels {0.6, 1.0} when i is even and {0.8, 1.5} when i is odd. In each selected cell the
    lowest accepted replicate is taken; a selected cell with no accepted task stays empty. The cell and replicate
    come from the slot index: cell (slot_index - 400) % 48, replicate (slot_index - 400) // 48. An accepted row
    below slot index 400 is from another design and raises ValueError."""
    from capacitybench import generate_v2 as g2

    path = Path(generation_log or _ROOT / V2_TASKS_DIR / "generation_log.jsonl")
    cells = g2.cells()
    pairs = sorted({(shape, profile) for shape, profile, _t in cells})
    want = {pair: ({0.6, 1.0} if i % 2 == 0 else {0.8, 1.5}) for i, pair in enumerate(pairs)}
    keep: dict[int, tuple[int, str]] = {}  # cell -> (replicate, task id)
    for r in (json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()):
        if not r.get("accepted"):
            continue
        k = int(r["slot_index"]) - g2.V2B_SLOT_BASE
        if k < 0:
            raise ValueError(f"{path}: accepted row {r['task_id']!r} has slot_index {r['slot_index']} < "
                             f"{g2.V2B_SLOT_BASE}; this log is from another design")
        j, rep = k % g2.N_CELLS, k // g2.N_CELLS
        shape, profile, tight = cells[j]
        if tight in want[(shape, profile)] and (j not in keep or rep < keep[j][0]):
            keep[j] = (rep, r["task_id"])
    return [keep[j][1] for j in sorted(keep)]


def admission_task_ids(task_ids, variant: int, v2_content: bool) -> list[str]:
    """The task set a (model, mode) is admitted on. Variant-0 logs on v2 content are always judged on the full
    96-task scored run, whatever subset an analysis reads, so every analysis admits the same (model, mode)s;
    a variant run (1, 2) covers only its subset and is judged on the tasks given."""
    if v2_content and variant == 0:
        return sorted(_task_lines(_ROOT / V2_TASKS_DIR / "tasks.jsonl"))
    return sorted(task_ids)


def admit_v2(records: list[dict], task_ids, variant: int, v2_content: bool, epochs: int = 3):
    """(admitted records, admission rows): the shared admission of v2_report, sensitivity, robust_regrade and
    variant_compare. `records` must hold every task of admission_task_ids (load them before subsetting)."""
    ids = admission_task_ids(task_ids, variant, v2_content)
    keep = set(ids)
    rows = admission_rows([r for r in records if r["task_id"] in keep], ids, epochs)
    return admit(records, rows), rows

def cluster_design_problems(task_ids, slots: dict[str, int], full_set: bool) -> list[str]:
    """For v2 task content: every task must be in the generation log (never its own cluster); in the full scored set
    every non-empty cell (cluster) holds 1 to R tasks (generate_v2.REPLICATES), and empty cells are allowed
    (spec 10: the draw as it falls)."""
    from capacitybench import generate_v2 as g2
    from capacitybench import slots as S

    n_cells, reps = g2.N_CELLS, g2.REPLICATES
    ids = sorted(task_ids)
    probs = []
    missing = [t for t in ids if t not in slots]
    if missing:
        probs.append(f"{len(missing)} task(s) not in the generation log (--slots): {', '.join(missing[:5])}")
    if full_set:
        sizes: dict[str, int] = {}
        for t in ids:
            c = S.cluster_of(t, slots)
            sizes[c] = sizes.get(c, 0) + 1
        if len(sizes) > n_cells or any(not 1 <= v <= reps for v in sizes.values()):
            probs.append(f"the scored set must hold 1 to {reps} tasks in each non-empty cell of at most {n_cells} "
                         f"cells; found {len(ids)} tasks in {len(sizes)} clusters of sizes {sorted(set(sizes.values()))}")
    return probs


def slot_replicates(slots_path, tasks_path) -> int:
    """R for the v2b cell map: generate_v2.REPLICATES for v2 task content (the scored set); otherwise the log's
    own, 1 + the highest replicate (slot_index - 400) // 48 of its accepted rows (a dev log, such as dev10's at
    R = 4), never below REPLICATES. Since R then always covers the log, every accepted row's slot name must be
    the 48-cell design's at its slot index (`{namespace}-{scenario}-{profile}-t{tightness}-k{replicate}`): a log
    of another design (another profile set) is refused with SystemExit, never re-clustered."""
    from capacitybench import generate_v2 as g2

    if is_v2_tasks(tasks_path):
        return g2.REPLICATES
    cells, reps = g2.cells(), [g2.REPLICATES]
    for r in (json.loads(ln) for ln in Path(slots_path).read_text().splitlines() if ln.strip()):
        if not r.get("accepted"):
            continue
        k, j = divmod(int(r["slot_index"]) - g2.V2B_SLOT_BASE, g2.N_CELLS)
        sc, pr, t = cells[j]
        want = f"{sc}-{pr}-t{t}-k{k}"
        if k < 0 or not (r.get("slot") == want or str(r.get("slot", "")).endswith(f"-{want}")):
            raise SystemExit(f"refusing --slots: {slots_path}: accepted row {r.get('task_id')!r} (slot "
                             f"{r.get('slot')!r}, slot_index {r['slot_index']}) is not the 48-cell v2b design's "
                             f"slot {want!r}; this log is from another design")
        reps.append(k + 1)
    return max(reps)


def v2_cluster_map(slots_path, tasks, tasks_path, replicates=None) -> tuple[dict[str, int], dict[str, str], bool]:
    """(cell map, task -> cluster, full_set). The cell map is the v2b design's, (slot_index - 400) % 48, so cells
    j and j + 24 never merge; its rows must lie in [400, 400 + 48 R), R = `replicates` (default
    generate_v2.REPLICATES; `slot_replicates` gives a dev log's). For v2 task content the log must pass
    `cluster_design_problems` (empty cells are allowed); full_set means --tasks is the whole committed scored set.
    Refusals are SystemExit."""
    from capacitybench import generate_v2 as g2
    from capacitybench import slots as S

    try:
        sl = S.load_slots(slots_path, base=g2.V2B_SLOT_BASE, n_slots=g2.N_CELLS,
                          replicates=g2.REPLICATES if replicates is None else replicates)
    except ValueError as e:
        raise SystemExit(f"refusing --slots: {e}")
    clusters = {t: S.cluster_of(t, sl) for t in tasks}
    full_set = False
    if is_v2_tasks(tasks_path):
        committed = set(_task_lines(_ROOT / V2_TASKS_DIR / "tasks.jsonl"))
        full_set = set(tasks) == committed
        probs = cluster_design_problems(tasks, sl, full_set=full_set)
        if probs:
            raise SystemExit("refusing: the v2 cluster design does not hold:\n  " + "\n  ".join(probs))
    return sl, clusters, full_set


def require_v2_logs(log_dirs, tasks, variant: int = 0, allow_extra=(), models_file=None) -> bool:
    """Gate for the other analysis scripts: when `tasks` is v2 content (every line in data/v2/tasks.jsonl), exit
    naming every log that v2_report would refuse (harness, task file, variant, a second successful log of a
    (model, mode) not named in `allow_extra`, generate config against `models_file`, default models_v2.txt).
    A file disjoint from the v2 set (v1) is not checked (the v1 scripts' own inputs); one that overlaps it
    without being an exact line subset is refused outright. Returns whether `tasks` is v2 content."""
    committed = _ROOT / V2_TASKS_DIR / "tasks.jsonl"
    if not committed.is_file():
        raise SystemExit(f"cannot decide whether {tasks} is a v2 task file: {V2_TASKS_DIR / 'tasks.jsonl'} is missing")
    if not is_v2_tasks(tasks):
        p = _locate(tasks)
        if p is not None and _task_lines(p).keys() & _task_lines(committed).keys():
            raise SystemExit(f"{tasks} is neither the v2 task set (or a subset of its lines) nor disjoint from it")
        return False
    models = load_models_file(models_file or _ROOT / V2_MODELS_FILE)
    refused = check_logs(log_dirs, variant, False, tasks, allow_extra=set(allow_extra or ()), models=models)
    if refused:
        raise SystemExit("refusing logs that are not v2 variant-{} logs for {}:\n  ".format(variant, tasks)
                         + "\n  ".join(refused))
    return True


def merge_log_dirs(per_dir: list[list[dict]]) -> list[dict]:
    """Concatenate per-directory records, refusing a (model, mode, task_id, epoch) found in two
    directories: load_samples keeps the latest log only within one directory, so a rerun saved in a
    second directory would otherwise be averaged in twice."""
    seen: dict[tuple, int] = {}
    dup: list[str] = []
    out: list[dict] = []
    for i, recs in enumerate(per_dir):
        for r in recs:
            k = (r["model"], r["mode"], r["task_id"], r["epoch"])
            if k in seen and seen[k] != i:
                dup.append(f"{k[0]} {k[1]} {k[2]} epoch {k[3]}")
            seen[k] = i
            out.append(r)
    if dup:
        raise ValueError(f"{len(dup)} samples appear in more than one LOGS directory (pass each sample once): "
                         + "; ".join(dup[:10]))
    return out


# ------------------------------------------------------------------ tier (c) blocks (Addendum 6)
# docs/tasks/02-tierc-reporting.md, registered by sha256 in docs/v2/preregistration.md Addendum 6. Only with
# --tierc-results; without it nothing here runs and nothing extra is read or imported.

TIERC_RULE = "tierc-r3"
TIERC_PROFILE = "rerank-std"  # the profile table tier (c) validated (tierc.profile_inputs reads profiles["rerank-std"])
TIERC_LOADS = (0.5, 0.8)
TIERC_FIXTURE_KEY = "_fixture"
SECONDARY_MIN_CELLS = 24  # design-coverage floor: at least half of the 48 v2b cells hold a task
R8_TOL = 1e-9
SAME = "= primary"  # a variant equal to the primary by construction (nothing excluded, nothing rescaled)
TIERC_VARIANTS = ("tierc_secondary", "tierc_rescale_s1", "tierc_rescale_s2")
RESCALE_VARIANTS = TIERC_VARIANTS[1:]
VARIANT_HOLM_HEADER = "Confirmatory family (Holm across V3-V5) (variant; not a confirmatory result):"
VARIANT_W_PREFIX = "(descriptive in this variant; not in the robustness rule) "
NO_AFFECTED = "No affected task (every GPU established, or no factor): the rescale variants equal the primary."
EXPOSURE_HEADER = "## Tier (c) GPU exposure (descriptive, exploratory; no between-agent inference)"
NOT_EVALUATED = ("missing input", "not evaluated (family incomplete)")
SIGNIFICANT = ("confirmed", "significant against prediction", "significant")
CONFIRM_MODE = {"V3": "loadtest", "V4": "oneshot", "V5": "oneshot"}
ROBUST_PREFIX = {"tierc_secondary": "secondary", "tierc_rescale_s1": "s1", "tierc_rescale_s2": "s2"}
ROBUST_COLS = (["kind", "claim", "mode", "primary_estimate", "primary_verdict"]
               + [f"{p}_{k}" for p in ROBUST_PREFIX.values() for k in ("estimate", "verdict", "label", "n_tasks", "n_cells")]
               + ["label"])
STATUS_COLS = (["gpu", "label"] + [f"{k}_{ld}" for ld in TIERC_LOADS for k in (
    "claim", "outcome3", "mean_log_ratio", "interval_lo", "interval_hi", "k_uuid", "stopped_short")] + ["factor"])
EXPOSURE_COLS = ["model", "mode", "n_answers", "n_valid", "n_not_established", "share_not_established",
                 "mean_score_not_established", "mean_score_established"]
SUBSET_TABLES = (("metrics", ["subset", "model", "mode", "metric", "n_tasks", "n_clusters", "value", "ci_lo", "ci_hi"]),
                 ("ranking", ["subset", "mode", "model", "mean_score", "rank", "rank_lo", "rank_hi", "n_clusters"]),
                 ("maxt", ["subset", "arm", "mode", "model", "n_clusters", "diff", "ci_lo", "ci_hi", "crit", "single_lo",
                           "single_hi"]),
                 ("pairwise_maxt", ["subset", "mode", "model_a", "model_b", "n_clusters", "diff", "ci_lo", "ci_hi",
                                    "crit"]),
                 ("v1_strata", ["subset", "stratum", "n", "rho", "used"]),
                 ("normalised", None), ("net_wins", None))  # None: NORM_COLS / NW_COLS, as main writes them
_LABEL_ORDER = ("robust", "robust (primary not significant)", "variant-only", "attenuated", "not robust",
                "not evaluated")
_WORST = {"not robust": 3, "attenuated": 2, "variant-only": 1}
_MISSING = object()


def tierc_registered_inputs() -> dict:
    """The registered tier (c) inputs (Addendum 5): profile file and sha256, calibration sha256, the committed
    measured file and the replay. Relative paths are resolved against the repo root."""
    from capacitybench import generate_v2 as g2
    from modal_profiling import runner, specs

    path = _ROOT / specs.TIERC_PROFILES
    nb = json.loads(path.read_text())[TIERC_PROFILE]["nonblocking_overhead_ms"]
    return {"profiles_path": path, "profiles_sha256": specs.TIERC_PROFILES_SHA256,
            "calibration_sha256": specs.TIERC_CALIBRATION_SHA256,
            "measured_path": runner.measurement_path(specs.PRIMARY_MODEL, runner.TIERC_DIR),
            "replay": {"accounting": "v2b", "max_batch": specs.TIERC_BATCH, "wait_ms": specs.TIERC_WAIT_MS,
                       "rearm_ms": g2.V2_REARM_MS, "nonblocking_ms": nb}}


def _tierc_refuse(msg: str):
    raise SystemExit(f"refusing --tierc-results: {msg}")


def _file_sha256(path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _has_key(x, key: str) -> bool:
    if isinstance(x, dict):
        return key in x or any(_has_key(v, key) for v in x.values())
    return isinstance(x, list) and any(_has_key(v, key) for v in x)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _cond_key(gpu: str, ld: float) -> str:
    return f"{gpu} load={ld}"  # tierc_analysis / rebuild_tiers.cond


def load_tierc(path, tasks: dict) -> dict:
    """The tier (c) results file, after refusals R1-R7 and R9-R12 (docs/tasks/02-tierc-reporting.md); each is a
    SystemExit starting "refusing --tierc-results:"."""
    from capacitybench import generate_v2 as g2
    from capacitybench.schema import GapModel

    p = Path(path)
    if not p.is_file():
        _tierc_refuse(f"{p.name}: file missing (R1)")
    try:
        doc = json.loads(p.read_text())
    except (ValueError, UnicodeDecodeError) as e:
        _tierc_refuse(f"{p.name} is not JSON: {e} (R1)")
    if not isinstance(doc, dict):
        _tierc_refuse(f"{p.name} is not a JSON object (R1)")
    if _has_key(doc, TIERC_FIXTURE_KEY):
        _tierc_refuse(f"{p.name} holds a `{TIERC_FIXTURE_KEY}` key: a test fixture is not a tier (c) result (R9)")
    if doc.get("rule") != TIERC_RULE:
        _tierc_refuse(f"rule is {doc.get('rule')!r}, not {TIERC_RULE!r} (R1)")

    def need(keys, ok, name):
        cur = doc
        for k in keys:
            cur = cur.get(k, _MISSING) if isinstance(cur, dict) else _MISSING
        if cur is _MISSING or not ok(cur):
            _tierc_refuse(f"required path {name} is missing or of the wrong type (R1)")
        return cur

    for k in ("profiles", "measured", "calibration"):
        need(("inputs", k, "sha256"), lambda v: isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v),
             f"inputs.{k}.sha256")
    need(("inputs", "replay"), lambda v: isinstance(v, dict), "inputs.replay")
    need(("stopped",), lambda v: isinstance(v, bool), "stopped")
    gpus = need(("claims", "gpus"), lambda v: isinstance(v, dict) and all(isinstance(s, str) for s in v.values()),
                "claims.gpus")
    if any(s not in ("established", "not_established") for s in gpus.values()):
        _tierc_refuse(f"claims.gpus {gpus} holds a label other than established / not_established (R6)")
    for g in gpus:
        for ld in TIERC_LOADS:
            c = _cond_key(g, ld)
            for k in ("claim", "outcome3"):
                need(("claims", "conditions", c, k), lambda v: isinstance(v, str), f"claims.conditions[{c}].{k}")
            need(("conditions", c, "primary", "outcome3"), lambda v: isinstance(v, str),
                 f"conditions[{c}].primary.outcome3")
            need(("conditions", c, "stopped_short"), lambda v: isinstance(v, bool), f"conditions[{c}].stopped_short")
            need(("conditions", c, "k_uuid"), lambda v: isinstance(v, int) and not isinstance(v, bool),
                 f"conditions[{c}].k_uuid")
            need(("conditions", c, "primary", "mean_log_ratio"), lambda v: v is None or _num(v),
                 f"conditions[{c}].primary.mean_log_ratio")
            need(("conditions", c, "primary", "interval"),
                 lambda v: v is None or (isinstance(v, list) and len(v) == 2 and all(_num(x) for x in v)),
                 f"conditions[{c}].primary.interval")
    need(("claims", "headline", "secondary_excludes_oracle_gpus"), lambda v: isinstance(v, list),
         "claims.headline.secondary_excludes_oracle_gpus")
    need(("sensitivity_rescale", "gpus"), lambda v: isinstance(v, dict), "sensitivity_rescale.gpus")
    for g, s in gpus.items():
        if s != "established":
            need(("sensitivity_rescale", "gpus", g),
                 lambda v: isinstance(v, dict) and "factor" in v and isinstance(v.get("loads"), dict)
                 and all(isinstance(x, dict) for x in v["loads"].values()),
                 f"sensitivity_rescale.gpus[{g}] (with factor and loads)")

    for g, s in gpus.items():
        per = [doc["claims"]["conditions"][_cond_key(g, ld)]["claim"] for ld in TIERC_LOADS]
        if (s == "established") != all(c == "established" for c in per):
            _tierc_refuse(f"claims.gpus[{g}] is {s!r} but its claims.conditions are {per}: a GPU is established "
                          "exactly when both of its conditions are (R6)")
    orphan = sorted(set(doc["sensitivity_rescale"]["gpus"]) - set(gpus))
    if orphan:
        _tierc_refuse(f"sensitivity_rescale.gpus has entries for {orphan}, which have no claim in claims.gpus: their "
                      "factors would be applied to an undefined claim (R7)")

    reg = tierc_registered_inputs()
    inp = doc["inputs"]
    if inp["profiles"]["sha256"] != reg["profiles_sha256"]:
        _tierc_refuse(f"inputs.profiles.sha256 {inp['profiles']['sha256']} is not the registered profiles sha256 "
                      f"{reg['profiles_sha256']} (R2)")
    got = _file_sha256(reg["profiles_path"]) if Path(reg["profiles_path"]).is_file() else "missing"
    if got != reg["profiles_sha256"]:
        _tierc_refuse(f"the profiles file {Path(reg['profiles_path']).name} has sha256 {got}, not the registered "
                      f"{reg['profiles_sha256']} (R3)")
    if inp["calibration"]["sha256"] != reg["calibration_sha256"]:
        _tierc_refuse(f"inputs.calibration.sha256 {inp['calibration']['sha256']} is not the registered calibration "
                      f"sha256 {reg['calibration_sha256']} (R10)")
    mp = Path(reg["measured_path"])
    got = _file_sha256(mp) if mp.is_file() else "missing (no committed measured file)"
    if got != inp["measured"]["sha256"]:
        _tierc_refuse(f"the measured file {mp.name} has sha256 {got}, not inputs.measured.sha256 "
                      f"{inp['measured']['sha256']} (R11)")
    if inp["replay"] != reg["replay"]:
        _tierc_refuse(f"inputs.replay {inp['replay']} is not the registered replay {reg['replay']} (R12)")

    std = sorted(t for t, s in tasks.items() if s.profile == TIERC_PROFILE)
    if not std:
        _tierc_refuse(f"no scored task carries the {TIERC_PROFILE} table tier (c) validated (R4)")
    prof = json.loads(Path(reg["profiles_path"]).read_text())[TIERC_PROFILE]
    gm = GapModel(**prof["gap_model"])
    for tid in std:
        t = tasks[tid]
        for g, o in sorted(t.gpus.items()):
            fg = prof["gpus"].get(g)
            if fg is None:
                _tierc_refuse(f"task {tid}: GPU {g} is absent from the registered {TIERC_PROFILE} profile (R5)")
            if dict(o.latency_ms) != {int(b): float(v) for b, v in fg["latency_ms"].items()}:
                _tierc_refuse(f"task {tid}: latency_ms of GPU {g} differs from the registered {TIERC_PROFILE} "
                              "table (R5)")
        if t.gap_model != gm:
            _tierc_refuse(f"task {tid}: gap_model differs from the registered {TIERC_PROFILE} profile (R5)")
        if t.nonblocking_overhead_ms != prof["nonblocking_overhead_ms"]:
            _tierc_refuse(f"task {tid}: nonblocking_overhead_ms {t.nonblocking_overhead_ms} is not the registered "
                          f"{prof['nonblocking_overhead_ms']} (R5)")
        if t.rearm_ms != g2.V2_REARM_MS:
            _tierc_refuse(f"task {tid}: rearm_ms {t.rearm_ms} is not V2_REARM_MS {g2.V2_REARM_MS} (R5)")
    want = sorted(g for g, s in gpus.items() if s != "established")
    have = doc["claims"]["headline"]["secondary_excludes_oracle_gpus"]
    if have != want:
        _tierc_refuse(f"claims.headline.secondary_excludes_oracle_gpus {have} disagrees with the not-established "
                      f"GPUs of claims.gpus {want} (R6)")
    for g in want:
        e = doc["sensitivity_rescale"]["gpus"][g]
        for f in [e["factor"]] + [x.get("factor") for x in e["loads"].values()]:
            if f is not None and not (_num(f) and math.isfinite(f) and f > 0):
                _tierc_refuse(f"GPU {g}: factor {f!r} is not a finite number > 0 (R7)")
    return doc


def _g(x) -> str:
    return "n/a" if x is None else f"{x:g}"


def _rescale_text(entry: dict) -> str:
    """A not-established GPU's report-only rescale (R15): its factor and, per load, the elasticity and factor."""
    parts = []
    for ld in TIERC_LOADS:
        x = entry["loads"].get(str(ld))
        if x is None:
            parts.append(f"load {ld:g}: no estimate")
        elif x.get("factor") is None:
            parts.append(f"load {ld:g}: factor n/a (elasticity {_g(x.get('elasticity'))} ≤ 0)")
        else:
            parts.append(f"load {ld:g}: elasticity {_g(x.get('elasticity'))}, factor {x['factor']:g}")
    head = "no factor (no testable load)" if entry["factor"] is None else f"factor {entry['factor']:g}"
    return f"{head} ({'; '.join(parts)})"


def gpu_status(doc: dict, tasks: dict) -> list[dict]:
    """One row per GPU in claims.gpus or in any scored task's gpus, sorted: its label (established; inconclusive
    (counted as not established); not established: <reasons>; not established: not in tier (c)), its per-load
    outcome, mean log r, 90% interval, k_uuid and stopped_short, its rescale factor, and its report line."""
    claims, conds = doc["claims"], doc["conditions"]
    resc = doc["sensitivity_rescale"]["gpus"]
    rows = []
    for g in sorted(set(claims["gpus"]) | {g for t in tasks.values() for g in t.gpus}):
        if g not in claims["gpus"]:
            rows.append(dict(gpu=g, label="not established: not in tier (c)",
                             line=f"  {g}: not established: not in tier (c)"))
            continue
        row, per, reasons = dict(gpu=g), [], []
        for ld in TIERC_LOADS:
            c = _cond_key(g, ld)
            cc, cond = claims["conditions"][c], conds[c]
            pr = cond["primary"]
            if cc["claim"] != "established":
                reasons.append("stopped short" if cond["stopped_short"] else cc["outcome3"].replace("_", " "))
            m, iv = pr["mean_log_ratio"], pr["interval"]
            row.update({f"claim_{ld}": cc["claim"], f"outcome3_{ld}": pr["outcome3"], f"mean_log_ratio_{ld}": m,
                        f"interval_lo_{ld}": iv[0] if iv else None, f"interval_hi_{ld}": iv[1] if iv else None,
                        f"k_uuid_{ld}": cond["k_uuid"], f"stopped_short_{ld}": cond["stopped_short"]})
            per.append(f"load {ld:g}: {pr['outcome3']}, "
                       + ("mean log r n/a (k = 0)" if m is None else f"mean log r {m:+.3f}") + ", "
                       + (f"interval n/a (not testable: {pr.get('reason')})" if iv is None
                          else f"90% interval [{iv[0]:+.3f}, {iv[1]:+.3f}]")
                       + f", k_uuid {cond['k_uuid']}, stopped_short {cond['stopped_short']}")
        if claims["gpus"][g] == "established":
            label = "established"
        elif all(r == "inconclusive" for r in reasons):
            label = "inconclusive (counted as not established)"
        else:
            label = "not established: " + ", ".join(dict.fromkeys(reasons))
        entry = resc.get(g) if label != "established" else None
        row.update(label=label, factor=entry["factor"] if entry else None)
        row["line"] = (f"  {g}: {label}" + (" (unresolved, not a failure of the mechanism)" if label.startswith(
            "inconclusive") else "") + "; " + "; ".join(per) + (f"; rescale: {_rescale_text(entry)}" if entry else ""))
        rows.append(row)
    return rows


def secondary_ids(tasks: dict, status: dict) -> set[str]:
    """The pre-registered secondary (Addendum 5 G2, ruling (a)): every task, whatever its profile, whose oracle GPU
    is labelled established. A task property, so the same set for every model, mode and baseline."""
    return {t for t, s in tasks.items() if s.oracle is not None and status.get(s.oracle.config.gpu) == "established"}


def secondary_floor_ok(task_ids, slots: dict) -> tuple[bool, int]:
    """(computed, n_cells): a variant is computed only if its tasks cover >= SECONDARY_MIN_CELLS of the v2b cells."""
    k = len({slots[t] for t in task_ids if t in slots})
    return k >= SECONDARY_MIN_CELLS, k


def _below_floor(n_tasks: int, n_cells: int) -> str:
    return f"not computed ({n_tasks} tasks in {n_cells} cells, below the floor of {SECONDARY_MIN_CELLS} cells)"


def rescale_factors(doc: dict) -> dict[str, float]:
    """{GPU: factor} for every not-established GPU with a non-null factor (R15)."""
    return {g: e["factor"] for g, e in doc["sensitivity_rescale"]["gpus"].items()
            if doc["claims"]["gpus"].get(g) != "established" and e["factor"] is not None}


def rescale_tasks(tasks: dict, factors: dict) -> tuple[dict, list[str]]:
    """(tasks with rescaled tables, affected ids), in memory (ruling (b)): on every rerank-std task, each GPU g in
    `factors` gets latency_ms[b] x factor. Everything else (gap model, re-arm, nb, targets, seeds, prices, cold
    starts, oracle) is unchanged; the input TaskSpecs are not modified."""
    out, affected = dict(tasks), []
    for tid in sorted(tasks):
        t = tasks[tid]
        if t.profile != TIERC_PROFILE or not set(t.gpus) & set(factors):
            continue
        gpus = {g: o.model_copy(update={"latency_ms": {b: v * factors[g] for b, v in o.latency_ms.items()}})
                if g in factors else o for g, o in t.gpus.items()}
        out[tid] = t.model_copy(update={"gpus": gpus})
        affected.append(tid)
    return out, affected


def _regrade_answer(row: dict) -> str | None:
    if row["model"].startswith("baseline:"):
        return json.dumps({"config": json.loads(row["config"])}) if row.get("config") else None
    return None if row.get("errored") else row.get("answer")


def regrade_rows(rows: list[dict], tasks: dict, affected, oracle_cost: bool = False) -> list[dict]:
    """Rows in order; each on an `affected` task re-graded with grade.grade on tasks[task_id] (fixed answers,
    cached by task and answer): score, passed, valid, efficiency, mean_cost_usd, viol_*, overclaim and, with
    `oracle_cost`, oracle_cost_usd from the task's oracle. Errored or missing answers score 0, valid false (R25)."""
    aff, cache, out = set(affected), {}, []
    for r in rows:
        if r["task_id"] not in aff:
            out.append(r)
            continue
        ans = _regrade_answer(r)
        if ans is None:
            out.append(dict(r, score=0.0, passed=False, valid=False))
            continue
        key = (r["task_id"], ans)
        if key not in cache:
            cache[key] = G.grade(tasks[r["task_id"]], ans)
        g = cache[key]
        upd = dict(score=g.score, passed=g.passed, valid=g.valid, efficiency=g.efficiency,
                   mean_cost_usd=g.mean_cost_usd, overclaim=g.overclaim,
                   **{f"viol_{k}": g.violations.get(k, 0) for k in report.VIOLS})
        if oracle_cost:
            upd["oracle_cost_usd"] = tasks[r["task_id"]].oracle.heldout_cost_usd
        out.append(dict(r, **upd))
    return out


def factor_one_check(rows: list[dict], tasks: dict, affected) -> None:
    """R8, the drift guard: every row on an affected task, re-graded on the unrescaled task, reproduces its logged
    score within R8_TOL."""
    aff = set(affected)
    for a, b in zip(rows, regrade_rows(rows, tasks, affected)):
        if a["task_id"] in aff and not abs(float(b["score"]) - float(a["score"])) <= R8_TOL:  # NaN refuses
            arm = a["model"] if a["model"].startswith("baseline:") else f"{a['model']} {a['mode']}"
            _tierc_refuse(f"re-grading task {a['task_id']} ({arm}, epoch {a['epoch']}) at factor 1 gives score "
                          f"{float(b['score'])!r}, not its logged {float(a['score'])!r} (R8)")


def resolve_rescaled(tasks: dict, affected, workers: int) -> tuple[dict, list[str]]:
    """S2 (oracles re-solved as analysis/sensitivity.py re-solves them): ({task: re-solved oracle}, dropped ids).
    sensitivity.solve_all at overhead 0 (an identity on the tables) runs oracle.solve(task, workers=1) per task in a
    Pool(workers), exhaustive when per_item_non_increasing fails, and validates on the validation seeds; a task with
    no passing config or < MIN_VALIDATION_PASSES is dropped."""
    import sensitivity

    solved = sensitivity.solve_all([tasks[t] for t in affected], 0.0, workers, shift=False, validate=True)
    ok = set(sensitivity.feasible_ids(solved))
    return {t: solved[t]["oracle"] for t in affected if t in ok}, sorted(t for t in affected if t not in ok)


def _direction(est, verdict: str) -> int:
    if verdict == "confirmed":
        return 1
    if verdict == "significant against prediction":
        return -1
    return 0 if est is None or est != est or est == 0 else (1 if est > 0 else -1)


def variant_label(primary: tuple, variant) -> str:
    """Block 4's label of one variant of a claim; primary and variant are (estimate, verdict), the variant may also
    be SAME (equal by construction) or None (not computed)."""
    pe, pv = primary
    if pv in NOT_EVALUATED or variant is None:
        return "not evaluated"
    if variant == SAME:
        return SAME
    ve, vv = variant
    if vv in NOT_EVALUATED:
        return "not evaluated"
    vsig = vv in SIGNIFICANT
    if pv in SIGNIFICANT:
        if (ve is not None and pe is not None and ve * pe < 0) or (vsig and _direction(ve, vv) != _direction(pe, pv)):
            return "not robust"
        return "robust" if vsig else "attenuated"
    return "variant-only" if vsig else "robust (primary not significant)"


def claim_label(primary_verdict: str, labels: list[str]) -> str:
    """The worst variant label (not robust > attenuated > variant-only > robust); not evaluated variants do not enter."""
    ev = [lb for lb in labels if lb != "not evaluated"]
    if primary_verdict in NOT_EVALUATED or not ev:
        return "not evaluated"
    worst = max(ev, key=lambda lb: _WORST.get(lb, 0))
    if worst in _WORST:
        return worst
    return "robust" if primary_verdict in SIGNIFICANT else "robust (primary not significant)"


def robustness_rows(claims: list[dict], counts: dict) -> list[dict]:
    """One tierc_robustness.csv row per claim. A claim has kind, claim, mode, primary = (estimate, verdict) and, per
    variant in TIERC_VARIANTS, (estimate, verdict), SAME or None; counts maps a variant to (n_tasks, n_cells)."""
    rows = []
    for c in claims:
        pe, pv = c["primary"]
        row = dict(kind=c["kind"], claim=c["claim"], mode=c["mode"], primary_estimate=pe, primary_verdict=pv)
        labels = []
        for v, p in ROBUST_PREFIX.items():
            x = c.get(v)
            lab = variant_label(c["primary"], x)
            est, verdict = (pe, SAME) if x == SAME else (None, "not computed") if x is None else x
            row.update({f"{p}_estimate": est, f"{p}_verdict": verdict, f"{p}_label": lab,
                        f"{p}_n_tasks": counts[v][0], f"{p}_n_cells": counts[v][1]})
            labels.append(lab)
        row["label"] = claim_label(pv, labels)
        rows.append(row)
    return rows


def ordering_rows(primary: list[dict], variants: dict) -> list[dict]:
    """Ordering claims for robustness_rows: each primary pairwise max-T row whose interval excludes 0, oriented so
    the claim is "<better> > <worse>"; per variant its oriented diff, "significant" when its interval excludes 0
    ("missing input" without the pair), or the variant's SAME / None."""
    claims = []
    for r in primary:
        if not (r["ci_lo"] > 0 or r["ci_hi"] < 0):
            continue
        sgn = 1.0 if r["diff"] > 0 else -1.0
        a, b = (r["model_a"], r["model_b"]) if sgn > 0 else (r["model_b"], r["model_a"])
        c = dict(kind="ordering", claim=f"{a} > {b}", mode=r["mode"], primary=(sgn * r["diff"], "significant"))
        for v, rows in variants.items():
            if rows is None or rows == SAME:
                c[v] = rows
                continue
            m = next((x for x in rows if (x["mode"], x["model_a"], x["model_b"]) == (r["mode"], r["model_a"],
                                                                                      r["model_b"])), None)
            c[v] = ((None, "missing input") if m is None or math.isnan(m["diff"]) else
                    (sgn * m["diff"], "significant" if (m["ci_lo"] > 0 or m["ci_hi"] < 0) else "not significant"))
        claims.append(c)
    return claims


def ranking_agreement(primary: list[dict], variant: list[dict]) -> dict:
    """Descriptive, per mode: (Kendall tau-a between the primary and variant orderings by mean score, the largest
    absolute shift of the `rank` column) over the models both rankings hold."""
    out = {}
    for mode in sorted({r["mode"] for r in primary}):
        p = {r["model"]: r for r in primary if r["mode"] == mode}
        v = {r["model"]: r for r in variant if r["mode"] == mode}
        ms = sorted(set(p) & set(v))
        if ms:
            tau = kendall_tau(np.array([p[m]["mean_score"] for m in ms]), np.array([v[m]["mean_score"] for m in ms]))
            out[mode] = (float(tau), max(abs(int(p[m]["rank"]) - int(v[m]["rank"])) for m in ms))
    return out


def exposure_rows(records: list[dict], base: list[dict], tasks: dict, status: dict) -> list[dict]:
    """Block 5 (descriptive): per (model, mode) of the registered records, then per baseline, the share of valid
    answers whose chosen GPU is not established and the mean primary score split by it. Errored, missing and
    unparseable answers count in n_answers only."""
    def gpu_of(r):  # one validity rule for LLM answers and baseline configs: the answer the re-grade grades
        ans = _regrade_answer(r)
        if ans is None:
            return None
        try:
            return G.parse_answer(ans, tasks[r["task_id"]]).config.gpu
        except G.AnswerError:
            return None

    llm = [r for r in records if not r["model"].startswith("baseline:")]
    rows = []
    for model, mode in sorted({(r["model"], r["mode"]) for r in llm}) + sorted({(r["model"], r["mode"]) for r in base}):
        rs = [r for r in llm + base if r["model"] == model and r["mode"] == mode]
        valid = [(g, float(r["score"])) for r in rs if (g := gpu_of(r)) is not None]
        ne = [s for g, s in valid if status.get(g) != "established"]
        es = [s for g, s in valid if status.get(g) == "established"]
        rows.append(dict(model=model, mode=mode, n_answers=len(rs), n_valid=len(valid), n_not_established=len(ne),
                         share_not_established=len(ne) / len(valid) if valid else float("nan"),
                         mean_score_not_established=float(np.mean(ne)) if ne else float("nan"),
                         mean_score_established=float(np.mean(es)) if es else float("nan")))
    return rows


def tierc_prepare(path, tasks: dict, records: list[dict], base: list[dict]) -> dict:
    """Every tier (c) refusal, before anything is written: load_tierc (R1-R7, R9-R12), then the factor-1 re-grade
    (R8) of the registered records and baseline rows on the affected tasks."""
    doc = load_tierc(path, tasks)
    reg = tierc_registered_inputs()
    rows = gpu_status(doc, tasks)
    factors = rescale_factors(doc)
    rescaled, affected = rescale_tasks(tasks, factors)
    factor_one_check(records + base, tasks, affected)
    return dict(doc=doc, reg=reg, rows=rows, status={r["gpu"]: r["label"] for r in rows}, factors=factors,
                rescaled=rescaled, affected=affected, name=Path(path).name, sha256=_file_sha256(path),
                measured_sha256=_file_sha256(reg["measured_path"]))


def _conf_text(confirm: dict, h: str) -> str:
    ok, complete, adj = _holm_family(confirm, CONFIRMATORY)
    v = confirmatory_verdicts(confirm)[h]
    if h not in ok:
        return f"verdict={v}"
    est, p = ok[h]
    return f"estimate={est:+.3f} raw p={p:.4f} Holm p=" + (f"{adj[h]:.4f}" if complete else "n/a") + f" verdict={v}"


def _conf_entry(confirm: dict, h: str) -> tuple:
    e = confirm[h]
    return (None if e is None else e[0], confirmatory_verdicts(confirm)[h])


def tierc_section(tc: dict, out: Path, records, base, srows, sens, tasks, clusters, sl, primary: dict, kw: dict,
                  workers: int) -> list[str]:
    """Blocks 1-5 of the tier (c) section (appended to report_output.txt) and the tierc_* CSVs. `primary` is the
    build_headlines result on all tasks; `kw` the arguments every subset passes to build_headlines (V3 comparator,
    shortcut family and F* from the primary). Nothing here refuses."""
    doc, status, rows = tc["doc"], tc["status"], tc["rows"]
    reg = tc["reg"]
    stop = doc.get("stop")
    keep = secondary_ids(tasks, status)
    excl = sorted(set(tasks) - keep)
    per_profile = {p: sum(tasks[t].profile == p for t in excl) for p in sorted({t.profile for t in tasks.values()})}
    ne = [r["gpu"] for r in rows if r["label"] != "established"]
    L = ["", "## Tier (c) validation status (Addendum 6)",
         f"Results file {tc['name']}: sha256 {tc['sha256']}; rule {doc['rule']}; stopped {doc['stopped']}; stop: "
         + ("none" if not stop else str(stop.get("reason", stop) if isinstance(stop, dict) else stop)),
         f"Measured file {Path(reg['measured_path']).name}: sha256 {tc['measured_sha256']} (inputs.measured.sha256 "
         f"{doc['inputs']['measured']['sha256']})",
         f"Calibration sha256 {doc['inputs']['calibration']['sha256']} (registered {reg['calibration_sha256']}); "
         f"profiles {Path(reg['profiles_path']).name} sha256 {doc['inputs']['profiles']['sha256']} (registered "
         f"{reg['profiles_sha256']})",
         "GPU labels (Addendum 5 G2; a GPU with no tier (c) claim is not established); per load: outcome, mean log r, "
         "90% interval, k_uuid, stopped_short; a not-established GPU also shows its report-only rescale (R15):"]
    L += [r["line"] for r in rows]
    L.append(f"Secondary excludes oracle GPUs: {', '.join(ne) or 'none'}; {len(excl)} tasks excluded ("
             + ", ".join(f"{p}: {n}" for p, n in per_profile.items()) + "): " + (", ".join(excl) or "none"))

    heads: dict = {}
    counts: dict = {}
    tables: dict = {name: [] for name, _ in SUBSET_TABLES}

    def collect(v, h, rec):
        heads[v] = h
        tables["metrics"].extend(metric_rows(rec, clusters, v))
        for name, _ in SUBSET_TABLES[1:]:
            tables[name].extend(dict(subset=v, **r) for r in h.get(name, []))

    def cells(ids):
        return secondary_floor_ok(ids, sl)

    _ok_all, k_all = cells(tasks)
    # Block 2: the pre-registered secondary
    ok, k = cells(keep)
    counts["tierc_secondary"] = (len(keep), k)
    L += ["", f"## Headlines: tierc_secondary ({len(keep)} tasks in {k} cells); pre-registered secondary (Addendum 5 "
              "G2), never the headline",
          "Estimand: tasks whose oracle GPU type passed tier (c) on rerank-std; excluded by oracle GPU across profiles "
          "(ruling (a): doubt about a GPU transfers across profiles), the same tasks for every model, mode and "
          "baseline. Kept tasks of other profiles are not validated by tier (c) either."]
    if not excl:
        L.append("Every oracle GPU is established: the secondary equals the primary.")
        heads["tierc_secondary"], counts["tierc_secondary"] = SAME, (len(tasks), k_all)
    elif not ok:
        L.append(_below_floor(len(keep), k))
        heads["tierc_secondary"] = None
    else:
        rec, bs, sr, se = _subset(records, base, srows, sens, keep)
        h = build_headlines(rec, bs, sr, clusters, se, variant="tierc_secondary", **kw)
        L += h["lines"]
        collect("tierc_secondary", h, rec)

    # Block 3: the report-only rescale variants (R15), fixed answers
    affected, rescaled = tc["affected"], tc["rescaled"]
    gl = []
    for g in ne:
        e = doc["sensitivity_rescale"]["gpus"].get(g)
        if e is None:
            continue
        n_aff = sum(g in tasks[t].gpus for t in affected) if g in tc["factors"] else 0
        gl.append(f"Not rescaled: {g}: no factor (no testable load)" if e["factor"] is None else
                  f"Rescaled GPU {g}: {_rescale_text(e)}; {n_aff} affected {TIERC_PROFILE} tasks")
    scope = (f"Only {TIERC_PROFILE} tables change (ruling (b): a measured magnitude does not transfer across profiles); "
             "gap model, re-arm, non-blocking overhead, targets, seeds, prices and cold starts unchanged; answers and "
             "baseline configs held fixed; V3 comparator from the primary; V1 and V2 not recomputed; the normalised and net-win rows against the shortcut family are not printed.")
    s1_head = "report-only sensitivity (R15), fixed oracle"
    s2_head = "report-only sensitivity (R15), re-solved oracle"
    if not affected:
        for v, head in zip(RESCALE_VARIANTS, (s1_head, s2_head)):
            L += ["", f"## Headlines: {v} ({len(tasks)} tasks in {k_all} cells); {head}", *gl, NO_AFFECTED]
            heads[v], counts[v] = SAME, (len(tasks), k_all)
    else:
        n = len(records)
        s1 = regrade_rows(records + base, rescaled, affected)
        counts["tierc_rescale_s1"] = (len(tasks), k_all)
        L += ["", f"## Headlines: tierc_rescale_s1 ({len(tasks)} tasks in {k_all} cells); {s1_head}", scope, *gl]
        h = build_headlines(s1[:n], s1[n:], [], clusters, None, variant="tierc_rescale_s1", **kw)
        L += h["lines"]
        collect("tierc_rescale_s1", h, s1[:n])
        oracles, dropped = resolve_rescaled(rescaled, affected, workers)
        keep2 = set(tasks) - set(dropped)
        import sensitivity

        s2_tasks = {t: sensitivity.with_oracle(rescaled[t], o) for t, o in oracles.items()}
        s2 = regrade_rows([r for r in records + base if r["task_id"] in keep2], s2_tasks, list(s2_tasks),
                          oracle_cost=True)
        ok2, k2 = cells(keep2)
        counts["tierc_rescale_s2"] = (len(keep2), k2)
        L += ["", f"## Headlines: tierc_rescale_s2 ({len(keep2)} tasks in {k2} cells); {s2_head}", scope, *gl,
              f"S2 dropped {len(dropped)} tasks (no passing config or < 4 of 5 validation passes): "
              + (", ".join(dropped) or "none")
              + " (the tasks most sensitive to the rescale, dropped for every arm; S1 keeps them)"]
        if not ok2:
            L.append(_below_floor(len(keep2), k2))
            heads["tierc_rescale_s2"] = None
        else:
            rec2 = [r for r in s2 if not r["model"].startswith("baseline:")]
            h = build_headlines(rec2, [r for r in s2 if r["model"].startswith("baseline:")], [], clusters, None,
                                variant="tierc_rescale_s2", **kw)
            L += h["lines"]
            collect("tierc_rescale_s2", h, rec2)

    # Block 4: robustness of V3-V5 and the primary model orderings
    def as_variant(v, key):
        x = heads[v]
        return x if not isinstance(x, dict) else x.get(key, [])

    pconf = primary["confirm"]
    claims = []
    for hyp, _side in CONFIRMATORY:
        c = dict(kind="confirmatory", claim=hyp, mode=CONFIRM_MODE[hyp], primary=_conf_entry(pconf, hyp))
        for v in TIERC_VARIANTS:
            x = heads[v]
            c[v] = _conf_entry(x["confirm"], hyp) if isinstance(x, dict) else x
        claims.append(c)
    n_conf = len(claims)
    claims += ordering_rows(primary.get("pairwise_maxt", []), {v: as_variant(v, "pairwise_maxt") for v in TIERC_VARIANTS})
    rrows = robustness_rows(claims, counts)
    L += ["", "## Tier (c) robustness (Addendum 6); the headline is the primary verdict in every case",
          "Per claim and variant: robust, attenuated (significance lost, same sign; never 'not robust' on that alone), "
          "not robust (sign change or significant the other way; only for a significant primary), variant-only (never "
          "support), robust (primary not significant), = primary (equal by construction), not evaluated. The variant "
          "Holm families are concordance checks, not confirmatory results."]
    for c, r in zip(claims, rrows):
        if r["kind"] == "confirmatory":
            head = f"  {r['claim']} ({r['mode']}): primary {_conf_text(pconf, r['claim'])}"
        else:
            head = f"  ordering {r['mode']}: {r['claim']}: primary diff={r['primary_estimate']:+.3f} (interval excludes 0)"
        parts = []
        for v, p in ROBUST_PREFIX.items():
            x = heads[v]
            if r["kind"] == "confirmatory" and isinstance(x, dict):
                desc = _conf_text(x["confirm"], r["claim"])
            elif isinstance(c[v], tuple):
                desc = (f"diff={_fmt3(c[v][0])} {c[v][1]}" if r["kind"] == "ordering" else f"verdict={c[v][1]}")
            else:
                desc = r[f"{p}_verdict"]
            parts.append(f"{v}: {desc} [{r[f'{p}_label']}; {r[f'{p}_n_tasks']} tasks in {r[f'{p}_n_cells']} cells]")
        L.append(head + " | " + " | ".join(parts) + f" => {r['label']}")
    for v in TIERC_VARIANTS:
        x = heads[v]
        if not isinstance(x, dict):
            L.append(f"  Kendall tau-a and largest rank shift, primary vs {v} (descriptive): "
                     + ("= primary" if x == SAME else "not computed"))
            continue
        agree = ranking_agreement(primary.get("ranking", []), x.get("ranking", []))
        L.append(f"  Kendall tau-a and largest rank shift, primary vs {v} (descriptive): "
                 + ("; ".join(f"{m} tau-a={t:.3f} shift={s}" for m, (t, s) in agree.items()) or "n/a"))
    tally = {lb: sum(r["label"] == lb for r in rrows) for lb in _LABEL_ORDER}
    name = lambda r: r["claim"] if r["kind"] == "confirmatory" else f"{r['mode']} {r['claim']}"  # noqa: E731
    L.append("Tier (c) robustness: " + (", ".join(f"{lb} {n}" for lb, n in tally.items() if n) or "no claims")
             + f" over {n_conf} confirmatory verdicts and {len(rrows) - n_conf} primary orderings; not robust: "
             + (", ".join(name(r) for r in rrows if r["label"] == "not robust") or "none") + "; attenuated: "
             + (", ".join(name(r) for r in rrows if r["label"] == "attenuated") or "none"))

    # Block 5: GPU exposure (descriptive)
    erows = exposure_rows(records, base, tasks, status)
    L += ["", EXPOSURE_HEADER,
          "Not a subset analysis: this table enters no test and supports no comparison between agents. Share of valid "
          "answers whose chosen GPU is not established; mean primary scores split by that indicator (no intervals)."]
    f3 = lambda x: "n/a" if math.isnan(x) else f"{x:.3f}"  # noqa: E731
    L += [f"  {r['model']} {r['mode']}: n_answers={r['n_answers']} n_valid={r['n_valid']} not established="
          f"{r['n_not_established']} (share {f3(r['share_not_established'])}); mean score not established="
          f"{f3(r['mean_score_not_established'])} established={f3(r['mean_score_established'])}"
          for r in erows]

    _write(out / "tierc_status.csv", STATUS_COLS, rows)
    _write(out / "tierc_robustness.csv", ROBUST_COLS, rrows)
    _write(out / "tierc_exposure.csv", EXPOSURE_COLS, erows)
    for name_, cols in SUBSET_TABLES:
        cols = cols or (NORM_COLS if name_ == "normalised" else NW_COLS)
        _write(out / f"tierc_{name_}.csv", cols, tables[name_])
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--tasks", default="data/v2/tasks.jsonl")
    ap.add_argument("--baselines", default=None, help="search-baseline CSV (optional; no baseline rows if omitted)")
    ap.add_argument("--out", default="results/v2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--slots", required=True, help="data/v2/generation_log.jsonl: slot clusters (required)")
    ap.add_argument("--sens-pertask", default=None,
                    help="per-task sensitivity CSV written by sensitivity.py (pertask*.csv), for V2; must exist if given "
                         "(omitted: V2, which is exploratory, is reported n/a)")
    ap.add_argument("--variant", type=int, default=0, help="prompt variant every log must carry (default 0)")
    ap.add_argument("--allow-v1-logs", action="store_true",
                    help="also accept v1-harness logs (inspect_task.py) as variant 0: rehearsal on v1 logs only")
    ap.add_argument("--prices", default=None, help='JSON {model: {"input_per_mtok": x, "output_per_mtok": y}}; dollars only if given')
    ap.add_argument("--allow-extra-log", action="append", default=[], metavar="FILE",
                    help="file name of a rerun log accepted as a second successful log of its (model, mode); repeatable; "
                         "each use is a Deviations row")
    ap.add_argument("--epochs", type=int, default=3, help="epochs every admitted (model, mode) must cover (default 3)")
    ap.add_argument("--models-file", default=None,
                    help="models file: generate configs the logs must match and the REGISTERED family "
                         "(default models_v2.txt; not checked with --allow-v1-logs)")
    ap.add_argument("--reps", type=int, default=report.N_BOOT,
                    help="bootstrap replicates (V1 CI, max-T intervals and rank sets; the sign-flip test is exact)")
    ap.add_argument("--tierc-results", default=None, metavar="PATH",
                    help="tier (c) results JSON: appends the Addendum 6 blocks and the tierc_* CSVs (optional)")
    a = ap.parse_args(argv)
    if a.workers > slack.MAX_WORKERS:
        ap.error(f"at most {slack.MAX_WORKERS} workers (shared machine)")
    if a.sens_pertask and not Path(a.sens_pertask).exists():
        ap.error(f"--sens-pertask file not found: {a.sens_pertask}")
    mfile = a.models_file or (None if a.allow_v1_logs else _ROOT / V2_MODELS_FILE)
    models = load_models_file(mfile) if mfile else None
    refused = check_logs(a.logs, a.variant, a.allow_v1_logs, a.tasks, allow_extra=set(a.allow_extra_log), models=models)
    if refused:
        raise SystemExit("refusing logs that are not v2 variant-{} logs:\n  ".format(a.variant) + "\n  ".join(refused))
    from _logs import load_samples

    tasks = {t.task_id: t for t in (TaskSpec.model_validate_json(ln)
                                    for ln in Path(a.tasks).read_text().splitlines() if ln.strip())}
    sl, clusters, full_set = v2_cluster_map(a.slots, tasks, a.tasks)
    skipped: list = []
    try:
        records = merge_log_dirs([load_samples(d, skipped_logs=skipped) for d in a.logs])
    except ValueError as e:
        ap.error(str(e))
    if skipped:
        print("incomplete logs skipped (model, mode, status):", skipped, file=sys.stderr)
    v2c = is_v2_tasks(a.tasks)
    records, adm = admit_v2(records, sorted(tasks), a.variant, v2c, a.epochs)  # variant 0: on the full 96-task run
    records = [r for r in records if r["task_id"] in tasks]
    admitted = {(r["model"], r["mode"]) for r in adm if r["admitted"]}
    records, sec_records = split_family(records, models["registered"] if models else [])
    brows: list[dict] = []
    if a.baselines:
        with open(a.baselines, newline="") as f:
            brows = filter_baseline_delta([r for r in csv.DictReader(f) if r["task_id"] in tasks], _delta_star())
    base = baseline_records(brows)
    sens = None
    if a.sens_pertask:
        with open(a.sens_pertask, newline="") as f:
            sens = [r for r in csv.DictReader(f) if r["task_id"] in tasks and (r["model"], r["mode"]) in admitted]
    prices = json.loads(Path(a.prices).read_text()) if a.prices else None
    tc = tierc_prepare(a.tierc_results, tasks, records, base) if a.tierc_results else None  # refusals: nothing written
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # F1-F3: the shortcut-family table and Gamma, from baseline rows and the task file only (no model log)
    fam_scores, fam_src, fam_missing = resolve_family(base, taskfile_scores(tasks), sorted(tasks), tasks=tasks, cells=sl)
    gate = gate_report(fam_scores, fam_missing, clusters, sorted(tasks), sources=fam_src)
    _write(out / "baseline_family.csv", ["member", "role", "source", "in_gate", "status", "n_tasks", "mean_score"],
           gate["rows"] + outside_gate_rows(base, tasks))

    rows = clustered_summary(report.summarize(records, base), records + base, clusters)
    _write(out / "summary.csv", SUMMARY_COLS_V2, rows)
    _write(out / "paired_diffs.csv", DIFF_COLS_V2, clustered_paired(records + base, clusters))
    _write(out / "baselines.csv", ["baseline", "n_tasks", "n_clusters", "mean_score", "ci_lo", "ci_hi", "boot_ci_lo", "boot_ci_hi"],
           baseline_summary(brows, clusters))
    _write(out / "admission.csv", ["model", "mode", "n_expected", "n_present", "n_infra_errors", "n_model_errors",
                                   "infra_error_rate", "admitted", "reason"], adm)
    _write(out / "secondary_models.csv", SECONDARY_COLS, secondary_rows(sec_records, base, clusters))
    _write(out / "headroom.csv", ["model", "oneshot", "loadtest", "gain", "headroom_gain", "n_tasks"], headroom_rows(records))
    _write(out / "stability.csv", ["mode", "k", "stability"],
           stability_rows(records, ks=stability_ks(len(set(clusters.values())))))
    _write(out / "dev_percentile.csv", ["model", "mode", "task_id", "epoch", "passed", "dev_lt", "dev_eq", "dev_midrank"],
           dev_percentile_rows(records + base, tasks))
    srows = slack.slack_rows(records, tasks, a.workers)
    _write(out / "slack.csv", slack.COLS, srows)
    _write(out / "tokens.csv", ["model", "mode", "n_samples", "input_tokens", "output_tokens", "reasoning_tokens",
                                "cache_read_tokens", "cache_write_tokens", "mean_input_per_sample", "mean_output_per_sample", "cost_usd"], load_token_rows(a.logs, prices))

    weak = {t.task_id for t in tasks.values() if t.oracle is not None and t.oracle.heldout_passes < 4}
    subsets = [("all", set(tasks))]
    if weak:
        subsets.append(("without_weak_oracle", set(tasks) - weak))
    L = ["# CapacityBench v2 report (the V3-V5 verdicts are computed in code by the registered decision rule)",
         f"Inference unit: slot cluster ({len(set(clusters.values()))} clusters over {len(tasks)} tasks); "
         "primary intervals are t-intervals over cluster means; V2-V5 also print the exact slot-cluster sign-flip p "
         "(task-bootstrap intervals only in the CSV boot_* columns).",
         "Registered family (max-T, Holm, V1, V6, V7, stability): "
         + (", ".join(models["registered"]) if models and models["registered"] else "every model in the logs")
         + "; secondary models (descriptive only, secondary_models.csv): "
         + (", ".join(sorted({r["model"] for r in sec_records})) or "none"),
         f"Prompt variant: {a.variant}" + (" (v1-harness logs accepted: rehearsal only, not a v2 result)"
                                          if a.allow_v1_logs else ""),
         "Incomplete logs skipped (model, mode, status): "
         + ("; ".join(f"{m} {md} {st}" for m, md, st in skipped) or "none"),
         "Extra logs allowed (--allow-extra-log): " + (", ".join(sorted(a.allow_extra_log)) or "none"),
         f"Admission (full coverage of {len(tasks)} tasks x {a.epochs} epochs; infrastructure errors <= {INFRA_ERROR_CAP:.0%}): "
         + ("; ".join(f"{r['model']} {r['mode']} EXCLUDED ({r['reason']})" for r in adm if not r["admitted"]) or "all admitted")
         + "; " + (", ".join(f"{r['model']} {r['mode']} {r['n_infra_errors']} infra / {r['n_model_errors']} model errors"
                             for r in adm if r["n_infra_errors"] or r["n_model_errors"]) or "no errored samples"), ""]
    L += gate["lines"] + ["Outside the gate (reported only): " + ("; ".join(
        f"{r['member']} [{r['role']}] {r['mean_score']:.3f}" for r in outside_gate_rows(base, tasks) if r["n_tasks"])
        or "no rows"), ""]
    for r in rows:
        L.append(f"{r['model']} / {r['mode']}: n={r['n']} score={_fmt(r['mean_score'])} "
                 f"[{_fmt(r['score_ci_lo'])}, {_fmt(r['score_ci_hi'])}] pass={_fmt(r['pass_rate'])}")
    metrics, ranking, maxt, strata, pmaxt, norm, nws = [], [], [], [], [], [], []
    arm3 = v3_comparator(base)  # registered: chosen once, on the whole --tasks set, from baseline rows only
    kw = dict(v1_reps=a.reps, maxt_reps=a.reps, boot_reps=a.reps, v3_arm=arm3, v3_full_set=full_set, family=fam_scores,
              fstar=gate["fstar"])
    heads = {}
    for name, keep in subsets:
        rec, bs, sr, se = _subset(records, base, srows, sens, keep)
        h = heads[name] = build_headlines(rec, bs, sr, clusters, se, **kw)
        L += ["", f"## Headlines: {name} ({len(keep)} tasks)" + ("" if name == "all" else
              f"; excluded {len(weak)} tasks whose oracle passes < 4 of 5 held-out traces: {', '.join(sorted(weak))}")] + h["lines"]
        metrics += metric_rows(rec, clusters, name)
        ranking += [dict(subset=name, **r) for r in h.get("ranking", [])]
        maxt += [dict(subset=name, **r) for r in h.get("maxt", [])]
        pmaxt += [dict(subset=name, **r) for r in h.get("pairwise_maxt", [])]
        strata += [dict(subset=name, **r) for r in h.get("v1_strata", [])]
        norm += [dict(subset=name, **r) for r in h.get("normalised", [])]
        nws += [dict(subset=name, **r) for r in h.get("net_wins", [])]
    if not weak:
        L += ["", "Every task's oracle passes >= 4 of 5 held-out traces: the without-weak-oracle headlines equal the full ones."]
    _write(out / "metrics.csv", ["subset", "model", "mode", "metric", "n_tasks", "n_clusters", "value", "ci_lo", "ci_hi"], metrics)
    _write(out / "ranking.csv", ["subset", "mode", "model", "mean_score", "rank", "rank_lo", "rank_hi", "n_clusters"], ranking)
    _write(out / "maxt.csv", ["subset", "arm", "mode", "model", "n_clusters", "diff", "ci_lo", "ci_hi", "crit", "single_lo", "single_hi"], maxt)
    _write(out / "pairwise_maxt.csv", ["subset", "mode", "model_a", "model_b", "n_clusters", "diff", "ci_lo", "ci_hi", "crit"], pmaxt)
    _write(out / "v1_strata.csv", ["subset", "stratum", "n", "rho", "used"], strata)
    _write(out / "normalised.csv", NORM_COLS, norm)
    _write(out / "net_wins.csv", NW_COLS, nws)
    if tc:
        L += tierc_section(tc, out, records, base, srows, sens, tasks, clusters, sl, heads["all"], kw, a.workers)
    (out / "report_output.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

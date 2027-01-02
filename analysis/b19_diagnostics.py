"""The registered B1.9 report-only diagnostics on the committed scored set (docs/tasks/18-b19-diagnostics.md).

Preregistration B1.9: "all on stability seeds; none rejects a task or changes a score". Each item calls the
registered function in `capacitybench/set_diagnostics.py` with its registered setting:
  - `audit`: `reliability_audit(task, m=100)`: per-config pass probability with Clopper-Pearson intervals over 100
    stability seeds, P(>= 4 of 5) and the expected-score ceiling, for the oracle and every passing config within 10%;
  - `resolves`: the 10 oracle re-solves of `resolve_spread(task, n=10)`, checkpointed one (task, j) at a time and put
    back together by `assemble_resolve` (equal to `resolve_spread`, tests/test_b19_diagnostics.py);
  - `cc`: `chance_constrained_oracle(task, n=30, p_min=0.8)`;
  - `intervals`: `score_intervals` (5 stability seed sets, two-way bootstrap, 2000 replicates, seed 0), cells
    computed per task and bootstrapped afterwards by the same code. No model output exists yet, so it runs on the
    registered search baselines (results/v2/search_baselines.csv through v2_report.filter_baseline_delta) and on the
    frozen oracle config taken as an answer.
Plus two robustness-arm re-solves the soundness review left unfinished (report-only, not registered arms):
  - `arm-shift45`: `analysis/sensitivity.py`'s re-solve at +45 ms with the p95 target shifted (its `--shift-target`
    mode, prereg section 6.2 V2), with the validation check;
  - `arm-latall-x1.05`: every GPU's latency table x 1.05 (robustness_arms' latency-arm construction on every GPU),
    re-solved by robustness_arms.solve_arm's method (sensitivity's solver at delta 0, with the validation check).
  A task is kept when its re-solved oracle passes >= 4 of 5 validation seeds; the baseline configs, held fixed, are
  re-graded by the grader on the kept tasks against the re-solved oracle.

Nothing here writes a task file, changes an oracle, a score or the grader; fail-fast runs only inside the oracle
solver and the chance-constrained scan (AGENTS.md rule 5). Held-out seeds never decide anything here (rule 14): the
arms keep a task by its validation seeds, and held-out seeds only grade.

Usage (resumable: one JSON line per unit in OUT/raw/ITEM.jsonl, gzipped once finished if over 1 MB; a rerun skips
finished units):
  python analysis/b19_diagnostics.py run ITEM [--tasks data/v2/tasks.jsonl] [--baselines results/v2/search_baselines.csv]
      [--workers 6] [--limit N] [--out results/v2/b19]
  python analysis/b19_diagnostics.py summarize [--tasks ...] [--baselines ...] [--slots data/v2/generation_log.jsonl]
      [--out results/v2/b19]
ITEM is one of: audit, resolves, cc, intervals, arm-shift45, arm-latall-x1.05.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import json
import math
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402

import robustness_arms as RA  # noqa: E402
import sensitivity as S  # noqa: E402
import v2_report as V  # noqa: E402
from capacitybench import generate as gen  # noqa: E402
from capacitybench import oracle  # noqa: E402
from capacitybench import set_diagnostics as sd  # noqa: E402
from capacitybench.schema import TaskSpec  # noqa: E402

AUDIT_M = 100        # B1.9: "over at least 100 stability seeds"
RESOLVES_N = 10      # B1.9: "10 oracle re-solves"
CC_N, CC_P = 30, 0.8  # B1.9: "lower bound ... at least 0.8, over 30 stability seeds"
BOOT_N, BOOT_SEED = 2000, 0  # set_diagnostics.score_intervals defaults
ARMS = {"arm-shift45": ("shift", 45.0), "arm-latall-x1.05": ("latall", 1.05)}
ITEMS = ("audit", "resolves", "cc", "intervals", *ARMS)
REFS = {"constant", "sibling"}  # read other tasks' oracles by design (prereg section 5): not competitors
GAPS = (("template_probe", "queueing_v2"), ("plan_probe", "queueing_v2"))
ORACLE_ANSWER = "oracle"
GZIP_OVER = 1_000_000  # a finished raw file larger than this is stored gzipped (mtime 0, so byte-deterministic)  # the frozen oracle config taken as an answer (intervals)


# ---------------------------------------------------------------- units


def resolve_one(task: TaskSpec, j: int) -> dict:
    """Re-solve j of `sd.resolve_spread` (stability seeds 100 + 5j + i, evaluated on stability 0..4), with the
    evaluation-set cost of the registered oracle that every row of that task shares."""
    sd._need_oracle(task)
    evals = sd.stability_seeds(task.task_id, range(5))
    ref_cost = float(np.mean([r.cost_usd for r in sd._runs(task, task.oracle.config, evals)]))
    seeds = sd.stability_seeds(task.task_id, range(sd.RESOLVE_BASE + 5 * j, sd.RESOLVE_BASE + 5 * j + 5))
    o = oracle.solve(task.model_copy(update={"oracle_seeds": seeds, "heldout_seeds": evals}))
    row = dict(j=j, oracle_seeds=seeds, config=None, oracle_cost_usd=None, eval_cost_usd=None, eval_passes=None,
               changed=True, score=0.0)
    if o is not None:
        row.update(config=o.config.model_dump(), oracle_cost_usd=o.oracle_cost_usd,
                   eval_cost_usd=o.heldout_cost_usd, eval_passes=o.heldout_passes,
                   changed=o.config != task.oracle.config,
                   score=sd._efficiency(ref_cost, o.heldout_cost_usd) if o.heldout_passes >= oracle.PASS_MIN else 0.0)
    return dict(task_id=task.task_id, eval_oracle_cost_usd=ref_cost, **row)


def assemble_resolve(task: TaskSpec, rows: list[dict]) -> dict:
    """The rows of `resolve_one` for j = 0..n-1 (any order) as `sd.resolve_spread(task, n)` returns them."""
    rows = sorted(rows, key=lambda r: r["j"])
    if [r["j"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{task.task_id}: re-solves {[r['j'] for r in rows]} are not 0..{len(rows) - 1}")
    out = [{k: v for k, v in r.items() if k not in ("task_id", "eval_oracle_cost_usd")} for r in rows]
    costs = [r["oracle_cost_usd"] for r in out if r["oracle_cost_usd"] is not None]
    scores = [r["score"] for r in out]
    return dict(task_id=task.task_id, n=len(out), registered_oracle_cost_usd=task.oracle.oracle_cost_usd,
                eval_oracle_cost_usd=rows[0]["eval_oracle_cost_usd"], resolves=out,
                oracle_cost_quantiles={f"{q:g}": (float(np.quantile(costs, q)) if costs else None) for q in sd.QUANTILES},
                changed_frac=float(np.mean([r["changed"] for r in out])) if out else 0.0,
                score_mean=float(np.mean(scores)) if scores else None, score_min=min(scores, default=None))


@contextlib.contextmanager
def _memo_runs():
    """Memoise `sd._runs` by (task, config, seeds) inside one unit. The simulator is deterministic (rule 6), so the
    result is the same; only repeated simulations of the same config (baseline reps, the oracle row) are saved."""
    real, cache = sd._runs, {}

    def runs(task, config, seeds):
        key = (task.task_id, config.model_dump_json(), tuple(seeds))
        if key not in cache:
            cache[key] = real(task, config, seeds)
        return cache[key]

    sd._runs = runs
    try:
        yield
    finally:
        sd._runs = real


def interval_cell(task: TaskSpec, rows: list[dict]) -> list[float]:
    """One task's row of score_intervals' score matrix: its mean score on each of the 5 seed sets."""
    return sd.score_intervals(rows, [task], n_boot=1)["per_set_mean"]


def bootstrap_mean(S_: np.ndarray, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """score_intervals' two-way bootstrap and result, on a precomputed task x seed-set matrix (rows in task order)."""
    S_ = np.asarray(S_, dtype=float)
    n = len(S_)
    rng = np.random.default_rng(seed)
    boot = np.array([S_[np.ix_(rng.integers(n, size=n), rng.integers(5, size=5))].mean()
                     for _ in range(n_boot)]) if n else np.zeros(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n_tasks=n, n_sets=5, n_boot=n_boot, seed=seed, mean=float(S_.mean()) if n else 0.0,
                ci95=[float(lo), float(hi)], per_set_mean=[float(x) for x in S_.mean(axis=0)] if n else [0.0] * 5)


def latall_task(task: TaskSpec, f: float) -> TaskSpec:
    """Every GPU's whole latency table times f (robustness_arms.apply_arm's latency construction on every GPU);
    targets, traffic, gaps and prices unchanged; oracle cleared."""
    gpus = {n: g.model_copy(update={"latency_ms": {b: v * f for b, v in g.latency_ms.items()}})
            for n, g in task.gpus.items()}
    return task.model_copy(update={"gpus": gpus, "oracle": None})


def _arm_base(task: TaskSpec, arm: str) -> tuple[TaskSpec, float, bool]:
    kind, x = ARMS[arm]
    return (task, x, True) if kind == "shift" else (latall_task(task, x), 0.0, False)


def _by_rep(recs: list[dict]) -> dict[str, list[float]]:
    out: dict[str, list] = defaultdict(list)
    for r in sorted(recs, key=lambda r: (r["model"], r["epoch"])):
        out[r["model"][len("baseline:"):]].append(float(r["score"]))
    return dict(out)


def arm_unit(task: TaskSpec, arm: str, base_rows: list[dict]) -> dict:
    """The oracle re-solved under the arm, with the validation check, and, if kept, the task's baseline configs
    re-graded against it."""
    base, delta, shift = _arm_base(task, arm)
    o = S._solve_one((base, delta, shift, True))
    res, vp = o["oracle"], o["validation_passes"]
    kept = res is not None and vp >= S.MIN_VALIDATION_PASSES
    rec = dict(task_id=task.task_id, arm=arm, config=None, oracle_cost_usd=None, heldout_cost_usd=None,
               heldout_passes=None, validation_passes=vp, exhaustive=o["exhaustive"], same_as_frozen=None,
               kept=kept, scores=None)
    if res is not None:
        rec.update(config=res.config.model_dump(), oracle_cost_usd=res.oracle_cost_usd,
                   heldout_cost_usd=res.heldout_cost_usd, heldout_passes=res.heldout_passes,
                   same_as_frozen=res.config == task.oracle.config)
    if kept:
        graded = S.with_oracle(S.perturb(base, delta, shift_target=shift), res)
        recs = RA.baseline_answers(V.baseline_records(base_rows))
        rec["scores"] = _by_rep(S._regrade_group((graded, recs)))
    return rec


def _answer_rows(task: TaskSpec, base_rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list] = defaultdict(list)
    for r in sorted(base_rows, key=lambda r: (r["baseline"], int(r.get("rep", 0) or 0))):
        out[r["baseline"]].append(dict(task_id=task.task_id, config=r.get("config") or None))
    out[ORACLE_ANSWER] = [dict(task_id=task.task_id, config=task.oracle.config.model_dump())]
    return dict(out)


def run_unit(item: str, task: TaskSpec, j, base_rows: list[dict]) -> dict:
    if item == "audit":
        return sd.reliability_audit(task, m=AUDIT_M)
    if item == "resolves":
        return resolve_one(task, j)
    if item == "cc":
        return sd.chance_constrained_oracle(task, n=CC_N, p_min=CC_P)
    if item == "intervals":
        with _memo_runs():
            return dict(task_id=task.task_id,
                        cells={k: interval_cell(task, rows) for k, rows in _answer_rows(task, base_rows).items()})
    if item in ARMS:
        return arm_unit(task, item, base_rows)
    raise ValueError(f"unknown item {item!r}; items: {', '.join(ITEMS)}")


def _work(args):
    item, task, j, rows = args
    t0 = time.time()
    return run_unit(item, task, j, rows), time.time() - t0


# ---------------------------------------------------------------- the run (checkpointed)


def _key(item: str, rec: dict) -> tuple[str, int | None]:
    return rec["task_id"], (rec["j"] if item == "resolves" else None)


def _units(item: str, tasks: list[TaskSpec]) -> list[tuple[TaskSpec, int | None]]:
    js = range(RESOLVES_N) if item == "resolves" else [None]
    return [(t, j) for t in tasks for j in js]


def _gz(path: Path) -> Path:
    return path.with_name(path.name + ".gz")


def _read_jsonl(path: Path) -> list[dict]:
    """The records of `path`, or of `path`.gz when only the compressed file exists."""
    if path.exists():
        text = path.read_text()
    elif _gz(path).exists():
        text = gzip.decompress(_gz(path).read_bytes()).decode()
    else:
        return []
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def _base_rows(path) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return V.filter_baseline_delta(list(csv.DictReader(f)), V._delta_star())


def _results(todo: list, workers: int):
    if workers > 1 and len(todo) > 1:
        with Pool(workers) as pool:
            yield from pool.imap_unordered(_work, todo, chunksize=1)
    else:
        yield from map(_work, todo)


def run(item: str, tasks: list[TaskSpec], base_rows: list[dict], out: Path, workers: int, limit: int | None) -> int:
    raw = out / "raw" / f"{item}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists() and _gz(raw).exists():  # resume from a compressed file
        raw.write_bytes(gzip.decompress(_gz(raw).read_bytes()))
    done = {_key(item, r) for r in _read_jsonl(raw)}
    by_task = defaultdict(list)
    for r in base_rows:
        by_task[r["task_id"]].append(r)
    todo = [(item, t, j, by_task.get(t.task_id, [])) for t, j in _units(item, tasks) if (t.task_id, j) not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"{item}: {len(done)} units done, {len(todo)} to run, {workers} workers", flush=True)
    with open(raw, "a") as f:
        for i, (rec, wall) in enumerate(_results(todo, workers)):
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            print(f"{item} {i + 1}/{len(todo)} {rec['task_id']} {'' if rec.get('j') is None else rec['j']} "
                  f"{wall:.0f}s", flush=True)
    order = {t.task_id: i for i, t in enumerate(tasks)}
    recs = {_key(item, r): r for r in _read_jsonl(raw)}  # one line per unit, in task-file order
    lines = [json.dumps(recs[k], sort_keys=True) for k in sorted(recs, key=lambda k: (order.get(k[0], len(order)), k[0],
                                                                                        -1 if k[1] is None else k[1]))]
    data = "".join(ln + "\n" for ln in lines).encode()
    if len(data) > GZIP_OVER:
        _gz(raw).write_bytes(gzip.compress(data, mtime=0))
        raw.unlink()
    else:
        raw.write_bytes(data)
        _gz(raw).unlink(missing_ok=True)
    return 0


# ---------------------------------------------------------------- summaries


def _q(xs, q):
    return float(np.quantile(xs, q)) if len(xs) else None


def summarize_audit(recs: list[dict]) -> dict:
    orc = [next(c for c in r["configs"] if c["oracle"]) for r in recs]
    ceil = [r["ceiling"] for r in recs]
    exp = [o["expected_score"] for o in orc]
    return {"n_tasks": len(recs), "m": recs[0]["m"] if recs else None,
            "ceiling_mean": float(np.mean(ceil)), "oracle_expected_mean": float(np.mean(exp)),
            "oracle_p_hat_mean": float(np.mean([o["p_hat"] for o in orc])),
            "oracle_p_hat_median": _q([o["p_hat"] for o in orc], 0.5),
            "n_ceiling_above_oracle": sum(c > e + 1e-12 for c, e in zip(ceil, exp)),
            "n_oracle_p_below_0.8": sum(o["p_hat"] < 0.8 for o in orc),
            "n_oracle_ci_below_0.8": sum(o["ci95"][1] < 0.8 for o in orc),
            "n_configs_mean": float(np.mean([len(r["configs"]) for r in recs])),
            "n_ceiling_zero": sum(c == 0 for c in ceil)}


def audit_rows(recs: list[dict], tasks: dict[str, TaskSpec]) -> list[dict]:
    out = []
    for r in recs:
        t = tasks[r["task_id"]]
        o = next(c for c in r["configs"] if c["oracle"])
        best = max(r["configs"], key=lambda c: c["expected_score"])
        out.append(dict(task_id=r["task_id"], profile=t.profile, oracle_gpu=t.oracle.config.gpu,
                        heldout_passes=t.oracle.heldout_passes, n_configs=len(r["configs"]), oracle_passes=o["passes"],
                        oracle_p_hat=o["p_hat"], oracle_ci_lo=o["ci95"][0], oracle_ci_hi=o["ci95"][1],
                        oracle_p_4of5=o["p_4of5"], ceiling=r["ceiling"], ceiling_is_oracle=bool(best["oracle"]),
                        ceiling_config=json.dumps(best["config"], sort_keys=True)))
    return out


def summarize_resolves(assembled: list[dict]) -> dict:
    rs = [x for a in assembled for x in a["resolves"]]
    spread = [(a["oracle_cost_quantiles"]["1"] - a["oracle_cost_quantiles"]["0"]) / a["registered_oracle_cost_usd"]
              for a in assembled if a["oracle_cost_quantiles"]["0"] is not None and a["registered_oracle_cost_usd"] > 0]
    return {"n_tasks": len(assembled), "n_resolves": len(rs),
            "changed_frac_mean": float(np.mean([a["changed_frac"] for a in assembled])),
            "n_tasks_never_changed": sum(a["changed_frac"] == 0 for a in assembled),
            "n_tasks_always_changed": sum(a["changed_frac"] == 1 for a in assembled),
            "infeasible_frac": float(np.mean([x["config"] is None for x in rs])),
            "noise_floor_score_mean": float(np.mean([a["score_mean"] for a in assembled])),
            "score_min_mean": float(np.mean([a["score_min"] for a in assembled])),
            "resolve_zero_frac": float(np.mean([x["score"] == 0 for x in rs])),
            "cost_range_rel_median": _q(spread, 0.5), "cost_range_rel_max": max(spread, default=None)}


def resolve_rows(assembled: list[dict]) -> list[dict]:
    return [dict(task_id=a["task_id"], n=a["n"], registered_oracle_cost_usd=a["registered_oracle_cost_usd"],
                 eval_oracle_cost_usd=a["eval_oracle_cost_usd"], changed_frac=a["changed_frac"],
                 n_infeasible=sum(x["config"] is None for x in a["resolves"]), score_mean=a["score_mean"],
                 score_min=a["score_min"], **{f"cost_q{k}": v for k, v in a["oracle_cost_quantiles"].items()})
            for a in assembled]


def summarize_cc(recs: list[dict], tasks: dict[str, TaskSpec]) -> dict:
    found = [r for r in recs if r["config"] is not None]
    rel = [r["cost_vs_oracle"] for r in found if r["cost_vs_oracle"] is not None]
    same = sum(r["config"] == tasks[r["task_id"]].oracle.config.model_dump() for r in found)
    return {"n_tasks": len(recs), "n": recs[0]["n"] if recs else None, "p_min": recs[0]["p_min"] if recs else None,
            "k_needed": recs[0]["k_needed"] if recs else None, "n_with_config": len(found),
            "n_same_as_oracle": same, "cost_vs_oracle_median": _q(rel, 0.5),
            "cost_vs_oracle_mean": float(np.mean(rel)) if rel else None,
            "cost_vs_oracle_min": min(rel, default=None), "cost_vs_oracle_max": max(rel, default=None),
            "n_costlier_than_oracle": sum(x > 1 + 1e-12 for x in rel),
            "n_oracle_meets_bound": sum(r["oracle_passes"] is not None and r["k_needed"] is not None
                                        and r["oracle_passes"] >= r["k_needed"] for r in recs)}


def cc_rows(recs: list[dict], tasks: dict[str, TaskSpec]) -> list[dict]:
    return [dict(task_id=r["task_id"], k_needed=r["k_needed"], evaluated=r["evaluated"],
                 config=None if r["config"] is None else json.dumps(r["config"], sort_keys=True),
                 same_as_oracle=None if r["config"] is None else r["config"] == tasks[r["task_id"]].oracle.config.model_dump(),
                 cost_usd=r["cost_usd"], passes=r["passes"], cp_lower=r["cp_lower"], oracle_cost_usd=r["oracle_cost_usd"],
                 oracle_passes=r["oracle_passes"], cost_vs_oracle=r["cost_vs_oracle"]) for r in recs]


def summarize_intervals(recs: list[dict], order: list[str], committed: dict[str, float]) -> dict:
    """Per answer source: score_intervals' result over the tasks that have that source (task-file order)."""
    by = {r["task_id"]: r["cells"] for r in recs}
    names = sorted({k for c in by.values() for k in c})
    out = {}
    for k in names:
        S_ = [by[t][k] for t in order if t in by and k in by[t]]
        out[k] = {**bootstrap_mean(np.array(S_)), "committed_mean": committed.get(k)}
    return out


def _tm(scores: dict[str, list[float]]) -> dict[str, float]:
    return {b: float(np.mean(v)) for b, v in scores.items()}


def _cluster_gap(a: dict[str, float], b: dict[str, float], clusters: dict[str, str]) -> dict | None:
    cells = defaultdict(list)
    for t in a:
        if t in b:
            cells[clusters.get(t, t)].append(a[t] - b[t])
    d = np.array([np.mean(v) for v in cells.values()])
    if len(d) < 2:
        return None
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    c = V.t_crit(len(d) - 1)
    return dict(diff=m, ci95=[m - c * se, m + c * se], n_cells=len(d))


def summarize_arm(recs: list[dict], ident: dict[str, dict[str, float]], clusters: dict[str, str],
                  frozen: dict[str, dict]) -> dict:
    """Counts, the re-solved oracles' GPUs, baseline means on the kept tasks against the identity means (the
    registered scores on every task), Kendall tau-a (all baselines; the competitors without `constant` and
    `sibling`), the largest rank shift and the V3/V4 comparator gaps with a cell-cluster t interval."""
    with_cfg = [r for r in recs if r["config"] is not None]
    kept = [r for r in recs if r["kept"]]
    per = defaultdict(dict)  # baseline -> task -> task mean
    for r in kept:
        for bl, v in _tm(r["scores"]).items():
            per[bl][r["task_id"]] = v
    names = sorted(set(per) & set(ident))
    arm_m = {bl: float(np.mean(list(per[bl].values()))) for bl in names}
    id_m = {bl: float(np.mean(list(ident[bl].values()))) for bl in names}
    comp = [bl for bl in names if bl not in REFS]

    def tau(bs):
        return V.kendall_tau(np.array([id_m[x] for x in bs]), np.array([arm_m[x] for x in bs])) if len(bs) > 1 else None

    shift = (int(np.abs(V._ranks(np.array([id_m[x] for x in comp])) - V._ranks(np.array([arm_m[x] for x in comp]))).max())
             if comp else None)
    gaps = {f"{a}-{b}": _cluster_gap(per[a], per[b], clusters) for a, b in GAPS if a in per and b in per}
    return {"n_tasks": len(recs), "n_kept": len(kept), "n_infeasible": sum(r["config"] is None for r in recs),
            "n_weak": sum(r["config"] is not None and not r["kept"] for r in recs),
            "n_same_as_frozen": sum(bool(r["same_as_frozen"]) for r in with_cfg),
            "n_changed": sum(not r["same_as_frozen"] for r in with_cfg),
            "n_same_as_frozen_kept": sum(bool(r["same_as_frozen"]) for r in kept),
            "n_gpu_changed": sum(r["config"]["gpu"] != frozen[r["task_id"]]["gpu"] for r in with_cfg),
            "oracle_gpus": dict(sorted(Counter(r["config"]["gpu"] for r in kept).items())),
            "n_cells_kept": len({clusters.get(r["task_id"], r["task_id"]) for r in kept}),
            "scores": arm_m, "identity_scores": id_m,
            "tau_a_all": tau(names), "tau_a_competitors": tau(comp), "n_competitors": len(comp),
            "max_rank_shift_competitors": shift, "gaps": gaps}


def arm_rows(recs: list[dict], tasks: dict[str, TaskSpec]) -> list[dict]:
    return [dict(task_id=r["task_id"], frozen_config=json.dumps(tasks[r["task_id"]].oracle.config.model_dump(), sort_keys=True),
                 config=None if r["config"] is None else json.dumps(r["config"], sort_keys=True),
                 validation_passes=r["validation_passes"], heldout_passes=r["heldout_passes"],
                 heldout_cost_usd=r["heldout_cost_usd"], same_as_frozen=r["same_as_frozen"], kept=r["kept"])
            for r in recs]


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    V._write(path, list(rows[0]), rows)


def _f(x, nd=3) -> str:
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _md(summary: dict, n_tasks: int) -> str:
    L = ["# B1.9 report-only diagnostics on the scored set (spec 18)", "",
         f"Run late, after the `frozen-v2` tag and before any v2b model run, on the {n_tasks} tasks of the task file. "
         "Report-only and **not confirmatory**: none rejects a task, changes an oracle or changes a score "
         "(preregistration B1.9). All B1.9 items use only `stability` seeds. Produced by "
         "`python analysis/b19_diagnostics.py summarize`; the per-unit records are in `raw/`.", ""]
    a = summary.get("audit")
    if a:
        L += ["## Reliability audit and expected-score ceiling", "",
              f"`set_diagnostics.reliability_audit`, m = {a['m']} stability traces per config, the oracle and every config "
              "passing the registered rule within 10% of its oracle-seed cost.", "",
              "| quantity | value |", "|---|---|",
              f"| expected-score ceiling (mean over tasks of the best expected score) | {_f(a['ceiling_mean'])} |",
              f"| oracle's expected score, P(>= 4 of 5) (mean) | {_f(a['oracle_expected_mean'])} |",
              f"| oracle per-trace pass rate, mean / median | {_f(a['oracle_p_hat_mean'])} / {_f(a['oracle_p_hat_median'])} |",
              f"| tasks whose oracle p-hat < 0.8 | {a['n_oracle_p_below_0.8']} |",
              f"| tasks whose oracle 95% CI lies below 0.8 | {a['n_oracle_ci_below_0.8']} |",
              f"| tasks where a near-oracle config beats the oracle's expected score | {a['n_ceiling_above_oracle']} |",
              f"| tasks with ceiling 0 | {a['n_ceiling_zero']} |",
              f"| configs audited per task (mean) | {_f(a['n_configs_mean'], 1)} |", ""]
    r = summary.get("resolves")
    if r:
        L += ["## Oracle re-solves (alternative-oracle noise floor)", "",
              f"`set_diagnostics.resolve_spread`, n = {r['n_resolves'] // max(r['n_tasks'], 1)} re-solves per task on stability "
              "seed sets 100 + 5j + i, each scored as an answer on stability set 0..4 against the registered oracle.", "",
              "| quantity | value |", "|---|---|",
              f"| share of re-solves choosing a different config (mean over tasks) | {_f(r['changed_frac_mean'])} |",
              f"| tasks whose 10 re-solves all match / all differ from the oracle | {r['n_tasks_never_changed']} / {r['n_tasks_always_changed']} |",
              f"| noise floor: mean score of an alternative oracle | {_f(r['noise_floor_score_mean'])} |",
              f"| mean of each task's worst re-solve score | {_f(r['score_min_mean'])} |",
              f"| share of re-solves scoring 0 / with no passing config | {_f(r['resolve_zero_frac'])} / {_f(r['infeasible_frac'])} |",
              f"| oracle-cost range across re-solves / registered cost, median (max) | {_f(r['cost_range_rel_median'])} ({_f(r['cost_range_rel_max'])}) |", ""]
    c = summary.get("cc")
    if c:
        L += ["## Chance-constrained oracle arm", "",
              f"`set_diagnostics.chance_constrained_oracle`: the cheapest config whose Clopper-Pearson 95% lower bound on its "
              f"per-trace pass probability is >= {c['p_min']} over {c['n']} stability traces (>= {c['k_needed']} passes).", "",
              "| quantity | value |", "|---|---|",
              f"| tasks with such a config | {c['n_with_config']} of {c['n_tasks']} |",
              f"| same config as the registered oracle | {c['n_same_as_oracle']} |",
              f"| its cost / the oracle's cost on the same traces, median (min, max) | {_f(c['cost_vs_oracle_median'])} ({_f(c['cost_vs_oracle_min'])}, {_f(c['cost_vs_oracle_max'])}) |",
              f"| costlier than the registered oracle | {c['n_costlier_than_oracle']} |",
              f"| registered oracle itself meets the bound | {c['n_oracle_meets_bound']} |", ""]
    iv = summary.get("intervals")
    if iv:
        L += ["## Seed-set bootstrap intervals on scores", "",
              "`set_diagnostics.score_intervals`: 5 alternative held-out-sized stability seed sets, two-way bootstrap over "
              "tasks and seed sets (2000 replicates, seed 0). No model output exists yet, so the answers are the registered "
              "search baselines and the frozen oracle config.", "",
              "| answers | tasks | committed held-out mean | stability-set mean [95% CI] |", "|---|---|---|---|"]
        for k, v in sorted(iv.items(), key=lambda kv: -kv[1]["mean"]):
            L.append(f"| {k} | {v['n_tasks']} | {_f(v['committed_mean'])} | {_f(v['mean'])} [{_f(v['ci95'][0])}, {_f(v['ci95'][1])}] |")
        L.append("")
    for arm in ARMS:
        s = summary.get(arm)
        if not s:
            continue
        L += [f"## Robustness-arm re-solve `{arm[4:]}`", "",
              "The oracle re-solved on every task with the validation check (kept: >= 4 of 5 validation passes); the "
              "registered baselines re-graded on the kept tasks. Not a registered arm's label; report-only.", "",
              "| quantity | value |", "|---|---|",
              f"| kept / infeasible / weak (validation < 4 of 5) | {s['n_kept']} / {s['n_infeasible']} / {s['n_weak']} of {s['n_tasks']} |",
              f"| re-solved oracle same as frozen / changed (of those with a config) | {s['n_same_as_frozen']} / {s['n_changed']} |",
              f"| re-solved oracle on another GPU | {s['n_gpu_changed']} |",
              f"| kept oracles by GPU | {', '.join(f'{g} {n}' for g, n in s['oracle_gpus'].items())} |",
              f"| Kendall tau-a vs identity, {s['n_competitors']} competitors (all baselines) | {_f(s['tau_a_competitors'])} ({_f(s['tau_a_all'])}) |",
              f"| largest rank shift (competitors) | {s['max_rank_shift_competitors']} |"]
        for g, v in s["gaps"].items():
            if v:
                L.append(f"| {g} [95% CI, {v['n_cells']} cells] | {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |")
        L.append("")
    return "\n".join(L)


def _clusters(slots, tasks: dict[str, TaskSpec], tasks_path) -> dict[str, str]:
    if not slots:
        return {t: t for t in tasks}
    _sl, clusters, _full = V.v2_cluster_map(slots, tasks, tasks_path, replicates=V.slot_replicates(slots, tasks_path))
    return clusters


def summarize(tasks_list: list[TaskSpec], base_rows: list[dict], out: Path, slots=None, tasks_path=None) -> dict:
    tasks = {t.task_id: t for t in tasks_list}
    order = [t.task_id for t in tasks_list]
    raw = {item: _read_jsonl(out / "raw" / f"{item}.jsonl") for item in ITEMS}
    summary: dict = {}
    if raw["audit"]:
        summary["audit"] = summarize_audit(raw["audit"])
        _write_csv(out / "audit.csv", audit_rows(raw["audit"], tasks))
    if raw["resolves"]:
        g = defaultdict(list)
        for r in raw["resolves"]:
            g[r["task_id"]].append(r)
        full = [assemble_resolve(tasks[t], g[t]) for t in order if len(g.get(t, [])) == RESOLVES_N]
        if full:
            summary["resolves"] = summarize_resolves(full)
            _write_csv(out / "resolves.csv", resolve_rows(full))
    if raw["cc"]:
        summary["cc"] = summarize_cc(raw["cc"], tasks)
        _write_csv(out / "cc.csv", cc_rows(raw["cc"], tasks))
    ident: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in base_rows:
        ident[r["baseline"]][r["task_id"]].append(float(r["score"]))
    ident_tm = {bl: {t: float(np.mean(v)) for t, v in d.items()} for bl, d in ident.items()}
    if raw["intervals"]:
        committed = {bl: float(np.mean(list(d.values()))) for bl, d in ident_tm.items()}
        committed[ORACLE_ANSWER] = float(np.mean([t.oracle.heldout_passes >= oracle.PASS_MIN for t in tasks_list]))
        summary["intervals"] = summarize_intervals(raw["intervals"], order, committed)
        _write_csv(out / "intervals.csv", [dict(answers=k, n_tasks=v["n_tasks"], committed_mean=v["committed_mean"],
                                                mean=v["mean"], ci_lo=v["ci95"][0], ci_hi=v["ci95"][1],
                                                **{f"set{j}_mean": x for j, x in enumerate(v["per_set_mean"])})
                                           for k, v in sorted(summary["intervals"].items())])
    clusters = _clusters(slots, tasks, tasks_path) if any(raw[a] for a in ARMS) else {}
    for arm in ARMS:
        if raw[arm]:
            summary[arm] = summarize_arm(raw[arm], ident_tm, clusters,
                                         {t: tasks[t].oracle.config.model_dump() for t in tasks})
            _write_csv(out / f"{arm[4:]}.csv", arm_rows(raw[arm], tasks))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out / "summary.md").write_text(_md(summary, len(tasks_list)) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("item", choices=ITEMS)
    ps = sub.add_parser("summarize")
    ps.add_argument("--slots", default=None, help="generation_log.jsonl: the 48-cell clusters for the arm gaps")
    for p in (pr, ps):
        p.add_argument("--tasks", default="data/v2/tasks.jsonl")
        p.add_argument("--baselines", default="results/v2/search_baselines.csv")
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--out", default="results/v2/b19")
    pr.add_argument("--limit", type=int, default=None, help="run at most N of the missing units")
    a = ap.parse_args(argv)
    tasks = gen.read_jsonl(a.tasks)
    base = _base_rows(a.baselines)
    out = Path(a.out)
    if a.cmd == "run":
        return run(a.item, tasks, base, out, a.workers, a.limit)
    summarize(tasks, base, out, a.slots, a.tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

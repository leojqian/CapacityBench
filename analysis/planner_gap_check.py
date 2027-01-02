"""Planner gap check (docs/tasks/07-planner-gap-check.md): does planner v2's p95 check need a slow-container term?

Draws the rerank-std gap tasks on a dev namespace (devg2, seed 3002), scores three p95 variants of the registered
planner (V0: as is; V1: + the gap's p90 - median; V2: + F_g^-1(0.686^(1/min(n, 19))) - median) on 5 fresh
analysis-only traces per task, and applies the adoption rule fixed in the spec. Analysis only: analytic.py is
unchanged. Never simulates held-out seeds and never reads held-out-derived fields.
Usage: python -m analysis.planner_gap_check --workers 10 [--limit N] [--namespace NS --seed S --out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.v2_report import t_crit  # noqa: E402
from capacitybench import analytic, generate, generate_v2, grade, tune_v2  # noqa: E402
from capacitybench.schema import Config, GapModel, TaskSpec, derive_seed  # noqa: E402
from capacitybench.search import config_rank  # noqa: E402
from capacitybench.sim import meets  # noqa: E402

REPO = generate_v2.REPO
PROFILES = REPO / "data/v2/profiles_rebuilt.json"
OUT = REPO / "results/v2/planner_gap_check"
NAMESPACE, SEED, PROFILE, REPLICATES = "devg2", 3002, "rerank-std", 4
VARIANTS = ("V0", "V1", "V2")  # simplest first: a tie goes to the earliest
BORDER_P = 0.686  # per-trace pass probability at which 4 of 5 passes has probability 0.5
N_CAP = 19  # the per-request p95 gap is the largest of n gaps while n <= 19
TIE = 0.01
N_BOOT, BOUND_PCT = 10_000, 10
TOP, TOP_SMALL = 20, 5
N_SCORING = 5


class Row(NamedTuple):
    config: Config
    pred: analytic.Prediction
    n: int


# ---------------------------------------------------------------- the variant terms

def gap_quantile(gm: GapModel, q: float) -> float:
    """F_g^-1(q) for the clipped gap as the simulator draws it: clip(exp(ln median + scale * T_q), lo, cap).
    Clipping is monotone, so the clipped quantile is the clipped raw quantile. q > 0.5 (log_t uses t_crit)."""
    z = t_crit(gm.df, alpha=2 * (1 - q)) if gm.family == "log_t" else NormalDist().inv_cdf(q)
    return min(max(math.exp(math.log(gm.median_ms) + gm.scale * z), gm.lo_ms), gm.cap_ms)


def term(task: TaskSpec, variant: str, n: int) -> float:
    """What `variant` adds to planner v2's predicted p95 (ms); 0 without a gap model."""
    gm = task.gap_model
    if gm is None or variant == "V0":
        return 0.0
    if variant == "V1":
        return gap_quantile(gm, 0.9) - gm.median_ms
    if variant == "V2":
        return gap_quantile(gm, BORDER_P ** (1.0 / min(n, N_CAP))) - gm.median_ms
    raise ValueError(f"unknown variant {variant!r}")


def planner_rows(task: TaskSpec) -> list[Row]:
    """predict_v2 once per valid config (median gap for capacity, batch fill and n), with n = _containers_needed."""
    return [Row(c, analytic.predict_v2(task, c), analytic._containers_needed(task, c))
            for c in task.space.enumerate(task.gpus)]


def p95_v(task: TaskSpec, r: Row, variant: str) -> float:
    return r.pred.p95_ms + term(task, variant, r.n)


def feasible(task: TaskSpec, r: Row, variant: str, margin: float = analytic.PLANNER_MARGIN) -> bool:
    tg = task.targets
    return margin * p95_v(task, r, variant) <= tg.p95_ms and r.pred.idle_usd <= tg.idle_budget_usd


def choose(task: TaskSpec, rows: list[Row], variant: str,
           margin: float = analytic.PLANNER_MARGIN) -> tuple[Config, bool, Row]:
    """(choice, found feasible, its row): the cheapest feasible config (tie: grid rank); if none is feasible,
    the lowest p95_v, then cost, then grid rank (as analytic.ranked_v2)."""
    ok = [r for r in rows if feasible(task, r, variant, margin)]
    if ok:
        r = min(ok, key=lambda r: (r.pred.cost_usd, config_rank(task, r.config)))
        return r.config, True, r
    r = min(rows, key=lambda r: (p95_v(task, r, variant), r.pred.cost_usd, config_rank(task, r.config)))
    return r.config, False, r


def top_feasible(task: TaskSpec, rows: list[Row], k: int = TOP) -> list[Row]:
    """The k cheapest V0-feasible configs (tie: grid rank)."""
    ok = [r for r in rows if feasible(task, r, "V0")]
    return sorted(ok, key=lambda r: (r.pred.cost_usd, config_rank(task, r.config)))[:k]


# ---------------------------------------------------------------- the adoption rule

def bootstrap_lower(diffs: list[float], cells: list[str]) -> float:
    """One-sided 90% lower bound of the mean paired difference: a cell-cluster percentile bootstrap (resample the
    cells with replacement, take all of each drawn cell's tasks), 10,000 resamples, default_rng(0), cells sorted,
    the 10th percentile (method "linear") of the resampled means."""
    by = defaultdict(list)
    for d, c in zip(diffs, cells):
        by[c].append(float(d))
    keys = sorted(by)
    sums = np.array([sum(by[c]) for c in keys])
    cnts = np.array([len(by[c]) for c in keys])
    rng = np.random.default_rng(0)
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(keys), size=len(keys))
        means[i] = sums[idx].sum() / cnts[idx].sum()
    return float(np.percentile(means, BOUND_PCT, method="linear"))


def adopt(scores: dict[str, list[float]], cells: list[str]) -> dict:
    """The spec's rule. scores: variant -> per-task scores (task order = cells order)."""
    S = {v: float(np.mean(scores[v])) for v in VARIANTS}
    best = max(S.values())
    v_star = next(v for v in VARIANTS if S[v] >= best - TIE - 1e-12)  # within 0.01 of the best: tied
    bound = None
    decision = "V0"
    if v_star != "V0":
        bound = bootstrap_lower([a - b for a, b in zip(scores[v_star], scores["V0"])], cells)
        decision = v_star if bound > 0 else "V0"
    return {"S": S, "v_star": v_star, "bound": bound, "decision": decision}


# ---------------------------------------------------------------- measures

def scoring_seeds(task: TaskSpec) -> list[int]:
    return [derive_seed(task.task_id, "gapcheck", i) for i in range(N_SCORING)]


def _check_scope(task: TaskSpec) -> None:
    if task.handler_model is not None:
        raise SystemExit(f"{task.task_id}: handler_model is set; out of scope for spec 07, stop and report")
    if task.gap_model is not None and task.gap_model.straggler_p > 0:
        raise SystemExit(f"{task.task_id}: gap_model.straggler_p > 0; out of scope for spec 07, stop and report")


class _Sims:
    """Full simulations through grade.evaluate, cached per (config, seed set)."""

    def __init__(self, task: TaskSpec, seedsets: dict[str, list[int]]):
        self.task, self.seedsets, self.cache = task, seedsets, {}

    def __call__(self, c: Config, which: str) -> dict:
        key = (c, which)
        if key not in self.cache:
            rs = grade.evaluate(self.task, c, self.seedsets[which])
            passes = sum(all(meets(self.task, r).values()) for r in rs)
            self.cache[key] = {"passes": passes, "passed": passes >= grade.PASS_MIN,
                               "cost": float(np.mean([r.cost_usd for r in rs]))}
        return self.cache[key]


def _score(choice: dict, oracle: dict) -> float:
    if not choice["passed"]:
        return 0.0
    return 1.0 if choice["cost"] <= 0 else min(1.0, oracle["cost"] / choice["cost"])


def measure(task: TaskSpec) -> dict:
    """One accepted gap task: each variant's choice and score, the 20 cheapest V0-feasible configs with each
    variant's verdict and the simulated outcome, and the same for V0 on the gap-free control. Seed sets: 5 fresh
    scoring seeds, and the validation seeds as a sensitivity. Held-out seeds are never simulated."""
    _check_scope(task)
    seedsets = {"scoring": scoring_seeds(task), "validation": list(task.validation_seeds)}
    sets = [w for w in seedsets if seedsets[w]]
    sim = _Sims(task, seedsets)
    rows = planner_rows(task)
    oracle = {w: sim(task.oracle.config, w) for w in sets}
    choices = {}
    for v in VARIANTS:
        c, ok, r = choose(task, rows, v)
        out = {"config": c.model_dump(), "feasible": ok, "n": r.n, "pred_p95_ms": r.pred.p95_ms,
               "term_ms": term(task, v, r.n), "pred_cost_usd": r.pred.cost_usd}
        for w in sets:
            s = sim(c, w)
            out[w] = {**s, "score": _score(s, oracle[w])}
        choices[v] = out
    top = []
    for r in top_feasible(task, rows):
        top.append({"config": r.config.model_dump(), "n": r.n, "pred_p95_ms": r.pred.p95_ms,
                    "pred_cost_usd": r.pred.cost_usd, "feasible": {v: feasible(task, r, v) for v in VARIANTS},
                    **{w: sim(r.config, w)["passed"] for w in sets}})
    ctask = task.model_copy(update={"gap_model": None, "gap_sha256": {}})
    csim = _Sims(ctask, seedsets)
    control = [{"config": r.config.model_dump(), "n": r.n, **{w: csim(r.config, w)["passed"] for w in sets}}
               for r in top_feasible(ctask, planner_rows(ctask))]
    return {"task_id": task.task_id, "scenario": task.scenario, "profile": task.profile,
            "targets": task.targets.model_dump(), "gap_model": task.gap_model.model_dump() if task.gap_model else None,
            "oracle_config": task.oracle.config.model_dump(), "oracle": oracle, "seed_sets": sets,
            "choices": choices, "top": top, "control_top": control}


# ---------------------------------------------------------------- summary

def _false_pass(rows: list[dict], key: str, variant: str | None, which: str, k: int) -> dict:
    """Pooled over tasks: of the k cheapest V0-feasible configs that `variant` also predicts feasible (all of them
    for variant None, the control), the fraction failing 4-of-5 on `which`."""
    sel = [x for r in rows for x in r[key][:k] if variant is None or x["feasible"][variant]]
    fails = sum(not x[which] for x in sel)
    return {"n": len(sel), "fails": fails, "rate": fails / len(sel) if sel else None}


def summarize(rows: list[dict], slots: list[dict]) -> dict:
    cells = [r["cell"] for r in rows]
    out = {"n_slots": len(slots), "n_accepted": len(rows), "cells_with_tasks": len(set(cells))}
    for which in ("scoring", "validation"):
        have = [r for r in rows if which in r["seed_sets"]]
        if not have:
            continue
        sc = {v: [r["choices"][v][which]["score"] for r in have] for v in VARIANTS}
        res = adopt(sc, [r["cell"] for r in have])
        by_sc = {}
        for scen in sorted({r["scenario"] for r in have}):
            sub = [r for r in have if r["scenario"] == scen]
            by_sc[scen] = {
                "n_tasks": len(sub),
                "S": {v: float(np.mean([r["choices"][v][which]["score"] for r in sub])) for v in VARIANTS},
                "false_pass_top20": {v: _false_pass(sub, "top", v, which, TOP) for v in VARIANTS},
                "false_pass_top5": {v: _false_pass(sub, "top", v, which, TOP_SMALL) for v in VARIANTS},
                "control_v0_false_pass_top20": _false_pass(sub, "control_top", None, which, TOP),
                "control_v0_false_pass_top5": _false_pass(sub, "control_top", None, which, TOP_SMALL),
                "choice_differs_from_v0": {v: sum(r["choices"][v]["config"] != r["choices"]["V0"]["config"]
                                                  for r in sub) for v in VARIANTS},
            }
        out[which] = {
            **res,
            "pass_rate": {v: float(np.mean([r["choices"][v][which]["passed"] for r in have])) for v in VARIANTS},
            "oracle_pass_rate": float(np.mean([r["oracle"][which]["passed"] for r in have])),
            "false_pass_top20": {v: _false_pass(have, "top", v, which, TOP) for v in VARIANTS},
            "false_pass_top5": {v: _false_pass(have, "top", v, which, TOP_SMALL) for v in VARIANTS},
            "control_v0_false_pass_top20": _false_pass(have, "control_top", None, which, TOP),
            "control_v0_false_pass_top5": _false_pass(have, "control_top", None, which, TOP_SMALL),
            "by_scenario": by_sc,
        }
    out["choice_differs_from_v0"] = {v: sum(r["choices"][v]["config"] != r["choices"]["V0"]["config"] for r in rows)
                                     for v in VARIANTS}
    out["choice_feasible"] = {v: sum(r["choices"][v]["feasible"] for r in rows) for v in VARIANTS}
    out["n_distribution_top20"] = dict(sorted(Counter(x["n"] for r in rows for x in r["top"]).items()))
    out["n_distribution_choices"] = {v: dict(sorted(Counter(r["choices"][v]["n"] for r in rows).items()))
                                     for v in VARIANTS}
    out["n_distribution_top20_by_scenario"] = {
        scen: dict(sorted(Counter(x["n"] for r in rows if r["scenario"] == scen for x in r["top"]).items()))
        for scen in sorted({r["scenario"] for r in rows})}
    return out


def _fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fp(d: dict) -> str:
    return f"{_fmt(d['rate'], 3)} ({d['fails']}/{d['n']})"


def render_md(d: dict) -> str:
    s = d["summary"]
    L = ["# Planner gap check (spec 07)", "",
         f"Profiles `data/v2/profiles_rebuilt.json` sha256 `{d['profiles_sha256']}`; git head `{d['git_head']}`; "
         f"namespace `{d['namespace']}`, seed {d['seed']}; limit {d['limit']}.", "",
         f"Slots: {s['n_slots']}; accepted gap tasks: {s['n_accepted']}; cells with tasks: {s['cells_with_tasks']}.",
         "", f"**Decision: {d['decision']}**", ""]
    sc = s.get("scoring")
    if sc:
        L += ["## Rule (scoring traces: 5 fresh analysis-only seeds per task)", "",
              "| Variant | S_v | pass rate | choice differs from V0 | choice predicted feasible |",
              "| --- | --- | --- | --- | --- |"]
        L += [f"| {v} | {_fmt(sc['S'][v])} | {_fmt(sc['pass_rate'][v], 3)} | {s['choice_differs_from_v0'][v]} | "
              f"{s['choice_feasible'][v]} |" for v in VARIANTS]
        L += ["", f"v* = {sc['v_star']}; bound (10th percentile of S_v* - S_V0, cell bootstrap) = "
              f"{_fmt(sc['bound'])}; oracle pass rate on these traces {_fmt(sc['oracle_pass_rate'], 3)}.", ""]
    for which, title in (("scoring", "scoring traces"), ("validation", "validation seeds (sensitivity only)")):
        x = s.get(which)
        if not x:
            continue
        L += [f"## False-pass rates, {title}", "",
              "Of the cheapest V0-feasible configs that each variant also predicts feasible, the fraction failing "
              "4 of 5. Control: V0 on the task with the gap removed.", "",
              "| Set | V0 | V1 | V2 | control V0 |", "| --- | --- | --- | --- | --- |"]
        for k in ("top20", "top5"):
            L.append(f"| all, {k} | " + " | ".join(_fp(x[f'false_pass_{k}'][v]) for v in VARIANTS)
                     + f" | {_fp(x[f'control_v0_false_pass_{k}'])} |")
        for scen, y in x["by_scenario"].items():
            for k in ("top20", "top5"):
                L.append(f"| {scen}, {k} | " + " | ".join(_fp(y[f'false_pass_{k}'][v]) for v in VARIANTS)
                         + f" | {_fp(y[f'control_v0_false_pass_{k}'])} |")
        L += ["", "| Scenario | tasks | S_V0 | S_V1 | S_V2 | differs V1 | differs V2 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for scen, y in x["by_scenario"].items():
            L.append(f"| {scen} | {y['n_tasks']} | " + " | ".join(_fmt(y['S'][v]) for v in VARIANTS)
                     + f" | {y['choice_differs_from_v0']['V1']} | {y['choice_differs_from_v0']['V2']} |")
        if which == "validation":
            L += ["", f"Rule applied to validation seeds (sensitivity only, not the decision): v* = {x['v_star']}, "
                  f"bound {_fmt(x['bound'])}, would give {x['decision']}; S = "
                  + ", ".join(f"{v} {_fmt(x['S'][v])}" for v in VARIANTS) + "."]
        L.append("")
    L += ["## Power", "", f"n over the 20 cheapest V0-feasible configs: {s['n_distribution_top20']}", "",
          "By scenario: " + "; ".join(f"{k} {v}" for k, v in s["n_distribution_top20_by_scenario"].items()), "",
          "n at each variant's choice: " + "; ".join(f"{v} {s['n_distribution_choices'][v]}" for v in VARIANTS), "",
          "## Slots", "", "Rejection counts include speculative attempts run in parallel after the winning one, so an "
          "accepted slot can show rejections with higher attempt numbers.", "", "| Slot | cell | accepted task | attempts | rejections by step |", "| --- | --- | --- | --- | --- |"]
    L += [f"| {x['slot']} | {x['cell']} | {x['task_id'] or 'EMPTY'} | {x['attempts']} | {x['rejections']} |"
          for x in d["slots"]]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- driver

def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout.strip()


def draw(out_dir: Path, limit: int | None, workers: int, namespace: str = NAMESPACE,
         seed: int = SEED) -> tuple[list[TaskSpec], list[dict]]:
    """Generate the rerank-std gap tasks; return (accepted tasks with their cell, slot records)."""
    main = generate_v2.main_slots_v2b(replicates=REPLICATES, namespace=namespace, profiles=(PROFILE,))
    if limit is not None:
        main = main[:limit]
    log = out_dir / "generation_log.jsonl"
    res = generate.generate(main, [], seed=seed, out=out_dir / "tasks_gap.jsonl", log_path=log, workers=workers,
                            sampler=tune_v2.sampler_for(None, PROFILES))
    rej = defaultdict(Counter)
    for line in log.read_text().splitlines():
        rec = json.loads(line)
        if not rec["accepted"]:
            rej[rec["slot"]][rec["step"]] += 1
    by_index = {st.slot.index: st for st in res["states"]}
    tasks, slots = [], []
    for s in main:
        st = by_index[s.index]
        cell = f"{s.scenario}-{s.profile}-t{s.tightness}"
        slots.append({"slot": s.name, "cell": cell, "task_id": st.task.task_id if st.task else None,
                      "attempts": st.attempts, "rejections": dict(sorted(rej[s.name].items()))})
        if st.task is not None:
            tasks.append((st.task, cell))
    return tasks, slots


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="smoke run: the first N slots, written to smoke/")
    ap.add_argument("--namespace", default=NAMESPACE, help="generation namespace (default: the devg2 run)")
    ap.add_argument("--seed", type=int, default=SEED, help="generation seed (default: the devg2 run)")
    ap.add_argument("--out", type=Path, default=OUT, help="output directory (default: the devg2 results)")
    a = ap.parse_args(argv)
    out_dir = a.out / "smoke" if a.limit is not None else a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tasks, slots = draw(out_dir, a.limit, a.workers, a.namespace, a.seed)
    gen_s = time.perf_counter() - t0
    for t, _ in tasks:
        _check_scope(t)
    print(f"generation: {len(tasks)} accepted of {len(slots)} slots in {gen_s:.0f}s; measuring", file=sys.stderr)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(measure, [t for t, _ in tasks]))
    for r, (_, cell) in zip(rows, tasks):
        r["cell"] = cell
    summ = summarize(rows, slots)
    d = {"spec": "docs/tasks/07-planner-gap-check.md", "profiles": "data/v2/profiles_rebuilt.json",
         "profiles_sha256": hashlib.sha256(PROFILES.read_bytes()).hexdigest(), "git_head": _git_head(),
         "namespace": a.namespace, "seed": a.seed, "limit": a.limit, "workers": a.workers,
         "planner_margin": analytic.PLANNER_MARGIN,
         "generate_wall_s": round(gen_s, 1), "wall_s": round(time.perf_counter() - t0, 1),
         "decision": summ["scoring"]["decision"] if "scoring" in summ else None,
         "summary": summ, "slots": slots, "tasks": rows}
    (out_dir / "summary.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(render_md(d))
    print(f"decision: {d['decision']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

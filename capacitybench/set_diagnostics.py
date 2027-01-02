"""Set-level R5 diagnostics for a v2 task file (docs/v2/redesign-spec.md R5; red-team B1).

Non-LLM code only. Reads a task file and reports the shortcut-family means and the gate statistic Gamma
(docs/v2/preregistration.md section 3.1, F1-F2), the fixed-template score, the oracles' spread over the template knobs and GPUs, the distinct-oracle count and `generate --check`.
These metrics are set-level: they never keep or reject a single task (generation never imports this).

    python -m capacitybench.set_diagnostics --tasks PATH [--slots GENERATION_LOG] [--workers N] [--json OUT]

Gamma = max over the family S of each member's mean score; it must be <= 0.60. A member that cannot be
computed (`constant_loco` needs --slots; the generation-time baselines need a graded task file) blocks a pass.

Exit code 0 iff every R5 verdict holds.

Report-only diagnostics (preregistration B1.9; plan 2026-12-24 Task 5): `reliability_audit`, `resolve_spread`,
`chance_constrained_oracle` and `score_intervals`. They simulate only `derive_seed(task_id, "stability", i)` traces
(the audit also reads the oracle seeds, to find the configs the registered rule passes), never a held-out, validation
or dev seed (AGENTS.md rule 14), and they never keep, reject or re-score a task. Index ranges of the stability role:
0..m-1 (audit, chance-constrained arm, re-solve evaluation set 0..4), 100 + 5j + i (re-solves), 200 + 5j + i
(score intervals)."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from capacitybench import generate as gen
from capacitybench import generate_v2 as g2
from capacitybench import grade, oracle, search, shortcut_gate
from capacitybench.schema import Config, SimResult, TaskSpec, derive_seed
from capacitybench.sim import meets
from capacitybench.slots import load_slots
from capacitybench.traffic import arrivals

R5 = {"gamma_max": shortcut_gate.GATE_LIMIT, "fixed_template_max": 0.30, "off_template_min": 0.25,
      "gpu_max_share": 0.50, "gpu_effective_min": 3.0, "distinct_min": 40}  # GPU lines: Deviations row, 2026-12-23
TEMPLATE_VALUES = {"wait_ms": 0, "buffer_containers": 0, "max_containers": 4, "scaledown_window_s": 10}


def _template_probe_score(task: TaskSpec) -> float:
    hist = search.template_probe_search(task, search.dev_probe(task), 8)
    return search.grade_config(task, search.choose(task, hist, 0.0)).score


def _fixed_template_score(task: TaskSpec) -> float:
    return search.grade_config(task, search.fixed_template_config(task)).score


def _scores(fn: Callable[[TaskSpec], float], tasks: Sequence[TaskSpec], workers: int) -> dict[str, float]:
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            vals = list(ex.map(fn, tasks))
    else:
        vals = [fn(t) for t in tasks]
    return {t.task_id: float(v) for t, v in zip(tasks, vals)}


def template_probe_scores(tasks: Sequence[TaskSpec], workers: int = 1) -> dict[str, float]:
    """template_probe at delta = 0: `search.choose` on its 8 dev-trace probes, graded on held-out."""
    return _scores(_template_probe_score, tasks, workers)


def _reference_rule_score(task: TaskSpec) -> float:
    return search.grade_config(task, search.reference_rule_config(task)).score


def _template_probe_long_score(task: TaskSpec) -> float:
    hist = search.template_probe_long_search(task, search.dev_probe(task), 8)
    return search.grade_config(task, search.choose(task, hist, 0.0)).score


def _constant_loco_scores(tasks: Sequence[TaskSpec], slots: dict[str, int]) -> dict[str, float]:
    from capacitybench import analytic
    return {t.task_id: search.grade_config(t, analytic.constant_guess(t, tasks, slots)).score for t in tasks}


def family_scores(tasks: Sequence[TaskSpec], workers: int = 1, slots: dict[str, int] | None = None,
                  tp: dict | None = None, ft: dict | None = None) -> dict[str, dict[str, float]]:
    """member -> {task_id: score} for the members of the shortcut family S that can be computed here (F1):
    the generation-time baselines in each task record, fixed_template, reference_rule, template_probe,
    template_probe_long and, with `slots`, constant_loco (cells as clusters). A member not computable is absent."""
    tasks = list(tasks)
    ids = [t.task_id for t in tasks]
    gen_time = shortcut_gate.task_baseline_scores({t.task_id: t for t in tasks})
    out = {m: gen_time[key] for m, key in (("naive", "naive"), ("over_provision", "over"), ("heuristic", "heuristic"),
                                          ("random_uniform", "random")) if all(i in gen_time[key] for i in ids)}
    out["fixed_template"] = ft if ft is not None else fixed_template_scores(tasks, workers)
    out["reference_rule"] = _scores(_reference_rule_score, tasks, workers)
    out["template_probe"] = tp if tp is not None else template_probe_scores(tasks, workers)
    out["template_probe_long"] = _scores(_template_probe_long_score, tasks, workers)
    if slots is not None and shortcut_gate.cell_map_problem(ids, slots, g2.N_CELLS) is None:
        out["constant_loco"] = _constant_loco_scores(tasks, slots)
    return {m: out[m] for m in shortcut_gate.MEMBERS if m in out}


def fixed_template_scores(tasks: Sequence[TaskSpec], workers: int = 1) -> dict[str, float]:
    """The single fixed template config, graded on held-out (oneshot, no probes)."""
    return _scores(_fixed_template_score, tasks, workers)


def _tightness(task_id: str) -> str | None:
    m = re.search(r"-t(\d+(?:\.\d+)?)(?:-|$)", task_id)
    return m.group(1) if m else None


def _mean_by(tasks: Sequence[TaskSpec], scores: dict[str, float], key: Callable[[TaskSpec], object]) -> dict:
    groups: dict[str, list[float]] = defaultdict(list)
    for t in tasks:
        groups[str(key(t))].append(scores[t.task_id])
    return {k: float(np.mean(v)) for k, v in sorted(groups.items())}


def set_metrics(tasks: Sequence[TaskSpec], check_rc: int, workers: int = 1, *,
                scores_override: tuple[dict, dict] | None = None, family_override: dict | None = None,
                slots: dict[str, int] | None = None) -> dict:
    """Every R5 metric. `scores_override` = (template_probe scores, fixed-template scores) by task_id and
    `family_override` = member -> scores, used instead of simulating (tests). Shares are over the tasks that
    have an oracle. Gamma is over the family members present; `family_missing` lists the rest (they block a pass)."""
    tasks = list(tasks)
    if scores_override is not None:
        tp, ft = scores_override
    else:
        tp, ft = template_probe_scores(tasks, workers), fixed_template_scores(tasks, workers)
    fam = family_override if family_override is not None else family_scores(tasks, workers, slots, tp=tp, ft=ft)
    ids = [t.task_id for t in tasks]
    fam = {m: sc for m, sc in fam.items() if all(i in sc for i in ids)}
    missing = {m: "not computed for every task" for m in shortcut_gate.MEMBERS if m not in fam}
    if "constant_loco" in missing and slots is None:
        missing["constant_loco"] = "needs --slots (the generation log: cells as clusters)"
    elif "constant_loco" in missing:
        missing["constant_loco"] = "cannot verify the cell map: " + str(shortcut_gate.cell_map_problem(ids, slots, g2.N_CELLS))
    gamma, fstar = shortcut_gate.gamma_of(fam, ids)
    oracles = [t.oracle.config for t in tasks if t.oracle is not None]
    n_o = len(oracles)
    gpus = list(dict.fromkeys(g for t in tasks for g in t.space.gpus))
    gpu_n = Counter(c.gpu for c in oracles)
    tp_vals = [tp[t.task_id] for t in tasks]
    return dict(
        n_tasks=len(tasks),
        gamma=gamma, fstar=fstar, family_means=shortcut_gate.family_means(fam, ids), family_missing=missing,
        template_probe_mean=float(np.mean(tp_vals)) if tasks else float("nan"),
        template_probe_pass=float(np.mean([s > 0 for s in tp_vals])) if tasks else float("nan"),
        fixed_template_mean=float(np.mean([ft[t.task_id] for t in tasks])) if tasks else float("nan"),
        off_template_share={k: (sum(getattr(c, k) != v for c in oracles) / n_o if n_o else 0.0)
                            for k, v in TEMPLATE_VALUES.items()},
        gpu_share={g: (gpu_n.get(g, 0) / n_o if n_o else 0.0) for g in gpus},
        distinct_oracle_configs=len(set(oracles)),
        by_stratum=dict(scenario=_mean_by(tasks, tp, lambda t: t.scenario),
                        profile=_mean_by(tasks, tp, lambda t: t.profile),
                        tightness=_mean_by(tasks, tp, lambda t: _tightness(t.task_id))),
        substitutions=sum(t.substituted_from is not None for t in tasks),
        check_rc=check_rc,
    )


def gpu_effective_n(share: dict[str, float]) -> float:
    """Effective number of oracle GPUs, 1 / sum(p^2) (inverse Simpson); 0 with no oracles."""
    s = sum(p * p for p in share.values())
    return 1.0 / s if s > 0 else 0.0


def r5_verdict(m: dict) -> dict[str, bool]:
    """True = the R5 threshold holds. Comparisons are inclusive."""
    v = {"gamma": shortcut_gate.gate_passes(m["gamma"], m["family_missing"]),
         "fixed_template": m["fixed_template_mean"] <= R5["fixed_template_max"]}
    for k in TEMPLATE_VALUES:
        v[f"off_{k}"] = m["off_template_share"][k] >= R5["off_template_min"]
    v["gpu_max_share"] = max(m["gpu_share"].values(), default=0.0) <= R5["gpu_max_share"]
    v["gpu_effective"] = gpu_effective_n(m["gpu_share"]) >= R5["gpu_effective_min"] - 1e-9
    v["distinct"] = m["distinct_oracle_configs"] >= R5["distinct_min"]
    v["acceptance"] = m["check_rc"] == 0
    return v


def _table(m: dict, v: dict[str, bool]) -> list[str]:
    rows = [("gamma", "Gamma = max family mean", m["gamma"], f"<= {R5['gamma_max']}"),
            ("fixed_template", "fixed template mean", m["fixed_template_mean"], f"<= {R5['fixed_template_max']}")]
    rows += [(f"off_{k}", f"off-template share {k} != {tv}", m["off_template_share"][k], f">= {R5['off_template_min']}")
             for k, tv in TEMPLATE_VALUES.items()]
    rows += [("gpu_max_share", f"largest oracle GPU share ({max(m['gpu_share'], key=m['gpu_share'].get, default='-')})",
              max(m["gpu_share"].values(), default=0.0), f"<= {R5['gpu_max_share']}"),
             ("gpu_effective", "effective oracle GPUs 1/sum(p^2)", gpu_effective_n(m["gpu_share"]),
              f">= {R5['gpu_effective_min']}")]
    rows += [("distinct", "distinct oracle configs", m["distinct_oracle_configs"], f">= {R5['distinct_min']}"),
             ("acceptance", "generate --check exit code", m["check_rc"], "== 0")]
    out = [f"Shortcut family S (F1): Gamma = {m['gamma']:.4f} (F* = {m['fstar']})"]
    out += [f"  {name}: {m['family_means'][name]:.4f}" if name in m["family_means"]
            else f"  {name}: MISSING ({m['family_missing'].get(name, 'not computed')})"
            for name in shortcut_gate.MEMBERS]
    if m["family_missing"]:
        out.append("  family incomplete: a pass cannot be claimed (F1)")
    out += [f"{'metric':<44} {'value':>8}  {'threshold':<10} verdict"]
    for key, name, val, thr in rows:
        sval = f"{val:.4f}" if isinstance(val, float) else str(val)
        out.append(f"{name:<44} {sval:>8}  {thr:<10} {'PASS' if v[key] else 'FAIL'}")
    return out


# ---------------------------------------------------------------- report-only diagnostics (stability seeds)

STABILITY = "stability"
NEAR_ORACLE_FRAC = 0.10  # the audit covers every passing config within 10% of the oracle's cost
RESOLVE_BASE, INTERVAL_BASE = 100, 200  # stability index offsets: re-solve seed sets, score-interval seed sets
QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)


def stability_seeds(task_id: str, idx) -> list[int]:
    return [derive_seed(task_id, STABILITY, i) for i in idx]


def p_at_least(p: float, k_min: int = oracle.PASS_MIN, n: int = 5) -> float:
    """P(at least k_min of n traces pass) for a per-trace pass probability p: sum_{k>=k_min} C(n,k) p^k (1-p)^(n-k)."""
    return float(sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(k_min, n + 1)))


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) 1 - alpha interval for k passes of n: bisection on the binomial tails."""
    def solve(f) -> float:  # f increasing in p from below 0 to above 0
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: (1 - _binom_cdf(k - 1, n, p)) - alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: alpha / 2 - _binom_cdf(k, n, p))
    return lower, upper


def _runs(task: TaskSpec, config: Config, seeds: list[int]) -> list[SimResult]:
    """Full simulations (no fail-fast) on the given traces."""
    return grade.evaluate(task, config, seeds, fail_fast=False)


def _ok(task: TaskSpec, r: SimResult) -> bool:
    return (not r.aborted) and all(meets(task, r).values())


def _efficiency(oracle_cost: float, cost: float) -> float:
    return 1.0 if cost <= 0 else min(1.0, oracle_cost / cost)


def _need_oracle(task: TaskSpec) -> None:
    if task.oracle is None:
        raise ValueError(f"{task.task_id}: the diagnostic needs the registered oracle; the task has none")


def _near_oracle_configs(task: TaskSpec, frac: float = NEAR_ORACLE_FRAC) -> list[Config]:
    """The oracle, then every other config passing the registered rule (>= 4 of 5 oracle seeds) at a mean oracle-seed
    cost within `frac` of the oracle's, in lower-bound order (the bound prunes the rest)."""
    _need_oracle(task)
    cap = task.oracle.oracle_cost_usd * (1 + frac)
    n_min = oracle.measured_n_min(task)
    configs = list(task.space.enumerate(task.gpus))
    lbs = [oracle.lower_bound_cost(task, c, n_min) for c in configs]
    out = [task.oracle.config]
    for i in sorted(range(len(configs)), key=lambda i: (lbs[i], i)):
        if lbs[i] > cap * (1 + oracle._STOP_RTOL):
            break
        c = configs[i]
        if c != task.oracle.config:
            cost = oracle._evaluate_config(task, c)
            if cost is not None and cost <= cap:
                out.append(c)
    return out


def reliability_audit(task: TaskSpec, m: int = 100) -> dict:
    """Per-trace pass rate p-hat over m stability traces, with its Clopper-Pearson 95% interval, P(>= 4 of 5) and the
    expected score P(>= 4 of 5) x min(1, oracle cost / cost) (mean full costs on the same traces), for the oracle and
    every passing config within 10% of its cost. `ceiling` is the largest expected score."""
    seeds = stability_seeds(task.task_id, range(m))
    rows = []
    for c in _near_oracle_configs(task):
        rs = _runs(task, c, seeds)
        k = sum(_ok(task, r) for r in rs)
        lo, hi = clopper_pearson(k, m)
        rows.append(dict(config=c.model_dump(), oracle=c == task.oracle.config, passes=k, p_hat=k / m, ci95=[lo, hi],
                         p_4of5=p_at_least(k / m), mean_cost_usd=float(np.mean([r.cost_usd for r in rs]))))
    ref = rows[0]["mean_cost_usd"]
    for r in rows:
        r["expected_score"] = r["p_4of5"] * _efficiency(ref, r["mean_cost_usd"])
    return dict(task_id=task.task_id, m=m, configs=rows, ceiling=max(r["expected_score"] for r in rows))


def resolve_spread(task: TaskSpec, n: int = 10) -> dict:
    """The oracle re-solved n times, on stability seed sets 100 + 5j + i (i = 0..4). Each alternative oracle is scored
    like an answer under the held-out rule, on the stability evaluation set 0..4 against the registered oracle's cost
    there: the oracle-versus-oracle noise floor. `changed_frac` counts a re-solve with no passing config as changed."""
    _need_oracle(task)
    evals = stability_seeds(task.task_id, range(5))
    ref_cost = float(np.mean([r.cost_usd for r in _runs(task, task.oracle.config, evals)]))
    out = []
    for j in range(n):
        seeds = stability_seeds(task.task_id, range(RESOLVE_BASE + 5 * j, RESOLVE_BASE + 5 * j + 5))
        # held-out replaced by the evaluation set, so solve() never touches a held-out seed (rule 14)
        o = oracle.solve(task.model_copy(update={"oracle_seeds": seeds, "heldout_seeds": evals}))
        row = dict(j=j, oracle_seeds=seeds, config=None, oracle_cost_usd=None, eval_cost_usd=None, eval_passes=None,
                   changed=True, score=0.0)
        if o is not None:
            row.update(config=o.config.model_dump(), oracle_cost_usd=o.oracle_cost_usd,
                       eval_cost_usd=o.heldout_cost_usd, eval_passes=o.heldout_passes,
                       changed=o.config != task.oracle.config,
                       score=_efficiency(ref_cost, o.heldout_cost_usd) if o.heldout_passes >= oracle.PASS_MIN else 0.0)
        out.append(row)
    costs = [r["oracle_cost_usd"] for r in out if r["oracle_cost_usd"] is not None]
    scores = [r["score"] for r in out]
    return dict(task_id=task.task_id, n=n, registered_oracle_cost_usd=task.oracle.oracle_cost_usd,
                eval_oracle_cost_usd=ref_cost, resolves=out,
                oracle_cost_quantiles={f"{q:g}": (float(np.quantile(costs, q)) if costs else None) for q in QUANTILES},
                changed_frac=float(np.mean([r["changed"] for r in out])) if out else 0.0,
                score_mean=float(np.mean(scores)) if scores else None, score_min=min(scores, default=None))


def _cc_cost(task: TaskSpec, config: Config, seeds: list[int], max_fail: int) -> tuple[float, int] | None:
    """(mean full cost, passes) if `config` fails at most max_fail of the traces, else None. Fail-fast as in the
    oracle (exact pass/fail); a run cut short is re-simulated in full before its cost enters the mean (rule 13)."""
    fails, results = 0, []
    for s in seeds:
        r = grade.evaluate(task, config, [s], fail_fast=True)[0]
        results.append(r)
        if not _ok(task, r):
            fails += 1
            if fails > max_fail:
                return None
    costs = [(grade.evaluate(task, config, [s])[0] if r.aborted else r).cost_usd for s, r in zip(seeds, results)]
    return float(np.mean(costs)), len(seeds) - fails


def chance_constrained_oracle(task: TaskSpec, n: int = 30, p_min: float = 0.8) -> dict:
    """The cheapest grid config whose Clopper-Pearson 95% lower bound on its per-trace pass probability is >= p_min,
    over n stability traces (so it passes at least k_needed of them), by a full scan in lower-bound order. The bound
    is the oracle's, scaled by (k_needed / n) / 0.8 when k_needed / n < 0.8, so it stays valid. Reports the config,
    its mean cost and that cost relative to the registered oracle's mean cost on the same traces."""
    _need_oracle(task)
    seeds = stability_seeds(task.task_id, range(n))
    k_needed = next((k for k in range(n + 1) if clopper_pearson(k, n)[0] >= p_min), None)
    res = dict(task_id=task.task_id, n=n, p_min=p_min, k_needed=k_needed, config=None, cost_usd=None, passes=None,
               cp_lower=None, oracle_cost_usd=None, oracle_passes=None, cost_vs_oracle=None, evaluated=0)
    if k_needed is None:
        return res
    scale = min(1.0, (k_needed / n) / oracle.LB_FRAC)
    n_min = min(int(np.count_nonzero(arrivals(task.traffic, s) >= 0.0)) for s in seeds)
    configs = list(task.space.enumerate(task.gpus))
    lbs = [scale * oracle.lower_bound_cost(task, c, n_min) for c in configs]
    best = None  # (cost, index, passes)
    for i in sorted(range(len(configs)), key=lambda i: (lbs[i], i)):
        if best is not None and lbs[i] > best[0] * (1 + oracle._STOP_RTOL):
            break
        res["evaluated"] += 1
        got = _cc_cost(task, configs[i], seeds, n - k_needed)
        if got is not None and (best is None or (got[0], i) < best[:2]):
            best = (got[0], i, got[1])
    ref = _runs(task, task.oracle.config, seeds)
    ref_cost = float(np.mean([r.cost_usd for r in ref]))
    res.update(oracle_cost_usd=ref_cost, oracle_passes=sum(_ok(task, r) for r in ref))
    if best is not None:
        cost, i, k = best
        res.update(config=configs[i].model_dump(), cost_usd=cost, passes=k, cp_lower=clopper_pearson(k, n)[0],
                   cost_vs_oracle=cost / ref_cost if ref_cost > 0 else None)
    return res


def _as_config(c) -> Config | None:
    if c is None or isinstance(c, Config):
        return c
    try:
        return Config.model_validate_json(c) if isinstance(c, str) else Config.model_validate(c)
    except ValueError:
        return None


def score_intervals(results, tasks, n_boot: int = 2000, seed: int = 0) -> dict:
    """Two-way bootstrap of the mean score over tasks and five alternative held-out-sized stability seed sets
    (200 + 5j + i). `results`: rows with "task_id" and "config" (a Config, dict or JSON string; None or invalid scores
    0); a task's several rows (epochs) are averaged. Each cell is the score under the held-out rule on that seed set,
    against the registered oracle's cost there. Each replicate resamples tasks and seed sets with replacement."""
    by_id = {t.task_id: t for t in tasks}
    rows: dict[str, list] = defaultdict(list)
    for r in results:
        rows[r["task_id"]].append(_as_config(r.get("config")))
    ids = [i for i in by_id if i in rows]
    S = np.zeros((len(ids), 5))
    for a, tid in enumerate(ids):
        t = by_id[tid]
        _need_oracle(t)
        for j in range(5):
            seeds = stability_seeds(tid, range(INTERVAL_BASE + 5 * j, INTERVAL_BASE + 5 * j + 5))
            ref = float(np.mean([r.cost_usd for r in _runs(t, t.oracle.config, seeds)]))
            vals = []
            for c in rows[tid]:
                if c is None or t.space.validate_config(c, t.gpus) is not None:
                    vals.append(0.0)
                    continue
                rs = _runs(t, c, seeds)
                ok = sum(_ok(t, r) for r in rs) >= oracle.PASS_MIN
                vals.append(_efficiency(ref, float(np.mean([r.cost_usd for r in rs]))) if ok else 0.0)
            S[a, j] = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    boot = np.array([S[np.ix_(rng.integers(len(ids), size=len(ids)), rng.integers(5, size=5))].mean()
                     for _ in range(n_boot)]) if ids else np.zeros(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n_tasks=len(ids), n_sets=5, n_boot=n_boot, seed=seed, mean=float(S.mean()) if ids else 0.0,
                ci95=[float(lo), float(hi)], per_set_mean=[float(x) for x in S.mean(axis=0)] if ids else [0.0] * 5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capacitybench.set_diagnostics", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--slots", default=None, help="generation_log.jsonl: enables constant_loco (cells as clusters)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--json", default=None, help="write metrics and verdicts as JSON")
    a = ap.parse_args(argv)
    rc = gen.check(a.tasks)
    slots = load_slots(a.slots, base=g2.V2B_SLOT_BASE, n_slots=g2.N_CELLS, replicates=g2.REPLICATES) if a.slots else None
    m = set_metrics(gen.read_jsonl(a.tasks), check_rc=rc, workers=a.workers, slots=slots)
    v = r5_verdict(m)
    if "template_probe_pass" in m:
        print(f"template_probe pass rate: {m['template_probe_pass']:.4f}; n_tasks {m.get('n_tasks')}; "
              f"substitutions {m.get('substitutions')}")
    if "by_stratum" in m:
        print("template_probe mean by stratum: " + json.dumps(m["by_stratum"], sort_keys=True))
    print("\n".join(_table(m, v)))
    ok = all(v.values())
    print(f"R5: {'PASS' if ok else 'FAIL'}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"tasks": a.tasks, "metrics": m, "r5": R5, "verdict": v, "pass": ok},
                                           indent=2, sort_keys=True) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

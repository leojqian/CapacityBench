"""Set-level R5 diagnostics for a v2 task file (docs/v2/redesign-spec.md R5; red-team B1).

Non-LLM code only. Reads a task file and reports the shortcut-family means and the gate statistic Gamma
(docs/v2/preregistration.md section 3.1, F1-F2), the fixed-template score, the oracles' spread over the template knobs and GPUs, the distinct-oracle count and `generate --check`.
These metrics are set-level: they never keep or reject a single task (generation never imports this).

    python -m capacitybench.set_diagnostics --tasks PATH [--slots GENERATION_LOG] [--workers N] [--json OUT]

Gamma = max over the family S of each member's mean score; it must be <= 0.60. A member that cannot be
computed (`constant_loco` needs --slots; the generation-time baselines need a graded task file) blocks a pass.

Exit code 0 iff every R5 verdict holds."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from capacitybench import generate as gen
from capacitybench import generate_v2 as g2
from capacitybench import search, shortcut_gate
from capacitybench.schema import TaskSpec
from capacitybench.slots import load_slots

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

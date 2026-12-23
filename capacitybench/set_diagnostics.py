"""Set-level R5 diagnostics for a v2 task file (docs/v2/redesign-spec.md R5; red-team B1).

Non-LLM code only. Reads a task file and reports the template_probe and fixed-template scores, the
oracles' spread over the template knobs and GPUs, the distinct-oracle count and `generate --check`.
These metrics are set-level: they never keep or reject a single task (generation never imports this).

    python -m capacitybench.set_diagnostics --tasks PATH [--workers N] [--json OUT]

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
from capacitybench import search
from capacitybench.schema import TaskSpec

R5 = {"template_probe_max": 0.60, "fixed_template_max": 0.30, "off_template_min": 0.25,
      "gpu_share_min": 0.15, "distinct_min": 40}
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
                scores_override: tuple[dict, dict] | None = None) -> dict:
    """Every R5 metric. `scores_override` = (template_probe scores, fixed-template scores) by task_id,
    used instead of simulating (tests). Shares are over the tasks that have an oracle."""
    tasks = list(tasks)
    if scores_override is not None:
        tp, ft = scores_override
    else:
        tp, ft = template_probe_scores(tasks, workers), fixed_template_scores(tasks, workers)
    oracles = [t.oracle.config for t in tasks if t.oracle is not None]
    n_o = len(oracles)
    gpus = list(dict.fromkeys(g for t in tasks for g in t.space.gpus))
    gpu_n = Counter(c.gpu for c in oracles)
    tp_vals = [tp[t.task_id] for t in tasks]
    return dict(
        n_tasks=len(tasks),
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


def r5_verdict(m: dict) -> dict[str, bool]:
    """True = the R5 threshold holds. Comparisons are inclusive."""
    v = {"template_probe": m["template_probe_mean"] <= R5["template_probe_max"],
         "fixed_template": m["fixed_template_mean"] <= R5["fixed_template_max"]}
    for k in TEMPLATE_VALUES:
        v[f"off_{k}"] = m["off_template_share"][k] >= R5["off_template_min"]
    for g, share in m["gpu_share"].items():
        v[f"gpu_{g}"] = share >= R5["gpu_share_min"]
    v["distinct"] = m["distinct_oracle_configs"] >= R5["distinct_min"]
    v["acceptance"] = m["check_rc"] == 0
    return v


def _table(m: dict, v: dict[str, bool]) -> list[str]:
    rows = [("template_probe", "template_probe mean", m["template_probe_mean"], f"<= {R5['template_probe_max']}"),
            ("fixed_template", "fixed template mean", m["fixed_template_mean"], f"<= {R5['fixed_template_max']}")]
    rows += [(f"off_{k}", f"off-template share {k} != {tv}", m["off_template_share"][k], f">= {R5['off_template_min']}")
             for k, tv in TEMPLATE_VALUES.items()]
    rows += [(f"gpu_{g}", f"oracle GPU share {g}", s, f">= {R5['gpu_share_min']}") for g, s in m["gpu_share"].items()]
    rows += [("distinct", "distinct oracle configs", m["distinct_oracle_configs"], f">= {R5['distinct_min']}"),
             ("acceptance", "generate --check exit code", m["check_rc"], "== 0")]
    out = [f"{'metric':<44} {'value':>8}  {'threshold':<10} verdict"]
    for key, name, val, thr in rows:
        sval = f"{val:.4f}" if isinstance(val, float) else str(val)
        out.append(f"{name:<44} {sval:>8}  {thr:<10} {'PASS' if v[key] else 'FAIL'}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capacitybench.set_diagnostics", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--json", default=None, help="write metrics and verdicts as JSON")
    a = ap.parse_args(argv)
    rc = gen.check(a.tasks)
    m = set_metrics(gen.read_jsonl(a.tasks), check_rc=rc, workers=a.workers)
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

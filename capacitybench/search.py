"""Budget-matched non-LLM search baselines. Each gets the agents' load_test budget: `budget` probes,
each one simulation on the task's dev trace with fail_fast=False. No LLM, held-out, oracle or
validation seed is touched while searching; only `run_task` grades the final choice on held-out seeds."""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from capacitybench.generate import heuristic_config, random_configs, read_jsonl
from capacitybench.grade import grade
from capacitybench.schema import KNOBS, Config, GradeResult, SimResult, TaskSpec, derive_seed
from capacitybench.sim import meets, simulate
from capacitybench.traffic import arrivals

Probe = Callable[[Config], SimResult]
History = list[tuple[Config, SimResult]]


def dev_probe(task: TaskSpec) -> Probe:
    """Same simulation as the agents' load_test tool: dev trace, no fail-fast."""
    arr = arrivals(task.traffic, task.dev_seed)
    return lambda c: simulate(task, c, arr, fail_fast=False)


def n_unmet(task: TaskSpec, r: SimResult) -> int:
    return 3 - sum(meets(task, r).values())


def _values(task: TaskSpec, knob: str) -> list:
    if knob == "gpu":
        return sorted(task.space.gpus, key=lambda n: (task.gpus[n].price_per_s, n))
    return list(getattr(task.space, knob))


def config_rank(task: TaskSpec, c: Config) -> tuple[int, ...]:
    return tuple(_values(task, k).index(getattr(c, k)) if k != "gpu" else task.space.gpus.index(c.gpu) for k in KNOBS)


def _f(task: TaskSpec, r: SimResult) -> tuple[int, float]:
    return (n_unmet(task, r), r.cost_usd)


def choose(task: TaskSpec, history: History) -> Config:
    """Fewest unmet targets, then cheapest, then lowest grid rank."""
    return min(history, key=lambda h: (*_f(task, h[1]), config_rank(task, h[0])))[0]


def random_search(task, probe: Probe, budget: int, rng: np.random.Generator) -> History:
    return [(c, probe(c)) for c in random_configs(task, rng, k=budget)]


def local_search(task, probe: Probe, budget: int, rng: np.random.Generator | None = None) -> History:
    """First-improvement coordinate descent from the heuristic config. `rng` is unused."""
    vals = {k: _values(task, k) for k in KNOBS}
    cur = heuristic_config(task)
    seen = {cur: probe(cur)}
    hist: History = [(cur, seen[cur])]
    while len(hist) < budget:
        moved = False
        for k in KNOBS:
            i = vals[k].index(getattr(cur, k))
            for j in (i - 1, i + 1):
                if not 0 <= j < len(vals[k]):
                    continue
                nb = cur.model_copy(update={k: vals[k][j]})
                if nb in seen or task.space.validate_config(nb, task.gpus) is not None:
                    continue
                if len(hist) >= budget:
                    return hist
                seen[nb] = probe(nb)
                hist.append((nb, seen[nb]))
                if _f(task, seen[nb]) < _f(task, seen[cur]):
                    cur, moved = nb, True
                    break
            if moved:
                break
        if not moved:
            break
    return hist


def tpe_search(task, probe: Probe, budget: int, rng: np.random.Generator) -> History:
    try:
        import optuna
    except ImportError as e:  # pragma: no cover
        raise ImportError("tpe_search needs optuna: pip install -e '.[search]'") from e
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(
        seed=int(rng.integers(2**31 - 1)), n_startup_trials=3))
    penalty = max(g.price_per_s for g in task.gpus.values()) * max(task.space.max_containers) * task.traffic.horizon_s
    cache: dict[Config, float] = {}
    hist: History = []
    for _ in range(200):
        if len(hist) >= budget:
            break
        trial = study.ask()
        c = Config(**{k: trial.suggest_categorical(k, _values(task, k)) for k in KNOBS})
        if task.space.validate_config(c, task.gpus) is not None:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        if c not in cache:
            r = probe(c)
            hist.append((c, r))
            cache[c] = r.cost_usd + n_unmet(task, r) * penalty
        study.tell(trial, cache[c])
    return hist


def dev_exhaustive(task, probe: Probe) -> History:
    return [(c, probe(c)) for c in task.space.enumerate(task.gpus)]


SEARCHERS: dict[str, Callable] = {"random": random_search, "local": local_search, "tpe": tpe_search}


def grade_config(task: TaskSpec, c: Config) -> GradeResult:
    return grade(task, json.dumps({"config": c.model_dump()}))


def _row(task, baseline, rep, hist, probed: bool = True) -> dict:
    c = choose(task, hist) if probed else hist[0][0]
    g = grade_config(task, c)
    return dict(task_id=task.task_id, baseline=baseline, rep=rep, config=json.dumps(c.model_dump()),
                n_probes=len(hist) if probed else 0, valid=g.valid, passed=g.passed, efficiency=g.efficiency, score=g.score)


def run_task(task: TaskSpec, budget: int = 8, reps: int = 10, others: Sequence[TaskSpec] = ()) -> list[dict]:
    probe = dev_probe(task)
    rows = []
    for name in ("random", "tpe"):
        for rep in range(reps):
            rng = np.random.default_rng(derive_seed(task.task_id, f"search:{name}", rep))
            rows.append(_row(task, name, rep, SEARCHERS[name](task, probe, budget, rng)))
    rows.append(_row(task, "local", 0, local_search(task, probe, budget)))
    rows.append(_row(task, "dev_exhaustive", 0, dev_exhaustive(task, probe)))
    from capacitybench import analytic  # late import: analytic imports this module
    for name, c in (("queueing", analytic.queueing_planner(task)), ("constant", analytic.constant_guess(task, others))):
        rows.append(_row(task, name, 0, [(c, None)], probed=False))
    return rows


def _run(args) -> list[dict]:
    task, budget, reps, others = args
    return run_task(task, budget, reps, others)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tasks = list(read_jsonl(a.tasks))
    jobs = [(t, a.budget, a.reps, tasks) for t in tasks]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for rs in ex.map(_run, jobs) for r in rs]
    rows.sort(key=lambda r: (r["task_id"], r["baseline"], r["rep"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

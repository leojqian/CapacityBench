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

from capacitybench.generate import fastest_gpu, heuristic_config, random_configs, read_jsonl, reference_config
from capacitybench.grade import grade
from capacitybench.schema import KNOBS, Config, GradeResult, SimResult, TaskSpec, derive_seed, interp_latency
from capacitybench.sim import meets, simulate
from capacitybench.slots import load_slots
from capacitybench.traffic import arrivals

Probe = Callable[[Config], SimResult]
History = list[tuple[Config, SimResult]]


def dev_probe(task: TaskSpec) -> Probe:
    """Same simulation as the agents' load_test tool: dev trace, no fail-fast."""
    arr = arrivals(task.traffic, task.dev_seed)
    return lambda c: simulate(task, c, arr, fail_fast=False, trace_seed=task.dev_seed)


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


DELTAS = (0.0, 0.05, 0.10, 0.20)


def _passes_with_margin(task: TaskSpec, r: SimResult, delta: float) -> bool:
    tg = task.targets  # mirrors sim.meets, with the p95 and idle thresholds tightened by (1 - delta)
    return (r.p95_ms <= (1 - delta) * tg.p95_ms and r.idle_usd <= (1 - delta) * tg.idle_budget_usd
            and r.served_frac >= tg.served_frac)


def choose(task: TaskSpec, history: History, delta: float = 0.0) -> Config:
    """Cheapest probe passing every target with margin `delta` (tie: lowest grid rank); if none,
    fewest unmet targets, then cheapest, then lowest grid rank. delta=0 is the original rule."""
    ok = [h for h in history if _passes_with_margin(task, h[1], delta)]
    if ok:
        return min(ok, key=lambda h: (h[1].cost_usd, config_rank(task, h[0])))[0]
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


def local_rs_search(task, probe: Probe, budget: int, rng: np.random.Generator) -> History:
    """Coordinate descent (as `local_search`) from a random valid config; when stuck, restart from a
    new unprobed random config until the budget is spent. No config is probed twice."""
    vals = {k: _values(task, k) for k in KNOBS}
    seen: dict[Config, SimResult] = {}
    hist: History = []

    def visit(c: Config) -> SimResult:
        seen[c] = probe(c)
        hist.append((c, seen[c]))
        return seen[c]

    for _ in range(100 * budget):
        if len(hist) >= budget:
            break
        start = random_configs(task, rng, k=1)[0]
        if start in seen:
            continue
        cur = start
        visit(cur)
        moved = True
        while moved and len(hist) < budget:
            moved = False
            for k in KNOBS:
                i = vals[k].index(getattr(cur, k))
                for j in (i - 1, i + 1):
                    if not 0 <= j < len(vals[k]) or len(hist) >= budget:
                        continue
                    nb = cur.model_copy(update={k: vals[k][j]})
                    if nb in seen or task.space.validate_config(nb, task.gpus) is not None:
                        continue
                    visit(nb)
                    if _f(task, seen[nb]) < _f(task, seen[cur]):
                        cur, moved = nb, True
                        break
                if moved:
                    break
    return hist


def _penalty(task: TaskSpec) -> float:
    return max(g.price_per_s for g in task.gpus.values()) * max(task.space.max_containers) * task.traffic.horizon_s


def _tpe(task, probe: Probe, budget: int, rng: np.random.Generator, warm: bool) -> History:
    try:
        import optuna
    except ImportError as e:  # pragma: no cover
        raise ImportError("tpe_search needs optuna: pip install -e '.[search]'") from e
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(
        seed=int(rng.integers(2**31 - 1)), n_startup_trials=3))
    if warm:
        h0 = heuristic_config(task)
        study.enqueue_trial({k: getattr(h0, k) for k in KNOBS})
    penalty = _penalty(task)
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
            cache[c] = (r, r.cost_usd + n_unmet(task, r) * penalty)
        r, val = cache[c]
        hist.append((c, r))  # a repeated config consumes a probe, as the agents' load_test does
        study.tell(trial, val)
    return hist


def tpe_search(task, probe: Probe, budget: int, rng: np.random.Generator) -> History:
    return _tpe(task, probe, budget, rng, warm=False)


def tpe_warm_search(task, probe: Probe, budget: int, rng: np.random.Generator) -> History:
    """TPE with the heuristic config enqueued as the first trial."""
    return _tpe(task, probe, budget, rng, warm=True)


def _matern52(a: np.ndarray, b: np.ndarray, ls: float = 0.3) -> np.ndarray:
    d = np.sqrt(np.maximum(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1), 0.0)) / ls
    return (1 + np.sqrt(5) * d + 5 * d**2 / 3) * np.exp(-np.sqrt(5) * d)


def gpbo_search(task, probe: Probe, budget: int, rng: np.random.Generator) -> History:
    """CherryPick-style GP expected improvement over the whole valid grid. Fixed Matern-5/2 kernel
    (length scale 0.3, signal variance 1, noise 1e-6), objective log(cost) + n_unmet*log(penalty),
    standardised before fitting. Probe 1 = heuristic, probe 2 = a random valid config, then argmax EI
    over all unprobed valid configs (tie: lowest grid rank). Repeats are impossible."""
    from math import erf, log, pi, sqrt
    cfgs = sorted(task.space.enumerate(task.gpus), key=lambda c: config_rank(task, c))
    vals = {k: _values(task, k) for k in KNOBS}
    X = np.array([[(vals[k].index(getattr(c, k)) / max(len(vals[k]) - 1, 1)) for k in KNOBS] for c in cfgs])
    index = {c: i for i, c in enumerate(cfgs)}
    logpen = log(_penalty(task))
    hist: History = []
    ys: list[float] = []
    done: list[int] = []

    def visit(c: Config) -> None:
        r = probe(c)
        hist.append((c, r))
        done.append(index[c])
        ys.append(log(max(r.cost_usd, 1e-12)) + n_unmet(task, r) * logpen)

    visit(heuristic_config(task))
    if budget > 1:
        for c in random_configs(task, rng, k=2):
            if index[c] != done[0]:
                visit(c)
                break
    erf_v = np.vectorize(erf)
    while len(hist) < budget:
        y = np.array(ys)
        mu_y, sd_y = y.mean(), y.std() or 1.0
        z = (y - mu_y) / sd_y
        Xo = X[done]
        K = _matern52(Xo, Xo) + 1e-6 * np.eye(len(done))
        L = np.linalg.cholesky(K)
        Ks = _matern52(X, Xo)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, z))
        mu = Ks @ alpha
        v = np.linalg.solve(L, Ks.T)
        sd = np.sqrt(np.maximum(1.0 - (v**2).sum(0), 1e-12))
        imp = z.min() - mu
        u = imp / sd
        ei = imp * 0.5 * (1 + erf_v(u / sqrt(2))) + sd * np.exp(-0.5 * u**2) / sqrt(2 * pi)
        ei[done] = -np.inf
        visit(cfgs[int(np.argmax(ei))])  # argmax returns the first max = lowest grid rank
    return hist


def plan_probe_search(task, probe: Probe, budget: int, margin: float) -> History:
    """Plan-then-probe: walk planner v2's ranking (`analytic.ranked_v2`: predicted-feasible under
    `margin` cheapest first, then the rest by predicted p95) and probe each config whose rounded
    prediction (`analytic.prediction_key`) differs from every one already probed, until `budget` probes.
    The first probe is planner v2's own choice. If fewer than `budget` distinct predictions exist, the
    remaining probes take the skipped configs in ranking order. Deterministic; no config is probed twice."""
    from capacitybench import analytic  # late import: analytic imports this module
    ranked = analytic.ranked_v2(task, margin)
    seen, pick, skipped = set(), [], []
    for c, p in ranked:
        if len(pick) >= budget:
            break
        key = analytic.prediction_key(p)
        (skipped if key in seen else pick).append(c)
        seen.add(key)
    pick += skipped[:budget - len(pick)]
    return [(c, probe(c)) for c in pick]


def _largest_batch(task: TaskSpec, gpu: str) -> int:
    return max(b for b in task.space.max_batch_size if b <= task.gpus[gpu].max_batch)


def template_gpus(task: TaskSpec) -> tuple[str, ...]:
    """Registered GPU rule of `template_probe` (prompt facts only): the fastest GPU (lowest batch-32
    latency, `generate.fastest_gpu`), then among the others the lowest price_per_s * latency(b*) / b*,
    b* = the largest grid batch the GPU allows (ties: space order). Length min(2, n_gpus)."""
    first = fastest_gpu(task)
    rest = [g for g in task.space.gpus if g in task.gpus and g != first]
    if not rest:
        return (first,)

    def per_request(g: str) -> float:
        b = _largest_batch(task, g)
        return task.gpus[g].price_per_s * interp_latency(task.gpus[g], b) / b

    return (first, min(rest, key=per_request))


def template_config(task: TaskSpec, gpu: str, min_containers: int, scaledown_window_s: int | None = None) -> Config:
    """The cost-minimal template: largest allowed grid batch, smallest wait, buffer and scaledown (or the
    given `scaledown_window_s`), and the smallest max_containers >= min_containers."""
    sp = task.space
    return Config(gpu=gpu, max_batch_size=_largest_batch(task, gpu), wait_ms=min(sp.wait_ms),
                  min_containers=min_containers, buffer_containers=min(sp.buffer_containers),
                  max_containers=min(v for v in sp.max_containers if v >= min_containers),
                  scaledown_window_s=min(sp.scaledown_window_s) if scaledown_window_s is None else scaledown_window_s)


def template_probe_search(task, probe: Probe, budget: int = 8, rng=None, scaledown_window_s: int | None = None) -> History:
    """Red-team B1's 8-probe rule: `template_gpus` x min_containers ascending (GPU 1 first), each as
    `template_config`, truncated to `budget`. Deterministic; `rng` is unused."""
    cfgs = [template_config(task, g, m, scaledown_window_s)
            for g in template_gpus(task) for m in sorted(task.space.min_containers)]
    return [(c, probe(c)) for c in cfgs[:budget]]


LONG_SCALEDOWN_S = 180  # prereg 3.1 F1: template_probe_long


def template_probe_long_search(task, probe: Probe, budget: int = 8, rng=None) -> History:
    """Shortcut-family member (prereg 3.1 F1): `template_probe`'s probe set with scaledown_window_s = 180.
    Every real grid has 180 (it is the grid maximum); a synthetic test grid without it uses its own maximum."""
    sd = LONG_SCALEDOWN_S if LONG_SCALEDOWN_S in task.space.scaledown_window_s else max(task.space.scaledown_window_s)
    return template_probe_search(task, probe, budget, rng, scaledown_window_s=sd)


def reference_rule_config(task: TaskSpec) -> Config:
    """Shortcut-family member (prereg 3.1 F1): `generate.reference_config`, the rule that sets the v1 targets. No calls."""
    return reference_config(task)


FIXED_TEMPLATE: dict = dict(gpu="A100-40GB", max_batch_size=32, wait_ms=0, min_containers=1, buffer_containers=0,
                            max_containers=4, scaledown_window_s=10)


def fixed_template_config(task: TaskSpec) -> Config:
    """The single fixed v1-modal config, a oneshot reference beside V4 (the same on every task)."""
    return Config(**FIXED_TEMPLATE)


# tuned on v1 only (results/v2/calibration_v1.md, pass 2; at margin 1.1 all four deltas tie, the rule
# takes the smallest), frozen before any v2 model run
DELTA_STAR = 0.0


def dev_exhaustive(task, probe: Probe) -> History:
    return [(c, probe(c)) for c in task.space.enumerate(task.gpus)]


SEARCHERS: dict[str, Callable] = {"random": random_search, "local": local_search, "tpe": tpe_search,
                                  "tpe_warm": tpe_warm_search, "local_rs": local_rs_search, "gpbo": gpbo_search}
STOCHASTIC = ("random", "tpe", "tpe_warm", "local_rs", "gpbo")


def grade_config(task: TaskSpec, c: Config) -> GradeResult:
    return grade(task, json.dumps({"config": c.model_dump()}))


def _row(task, baseline, rep, hist, probed: bool = True, delta: float = 0.0) -> dict:
    # unprobed baselines pass a dummy history [(c, None)]: only its single config is read
    c = choose(task, hist, delta) if probed else hist[0][0]
    g = grade_config(task, c)
    return dict(task_id=task.task_id, baseline=baseline, rep=rep, delta=delta, config=json.dumps(c.model_dump()),
                n_probes=len(hist) if probed else 0, valid=g.valid, passed=g.passed, efficiency=g.efficiency, score=g.score)


def run_task(task: TaskSpec, budget: int = 8, reps: int = 10, others: Sequence[TaskSpec] = (),
             slots: dict[str, int] | None = None) -> list[dict]:
    probe = dev_probe(task)
    rows = []

    def add(name, rep, hist):
        rows.extend(_row(task, name, rep, hist, delta=d) for d in DELTAS)

    for name in STOCHASTIC:
        for rep in range(reps):
            rng = np.random.default_rng(derive_seed(task.task_id, f"search:{name}", rep))
            add(name, rep, SEARCHERS[name](task, probe, budget, rng))
    add("local", 0, local_search(task, probe, budget))
    rows.append(_row(task, "dev_exhaustive", 0, dev_exhaustive(task, probe)))
    from capacitybench import analytic  # late import: analytic imports this module
    add("plan_probe", 0, plan_probe_search(task, probe, budget, analytic.PLANNER_MARGIN))
    add("template_probe", 0, template_probe_search(task, probe, budget))
    add("template_probe_long", 0, template_probe_long_search(task, probe, budget))
    guesses = [("queueing", analytic.queueing_planner(task)),
               ("queueing_v2", analytic.queueing_planner_v2(task, analytic.PLANNER_MARGIN)),
               ("constant", analytic.constant_guess(task, others, slots)),
               ("fixed_template", fixed_template_config(task)),
               ("reference_rule", reference_rule_config(task))]
    sib = analytic.sibling_guess(task, others, slots) if slots is not None else None
    if sib is not None:
        guesses.append(("sibling", sib))
    for name, c in guesses:
        rows.append(_row(task, name, 0, [(c, None)], probed=False))
    return rows


def _run(args) -> list[dict]:
    task, budget, reps, others, slots = args
    return run_task(task, budget, reps, others, slots)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--slots", default=None, help="generation_log.jsonl: enables leave-slot-out constant and sibling")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tasks = list(read_jsonl(a.tasks))
    from capacitybench import generate_v2 as g2

    # --slots is a v2 path: the v2b cell map, (slot_index - 400) % 48 (slots.py defaults are 200/24 until Task 7)
    slots = load_slots(a.slots, base=g2.V2B_SLOT_BASE, n_slots=g2.N_CELLS, replicates=g2.REPLICATES) if a.slots else None
    jobs = [(t, a.budget, a.reps, tasks, slots) for t in tasks]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for rs in ex.map(_run, jobs) for r in rs]
    rows.sort(key=lambda r: (r["task_id"], r["baseline"], r["rep"], r["delta"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

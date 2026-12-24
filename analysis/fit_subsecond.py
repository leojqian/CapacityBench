"""Pre-registered sub-second fit, oracle agreement with the real-window bootstrap, and the default-mode rule (B1.2, B1.3).

The fit uses the fit-half real windows only; the check half is reported and never tuned on. CPU only.

Usage:
  python -m analysis.fit_subsecond --artifact data/v2/subsecond_artifact.json --code CODE.csv --conv CONV.csv \
      --tasks data/v2/tasks.jsonl --n-tasks 12 [--cache-dir DIR] [--modal-probe PROBE.json] [--processes N] --out data/v2/subsecond_fit.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from analysis.subsecond_real import bootstrap_window, load_azure_llm, real_windows, window_stats_subsecond
from capacitybench import grade as _grade
from capacitybench import oracle as _oracle
from capacitybench.schema import Config, SubsecondSpec, TaskSpec, TrafficSpec, derive_seed
from capacitybench.sim import meets
from capacitybench.traffic import arrivals

STATS = ("cv", "idc_10ms", "idc_100ms", "idc_1s", "idc_10s", "idc_60s", "gap_lag1", "count_lag1", "share_sub_ms")
SIGNED = ("gap_lag1", "count_lag1")  # can be <= 0: compared as log((1+a)/(1+b)) (Ruling R5, see the Deviations table)
# Rate bands of B1.2: real windows in [lo, hi) are compared with simulation at `rate` req/s.
BANDS = (("10-25", 10.0, 25.0, 20), ("25-50", 25.0, 50.0, 30), ("50-100", 50.0, 100.000001, 60))
WINDOW_S = 600
N_SIM_WINDOWS = 5
N_PASSFAIL_CONFIGS = 200
_EPS = 1e-12


# ---------------------------------------------------------------- objective and fit


def _median(rows, key):
    v = np.array([r[key] for r in rows], dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


def medians(rows) -> dict:
    return {k: _median(rows, k) for k in STATS}


def objective(sim_rows, real_rows) -> float:
    """B1.2: sum over the 9 statistics of |log(sim median / real median)|."""
    sm, rm = medians(sim_rows), medians(real_rows)
    tot = 0.0
    for k in STATS:
        a, b = sm[k], rm[k]
        if not (np.isfinite(a) and np.isfinite(b)):
            tot += float("inf")  # a statistic that cannot be computed counts as a total miss
        elif k in SIGNED:
            tot += abs(np.log((1.0 + a) / (1.0 + b)))
        else:
            tot += abs(np.log(max(a, _EPS) / max(b, _EPS)))
    return float(tot)


def band_of(rate: float):
    for label, lo, hi, sim_rate in BANDS:
        if lo <= rate < hi:
            return label, sim_rate
    return None


def default_grid(mode: str) -> list[dict]:
    s_grid, tau_grid = (0.20, 0.25, 0.30, 0.35), (15.0, 20.0, 30.0)
    if mode == "poisson":
        return [dict(mode="poisson", ou_s=s, ou_tau_s=t) for s, t in itertools.product(s_grid, tau_grid)]
    return [
        dict(mode="tick", tick_mean_ms=p, tick_cv=c, ou_s=s, ou_tau_s=t)
        for p, c, s, t in itertools.product((15.0, 18.0, 20.0, 25.0), (0.5, 0.75, 1.0), s_grid, tau_grid)
    ]


def sim_rows(params: dict, rate: float, n: int = N_SIM_WINDOWS) -> list[dict]:
    """n simulated 600 s windows at `rate`, seeds derive_seed(f"fit-{mode}-{rate}", "realism", i)."""
    tag = f"fit-{params['mode']}-{int(rate)}"
    spec = TrafficSpec(kind="steady", horizon_s=WINDOW_S, base_rps=float(rate), subsecond=SubsecondSpec(**params))
    out = []
    for i in range(n):
        t = arrivals(spec, derive_seed(tag, "realism", i), warmup_s=0)
        out.append(window_stats_subsecond(t, WINDOW_S))
    return out


def fit(real_fit_rows, mode: str, grid=None, rates=(20, 30, 60)) -> dict:
    """Best grid point per band (lowest objective; ties go to the earlier grid point)."""
    grid = default_grid(mode) if grid is None else grid
    out = {}
    for label, lo, hi, sim_rate in BANDS:
        if sim_rate not in rates:
            continue
        real = [r for r in real_fit_rows if lo <= r["rate"] < hi]
        if not real:
            continue
        best = None
        for params in grid:
            sr = sim_rows(params, sim_rate)
            obj = objective(sr, real)
            if best is None or obj < best[0]:
                best = (obj, params, sr)
        obj, params, sr = best
        out[label] = {
            "rate": sim_rate, "params": params, "fit_objective": obj,
            "n_real_windows": len(real), "sim_medians": medians(sr), "real_medians": medians(real),
        }
    return out


# ---------------------------------------------------------------- oracle agreement


@contextmanager
def patched_arrivals(fn):
    """Route the trace source of grade._trace and the oracle's n_min count through fn(spec, seed, warmup_s) (Ruling R2)."""
    old = (_grade.arrivals, _oracle.arrivals)
    _grade.arrivals = _oracle.arrivals = fn
    try:
        yield
    finally:
        _grade.arrivals, _oracle.arrivals = old


def realism_task(task: TaskSpec, n_seeds: int) -> TaskSpec:
    seeds = [derive_seed(task.task_id, "realism", i) for i in range(n_seeds)]
    return task.model_copy(update={
        "oracle_seeds": seeds, "heldout_seeds": seeds, "validation_seeds": [], "trace_sha256": {}, "oracle": None,
    })


def profile_source(task: TaskSpec, source_fn, n_seeds: int = 5, n_configs: int = N_PASSFAIL_CONFIGS) -> dict:
    """Oracle and pass/fail vector over the whole grid, with traces from source_fn(task, seed).

    `passfail` is the registered first-`n_configs` slice; `passfail_full` covers every config in enumeration order."""
    t = realism_task(task, n_seeds)
    with patched_arrivals(lambda spec, seed, warmup_s=60: source_fn(t, seed)):
        res = _oracle.solve(t)
        cfgs = list(t.space.enumerate(t.gpus))
        full = [c is not None for c in _oracle.config_costs(t, cfgs)]
    return {
        "task_id": task.task_id,
        "config": None if res is None else res.config.model_dump(),
        "cost": None if res is None else float(res.oracle_cost_usd),
        "passfail": full[:n_configs],
        "passfail_full": full,
    }


def cross_evaluate(task: TaskSpec, source_fn, config: dict, n_seeds: int = 5) -> dict:
    """Run `config` on the traces of source_fn (same realism seeds): passes (>= 4 of 5), failing targets, mean cost."""
    t = realism_task(task, n_seeds)
    cfg = Config(**config)
    with patched_arrivals(lambda spec, seed, warmup_s=60: source_fn(t, seed)):
        res = _grade.evaluate(t, cfg, t.oracle_seeds, fail_fast=False)
    ok = [meets(t, r) for r in res]
    return {
        "passes": int(sum(all(m.values()) for m in ok)),
        "passed": bool(sum(all(m.values()) for m in ok) >= _oracle.PASS_MIN),
        "fail_counts": {k: int(sum(not m[k] for m in ok)) for k in ("p95", "served", "idle")},
        "cost": float(np.mean([r.cost_usd for r in res])),
    }


def jaccard(a, b) -> float:
    """Jaccard index of the passing sets of two boolean vectors (1.0 when both sets are empty)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = int(np.count_nonzero(a | b))
    return 1.0 if u == 0 else int(np.count_nonzero(a & b)) / u


def kappa_counts(a, b):
    """(agreements, expected agreements) of two boolean vectors, for pooling."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = len(a)
    po = float(np.mean(a == b))
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return po, pe, n


def cohen_kappa(a, b):
    """Cohen's kappa of two boolean vectors; None when chance agreement is 1 (a constant on both sides)."""
    po, pe, _ = kappa_counts(a, b)
    return None if pe >= 1.0 else float((po - pe) / (1.0 - pe))


def compare_profiles(pa: list[dict], pb: list[dict]) -> dict:
    """Registered metrics (same_oracle_frac, median |log cost ratio|, first-200 pass/fail agreement), with Ruling R6:
    a joint 'no oracle' is a disagreement. `same_oracle_frac_joint_none_agrees` reports the other convention.
    Exploratory (I1a): Jaccard of the passing sets and Cohen's kappa over the whole grid, when `passfail_full` is present."""
    per, same, same_alt, logs, agree, cnt = [], 0, 0, [], 0, 0
    jac, kap, pooled_po, pooled_pe, pooled_n = [], [], 0.0, 0.0, 0
    for a, b in zip(pa, pb):
        s = a["config"] is not None and a["config"] == b["config"]
        s_alt = s or (a["config"] is None and b["config"] is None)
        lr = None
        if a["cost"] is not None and b["cost"] is not None and a["cost"] > 0 and b["cost"] > 0:
            lr = abs(float(np.log(a["cost"] / b["cost"])))
            logs.append(lr)
        ag = float(np.mean([x == y for x, y in zip(a["passfail"], b["passfail"])]))
        agree += sum(x == y for x, y in zip(a["passfail"], b["passfail"]))
        cnt += len(a["passfail"])
        same += s
        same_alt += s_alt
        row = {"task_id": a["task_id"], "same_oracle": bool(s), "abs_log_cost_ratio": lr, "passfail_agreement": ag}
        if "passfail_full" in a:
            fa, fb = a["passfail_full"], b["passfail_full"]
            j, k = jaccard(fa, fb), cohen_kappa(fa, fb)
            po, pe, n = kappa_counts(fa, fb)
            pooled_po += po * n
            pooled_pe += pe * n
            pooled_n += n
            jac.append(j)
            if k is not None:
                kap.append(k)
            row.update({"jaccard_pass_sets": j, "kappa_full_grid": k, "n_pass_a": int(sum(fa)), "n_pass_b": int(sum(fb))})
        per.append(row)
    n = max(len(pa), 1)
    out = {
        "same_oracle_frac": same / n,
        "same_oracle_frac_joint_none_agrees": same_alt / n,
        "median_abs_log_cost_ratio": float(np.median(logs)) if logs else None,
        "passfail_agreement": agree / cnt if cnt else None,
        "passfail_agreement_note": "first 200 enumerated configs: degenerate (all T4 at batch 1, failing on every source)",
        "n_tasks": len(pa),
        "per_task": per,
    }
    if jac:
        po, pe = pooled_po / pooled_n, pooled_pe / pooled_n
        out["exploratory_full_grid"] = {
            "mean_jaccard_pass_sets": float(np.mean(jac)),
            "mean_kappa_per_task": float(np.mean(kap)) if kap else None,
            "pooled_kappa": None if pe >= 1.0 else float((po - pe) / (1.0 - pe)),
        }
    return out


def oracle_agreement(tasks, arrivals_fn_a, arrivals_fn_b, n_seeds: int = 5) -> dict:
    """Re-solve each task's oracle with traces from each source (realism-role seeds) and compare."""
    pa = [profile_source(t, arrivals_fn_a, n_seeds) for t in tasks]
    pb = [profile_source(t, arrivals_fn_b, n_seeds) for t in tasks]
    return compare_profiles(pa, pb)


# ---------------------------------------------------------------- default-mode rule


def decide_default(cond1_artifact_ok, cond2_probe_ok, cond3_beats_poisson) -> str:
    """B1.3: tick is the graded default only if all three conditions hold (None, a pending probe, is not met)."""
    return "tick" if (cond1_artifact_ok is True and cond2_probe_ok is True and cond3_beats_poisson is True) else "poisson"


def tick_beats_poisson(tick_cmp: dict, poisson_cmp: dict) -> bool:
    """Condition 3: higher same_oracle_frac; ties broken by passfail_agreement (a full tie is not a win)."""
    return _beats(tick_cmp, poisson_cmp, "same_oracle_frac")


def _beats(tick_cmp, poisson_cmp, key) -> bool:
    a, b = tick_cmp[key], poisson_cmp[key]
    if a != b:
        return a > b
    return (tick_cmp["passfail_agreement"] or 0.0) > (poisson_cmp["passfail_agreement"] or 0.0)


# ---------------------------------------------------------------- CLI


_JOB: dict = {}


def _run_job(args):
    ti, name = args
    return ti, name, profile_source(_JOB["tasks"][ti], _JOB["fns"][name][ti], _JOB["n_seeds"])


def _run_xeval(args):
    ti, name = args  # the oracle config of source `name`, run on the bootstrap traces
    cfg = _JOB["prof"][name][ti]["config"]
    return ti, name, (None if cfg is None else cross_evaluate(_JOB["tasks"][ti], _JOB["fns"]["bootstrap"][ti], cfg, _JOB["n_seeds"]))


def _pmap(fn, jobs, processes):
    if processes > 1:
        with mp.get_context("fork").Pool(processes) as pool:
            yield from pool.imap_unordered(fn, jobs)
    else:
        yield from map(fn, jobs)


def _summarise_xeval(tasks, xs, own, boot) -> dict:
    per, n_ok, ratios = [], 0, []
    for t, x, o, b in zip(tasks, xs, own, boot):
        row = {"task_id": t.task_id, "evaluated": x is not None}
        if x is not None:
            ratio = x["cost"] / b["cost"] if b["cost"] else None
            row.update(x, bootstrap_oracle_exists=b["cost"] is not None, cost_vs_bootstrap_oracle=ratio)
            n_ok += x["passed"]
            if x["passed"] and ratio is not None:
                ratios.append(ratio)
        per.append(row)
    return {
        "n_with_oracle": sum(x is not None for x in xs),
        "n_pass_on_bootstrap": n_ok,
        "median_cost_vs_bootstrap_oracle_when_passing": float(np.median(ratios)) if ratios else None,
        "per_task": per,
    }


def select_tasks(path, n: int) -> list[TaskSpec]:
    out = []
    for line in Path(path).read_text().splitlines():
        t = TaskSpec.model_validate_json(line)
        if t.scenario == "steady" and 10 <= t.traffic.base_rps <= 87:
            out.append(t)
        if len(out) == n:
            break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--conv", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--modal-probe", default=None)
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    art = json.loads(Path(a.artifact).read_text())
    cols = art["windows"]["columns"]
    rows = [dict(zip(cols, r)) for r in art["windows"]["rows"]]
    fit_rows = [r for r in rows if r["half"] == "fit"]
    check_rows = [r for r in rows if r["half"] == "check"]
    fit_days = set(art["fit_days"])

    result: dict = {"modes": {}, "n_fit_windows": len(fit_rows), "n_check_windows": len(check_rows)}
    fitted = {}
    for mode in ("poisson", "tick"):
        f = fit(fit_rows, mode)
        fitted[mode] = f
        for label, lo, hi, sim_rate in BANDS:
            if label not in f:
                continue
            real_chk = [r for r in check_rows if lo <= r["rate"] < hi]
            sr = sim_rows(f[label]["params"], sim_rate)
            f[label]["check_objective"] = objective(sr, real_chk)
            f[label]["check_real_medians"] = medians(real_chk)
            f[label]["n_check_windows"] = len(real_chk)
        result["modes"][mode] = {"bands": f}

    # bootstrap pools from the check half only (out of sample), one per stream
    pools = {}
    for stream, path in (("code", a.code), ("conv", a.conv)):
        t = load_azure_llm(path, cache_dir=a.cache_dir)
        rw = [r for r in real_windows(t) if r["day"] not in fit_days]
        pools[stream] = (rw, t)

    def boot(task, seed):
        order = ("code", "conv") if seed % 2 == 0 else ("conv", "code")
        for s in order:
            try:
                return bootstrap_window(pools[s][0], pools[s][1], task.traffic.base_rps, seed, task.traffic.horizon_s, 60)
            except ValueError:
                continue
        raise ValueError(f"no bootstrap window near {task.traffic.base_rps} req/s")

    def mode_fn(mode):
        def fn(task, seed):
            label, _ = band_of(task.traffic.base_rps)
            p = fitted[mode][label]["params"]
            spec = TrafficSpec(kind="steady", horizon_s=task.traffic.horizon_s, base_rps=task.traffic.base_rps,
                               subsecond=SubsecondSpec(**p))
            return arrivals(spec, seed)
        return fn

    tasks = select_tasks(a.tasks, a.n_tasks)
    fns = {"poisson": [mode_fn("poisson")] * len(tasks), "tick": [mode_fn("tick")] * len(tasks), "bootstrap": [boot] * len(tasks)}
    _JOB.update(tasks=tasks, fns=fns, n_seeds=5)
    jobs = [(i, n) for i in range(len(tasks)) for n in ("bootstrap", "tick", "poisson")]
    prof: dict = {n: [None] * len(tasks) for n in fns}
    for ti, name, p in _pmap(_run_job, jobs, a.processes):
        prof[name][ti] = p
        print("done", tasks[ti].task_id, name, flush=True)
    _JOB["prof"] = prof
    xev: dict = {m: [None] * len(tasks) for m in ("poisson", "tick")}
    for ti, name, x in _pmap(_run_xeval, [(i, m) for i in range(len(tasks)) for m in ("poisson", "tick")], a.processes):
        xev[name][ti] = x
        print("xeval", tasks[ti].task_id, name, flush=True)

    agree = {m: compare_profiles(prof[m], prof["bootstrap"]) for m in ("poisson", "tick")}
    result["oracle_agreement_vs_bootstrap"] = agree
    result["oracle_profiles"] = {n: [{k: v for k, v in p.items() if k not in ("passfail", "passfail_full")} for p in ps] for n, ps in prof.items()}
    result["cross_evaluation_on_bootstrap"] = {m: _summarise_xeval(tasks, xev[m], prof[m], prof["bootstrap"]) for m in xev}
    result["tasks"] = [{"task_id": t.task_id, "base_rps": t.traffic.base_rps, "band": band_of(t.traffic.base_rps)[0]} for t in tasks]

    # condition 1: the artifact tests do not flag tick (stable period, no shared phase)
    c1 = bool(art["artifact_tests"]["tick_stable"]) and not art["artifact_tests"]["shared_phase"]
    if a.modal_probe:
        probe = json.loads(Path(a.modal_probe).read_text())
        c2 = bool(probe.get("not_contradicted"))
    else:
        c2 = None
    c3 = tick_beats_poisson(agree["tick"], agree["poisson"])
    result["default_mode"] = {
        "decision": decide_default(c1, c2, c3),
        "condition_1_artifact_tests_pass": c1,
        "condition_1_inputs": {k: art["artifact_tests"][k] for k in ("tick_stable", "shared_phase", "cross_phase_ratio")},
        "condition_2_modal_probe_not_contradicting": "pending" if c2 is None else c2,
        "condition_3_tick_beats_poisson_on_oracle_agreement": c3,
        "condition_3_if_joint_no_oracle_counted_as_agreement": _beats(
            {**agree["tick"], "same_oracle_frac": agree["tick"]["same_oracle_frac_joint_none_agrees"]},
            {**agree["poisson"], "same_oracle_frac": agree["poisson"]["same_oracle_frac_joint_none_agrees"]}, "same_oracle_frac"),
    }
    Path(a.out).write_text(json.dumps(result, indent=1, allow_nan=False, default=float) + "\n")
    print(json.dumps(result["default_mode"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

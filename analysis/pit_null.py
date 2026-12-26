"""Synthetic null and power study of the B1.8a PIT checks (prerequisites Task 5). $0, no Modal; CPU-heavy.

One synthetic study is one B1.8a validation: the registered k containers per GPU (validation_power.json, variant
L10_potvinB), each with both load phases (0.5, 0.8) of 660 s (60 s warm-up, 600 s scored), drawn from the lane's own
simulator (validate.simulate) as pseudo-measured B1.8a records, then pushed through the real analysis path:
validate.clock_line, each container's phase drift (validate.container_drift, in-run timings only), and each phase's
cross-fitted randomised PIT (validate.pit_value: calibrate on the other load of the same container, 200 fresh-seed
draws with block-bootstrapped jitter, each draw scaling the handler times by exp(+-d), d ~ N(mu-hat, s-hat^2) of the
OTHER containers' drifts: the leave-one-container-out proper predictive). The p95 TOST decides; on top of it:

- the registered secondary test (gatekept: only on conditions whose TOST passed), the dispersion statistic T =
  |ln(pooled within-condition variance of norm_ppf(u))| (validate.dispersion_statistic). Its critical value is the
  largest 95th percentile of T over the drift arms (mu, s) in ARMS, 1,000 studies each; the arms must agree within
  20% or nothing is registered;
- report-only diagnostics (validate.pooled_pit): AD, KS, the u-pooled area and mean(u) - 0.5, pooled and per load
  (Bonferroni over the two loads), with reference critical values from the (0, 0) arm.

The phase drift: phase l of a container runs the table times f exp(e_l), f shared by the container, e_0.8 - e_0.5 ~
N(mu, s^2). Each container's start-up timings carry one fixed additive cost per shape drawn from the stored hosts'
start-up minus in-run differences, so the start-up / in-run ratio is largest at small b and cross-fitting's start-up
fit (validate.startup_fit: additive or affine, by leave-one-size-out error) is exercised. Power scenarios (500
studies each, at the arm POWER_ARM) perturb the simulated side, the calibration the PIT draws use: service table
+-10%, jitter SD x0.75 and x1.25, gap +-20%.

Usage:
  python -m analysis.pit_null [--workers N] [--seed S] [--out data/v2/pit_null.json]
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import multiprocessing as mp
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from modal_profiling import specs as S
from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parents[1]
MEASURED, PROFILES, OUT = "data/measured/bge-reranker-v2-m3.json", "data/v2/profiles_measured.json", "data/v2/pit_null.json"
SEED, N_NULL, N_POWER, N_DRAWS = 20261225, 1000, 500, V.PIT_MIN_DRAWS
ARMS = ((0.0, 0.0), (0.0, 0.013), (0.013, 0.0), (0.013, 0.013), (0.0, 0.026))  # drift (mu, s) of the null arms
POWER_ARM, REFERENCE_ARM, ARM_AGREEMENT = (0.013, 0.013), (0.0, 0.0), 0.20
SYNTHETIC_SWITCH = 0.075  # textbook KS false-fail above 7.5% in the reference arm: judge KS against the synthetic D
POOLED_Q, PER_LOAD_Q, T_Q = 1 - V.PIT_ALPHA, 1 - V.PIT_PER_LOAD_ALPHA, 0.95
CLOCK_OFFSET_S = 500.0  # container clock = schedule clock + this (no skew, no network delay)
SCENARIOS = {"null": None, "table+10": ("table", 1.10), "table-10": ("table", 0.90), "jitter*0.75": ("jitter", 0.75),
             "jitter*1.25": ("jitter", 1.25), "gap+20": ("gap", 1.20), "gap-20": ("gap", 0.80)}
NOTES = [
    "Truth per GPU: the rerank-std sweep handler table (profiles_measured.json, blocking overhead removed) at keys 1-16, "
    "times one speed factor per container exp(between_sd z), z ~ N(0, 1), shared by its two loads (between_sd: "
    "validation_power.json L10_potvinB); gap = the profile's blocking overhead; non-blocking overhead = the profile's; "
    "o1_driver_ms = gap + non-blocking.",
    "Phase drift: phase l's truth is the container's table times exp(e_l), e_0.5 = -mu / 2 + s z_1 / sqrt(2), e_0.8 = "
    "mu / 2 + s z_2 / sqrt(2), so a container's log speed difference (0.8 over 0.5) is N(mu, s^2). The arms bracket "
    "random (s) and systematic (mu) drift around the stored pair's 1.3% (inputs.phase_drift, n = 2).",
    "Predictive: each container's PIT draws use the drift law of the other containers of the same study "
    "(validate.drift_law over validate.container_drift: in-run medians only), drawn per draw from the record's own "
    "seed stream, sign + when load 0.5 calibrates 0.8. No measurement-error subtraction: the medians' own noise "
    "widens s-hat slightly; the arms size T with that estimation step inside.",
    "Start-up timings (host cal_ms, one per container, which also set the arrival rate as in the runner): the "
    "container's table (at f, without e_l) plus one fixed additive cost c (ms, the same for every shape) per "
    "container, drawn uniformly from the four stored us-west runs' mean start-up minus in-run differences over their "
    "shared sizes. So start-up = c + exp(-e_l) x in-run of the calibrating phase. Shortcuts: the costs are T4 / L4 "
    "milliseconds borrowed by every GPU (on the faster GPUs the ratio at b = 1 is larger than measured); on the "
    "stored hosts the difference also grows with b (inputs.startup: fits and leave-one-size-out residuals).",
    "Jitter: one Gaussian AR(1) series per load phase (independent), added per batch to the handler time (the gap is "
    "constant), with the SD and lag-1 autocorrelation pooled over the four stored us-west runs (residuals after the "
    "60 s warm-up) and borrowed by every GPU, the same at both loads. Shortcut: the stored runs' residual SD is about "
    "3-4 ms at load 0.5 and 7.5 ms at 0.8; that load dependence is not in this null (the jitter power scenarios "
    "bracket it).",
    "Records: container clock = schedule + 500 s, no skew and no network delay (the FIFO rule never excludes); batch "
    "times rounded to 0.1 ms, scheduled arrivals to 1 us and latencies to 1 us, as the runner stores them. Each "
    "record's clock line is fitted once (validate.clock_line) and passed to every use, as b18a_pits does.",
    "The first 60 s run on the same process (no warm-up transient); only the drift, the PIT and its statistics are "
    "computed (not the mechanism check or the paired ratio, so every condition counts as TOST-passed for T); a study "
    "with an excluded or failed PIT would raise (none did).",
    "Power scenarios perturb the simulated side (the calibration handed to the PIT draws), the pseudo-measured truth "
    "staying the null truth, so each measures a check's power against a simulator error of that size.",
    "Seeds: every study draws from SeedSequence(seed, spawn_key=(scenario index, round(mu x 1e6), round(s x 1e6), "
    "study, GPU index, container)); the PIT seed bases are 'pit_null:...', disjoint from the real runs' 'validate:...' "
    "bases; the result does not depend on the worker count.",
]


# ---------------------------------------------------------------------------------------------- inputs
@lru_cache(maxsize=None)
def _profiles() -> dict:
    return json.loads((ROOT / PROFILES).read_text())["rerank-std"]["gpus"]


def gpu_params() -> dict[str, dict]:
    """Per GPU: the true handler table (sweep latency minus blocking, at the calibration keys), gap, non-blocking
    overhead and the between-container SD of the handler level (log scale)."""
    between = json.loads((ROOT / V.POWER_JSON).read_text())["variants"][V.POWER_VARIANT]["between_sd"]
    out = {}
    for gpu in S.DEFAULT_GPUS:
        g = _profiles()[gpu]
        blk = float(g["overhead_blocking_ms"])
        out[gpu] = {"cal_ms": {b: float(g["latency_ms"][str(b)]) - blk for b in S.CAL_KEYS}, "gap_ms": blk,
                    "nonblocking_ms": float(g["overhead_nonblocking_ms"]), "between_sd": float(between[gpu]["sd"])}
    return out


def _acf1(x: np.ndarray) -> float:
    x = x - x.mean()
    return float(np.dot(x[:-1], x[1:]) / np.dot(x, x))


def _us_west_pairs(doc: dict) -> list[tuple[str, list[dict]]]:
    out = []
    for gpu, g in doc["gpus"].items():
        es = sorted((e for e in g.get("validation", []) if not e.get("protocol") and e.get("pinned_region") == "us-west"
                     and e.get("batches")), key=lambda e: e["load"])
        out.append((gpu, es))
    return out


def _loo_residuals(st: dict, t: dict, sizes: list[int]) -> list[dict]:
    """Leave one shared size out: fit each form on the rest, predict the left-out in-run median as (start-up - a) /
    beta (log residuals; affine needs 2 remaining sizes), with the old single median ratio and no rescale beside."""
    out = []
    for b in sizes:
        rest = [x for x in sizes if x != b]
        x = np.array([t[k] for k in rest])
        y = np.array([st[k] for k in rest])
        row = {"batch": b, "fit_sizes": rest}
        for form in ("additive", "affine"):
            line = V._startup_line(x, y, form) if rest else None
            row[f"log_resid_{form}"] = (math.log((st[b] - line[0]) / line[1] / t[b])
                                        if line is not None and line[1] > 0 and st[b] > line[0] else None)
        row["log_resid_single_factor"] = (math.log(st[b] * float(np.median([t[k] / st[k] for k in rest])) / t[b])
                                          if rest else None)
        row["log_resid_unscaled"] = math.log(st[b] / t[b])
        out.append(row)
    return out


def startup_calibration(doc: dict) -> dict:
    """On the stored us-west runs: per run, start-up minus in-run medians at the shared sizes, validate.startup_fit
    (the winning form and both leave-one-size-out errors), and the leave-one-size-out residuals of each form."""
    runs = []
    for gpu, es in _us_west_pairs(doc):
        for e in es:
            st = {int(b): float(v) for b, v in e["host"]["cal_ms"].items()}
            t = V.inrun_handler_table(e, V.WARMUP_S)
            sizes = sorted(set(st) & set(t))
            fit = V.startup_fit(st, t)
            runs.append({"gpu": gpu, "load": e["load"], "sizes": sizes,
                         "diff_ms": {str(b): st[b] - t[b] for b in sizes},
                         "mean_diff_ms": float(np.mean([st[b] - t[b] for b in sizes])) if sizes else None,
                         "fit": {k: fit[k] for k in ("form", "a_ms", "beta", "loo_rmse", "flag")},
                         "loo": _loo_residuals(st, t, sizes)})

    def span(key):
        v = [x[key] for r in runs for x in r["loo"] if x[key] is not None]
        return [min(v), max(v)] if v else None

    return {"runs": runs, "winners": {f"{r['gpu']} load {r['load']}": r["fit"]["form"] for r in runs},
            "loo_range": {k: span(f"log_resid_{k}") for k in ("additive", "affine", "single_factor", "unscaled")},
            "method": "start-up timing h_start = a + beta h_inrun over a run's shared batch sizes, additive (beta = 1) "
                      "or affine, the form with the lower leave-one-batch-size-out RMS log error winning "
                      "(validate.startup_fit); residual log((h_start(b) - a) / beta / h_inrun(b)) with the fit on the "
                      "other shared sizes"}


@lru_cache(maxsize=None)
def _host_params(measured: str) -> str:
    doc = json.loads((ROOT / measured).read_text())
    runs = []
    for gpu, es in _us_west_pairs(doc):
        res = [V._inrun_jitter(e, V.WARMUP_S) for e in es]
        runs += [{"gpu": gpu, "load": e["load"], "n": int(len(r)), "sd_ms": float(np.std(r)), "acf1": _acf1(r)}
                 for e, r in zip(es, res)]
    n = np.array([r["n"] for r in runs], dtype=float)
    paired = [(g, es) for g, es in _us_west_pairs(doc) if [e["load"] for e in es] == list(S.VALIDATION_LOADS)]
    startup = startup_calibration(doc)
    return json.dumps({
        "phase_drift": {**V.phase_drift([es for _, es in paired], V.WARMUP_S), "gpus": [g for g, _ in paired]},
        "startup_offsets_ms": [r["mean_diff_ms"] for r in startup["runs"]], "startup": startup,
        "jitter_sd_ms": float(math.sqrt(np.sum(n * np.array([r["sd_ms"] for r in runs]) ** 2) / n.sum())),
        "jitter_phi": float(np.sum(n * np.array([r["acf1"] for r in runs])) / n.sum()),
        "jitter_method": "residual SD pooled over the four stored us-west runs (n-weighted variances), lag-1 ACF their "
                         "n-weighted mean", "per_run": runs})


def host_params(measured: str = MEASURED) -> dict:
    """The phase drift (validate.phase_drift), the start-up offsets and fits, and the pooled jitter SD and lag-1
    autocorrelation, from the stored paired us-west runs."""
    return json.loads(_host_params(measured))


# ---------------------------------------------------------------------------------------------- the generator
def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    e = rng.standard_normal(n).tolist()
    c, x, out = math.sqrt(1 - phi * phi), e[0], [0.0] * n
    out[0] = x
    for t in range(1, n):
        x = phi * x + c * e[t]
        out[t] = x
    return np.array(out)


def simulate_run(arr, cal_ms: dict, gap_ms: float, nonblocking_ms: float, jitter_ms) -> tuple[np.ndarray, np.ndarray]:
    """validate.simulate on one trace, keeping the batch records [start s, handler end s, size] (schedule clock): the
    handler runs table + jitter without the gap; the next batch waits for the gap (the host table's blocking part)."""
    arr = list(map(float, arr))
    table, calk = V.host_table(cal_ms, gap_ms), {int(k): float(v) for k, v in cal_ms.items()}
    mb, lat, batches, i, free, n, nb = S.VALIDATION_BATCH, [], [], 0, 0.0, len(arr), 0
    while i < n:
        t_full = arr[i + mb - 1] if i + mb - 1 < n else float("inf")
        start = max(free, min(t_full, arr[i] + S.VALIDATION_WAIT_MS / 1000))
        j = max(i + 1, min(bisect.bisect_right(arr, start, lo=i), i + mb))
        end = start + (V.interp(table, j - i) + jitter_ms[nb]) / 1000
        batches.append([start, start + (V.interp(calk, j - i) + jitter_ms[nb]) / 1000, j - i])
        lat += [(end - arr[r]) * 1000 + nonblocking_ms for r in range(i, j)]
        free, i, nb = end, j, nb + 1
    return np.array(lat), np.array(batches).reshape(-1, 3)


def pit_base(seed: int, scenario: str, mu: float, s: float, study: int, gpu: str, ci: int) -> str:
    return f"pit_null:{seed}:{scenario}:{mu!r}:{s!r}:{study}:{gpu}:{ci}"


def synthetic_container(gpu: str, ci: int, ss: np.random.SeedSequence, mu: float, s: float, g: dict, h: dict,
                        duration_s: float, base: str) -> dict[float, dict]:
    """Both load phases of one pseudo-measured B1.8a container, as the runner stores them: {load: record}. Phase l
    runs the table times f exp(e_l), e_0.8 - e_0.5 ~ N(mu, s^2); the start-up timings are the table times f plus one
    additive cost per shape drawn from the stored hosts' offsets; the arrival rate comes from the start-up table."""
    rng = np.random.default_rng(ss)
    f = math.exp(g["between_sd"] * rng.standard_normal())
    lo, hi = S.VALIDATION_LOADS
    e = {lo: -mu / 2 + s / math.sqrt(2) * rng.standard_normal(), hi: mu / 2 + s / math.sqrt(2) * rng.standard_normal()}
    offs = h["startup_offsets_ms"]
    c = offs[int(rng.integers(len(offs)))]
    startup = {b: v * f + c for b, v in g["cal_ms"].items()}
    cap = V.capacity_rps(V.host_table(startup, g["gap_ms"]), S.VALIDATION_BATCH)
    seeds = {ld: int(rng.integers(1 << 62)) for ld in S.VALIDATION_LOADS}
    arrs = {ld: V._arrivals(ld * cap, duration_s, seeds[ld]) for ld in S.VALIDATION_LOADS}
    jits = {ld: h["jitter_sd_ms"] * _ar1(len(arrs[ld]), h["jitter_phi"], rng) for ld in S.VALIDATION_LOADS}
    out = {}
    for ld in S.VALIDATION_LOADS:
        cal = {b: v * f * math.exp(e[ld]) for b, v in g["cal_ms"].items()}
        lat, batches = simulate_run(arrs[ld], cal, g["gap_ms"], g["nonblocking_ms"], jits[ld])
        out[ld] = {"protocol": S.B18A_PROTOCOL, "container_index": ci, "run_index": ci, "load": ld,
                   "rate_rps": ld * cap, "n": len(arrs[ld]), "seed": seeds[ld], "duration_s": duration_s,
                   "pinned_region": S.B18A_REGION, "pit_seed_base": f"{base}:{ld}",
                   "measured_p95_ms": V.p95(lat), "host": {"cal_ms": {str(b): v for b, v in startup.items()}},
                   "overheads": {"o1_driver_ms": g["gap_ms"] + g["nonblocking_ms"]},
                   "batches": [[a, b, int(k)] for a, b, k in zip(np.round(CLOCK_OFFSET_S + batches[:, 0], 4).tolist(),
                                                                np.round(CLOCK_OFFSET_S + batches[:, 1], 4).tolist(),
                                                                batches[:, 2])],
                   "requests": np.column_stack([np.round(arrs[ld], 6), np.round(lat, 3)]).tolist()}
    return out


def perturb(cal: dict, scenario: str) -> dict:
    """The calibration handed to the PIT draws under a power scenario (a copy); the null returns it unchanged."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; one of {sorted(SCENARIOS)}")
    if SCENARIOS[scenario] is None:
        return cal
    what, f = SCENARIOS[scenario]
    out = dict(cal)
    if what == "table":
        out["cal_ms"] = {b: v * f for b, v in cal["cal_ms"].items()}
    elif what == "gap":
        out["gap_ms"] = cal["gap_ms"] * f
    else:
        out["resid"] = np.asarray(cal["resid"]) * f
    return out


# ---------------------------------------------------------------------------------------------- one study, many studies
def _key(x: float) -> int:
    return int(round(x * 1e6))


def _one_study(task: tuple) -> dict:
    """One synthetic B1.8a validation: every container's two pseudo-measured phases and its drift; each phase scored
    by its cross-fitted randomised PIT with the drift law of the other containers (leave one out); then T and the
    report-only statistics."""
    seed, scenario, mu, s, j, k, duration_s, n_draws = task
    gp, hp, sc = gpu_params(), host_params(), list(SCENARIOS).index(scenario)
    cont = []
    for gi, (gpu, kg) in enumerate(k):
        for c in range(kg):
            ss = np.random.SeedSequence(seed, spawn_key=(sc, _key(mu), _key(s), j, gi, c))
            pair = synthetic_container(gpu, c, ss, mu, s, gp[gpu], hp, duration_s,
                                       pit_base(seed, scenario, mu, s, j, gpu, c))
            lines = {ld: V.clock_line(pair[ld]) for ld in S.VALIDATION_LOADS}
            if any(x["excluded"] for x in lines.values()):
                raise RuntimeError(f"study {j}: {gpu} container {c}: a clock line was excluded")
            cont.append((gpu, c, pair, lines, V.container_drift(list(pair.values()), V.WARMUP_S, lines)))
    rows, pairs, flags, drift_flags, forms = [], [], 0, 0, {}
    for i, (gpu, c, pair, lines, _) in enumerate(cont):
        law = V.drift_law([x[4] for m, x in enumerate(cont) if m != i])
        drift_flags += bool(law["flag"])
        us = []
        for ld, ol in zip(S.VALIDATION_LOADS, reversed(S.VALIDATION_LOADS)):
            if scenario == "null":  # the real analysis path, as b18a_pits runs it
                r = V.pit_value(pair[ld], n_draws, other=pair[ol], fifo=lines[ld], other_fifo=lines[ol], drift=law)
            else:
                cal = perturb(V.crossfit_calibration(pair[ol], V.WARMUP_S, lines[ol]), scenario)
                r = V.pit_from_calibration(pair[ld], cal, n_draws, V.WARMUP_S, fifo=lines[ld], drift=law)
            if r.get("excluded"):
                raise RuntimeError(f"study {j}: {gpu} container {c} load {ld} was excluded")
            us.append(r["pit"])
            flags += bool(r["startup_scale_flag"])
            form = "none" if r["startup_scale_flag"] else r["startup_fit"]["form"]
            forms[form] = forms.get(form, 0) + 1
            rows.append({"gpu": gpu, "container": f"{gpu}:{c}", "load": ld, "pit": r["pit"]})
        pairs.append(us)
    st = V.pit_statistics(rows)
    ds = [x[4] for x in cont if x[4] is not None]

    def pick(x):
        return {"ad": x["ad"], "ks_d": x["ks"]["D"], "ks_p": x["ks"]["p"], "area": x["area"],
                "mean_u": x["mean_u_minus_half"]}

    disp = V.dispersion_statistic(rows)
    return {"T": disp["T"], "v": disp["v"], "pooled": pick(st["pooled"]),
            "per_load": {ld: pick(x) for ld, x in st["per_load"].items()}, "pairs": pairs, "startup_flags": flags,
            "startup_forms": forms, "drift_flags": drift_flags, "drift_mu": float(np.mean(ds)),
            "drift_s": float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0}


def _map(tasks: list, workers: int, log=None) -> list[dict]:
    """_one_study over the tasks, in task order (so the result does not depend on the worker count)."""
    if workers <= 1:
        return [_one_study(t) for t in tasks]
    out, t0 = [], time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, r in enumerate(pool.imap(_one_study, tasks, chunksize=1), 1):
            out.append(r)
            if log and (i % 50 == 0 or i == len(tasks)):
                el = time.time() - t0
                log(f"{i}/{len(tasks)} studies, {el:.0f} s, about {el / i * (len(tasks) - i):.0f} s left")
        pool.close()
        pool.join()
    return out


def _q(x: np.ndarray, p: float) -> float:
    return float(np.quantile(x, p, method="inverted_cdf"))


def _stat_summary(rs: list[dict], q: float, alpha: float, ad_textbook: float) -> dict:
    ad, ksd, ksp, area, mu = (np.array([r[x] for r in rs]) for x in ("ad", "ks_d", "ks_p", "area", "mean_u"))
    return {"fail_rate_ks_textbook": float(np.mean(ksp < alpha)), "fail_rate_ad_textbook": float(np.mean(ad > ad_textbook)),
            "alpha": alpha, "quantile": q, "ad_q": _q(ad, q), "ks_d_q": _q(ksd, q), "area_q": _q(area, q),
            "ad_quantiles": {str(p): _q(ad, p) for p in (0.5, 0.9, 0.95, 0.975, 0.99)}, "ad_mean": float(ad.mean()),
            "area_mean": float(area.mean()), "mean_u_minus_half": {"mean": float(mu.mean()), "sd": float(mu.std())}}


def _summary(res: list[dict], mu: float, s: float, scenario: str, seed: int, k: tuple, duration_s: float,
             n_draws: int) -> dict:
    u = np.array([p for r in res for p in r["pairs"]])
    n = len(res)
    T, v = np.array([r["T"] for r in res]), np.array([r["v"] for r in res])
    mus, sds = np.array([r["drift_mu"] for r in res]), np.array([r["drift_s"] for r in res])
    forms: dict = {}
    for r in res:
        for f, c in sorted(r["startup_forms"].items()):
            forms[f] = forms.get(f, 0) + c
    return {"scenario": scenario, "mu": mu, "s": s, "seed": seed, "n_studies": n, "k": dict(k),
            "n_values": 2 * len(res[0]["pairs"]), "duration_s": duration_s, "warmup_s": V.WARMUP_S, "n_draws": n_draws,
            "mc_se_at_5pct": math.sqrt(0.05 * 0.95 / n),
            "T": {"q95": _q(T, T_Q), "quantiles": {str(p): _q(T, p) for p in (0.5, 0.9, 0.95, 0.99)},
                  "mean": float(T.mean()), "v_mean": float(v.mean()), "share_v_above_1": float(np.mean(v > 1))},
            "pooled": _stat_summary([r["pooled"] for r in res], POOLED_Q, V.PIT_ALPHA, V.AD_TEXTBOOK_CRITICAL),
            "per_load": {ld: _stat_summary([r["per_load"][ld] for r in res], PER_LOAD_Q, V.PIT_PER_LOAD_ALPHA,
                                           V.AD_TEXTBOOK_CRITICAL_025) for ld in res[0]["per_load"]},
            "u_histogram_10": [int(c) for c in np.histogram(u, bins=10, range=(0, 1))[0]],
            "u_mean": float(u.mean()), "u_sd": float(u.std()),
            "pair_corr_u": float(np.corrcoef(u[:, 0], u[:, 1])[0, 1]) if n * len(res[0]["pairs"]) > 2 else None,
            "phase_drift_estimates": {"mu_hat_mean": float(mus.mean()), "mu_hat_sd": float(mus.std()),
                                      "s_hat_mean": float(sds.mean()), "s_hat_sd": float(sds.std())},
            "drift_law_flags": int(sum(r["drift_flags"] for r in res)),
            "startup_scale_flags": int(sum(r["startup_flags"] for r in res)), "startup_forms": dict(sorted(forms.items()))}


def at_registered(res: list[dict], reg: dict) -> dict:
    """Rejection rates at the registered values: T (the secondary test; size in the null arms, power under a
    scenario), and the report-only AD and KS, pooled and per load."""
    dg = reg["diagnostics"]
    syn = dg["use_synthetic_critical"]

    def ks_rej(x, crit_d, alpha):
        return x["ks_d"] > crit_d if syn else x["ks_p"] < alpha

    lds = list(res[0]["per_load"])
    tc = reg["dispersion"]["T_critical"]
    return {"T_reject": None if tc is None else float(np.mean([r["T"] > tc for r in res])),
            "pooled_ad_reject": float(np.mean([r["pooled"]["ad"] > dg["ad_critical"] for r in res])),
            "pooled_ad_reject_textbook": float(np.mean([r["pooled"]["ad"] > V.AD_TEXTBOOK_CRITICAL for r in res])),
            "pooled_ks_reject": float(np.mean([ks_rej(r["pooled"], dg["ks_critical_d"], V.PIT_ALPHA) for r in res])),
            "per_load_ad_reject": {ld: float(np.mean([r["per_load"][ld]["ad"] > dg["per_load_ad_critical"][ld]
                                                      for r in res])) for ld in lds},
            "per_load_ks_reject": {ld: float(np.mean([ks_rej(r["per_load"][ld], dg["per_load_ks_critical_d"][ld],
                                                             V.PIT_PER_LOAD_ALPHA) for r in res])) for ld in lds}}


def _tasks(n_studies: int, mu: float, s: float, scenario: str, seed: int, k: dict | None, duration_s: float,
           n_draws: int):
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; one of {sorted(SCENARIOS)}")
    kk = tuple((g, int(n)) for g, n in (k or V.planned_containers()).items() if int(n) > 0)
    return kk, [(seed, scenario, float(mu), float(s), j, kk, float(duration_s), n_draws) for j in range(n_studies)]


def study(n_studies: int, mu: float, s: float, scenario: str, seed: int, *, k: dict | None = None,
          duration_s: float = S.B18A_PHASE_S, n_draws: int = N_DRAWS, workers: int = 1, raw: bool = False):
    """n_studies synthetic B1.8a validations under `scenario` at drift (mu, s): T's quantiles, and the report-only
    statistics' textbook false-fail (under a power scenario: rejection) rates and quantiles. k: containers per GPU
    (default: the registered k); duration_s: each load phase's length; raw: also return the per-study results."""
    kk, tasks = _tasks(n_studies, mu, s, scenario, seed, k, duration_s, n_draws)
    res = _map(tasks, workers)
    out = _summary(res, float(mu), float(s), scenario, seed, kk, float(duration_s), n_draws)
    return (out, res) if raw else out


# ---------------------------------------------------------------------------------------------- the registered study
def arm_key(mu: float, s: float) -> str:
    return f"mu={mu:.6g},s={s:.6g}"


def registered_values(null: dict) -> dict:
    """The registered values from the null arms' summaries ({arm_key: summary}): T's critical value, the largest
    95th percentile of T over the arms, registered only if every arm's lies within 20% of it (else T_critical None
    and needs_context); and the report-only diagnostics' reference values from the (0, 0) arm."""
    q = {key: x["T"]["q95"] for key, x in null.items()}
    top = max(q.values())
    short = {key: (top - v) / top for key, v in q.items()}
    ok = all(d <= ARM_AGREEMENT for d in short.values())
    ref = null[arm_key(*REFERENCE_ARM)]
    full_df = int(ref["n_values"]) - 2 * len(ref["k"])  # values - conditions (2 loads per GPU)
    theory = V.dispersion_q95(full_df)
    return {
        "dispersion": {
            "T_critical": top if ok else None, "needs_context": not ok, "q95_per_arm": q,
            "full_design_df": full_df, "chi2_q95_full_design_df": theory,
            "df_scale": top / theory if ok else None,
            "df_rule": "T_crit(df) = Q95(|ln(chi^2_df / df)|) x df_scale, df = the gatekept u values - the gatekept "
                       "conditions; df_scale = T_critical / Q95 at the full-design df (validate.dispersion_critical); "
                       "Q95 by a fixed-seed Monte Carlo of 1,000,000 draws (validate.dispersion_q95)",
            "shortfall_from_max": short, "agreement_limit": ARM_AGREEMENT,
            "rule": "T = |ln(pooled within-condition variance of norm_ppf(u))|; critical value = the largest "
                    "inverted-CDF 95th percentile of T over the drift arms (1,000 studies each), registered only if "
                    "every arm's lies within 20% of it",
            "gatekeeping": "evaluated only on conditions whose p95 TOST passed; a failure narrows the claim to the p95 "
                           "level with a disclosure of its direction, and never changes the TOST verdict, "
                           "condition_state, gpu verdicts or the abort",
            "claims": {"pass": V.DISPERSION_CLAIMS[True], "fail": V.DISPERSION_CLAIMS[False]}},
        "diagnostics": {
            "role": "report_only", "source_arm": list(REFERENCE_ARM),
            "ad_critical": ref["pooled"]["ad_q"], "ks_critical_d": ref["pooled"]["ks_d_q"],
            "area_critical": ref["pooled"]["area_q"],
            "per_load_ad_critical": {ld: x["ad_q"] for ld, x in ref["per_load"].items()},
            "per_load_ks_critical_d": {ld: x["ks_d_q"] for ld, x in ref["per_load"].items()},
            "per_load_area_critical": {ld: x["area_q"] for ld, x in ref["per_load"].items()},
            "per_load_alpha": V.PIT_PER_LOAD_ALPHA,
            "use_synthetic_critical": bool(ref["pooled"]["fail_rate_ks_textbook"] > SYNTHETIC_SWITCH),
            "rule": "reference values: the inverted-CDF 95th percentile of the pooled AD, KS D and u-pooled area, "
                    "and the 97.5th of each load's (Bonferroni over the 2 loads), over the (0, 0) arm",
            "switch_rule": "use_synthetic_critical: true if the (0, 0) arm's textbook KS false-fail rate (pooled) "
                           "exceeds 7.5%; then KS is judged against the synthetic D, else at the textbook p-value",
            "textbook_ad_critical": V.AD_TEXTBOOK_CRITICAL, "textbook_ad_critical_025": V.AD_TEXTBOOK_CRITICAL_025,
            "textbook_ks_alpha": V.PIT_ALPHA}}


def build(seed: int = SEED, workers: int = 1, n_null: int = N_NULL, n_power: int = N_POWER, log=None) -> dict:
    hp = host_params()
    conds = [("null", m, s, n_null) for m, s in ARMS] + [(x, *POWER_ARM, n_power) for x in SCENARIOS if x != "null"]
    plan, tasks = [], []
    for scen, m, s, n in conds:
        kk, ts = _tasks(n, m, s, scen, seed, None, S.B18A_PHASE_S, N_DRAWS)
        plan.append((scen, m, s, kk, len(tasks), len(tasks) + len(ts)))
        tasks += ts
    res = _map(tasks, workers, log)
    null, power, raw = {}, {}, {}
    for scen, m, s, kk, a, b in plan:
        summ = _summary(res[a:b], m, s, scen, seed, kk, float(S.B18A_PHASE_S), N_DRAWS)
        raw[(scen, m, s)] = res[a:b]
        if scen == "null":
            null[arm_key(m, s)] = summ
        else:
            power[scen] = summ
    registered = registered_values(null)
    for scen, m, s, kk, a, b in plan:
        (null[arm_key(m, s)] if scen == "null" else power[scen])["at_registered"] = at_registered(raw[(scen, m, s)],
                                                                                                  registered)
    gp = gpu_params()
    return {
        "description": "Synthetic null and power study of the B1.8a PIT checks (prerequisites Task 5; "
                       "analysis/pit_null.py): the gatekept dispersion test and the report-only diagnostics. The p95 "
                       "TOST is the sole pass/fail criterion. Regenerates byte for byte at the same seed.",
        "method": {
            "pit": "randomised PIT u = (r + V) / (M + 1), r = #{simulated p95 < measured p95} over M = 200 draws, "
                   "V ~ U(0, 1) from SeedSequence(derive_seed(base, 'stability', 0), spawn_key=(2,))",
            "predictive": "draw i scales the cross-fitted handler times by exp(+-d_i), d_i ~ N(mu, s^2) from "
                          "SeedSequence(derive_seed(base, 'stability', i), spawn_key=(3,)); (mu, s) = mean and SD of "
                          "the OTHER containers' drifts (validate.drift_law; fewer than 3: no drift, flagged); + when "
                          "load 0.5 calibrates 0.8",
            "calibration": "cross-fit: calibrate on the other load phase of the same container (its in-run handler "
                           "medians wherever they exist, else its start-up timings mapped by validate.startup_fit, "
                           "additive or affine by leave-one-size-out error, raw and flagged with fewer than 2 shared "
                           "sizes; in-run gap, non-blocking remainder, jitter residuals), score this one",
            "jitter": "moving-block bootstrap of the calibrating phase's residuals; block length = the first lag at "
                      "which the residual ACF falls below 2 / sqrt(n), capped at 50",
            "seeds": "PIT draw i of a run: derive_seed(pit_seed_base, 'stability', i); arrivals from that seed, jitter "
                     "from SeedSequence(it, spawn_key=(1,)), drift from spawn_key=(3,)",
            "secondary": "T = |ln v|, v = the pooled within-condition (GPU, load) variance of norm_ppf(u), each "
                         "condition centred on its own mean; gatekept by the TOST",
            "diagnostics": "report-only: AD, KS, u-pooled area, mean(u) - 0.5, pooled (2k values, one per container "
                           "and load, never averaged) and per load (k values, Bonferroni over the loads)",
            "scenarios": {x: list(v) if v else None for x, v in SCENARIOS.items()}},
        "inputs": {"k": V.planned_containers(), "phase_s": S.B18A_PHASE_S, "warmup_s": V.WARMUP_S, "n_draws": N_DRAWS,
                   "seed": seed, "n_studies": {"null_per_arm": n_null, "power_per_scenario": n_power},
                   "arms": [list(a) for a in ARMS], "power_arm": list(POWER_ARM), "reference_arm": list(REFERENCE_ARM),
                   "gpu_params": {g: {**p, "cal_ms": {str(b): v for b, v in p["cal_ms"].items()}} for g, p in gp.items()},
                   "phase_drift": hp["phase_drift"],
                   "startup": {"offsets_ms": hp["startup_offsets_ms"], **hp["startup"]},
                   "jitter": {k: hp[k] for k in ("jitter_sd_ms", "jitter_phi", "jitter_method", "per_run")}},
        "null": null, "power": power, "registered": registered, "notes": NOTES}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(v, "1")  # one BLAS thread per worker
    t0 = time.time()
    doc = build(a.seed, a.workers, log=lambda m: print(m, file=sys.stderr, flush=True))
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.write_text(json.dumps(doc, indent=1) + "\n")
    d = doc["registered"]["dispersion"]
    print(f"wrote {out} in {time.time() - t0:.0f} s with {a.workers} workers; T critical {d['T_critical']} "
          f"(q95 per arm {d['q95_per_arm']}; needs_context {d['needs_context']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Synthetic null and power study of the B1.8a pooled PIT check (prerequisites Task 5). $0, no Modal; CPU-heavy.

One synthetic study is one B1.8a validation: the registered k containers per GPU (validation_power.json, variant
L10_potvinB), each with both load phases (0.5, 0.8) of 660 s (60 s warm-up, 600 s scored), drawn from the lane's own
simulator (validate.simulate) as pseudo-measured B1.8a records, then pushed through the real analysis path:
validate.clock_line, the cross-fitted randomised PIT (validate.pit_value: calibrate on the other load of the same
container, 200 fresh-seed draws with block-bootstrapped jitter) and the pooled statistic (validate.pooled_pit: AD
primary, KS secondary, fallback load 0.5 only). The share of studies that fail at the textbook critical values is the
false-fail rate; the 95th percentile of AD over the studies is the synthetic critical value.

Each load phase of a container runs at its own host speed f_l = f exp(e_l): f shared by the container, e_l ~ N(0,
s_d^2 / 2) per phase, so s_d is the SD of the log speed difference between a container's two phases (the identifiable
quantity: cross-fitting cancels f). The null brackets s_d at {0, s_d-hat, 2 s_d-hat}, s_d-hat estimated from the
stored paired runs. Each container's start-up timings run slow by a factor drawn from the stored hosts' start-up /
in-run ratios, so cross-fitting's start-up rescale (validate.startup_scale) is exercised. The registered AD critical
value is the largest synthetic 95th percentile over the three arms (the conservative choice), and the KS one likewise.
Power scenarios (500 studies each, at s_d-hat) perturb the simulated side, the calibration the PIT draws use: service
table +-10%, jitter SD x0.75 and x1.25, gap +-20%.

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
SD_MULTIPLES, SYNTHETIC_SWITCH = (0.0, 1.0, 2.0), 0.075  # s_d arms in s_d-hat; textbook KS false-fail above 7.5%
CLOCK_OFFSET_S = 500.0  # container clock = schedule clock + this (no skew, no network delay)
SCENARIOS = {"null": None, "table+10": ("table", 1.10), "table-10": ("table", 0.90), "jitter*0.75": ("jitter", 0.75),
             "jitter*1.25": ("jitter", 1.25), "gap+20": ("gap", 1.20), "gap-20": ("gap", 0.80)}
NOTES = [
    "Truth per GPU: the rerank-std sweep handler table (profiles_measured.json, blocking overhead removed) at keys 1-16, "
    "times one speed factor per container exp(between_sd z), z ~ N(0, 1), shared by its two loads (between_sd: "
    "validation_power.json L10_potvinB); gap = the profile's blocking overhead; non-blocking overhead = the profile's; "
    "o1_driver_ms = gap + non-blocking.",
    "Phase speed: each load phase's truth is the container's table times exp(e_l), e_l ~ N(0, s_d^2 / 2) independent "
    "per phase. s_d-hat: per stored us-west container (T4, L4; 120 s paired runs, 60 s warm-up), d_c = the mean over "
    "the batch sizes both phases ran in-run (validate.inrun_handler_table: at least 5 back-to-back batches) of "
    "log(median at 0.8 / median at 0.5); s_d-hat = sqrt(mean d_c^2) over the n = 2 containers (zero-mean RMS; the "
    "medians' own sampling noise inflates it, the conservative direction).",
    "Start-up timings (host cal_ms, which also set the arrival rate as in the runner): the container's table (at f, "
    "without e_l) times one factor per container drawn uniformly from the four stored us-west runs' start-up / in-run "
    "ratios (the inverse of validate.startup_scale on each run), the same at every batch size. Shortcut: on the stored "
    "hosts the ratio is size-dependent, so the rescale is exact here but not there; the residual start-up bias on the "
    "stored hosts, with and without the rescale, is in inputs.startup.residual_bias.",
    "Jitter: one Gaussian AR(1) series per load phase (independent), added per batch to the handler time (the gap is constant), with "
    "the SD and lag-1 autocorrelation pooled over the four stored us-west runs (residuals after the 60 s warm-up) and "
    "borrowed by every GPU, the same at both loads. Shortcut: the stored runs' residual SD is about 3-4 ms at load 0.5 "
    "and 7.5 ms at 0.8; that load dependence is not in this null (the jitter power scenarios bracket it).",
    "Records: container clock = schedule + 500 s, no skew and no network delay (the FIFO rule never excludes); batch "
    "times rounded to 0.1 ms, scheduled arrivals to 1 us and latencies to 1 us, as the runner stores them. Each "
    "record's clock line is fitted once (validate.clock_line) and passed to both of its uses, as apply_b18 does.",
    "The first 60 s run on the same process (no warm-up transient); only the PIT is computed (not the mechanism check "
    "or the paired ratio); a study with an excluded or failed PIT would raise (none did).",
    "Power scenarios perturb the simulated side (the calibration handed to the PIT draws), the pseudo-measured truth "
    "staying the null truth, so each measures the check's power against a simulator error of that size.",
    "Seeds: every study draws from SeedSequence(seed, spawn_key=(scenario index, round(s_d x 1e6), study, GPU index, container)); "
    "the PIT seed bases are 'pit_null:...', disjoint from the real runs' 'validate:...' bases; the result does not "
    "depend on the worker count.",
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


def startup_residual_bias(doc: dict) -> list[dict]:
    """On the stored paired hosts: calibrate on one phase as cross-fitting does (validate.crossfit_calibration, with the
    start-up rescale) and compare its table with the other phase's in-run medians at the batch sizes the calibrating
    phase did not run in-run (where it falls back on start-up timings): log(calibration / in-run), with and without
    the rescale."""
    out = []
    for gpu, es in _us_west_pairs(doc):
        if [e["load"] for e in es] != list(S.VALIDATION_LOADS):
            continue
        tabs = {e["load"]: V.inrun_handler_table(e, V.WARMUP_S) for e in es}
        for cal_e, sc_e in ((es[0], es[1]), (es[1], es[0])):
            cal = V.crossfit_calibration(cal_e, V.WARMUP_S)["cal_ms"]
            raw = {int(b): float(v) for b, v in cal_e["host"]["cal_ms"].items()}
            raw.update(tabs[cal_e["load"]])
            for b in sorted(set(tabs[sc_e["load"]]) - set(tabs[cal_e["load"]])):
                out.append({"gpu": gpu, "calibration_load": cal_e["load"], "scored_load": sc_e["load"], "batch": b,
                            "log_bias_rescaled": math.log(V.interp(cal, b) / tabs[sc_e["load"]][b]),
                            "log_bias_unscaled": math.log(V.interp(raw, b) / tabs[sc_e["load"]][b])})
    return out


@lru_cache(maxsize=None)
def _host_params(measured: str) -> str:
    doc = json.loads((ROOT / measured).read_text())
    runs, per, ratios = [], [], []
    for gpu, es in _us_west_pairs(doc):
        res = [V._inrun_jitter(e, V.WARMUP_S) for e in es]
        runs += [{"gpu": gpu, "load": e["load"], "n": int(len(r)), "sd_ms": float(np.std(r)), "acf1": _acf1(r)}
                 for e, r in zip(es, res)]
        tabs = [V.inrun_handler_table(e, V.WARMUP_S) for e in es]
        for e, t in zip(es, tabs):
            f, shared = V.startup_scale(e["host"]["cal_ms"], t)
            ratios.append({"gpu": gpu, "load": e["load"], "startup_over_inrun": 1.0 / f, "sizes": shared})
        if [e["load"] for e in es] == list(S.VALIDATION_LOADS):
            shared = sorted(set(tabs[0]) & set(tabs[1]))
            logs = [math.log(tabs[1][b] / tabs[0][b]) for b in shared]
            per.append({"gpu": gpu, "sizes": shared, "log_ratio_08_over_05": logs, "d": float(np.mean(logs))})
    n = np.array([r["n"] for r in runs], dtype=float)
    bias = startup_residual_bias(doc)
    return json.dumps({
        "s_d_hat": float(math.sqrt(np.mean([c["d"] ** 2 for c in per]))), "s_d_n_containers": len(per),
        "s_d_per_container": per,
        "s_d_method": "per stored us-west container, d = the mean over the batch sizes both load phases ran in-run "
                      "(validate.inrun_handler_table, at least 5 back-to-back batches after the 60 s warm-up) of "
                      "log(in-run median at 0.8 / at 0.5); s_d-hat = sqrt(mean d^2) over the containers",
        "startup_ratios": ratios,
        "startup_method": "per stored us-west run: start-up timing / in-run median, the median over the batch sizes in "
                          "both (1 / validate.startup_scale)",
        "residual_bias": {"per_size": bias,
                          "rescaled_range": [min(b["log_bias_rescaled"] for b in bias),
                                             max(b["log_bias_rescaled"] for b in bias)] if bias else None,
                          "unscaled_range": [min(b["log_bias_unscaled"] for b in bias),
                                             max(b["log_bias_unscaled"] for b in bias)] if bias else None},
        "jitter_sd_ms": float(math.sqrt(np.sum(n * np.array([r["sd_ms"] for r in runs]) ** 2) / n.sum())),
        "jitter_phi": float(np.sum(n * np.array([r["acf1"] for r in runs])) / n.sum()),
        "jitter_method": "residual SD pooled over the four stored us-west runs (n-weighted variances), lag-1 ACF their "
                         "n-weighted mean", "per_run": runs})


def host_params(measured: str = MEASURED) -> dict:
    """s_d-hat, the start-up / in-run ratios, the residual start-up bias, and the pooled jitter SD and lag-1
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


def pit_base(seed: int, scenario: str, s_d: float, study: int, gpu: str, ci: int) -> str:
    return f"pit_null:{seed}:{scenario}:{s_d!r}:{study}:{gpu}:{ci}"


def synthetic_container(gpu: str, ci: int, ss: np.random.SeedSequence, s_d: float, g: dict, h: dict, duration_s: float,
                        base: str) -> dict[float, dict]:
    """Both load phases of one pseudo-measured B1.8a container, as the runner stores them: {load: record}. Phase l
    runs the table times f exp(e_l), e_l ~ N(0, s_d^2 / 2); the start-up timings are the table times f and one
    start-up / in-run ratio drawn from the stored hosts; the arrival rate comes from the start-up table."""
    rng = np.random.default_rng(ss)
    f = math.exp(g["between_sd"] * rng.standard_normal())
    e = {ld: s_d / math.sqrt(2) * rng.standard_normal() for ld in S.VALIDATION_LOADS}
    ratios = [r["startup_over_inrun"] for r in h["startup_ratios"]]
    o = ratios[int(rng.integers(len(ratios)))]
    startup = {b: v * f * o for b, v in g["cal_ms"].items()}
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
                   "batches": [[s, e, int(k)] for s, e, k in zip(np.round(CLOCK_OFFSET_S + batches[:, 0], 4).tolist(),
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
def _sd_key(s_d: float) -> int:
    return int(round(s_d * 1e6))


def _one_study(task: tuple) -> dict:
    """One synthetic B1.8a validation: every container's two pseudo-measured phases, each scored by its cross-fitted
    randomised PIT, pooled by validate.pooled_pit."""
    seed, scenario, s_d, j, k, duration_s, n_draws = task
    gp, hp, sc = gpu_params(), host_params(), list(SCENARIOS).index(scenario)
    rows, pairs, flags = [], [], 0
    for gi, (gpu, kg) in enumerate(k):
        for c in range(kg):
            ss = np.random.SeedSequence(seed, spawn_key=(sc, _sd_key(s_d), j, gi, c))
            pair = synthetic_container(gpu, c, ss, s_d, gp[gpu], hp, duration_s, pit_base(seed, scenario, s_d, j, gpu, c))
            lines = {ld: V.clock_line(pair[ld]) for ld in S.VALIDATION_LOADS}
            us = []
            for ld, ol in zip(S.VALIDATION_LOADS, reversed(S.VALIDATION_LOADS)):
                if scenario == "null":  # the real analysis path, as apply_b18 runs it
                    r = V.pit_value(pair[ld], n_draws, other=pair[ol], fifo=lines[ld], other_fifo=lines[ol])
                else:
                    cal = perturb(V.crossfit_calibration(pair[ol], V.WARMUP_S, lines[ol]), scenario)
                    r = V.pit_from_calibration(pair[ld], cal, n_draws, V.WARMUP_S, fifo=lines[ld])
                if r.get("excluded") or any(lines[x]["excluded"] for x in lines):
                    raise RuntimeError(f"study {j}: {gpu} container {c} load {ld} was excluded")
                us.append(r["pit"])
                flags += bool(r["startup_scale_flag"])
                rows.append({"container": f"{gpu}:{c}", "load": ld, "pit": r["pit"]})
            pairs.append(us)
    fam = V.pooled_pit(rows, critical=V.AD_TEXTBOOK_CRITICAL)
    return {"ad": fam["ad"], "ks_p": fam["ks"]["p"], "ks_d": fam["ks"]["D"], "fb_ad": fam["fallback"]["ad"],
            "fb_ks_p": fam["fallback"]["ks"]["p"], "pairs": pairs, "startup_flags": flags}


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


def _summary(res: list[dict], s_d: float, scenario: str, seed: int, k: tuple, duration_s: float, n_draws: int) -> dict:
    ad, ks, ksd = (np.array([r[x] for r in res]) for x in ("ad", "ks_p", "ks_d"))
    fad, fks = np.array([r["fb_ad"] for r in res]), np.array([r["fb_ks_p"] for r in res])
    u = np.array([p for r in res for p in r["pairs"]])
    n = len(res)
    return {"scenario": scenario, "s_d": s_d, "seed": seed, "n_studies": n, "k": dict(k), "n_values": 2 * len(res[0]["pairs"]),
            "duration_s": duration_s, "warmup_s": V.WARMUP_S, "n_draws": n_draws,
            "fail_rate_ks_textbook": float(np.mean(ks < V.PIT_ALPHA)),
            "fail_rate_ad_textbook": float(np.mean(ad > V.AD_TEXTBOOK_CRITICAL)),
            "ad_q95": _q(ad, 0.95), "ad_quantiles": {str(p): _q(ad, p) for p in (0.5, 0.9, 0.95, 0.99)},
            "ad_mean": float(ad.mean()), "ks_d_q95": _q(ksd, 0.95), "mc_se_at_5pct": math.sqrt(0.05 * 0.95 / n),
            "fallback": {"load": V.PIT_FALLBACK_LOAD, "n_values": len(res[0]["pairs"]),
                         "fail_rate_ks_textbook": float(np.mean(fks < V.PIT_ALPHA)),
                         "fail_rate_ad_textbook": float(np.mean(fad > V.AD_TEXTBOOK_CRITICAL)), "ad_q95": _q(fad, 0.95)},
            "u_histogram_10": [int(c) for c in np.histogram(u, bins=10, range=(0, 1))[0]],
            "u_mean": float(u.mean()), "u_sd": float(u.std()),
            "pair_corr_u": float(np.corrcoef(u[:, 0], u[:, 1])[0, 1]) if n * len(res[0]["pairs"]) > 2 else None,
            "startup_scale_flags": int(sum(r["startup_flags"] for r in res))}


def _tasks(n_studies: int, s_d: float, scenario: str, seed: int, k: dict | None, duration_s: float, n_draws: int):
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; one of {sorted(SCENARIOS)}")
    kk = tuple((g, int(n)) for g, n in (k or V.planned_containers()).items() if int(n) > 0)
    return kk, [(seed, scenario, float(s_d), j, kk, float(duration_s), n_draws) for j in range(n_studies)]


def study(n_studies: int, s_d: float, scenario: str, seed: int, *, k: dict | None = None,
          duration_s: float = S.B18A_PHASE_S, n_draws: int = N_DRAWS, workers: int = 1) -> dict:
    """n_studies synthetic B1.8a validations under `scenario` at phase speed SD s_d: the false-fail (under a power
    scenario: rejection) rates at the textbook KS and AD critical values, and the synthetic AD quantiles. k: containers
    per GPU (default: the registered k); duration_s: each load phase's length."""
    kk, tasks = _tasks(n_studies, s_d, scenario, seed, k, duration_s, n_draws)
    return _summary(_map(tasks, workers), float(s_d), scenario, seed, kk, float(duration_s), n_draws)


# ---------------------------------------------------------------------------------------------- the registered study
def build(seed: int = SEED, workers: int = 1, n_null: int = N_NULL, n_power: int = N_POWER, log=None) -> dict:
    hp = host_params()
    sds = [m * hp["s_d_hat"] for m in SD_MULTIPLES]
    conds = [("null", x, n_null) for x in sds] + [(s, hp["s_d_hat"], n_power) for s in SCENARIOS if s != "null"]
    plan, tasks = [], []
    for scen, sd, n in conds:
        kk, ts = _tasks(n, sd, scen, seed, None, S.B18A_PHASE_S, N_DRAWS)
        plan.append((scen, sd, kk, len(tasks), len(tasks) + len(ts)))
        tasks += ts
    res = _map(tasks, workers, log)
    null, power, raw = {}, {}, {}
    for scen, sd, kk, a, b in plan:
        s = _summary(res[a:b], sd, scen, seed, kk, float(S.B18A_PHASE_S), N_DRAWS)
        raw[(scen, sd)] = res[a:b]
        if scen == "null":
            null[f"s_d={sd:.6g}"] = s
        else:
            power[scen] = s
    best = max(null.values(), key=lambda s: s["ad_q95"])
    crit = best["ad_q95"]
    for scen, s in power.items():
        rs = raw[(scen, hp["s_d_hat"])]
        s["power_registered"] = float(np.mean([r["ad"] > crit for r in rs]))
    registered = {
        "ad_critical": crit, "source_s_d": best["s_d"],
        "rule": "the largest synthetic-null 95th percentile of AD over s_d in {0, s_d-hat, 2 s_d-hat} (inverted-CDF "
                "quantile over the 1,000 studies at each s_d); the validation's PIT family fails when the pooled AD "
                "exceeds it (always: the primary statistic is decided against the synthetic value)",
        "ks_critical_d": max(s["ks_d_q95"] for s in null.values()),
        "ks_rule": "the largest synthetic-null 95th percentile of KS D over the same arms; the KS secondary is judged "
                   "against it when use_synthetic_critical is true, else at the textbook 5% p-value",
        "use_synthetic_critical": any(s["fail_rate_ks_textbook"] > SYNTHETIC_SWITCH for s in null.values()),
        "switch_rule": "true if the textbook KS false-fail rate exceeds 7.5% at any s_d (pre-declared switch)",
        "textbook_ad_critical": V.AD_TEXTBOOK_CRITICAL, "textbook_ks_alpha": V.PIT_ALPHA,
        "fallback_ad_q95_max": max(s["fallback"]["ad_q95"] for s in null.values())}
    gp = gpu_params()
    return {
        "description": "Synthetic null and power study of the B1.8a pooled PIT check (prerequisites Task 5; "
                       "analysis/pit_null.py). Regenerates byte for byte at the same seed.",
        "method": {
            "pit": "randomised PIT u = (r + V) / (M + 1), r = #{simulated p95 < measured p95} over M = 200 draws, "
                   "V ~ U(0, 1) from SeedSequence(derive_seed(base, 'stability', 0), spawn_key=(2,))",
            "calibration": "cross-fit: calibrate on the other load phase of the same container (in-run handler medians "
                           "over its start-up timings rescaled by its own median in-run / start-up ratio over the "
                           "sizes both have, 1.0 and a flag when none; in-run gap, non-blocking remainder, jitter "
                           "residuals), score this one; a missing other phase excludes the container "
                           "('incomplete_trace')",
            "jitter": "moving-block bootstrap of the calibrating phase's residuals; block length = the first lag at "
                      "which the residual ACF falls below 2 / sqrt(n), capped at 50",
            "seeds": "PIT draw i of a run: derive_seed(pit_seed_base, 'stability', i); arrivals from that seed, jitter "
                     "from SeedSequence(it, spawn_key=(1,))",
            "statistic": "Anderson-Darling on the 2k pooled values (one per container and load, never averaged), "
                         "primary; KS secondary; fallback pooling: load 0.5 only (k values), reported",
            "scenarios": {s: list(v) if v else None for s, v in SCENARIOS.items()}},
        "inputs": {"k": V.planned_containers(), "phase_s": S.B18A_PHASE_S, "warmup_s": V.WARMUP_S, "n_draws": N_DRAWS,
                   "seed": seed, "n_studies": {"null_per_s_d": n_null, "power_per_scenario": n_power},
                   "s_d_values": sds, "power_s_d": hp["s_d_hat"],
                   "gpu_params": {g: {**p, "cal_ms": {str(b): v for b, v in p["cal_ms"].items()}} for g, p in gp.items()},
                   "s_d_hat": {k: hp[k] for k in ("s_d_hat", "s_d_n_containers", "s_d_method", "s_d_per_container")},
                   "startup": {k: hp[k] for k in ("startup_ratios", "startup_method", "residual_bias")},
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
    print(f"wrote {out} in {time.time() - t0:.0f} s with {a.workers} workers; registered AD critical "
          f"{doc['registered']['ad_critical']:.4f} (s_d {doc['registered']['source_s_d']:.4g})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

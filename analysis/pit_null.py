"""Synthetic null and power study of the B1.8a pooled PIT check (prerequisites Task 5). $0, no Modal; CPU-heavy.

One synthetic study is one B1.8a validation: the registered k containers per GPU (validation_power.json, variant
L10_potvinB), each with both load phases (0.5, 0.8) of 660 s (60 s warm-up, 600 s scored), drawn from the lane's own
simulator (validate.simulate) as pseudo-measured B1.8a records, then pushed through the real analysis path:
validate.clock_line, the cross-fitted randomised PIT (validate.pit_value: calibrate on the other load of the same
container, 200 fresh-seed draws with block-bootstrapped jitter) and the pooled statistic (validate.pooled_pit: AD
primary, KS secondary, fallback load 0.5 only). The share of studies that fail at the textbook critical values is the
false-fail rate; the 95th percentile of AD over the studies is the synthetic critical value.

The null brackets the shared host effect rho (the correlation of a container's two jitter series) at
{0, rho-hat, 0.8}, rho-hat estimated from the stored paired runs. The registered AD critical value is the largest
synthetic 95th percentile over those three (the conservative choice). Power scenarios (500 studies each, at rho-hat)
perturb the simulated side, the calibration the PIT draws use: service table +-10%, jitter SD x0.75 and x1.25, gap
+-20%.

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
RHO_BRACKET, SYNTHETIC_SWITCH = (0.0, 0.8), 0.075  # plus rho-hat; textbook KS false-fail above 7.5% switches
CLOCK_OFFSET_S = 500.0  # container clock = schedule clock + this (no skew, no network delay)
SCENARIOS = {"null": None, "table+10": ("table", 1.10), "table-10": ("table", 0.90), "jitter*0.75": ("jitter", 0.75),
             "jitter*1.25": ("jitter", 1.25), "gap+20": ("gap", 1.20), "gap-20": ("gap", 0.80)}
NOTES = [
    "Truth per GPU: the rerank-std sweep handler table (profiles_measured.json, blocking overhead removed) at keys 1-16, "
    "times one speed factor per container exp(between_sd z), z ~ N(0, 1), shared by its two loads (between_sd: "
    "validation_power.json L10_potvinB); gap = the profile's blocking overhead; non-blocking overhead = the profile's; "
    "o1_driver_ms = gap + non-blocking.",
    "Shortcut: the start-up timings (host cal_ms) equal the true handler table. On the stored hosts the start-up "
    "timings ran 5-19% slower than the in-run medians at b = 1; cross-fitting falls back on them for batch sizes the "
    "calibrating load ran fewer than 5 times. That bias is not in this null (the table+10 power scenario is its "
    "analogue).",
    "Jitter: one Gaussian AR(1) series per load phase, added per batch to the handler time (the gap is constant), with "
    "the SD and lag-1 autocorrelation pooled over the four stored us-west runs (residuals after the 60 s warm-up) and "
    "borrowed by every GPU, the same at both loads. Shortcut: the stored runs' residual SD is about 3-4 ms at load 0.5 "
    "and 7.5 ms at 0.8; that load dependence is not in this null (the jitter power scenarios bracket it).",
    "Shared host effect rho: the two loads' jitter series share an AR(1) component, so that their correlation, aligned "
    "by batch index, is rho (negative rho flips the shared component's sign at load 0.8).",
    "Records: container clock = schedule + 500 s, no skew and no network delay (the FIFO rule never excludes); batch "
    "times rounded to 0.1 ms, scheduled arrivals to 1 us and latencies to 1 us, as the runner stores them. Each "
    "record's clock line is fitted once (validate.clock_line) and passed to both of its uses, as apply_b18 does.",
    "The first 60 s run on the same process (no warm-up transient); only the PIT is computed (not the mechanism check "
    "or the paired ratio); a study with an excluded or failed PIT would raise (none did).",
    "Power scenarios perturb the simulated side (the calibration handed to the PIT draws), the pseudo-measured truth "
    "staying the null truth, so each measures the check's power against a simulator error of that size.",
    "Seeds: every study draws from SeedSequence(seed, spawn_key=(scenario index, rho key, study, GPU index, container)); "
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


@lru_cache(maxsize=None)
def _host_params(measured: str) -> str:
    doc = json.loads((ROOT / measured).read_text())
    runs, per = [], []
    for gpu, g in doc["gpus"].items():
        es = sorted((e for e in g.get("validation", []) if not e.get("protocol") and e.get("pinned_region") == "us-west"
                     and e.get("batches")), key=lambda e: e["load"])
        res = [V._inrun_jitter(e, V.WARMUP_S) for e in es]
        runs += [{"gpu": gpu, "load": e["load"], "n": int(len(r)), "sd_ms": float(np.std(r)), "acf1": _acf1(r)}
                 for e, r in zip(es, res)]
        if [e["load"] for e in es] == list(S.VALIDATION_LOADS):
            m = min(len(r) for r in res)
            per.append({"gpu": gpu, "n": m, "r": float(np.corrcoef(res[0][:m], res[1][:m])[0, 1])})
    n = np.array([r["n"] for r in runs], dtype=float)
    z = sum((c["n"] - 3) * math.atanh(c["r"]) for c in per) / sum(c["n"] - 3 for c in per)
    return json.dumps({
        "rho_hat": math.tanh(z), "rho_per_container": per,
        "rho_method": "Pearson correlation of a container's two in-run jitter residual series (validate._inrun_jitter, "
                      "after the 60 s warm-up), aligned by back-to-back batch order and cut to the shorter; the two "
                      "stored us-west containers (T4, L4; 120 s runs, seed 7) pooled by Fisher z with weights n - 3",
        "jitter_sd_ms": float(math.sqrt(np.sum(n * np.array([r["sd_ms"] for r in runs]) ** 2) / n.sum())),
        "jitter_phi": float(np.sum(n * np.array([r["acf1"] for r in runs])) / n.sum()),
        "jitter_method": "residual SD pooled over the four stored us-west runs (n-weighted variances), lag-1 ACF their "
                         "n-weighted mean", "per_run": runs})


def host_params(measured: str = MEASURED) -> dict:
    """rho-hat, the pooled jitter SD and lag-1 autocorrelation, from the stored paired us-west runs."""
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


def jitter_series(n: int, rho: float, sd: float, phi: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two unit-AR(1)-based jitter series (ms) of SD `sd` and lag-1 autocorrelation `phi` whose correlation, index by
    index, is rho: a shared component of weight sqrt(|rho|) (sign-flipped in the second when rho < 0)."""
    s, a, b = (_ar1(n, phi, rng) for _ in range(3))
    w, v = math.sqrt(abs(rho)), math.sqrt(1 - abs(rho))
    return sd * (w * s + v * a), sd * (math.copysign(w, rho) * s + v * b)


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


def pit_base(seed: int, scenario: str, rho: float, study: int, gpu: str, ci: int) -> str:
    return f"pit_null:{seed}:{scenario}:{rho!r}:{study}:{gpu}:{ci}"


def synthetic_container(gpu: str, ci: int, ss: np.random.SeedSequence, rho: float, g: dict, h: dict, duration_s: float,
                        base: str) -> dict[float, dict]:
    """Both load phases of one pseudo-measured B1.8a container, as the runner stores them: {load: record}."""
    rng = np.random.default_rng(ss)
    f = math.exp(g["between_sd"] * rng.standard_normal())
    cal = {b: v * f for b, v in g["cal_ms"].items()}
    cap = V.capacity_rps(V.host_table(cal, g["gap_ms"]), S.VALIDATION_BATCH)
    seeds = {ld: int(rng.integers(1 << 62)) for ld in S.VALIDATION_LOADS}
    arrs = {ld: V._arrivals(ld * cap, duration_s, seeds[ld]) for ld in S.VALIDATION_LOADS}
    jits = jitter_series(max(len(a) for a in arrs.values()), rho, h["jitter_sd_ms"], h["jitter_phi"], rng)
    out = {}
    for ld, jit in zip(S.VALIDATION_LOADS, jits):
        lat, batches = simulate_run(arrs[ld], cal, g["gap_ms"], g["nonblocking_ms"], jit)
        out[ld] = {"protocol": S.B18A_PROTOCOL, "container_index": ci, "run_index": ci, "load": ld,
                   "rate_rps": ld * cap, "n": len(arrs[ld]), "seed": seeds[ld], "duration_s": duration_s,
                   "pinned_region": S.B18A_REGION, "pit_seed_base": f"{base}:{ld}",
                   "measured_p95_ms": V.p95(lat), "host": {"cal_ms": {str(b): v for b, v in cal.items()}},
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
def _rho_key(rho: float) -> int:
    return int(round((rho + 1) * 1e6))


def _one_study(task: tuple) -> dict:
    """One synthetic B1.8a validation: every container's two pseudo-measured phases, each scored by its cross-fitted
    randomised PIT, pooled by validate.pooled_pit."""
    seed, scenario, rho, j, k, duration_s, n_draws = task
    gp, hp, sc = gpu_params(), host_params(), list(SCENARIOS).index(scenario)
    rows, pairs = [], []
    for gi, (gpu, kg) in enumerate(k):
        for c in range(kg):
            ss = np.random.SeedSequence(seed, spawn_key=(sc, _rho_key(rho), j, gi, c))
            pair = synthetic_container(gpu, c, ss, rho, gp[gpu], hp, duration_s, pit_base(seed, scenario, rho, j, gpu, c))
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
                rows.append({"container": f"{gpu}:{c}", "load": ld, "pit": r["pit"]})
            pairs.append(us)
    fam = V.pooled_pit(rows, critical=V.AD_TEXTBOOK_CRITICAL)
    return {"ad": fam["ad"], "ks_p": fam["ks"]["p"], "fb_ad": fam["fallback"]["ad"], "fb_ks_p": fam["fallback"]["ks"]["p"],
            "pairs": pairs}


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


def _summary(res: list[dict], rho: float, scenario: str, seed: int, k: tuple, duration_s: float, n_draws: int) -> dict:
    ad, ks = np.array([r["ad"] for r in res]), np.array([r["ks_p"] for r in res])
    fad, fks = np.array([r["fb_ad"] for r in res]), np.array([r["fb_ks_p"] for r in res])
    u = np.array([p for r in res for p in r["pairs"]])
    n = len(res)
    return {"scenario": scenario, "rho": rho, "seed": seed, "n_studies": n, "k": dict(k), "n_values": 2 * len(res[0]["pairs"]),
            "duration_s": duration_s, "warmup_s": V.WARMUP_S, "n_draws": n_draws,
            "fail_rate_ks_textbook": float(np.mean(ks < V.PIT_ALPHA)),
            "fail_rate_ad_textbook": float(np.mean(ad > V.AD_TEXTBOOK_CRITICAL)),
            "ad_q95": _q(ad, 0.95), "ad_quantiles": {str(p): _q(ad, p) for p in (0.5, 0.9, 0.95, 0.99)},
            "ad_mean": float(ad.mean()), "mc_se_at_5pct": math.sqrt(0.05 * 0.95 / n),
            "fallback": {"load": V.PIT_FALLBACK_LOAD, "n_values": len(res[0]["pairs"]),
                         "fail_rate_ks_textbook": float(np.mean(fks < V.PIT_ALPHA)),
                         "fail_rate_ad_textbook": float(np.mean(fad > V.AD_TEXTBOOK_CRITICAL)), "ad_q95": _q(fad, 0.95)},
            "u_histogram_10": [int(c) for c in np.histogram(u, bins=10, range=(0, 1))[0]],
            "u_mean": float(u.mean()), "u_sd": float(u.std()),
            "pair_corr_u": float(np.corrcoef(u[:, 0], u[:, 1])[0, 1]) if n * len(res[0]["pairs"]) > 2 else None}


def _tasks(n_studies: int, rho: float, scenario: str, seed: int, k: dict | None, duration_s: float, n_draws: int):
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; one of {sorted(SCENARIOS)}")
    kk = tuple((g, int(n)) for g, n in (k or V.planned_containers()).items() if int(n) > 0)
    return kk, [(seed, scenario, float(rho), j, kk, float(duration_s), n_draws) for j in range(n_studies)]


def study(n_studies: int, rho: float, scenario: str, seed: int, *, k: dict | None = None,
          duration_s: float = S.B18A_PHASE_S, n_draws: int = N_DRAWS, workers: int = 1) -> dict:
    """n_studies synthetic B1.8a validations under `scenario` at shared host effect rho: the false-fail (under a power
    scenario: rejection) rates at the textbook KS and AD critical values, and the synthetic AD quantiles. k: containers
    per GPU (default: the registered k); duration_s: each load phase's length."""
    kk, tasks = _tasks(n_studies, rho, scenario, seed, k, duration_s, n_draws)
    return _summary(_map(tasks, workers), float(rho), scenario, seed, kk, float(duration_s), n_draws)


# ---------------------------------------------------------------------------------------------- the registered study
def build(seed: int = SEED, workers: int = 1, n_null: int = N_NULL, n_power: int = N_POWER, log=None) -> dict:
    hp = host_params()
    rhos = [RHO_BRACKET[0], hp["rho_hat"], RHO_BRACKET[1]]
    conds = [("null", r, n_null) for r in rhos] + [(s, hp["rho_hat"], n_power) for s in SCENARIOS if s != "null"]
    plan, tasks = [], []
    for scen, rho, n in conds:
        kk, ts = _tasks(n, rho, scen, seed, None, S.B18A_PHASE_S, N_DRAWS)
        plan.append((scen, rho, kk, len(tasks), len(tasks) + len(ts)))
        tasks += ts
    res = _map(tasks, workers, log)
    null, power, raw = {}, {}, {}
    for scen, rho, kk, a, b in plan:
        s = _summary(res[a:b], rho, scen, seed, kk, float(S.B18A_PHASE_S), N_DRAWS)
        raw[(scen, rho)] = res[a:b]
        if scen == "null":
            null[f"rho={rho:.6g}"] = s
        else:
            power[scen] = s
    best = max(null.values(), key=lambda s: s["ad_q95"])
    crit = best["ad_q95"]
    for scen, s in power.items():
        rs = raw[(scen, hp["rho_hat"])]
        s["power_registered"] = float(np.mean([r["ad"] > crit for r in rs]))
    registered = {
        "ad_critical": crit, "source_rho": best["rho"],
        "rule": "the largest synthetic-null 95th percentile of AD over rho in {0, rho-hat, 0.8} (inverted-CDF quantile "
                "over the 1,000 studies at each rho); the validation's PIT family fails when the pooled AD exceeds it",
        "use_synthetic_critical": any(s["fail_rate_ks_textbook"] > SYNTHETIC_SWITCH for s in null.values()),
        "switch_rule": "true if the textbook KS false-fail rate exceeds 7.5% at any rho (pre-declared switch)",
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
                           "over the start-up timings, in-run gap, non-blocking remainder, jitter residuals), score "
                           "this one; a missing other phase excludes the container ('incomplete_trace')",
            "jitter": "moving-block bootstrap of the calibrating phase's residuals; block length = the first lag at "
                      "which the residual ACF falls below 2 / sqrt(n), capped at 50",
            "seeds": "PIT draw i of a run: derive_seed(pit_seed_base, 'stability', i); arrivals from that seed, jitter "
                     "from SeedSequence(it, spawn_key=(1,))",
            "statistic": "Anderson-Darling on the 2k pooled values (one per container and load, never averaged), "
                         "primary; KS secondary; fallback pooling: load 0.5 only (k values), reported",
            "scenarios": {s: list(v) if v else None for s, v in SCENARIOS.items()}},
        "inputs": {"k": V.planned_containers(), "phase_s": S.B18A_PHASE_S, "warmup_s": V.WARMUP_S, "n_draws": N_DRAWS,
                   "seed": seed, "n_studies": {"null_per_rho": n_null, "power_per_scenario": n_power},
                   "rho_values": rhos, "power_rho": hp["rho_hat"],
                   "gpu_params": {g: {**p, "cal_ms": {str(b): v for b, v in p["cal_ms"].items()}} for g, p in gp.items()},
                   "rho_hat": {k: hp[k] for k in ("rho_hat", "rho_method", "rho_per_container")},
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
          f"{doc['registered']['ad_critical']:.4f} (rho {doc['registered']['source_rho']:.4g})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

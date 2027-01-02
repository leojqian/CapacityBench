"""Offline sizing of the B1.8a FIFO-consistency rule on the four stored 120 s runs (prerequisites Task 4). $0, no Modal.

The rule (validate.fifo_consistency): fit the clock offset line theta0 + delta t to the batches' FIFO intervals,
|delta| <= 100 ppm, and exclude a run when the one-sided 99% lower Clopper-Pearson bound on the share of batches that
miss the line by more than tau exceeds p_max. This script runs checks (a)-(f) of the prerequisites report, rule 2:
  (a) the fitted delta reconciles runs 3 and 4's disjoint half intervals; the binding batches of runs 1 and 2;
  (b) the statistic on 30, 60 and 120 s windows, with no trend in window length;
  (c) the pooled per-batch violation share and its one-sided 95% upper bound; p_max >= 3 x that bound;
  (d) a block bootstrap of each run out to 600 s over delta in {0, 10, 20, 30} ppm: false-exclusion rate by length;
  (e) power: reorders injected (adjacent batches swapped, one request moved to the next batch) into the real 120 s
      runs and into 600 s bootstrap runs; target: a run with 1% reordered batches excluded with probability >= 0.9;
  (f) all four runs pass at the chosen (tau, p_max).
Choice, fixed here before the numbers: p_max(tau) is 3 x the (c) bound rounded up to 0.001; tau is the largest grid
value that passes (d) and (f) and meets the (e) target on every run and both injection kinds at 600 s; when none
meets it, tau stays at the registered starting value 2 ms and the shortfall is reported, never tuned away.

Usage:
  python -m analysis.fifo_rule_sizing [--measured data/measured/bge-reranker-v2-m3.json]
      [--out data/v2/fifo_rule_sizing.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from capacitybench.schema import derive_seed
from modal_profiling import specs as S
from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parents[1]
MEASURED = "data/measured/bge-reranker-v2-m3.json"
TAU_GRID, TAU_START = (1.0, 1.5, 2.0, 3.0), 2.0  # ms; 2 ms is the registered starting value
DELTA_MAX_PPM, PMAX_FACTOR, PMAX_STEP, UPPER_CONF = 100.0, 3.0, 0.001, 0.95
WINDOWS_S = (30.0, 60.0, 120.0)
LENGTHS_S, DELTAS_PPM, BLOCK_S = (60.0, 120.0, 600.0), (0.0, 10.0, 20.0, 30.0), 10.0
KINDS, POWER_SHARES, POWER_SHARE, POWER_TARGET, POWER_DELTA_PPM = ("swap", "move"), (0.01, 0.02, 0.03, 0.05), 0.01, 0.9, 20.0
PMAX_PROBE = tuple(round(0.001 * i, 3) for i in range(1, 11))  # p_max values at which (e)'s 1% power is also reported
N_BOOT, N_POWER = 100, 100
SEED_SOURCE = 'derive_seed("fifo_rule_sizing", "stability", i)'
RUNTIME_NOTE = ("about 85 s on one laptop core (84 s measured): over the ~30 s limit, so the byte-for-byte "
                "regeneration test runs only with CB_SLOW=1 (ruling 4); sections a, b, c and f are regenerated in the suite")


def _seed(i: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(derive_seed("fifo_rule_sizing", "stability", i), spawn_key=key))


def stored_runs(measured: str = MEASURED) -> list[dict]:
    """The four stored 120 s validation runs (pinned us-west, legacy, with batch records), numbered 1-4 in file order."""
    doc = json.loads((ROOT / measured).read_text())
    out = []
    for gpu, g in doc["gpus"].items():
        for idx, e in enumerate(g.get("validation", [])):
            if e.get("protocol") or e.get("pinned_region") != "us-west" or not e.get("batches"):
                continue
            arr, dur, _ = V.run_trace(e)
            out.append({"run": len(out) + 1, "gpu": gpu, "index": idx, "load": e["load"], "duration_s": dur,
                        "arrivals": arr, "batches": e["batches"]})
    return out


def inject(batches, kind: str, share: float, rng, max_batch: int = S.VALIDATION_BATCH) -> tuple[list, list[int]]:
    """ceil(share x n) reorder events on disjoint adjacent pairs (k, k+1), in seeded random order; only sizes change.
    "swap": the pair is served in the other order (their sizes exchange; pairs of equal size are not eligible, since
    exchanging them changes nothing). "move": one request of batch k (size >= 2) is served in batch k+1 (not full).
    Returns the new batch list and the event positions k."""
    sizes = [int(b[2]) for b in batches]
    n, m = len(sizes), math.ceil(share * len(sizes) - 1e-9)
    ok = (lambda k: sizes[k] != sizes[k + 1]) if kind == "swap" else (lambda k: sizes[k] >= 2 and sizes[k + 1] < max_batch)
    used, ks = set(), []
    for k in rng.permutation(n - 1).tolist():
        if len(ks) == m:
            break
        if ok(k) and k not in used and k + 1 not in used:
            ks.append(k)
            used |= {k, k + 1}
    if len(ks) < m:
        raise ValueError(f"only {len(ks)} disjoint {kind} events fit in {n} batches; {m} asked")
    for k in ks:
        sizes[k], sizes[k + 1] = (sizes[k + 1], sizes[k]) if kind == "swap" else (sizes[k] - 1, sizes[k + 1] + 1)
    return [[b[0], b[1], s] for b, s in zip(batches, sizes)], sorted(ks)


def _blocks(arrivals, batches, fit, block_s: float = BLOCK_S) -> list[dict]:
    """The run cut into contiguous blocks of at least block_s s, on the client clock (the fitted line removed). Each
    block keeps its arrivals and batch times relative to its first batch start, and the gap from its last batch start
    to the next block's first arrival, so every batch's FIFO interval survives the stitching unchanged."""
    b, arr = np.asarray(batches, dtype=float), np.asarray(arrivals, dtype=float)
    sizes = b[:, 2].astype(int)
    first = np.concatenate([[0], np.cumsum(sizes)])
    theta = (fit["theta0_ms"] + fit["delta_ppm"] * 1e-3 * (b[:, 0] - b[0, 0])) / 1000
    s, e = b[:, 0] - theta, b[:, 1] - theta
    out, k0 = [], 0
    for k in range(len(b) - 1):
        if s[k + 1] - s[k0] >= block_s:  # the final remainder has no next arrival and is dropped
            out.append({"arr": arr[first[k0]:first[k + 1]] - s[k0], "s": s[k0:k + 1] - s[k0], "e": e[k0:k + 1] - s[k0],
                        "sizes": sizes[k0:k + 1], "gap": arr[first[k + 1]] - s[k]})
            k0 = k + 1
    return out


def bootstrap_run(arrivals, batches, fit, length_s: float, delta_ppm: float, rng, block_s: float = BLOCK_S):
    """A synthetic run of about length_s s: the source run's blocks drawn with replacement and stitched end to end, its
    batch times put on a container clock 500 s ahead that runs delta_ppm fast. Returns (arrivals, batches)."""
    blocks = _blocks(arrivals, batches, fit, block_s)
    arr, rows, nxt = [], [], 0.0  # nxt: the client time of the next block's first arrival
    while True:
        blk = blocks[int(rng.integers(len(blocks)))]
        t = nxt - blk["arr"][0]  # the block's first batch start
        if rows and t >= length_s:
            break
        arr.append(t + blk["arr"])
        rows.append(np.column_stack([t + blk["s"], t + blk["e"], blk["sizes"]]))
        nxt = t + blk["s"][-1] + blk["gap"]
    a, r = np.concatenate(arr), np.concatenate(rows)
    clock = 500 + r[:, :2] * (1 + delta_ppm * 1e-6)
    return a.tolist(), [[x, y, int(z)] for (x, y), z in zip(clock.tolist(), r[:, 2])]


def _fit(arrivals, batches) -> dict:
    t, lo, hi = V.fifo_bounds(arrivals, batches)
    return {"t": t, "lo": lo, "hi": hi, **V._fifo_fit(t, lo, hi, DELTA_MAX_PPM)}


def _interval(lo, hi) -> list[float]:
    """[max lo, min hi] of a set of FIFO intervals (ms), the feasible offsets at delta = 0 (-inf with no lower bound)."""
    flo = lo[np.isfinite(lo)]
    return [float(np.max(flo)) if len(flo) else -math.inf, float(np.min(hi))]


def _batch(f: dict, i: int, side: str, sizes) -> dict:
    return {"index": int(i), "t_s": float(f["t"][i]), "size": int(sizes[i]), "side": side}


def check_a(runs, fits) -> dict:
    out = []
    for r, f in zip(runs, fits):
        sizes = [int(x[2]) for x in r["batches"]]
        k = 1e-3 * f["delta_ppm"] * f["t"]
        lo_d, hi_d = f["lo"] - k, f["hi"] - k
        halves = [f["t"] < 60.0, f["t"] >= 60.0]
        raw = [_interval(f["lo"][h], f["hi"][h]) for h in halves]
        fitted = [_interval(lo_d[h], hi_d[h]) for h in halves]
        half_slack = [b - a for a, b in raw]
        whole = V.fifo_slack_ms(r["arrivals"], r["batches"])
        flo = np.isfinite(f["lo"])
        viol = np.flatnonzero(f["v_ms"] > 0)
        out.append({
            "run": r["run"], "gpu": r["gpu"], "load": r["load"], "n_batches": len(sizes),
            "half_slack_unfitted_ms": half_slack, "whole_slack_unfitted_ms": whole,
            "halves_disjoint_unfitted": bool(min(half_slack) >= 0 and whole < 0),
            "delta_ppm": f["delta_ppm"], "delta_range_ppm": f["delta_range_ppm"],
            "delta_range_overlaps_5_30_ppm": bool(f["delta_range_ppm"][0] <= 30 and f["delta_range_ppm"][1] >= 5),
            "objective_ms": f["objective_ms"], "half_slack_fitted_ms": [b - a for a, b in fitted],
            "whole_slack_fitted_ms": f["min_max_slack_detrended_ms"],
            "reconciled": bool(f["objective_ms"] <= 1e-9),
            "binding_unfitted": [_batch(f, int(np.flatnonzero(flo)[np.argmax(f["lo"][flo])]), "lower", sizes),
                                 _batch(f, int(np.argmin(f["hi"])), "upper", sizes)],
            "binding_fitted": [_batch(f, int(np.flatnonzero(flo)[np.argmax(lo_d[flo])]), "lower", sizes),
                               _batch(f, int(np.argmin(hi_d)), "upper", sizes)],
            "violating_fitted": [{**_batch(f, i, "lower" if f["lo"][i] - k[i] > f["theta0_ms"] else "upper", sizes),
                                  "v_ms": float(f["v_ms"][i])} for i in viol]})
    return {"runs": out, "note": "Halves split at t = 60 s on the container clock from the first batch start. "
            "'reconciled': the whole run has a feasible line (zero total violation) at the fitted delta. Binding batches "
            "attain the run's max lower bound and min upper bound, before and after the fit."}


def check_c(fits) -> dict:
    v = np.concatenate([f["v_ms"] for f in fits])
    by_tau = {}
    for tau in TAU_GRID:
        k = int(np.sum(v > tau))
        ub = V.cp_upper(k, len(v), UPPER_CONF)
        by_tau[str(tau)] = {"n_violating": k, "share": k / len(v), "upper_95": ub, "p_max_min": PMAX_FACTOR * ub,
                            "p_max": round(math.ceil(PMAX_FACTOR * ub / PMAX_STEP - 1e-9) * PMAX_STEP, 3)}
    return {"n_batches": int(len(v)), "max_violation_ms": float(v.max()), "by_tau": by_tau,
            "note": "Pooled over the four whole-run fits. upper_95: one-sided 95% Clopper-Pearson upper bound. p_max: "
                    "3 x upper_95, rounded up to 0.001."}


def check_b(runs, c) -> dict:
    by_w = {}
    for w in WINDOWS_S:
        cells = []
        for r in runs:
            t, lo, hi = V.fifo_bounds(r["arrivals"], r["batches"])
            nw = max(1, round(r["duration_s"] / w))  # equal windows over the batches' span: no sliver at the end
            win = np.minimum(np.floor(t / (t[-1] / nw)).astype(int), nw - 1)
            for j in np.unique(win):
                sel = win == j
                f = V._fifo_fit(t[sel] - t[sel][0], lo[sel], hi[sel], DELTA_MAX_PPM)
                a, z = _interval(lo[sel], hi[sel])
                cells.append({"n": int(sel.sum()), "v": f["v_ms"], "slack_unfitted": z - a,
                              "slack_fitted": f["min_max_slack_detrended_ms"]})
        n = sum(x["n"] for x in cells)
        by_w[str(w)] = {"n_windows": len(cells), "n_batches": n,
                        "mean_slack_unfitted_ms": float(np.mean([x["slack_unfitted"] for x in cells])),
                        "mean_slack_fitted_ms": float(np.mean([x["slack_fitted"] for x in cells])),
                        "by_tau": {str(tau): {"n_violating": int(sum(np.sum(x["v"] > tau) for x in cells)),
                                              "share": float(sum(np.sum(x["v"] > tau) for x in cells) / n),
                                              "max_cp_lower_99": max(V.cp_lower(int(np.sum(x["v"] > tau)), x["n"])
                                                                     for x in cells)} for tau in TAU_GRID}}
    trend = {}
    for tau in TAU_GRID:
        sh = [by_w[str(w)]["by_tau"][str(tau)]["share"] for w in WINDOWS_S]
        trend[str(tau)] = {"shares": sh, "no_trend": bool(max(sh) - min(sh) <= c["by_tau"][str(tau)]["upper_95"])}
    return {"by_window_s": by_w, "trend": trend,
            "note": "Each run cut into 4, 2 or 1 equal windows over its batches' span (about 30, 60 and 120 s), each refitted. no_trend: the pooled "
                    "violation shares across window lengths differ by at most the (c) one-sided 95% upper bound. The "
                    "unfitted min/max slack (the old statistic) is shown for contrast."}


def _rule_cell(fit, p_max_by_tau) -> dict:
    n = len(fit["v_ms"])
    return {str(t): V.cp_lower(int(np.sum(fit["v_ms"] > t)), n) for t in p_max_by_tau}


def check_d(runs, fits, p_max_by_tau, n_boot: int = N_BOOT) -> dict:
    cells = {}
    for ri, (r, f) in enumerate(zip(runs, fits)):
        for li, L in enumerate(LENGTHS_S):
            for d in DELTAS_PPM:
                excl = {str(t): 0 for t in TAU_GRID}
                old, nb = 0, []
                for i in range(n_boot):
                    arr, b = bootstrap_run(r["arrivals"], r["batches"], f, L, d, _seed(i, ri, li))
                    cp = _rule_cell(_fit(arr, b), p_max_by_tau)
                    for t in TAU_GRID:
                        excl[str(t)] += cp[str(t)] > p_max_by_tau[t]
                    old += V.fifo_slack_ms(arr, b) < -V.FIFO_TOL_MS
                    nb.append(len(b))
                cells[(r["run"], L, d)] = {"excl": excl, "old": old, "n": float(np.mean(nb))}
    out, ok = {}, {}
    for t in TAU_GRID:
        tab = {}
        for L in LENGTHS_S:
            tab[str(L)] = {str(d): sum(cells[(r["run"], L, d)]["excl"][str(t)] for r in runs) / (n_boot * len(runs))
                           for d in DELTAS_PPM}
        se = lambda p: 2 * math.sqrt(max(p, 1 / (n_boot * len(runs))) * (1 - p) / (n_boot * len(runs)))  # noqa: E731
        flat = all(tab[str(b)][str(d)] <= tab[str(a)][str(d)] + se(tab[str(a)][str(d)])
                   for d in DELTAS_PPM for a, b in zip(LENGTHS_S, LENGTHS_S[1:]))
        ok[t] = flat and max(max(row.values()) for row in tab.values()) <= 0.01
        out[str(t)] = {"p_max": p_max_by_tau[t], "false_exclusion": tab, "flat_or_falling": flat, "pass": ok[t]}
    old = {str(L): {str(d): sum(cells[(r["run"], L, d)]["old"] for r in runs) / (n_boot * len(runs))
                    for d in DELTAS_PPM} for L in LENGTHS_S}
    mean_n = {str(r["run"]): {str(L): cells[(r["run"], L, 0.0)]["n"] for L in LENGTHS_S} for r in runs}
    return {"by_tau": out, "old_rule_exclusion": old, "mean_batches": mean_n, "_ok": ok,
            "note": f"{n_boot} bootstrap runs per (source run, length, delta), pooled over the four source runs; the "
                    "same block draw at every delta (common random numbers). Blocks: >= 10 s of contiguous batches with "
                    "their arrivals, on the client clock after removing the source run's fitted line. pass: the rate "
                    "is <= 0.01 everywhere and does not rise with length beyond 2 Monte Carlo SE. old_rule_exclusion: "
                    "the unfitted min/max slack below -2 ms, for contrast."}


def check_e(runs, fits, p_max_by_tau, n_power: int = N_POWER) -> dict:
    out = {}
    for setting, L_idx in (("real_120s", None), ("bootstrap_600s", LENGTHS_S.index(600.0))):
        rows = {}
        for ri, (r, f) in enumerate(zip(runs, fits)):
            for kind_i, kind in enumerate(KINDS):
                for si, sh in enumerate(POWER_SHARES):
                    cps, ev_v = {str(t): [] for t in TAU_GRID}, []
                    for i in range(n_power):
                        if L_idx is None:
                            arr, b = r["arrivals"], r["batches"]
                        else:
                            arr, b = bootstrap_run(r["arrivals"], r["batches"], f, 600.0, POWER_DELTA_PPM,
                                                   _seed(i, ri, L_idx))
                        bad, ks = inject(b, kind, sh, _seed(i, ri, (10 if L_idx is None else 20) + kind_i, si))
                        g = _fit(arr, bad)
                        for t, cp in _rule_cell(g, p_max_by_tau).items():
                            cps[t].append(cp)
                        ev_v += g["v_ms"][ks].tolist()
                    rows[(r["run"], kind, sh)] = {"cp": cps, "ev": np.array(ev_v)}
        by_tau = {}
        for t in TAU_GRID:
            pw = {f"run{r['run']}": {kind: {str(sh): float(np.mean(np.array(rows[(r['run'], kind, sh)]["cp"][str(t)])
                                                                  > p_max_by_tau[t])) for sh in POWER_SHARES}
                                     for kind in KINDS} for r in runs}
            at1 = min(pw[f"run{r['run']}"][kind][str(POWER_SHARE)] for r in runs for kind in KINDS)
            least = {f"run{r['run']}": {kind: next((sh for sh in POWER_SHARES
                                                    if pw[f"run{r['run']}"][kind][str(sh)] >= POWER_TARGET), None)
                                        for kind in KINDS} for r in runs}
            probe = {str(p): min(float(np.mean(np.array(rows[(r["run"], kind, POWER_SHARE)]["cp"][str(t)]) > p))
                                 for r in runs for kind in KINDS) for p in PMAX_PROBE}
            ev = {kind: float(np.mean(np.concatenate([rows[(r["run"], kind, sh)]["ev"] for r in runs
                                                      for sh in POWER_SHARES]) > t)) for kind in KINDS}
            by_tau[str(t)] = {"p_max": p_max_by_tau[t], "power": pw, "min_power_at_1pct": at1,
                              "meets_target": bool(at1 >= POWER_TARGET), "least_share_at_target": least,
                              "min_power_at_1pct_by_p_max": probe, "event_detected_share": ev}
        ev_all = {kind: np.concatenate([rows[(r["run"], kind, sh)]["ev"] for r in runs for sh in POWER_SHARES])
                  for kind in KINDS}
        out[setting] = {"by_tau": by_tau, "event_violation_ms_quantiles": {
            kind: dict(zip(("q10", "q50", "q90"), np.quantile(v, [0.1, 0.5, 0.9]).tolist())) for kind, v in ev_all.items()}}
    out["note"] = (f"{n_power} injected runs per (source run, kind, share). The share is reorder events / batches; each "
                   "event is one swap of adjacent batches or one request moved to the next batch. bootstrap_600s: 600 s "
                   f"bootstrap runs at {POWER_DELTA_PPM:g} ppm (the (d) block draws). Power: P(excluded) at the tau's "
                   "p_max. event_detected_share: injected events whose batch misses the fitted line by more than tau. "
                   "min_power_at_1pct_by_p_max: the 1% power, minimised over runs and kinds, had p_max been that value.")
    return out


def build(measured: str = MEASURED, n_boot: int = N_BOOT, n_power: int = N_POWER) -> dict:
    runs = stored_runs(measured)
    fits = [_fit(r["arrivals"], r["batches"]) for r in runs]
    a, c = check_a(runs, fits), check_c(fits)
    b = check_b(runs, c)
    p_max_by_tau = {t: c["by_tau"][str(t)]["p_max"] for t in TAU_GRID}
    d = check_d(runs, fits, p_max_by_tau, n_boot)
    e = check_e(runs, fits, p_max_by_tau, n_power)
    f_by_tau = {t: [V.fifo_consistency(r["arrivals"], r["batches"], tau_ms=t, p_max=p_max_by_tau[t]) for r in runs]
                for t in TAU_GRID}
    passes_f = {t: not any(x["excluded"] for x in f_by_tau[t]) for t in TAU_GRID}
    d_ok = d.pop("_ok")
    eligible = [t for t in TAU_GRID if passes_f[t] and d_ok[t]]
    meets = [t for t in eligible if e["bootstrap_600s"]["by_tau"][str(t)]["meets_target"]]
    tau = max(meets) if meets else TAU_START
    keep = ("theta0_ms", "delta_ppm", "delta_range_ppm", "n_batches", "n_violating", "share", "cp_lower_99", "excluded",
            "review_flags", "max_window_departure_ms", "min_max_slack_detrended_ms")
    f_rows = [{"run": r["run"], **{k: x[k] for k in keep}} for r, x in zip(runs, f_by_tau[tau])]
    return {
        "inputs": {"measured": measured, "runs": [{k: r[k] for k in ("run", "gpu", "index", "load", "duration_s")}
                                                  | {"n_batches": len(r["batches"])} for r in runs],
                   "delta_max_ppm": DELTA_MAX_PPM, "tau_grid_ms": list(TAU_GRID), "tau_start_ms": TAU_START,
                   "p_max_factor": PMAX_FACTOR, "p_max_step": PMAX_STEP, "upper_conf": UPPER_CONF,
                   "windows_s": list(WINDOWS_S), "lengths_s": list(LENGTHS_S), "deltas_ppm": list(DELTAS_PPM),
                   "block_s": BLOCK_S, "n_boot": n_boot, "power_shares": list(POWER_SHARES),
                   "power_share": POWER_SHARE, "power_target": POWER_TARGET, "power_delta_ppm": POWER_DELTA_PPM,
                   "n_power": n_power, "seed_source": SEED_SOURCE,
                   "seed_key": "default_rng(SeedSequence(derive_seed(...,i), spawn_key)): (d) (run, length); (e) real "
                               "(run, 10 + kind, share), 600 s injection (run, 20 + kind, share) on the (d) draw"},
        "a_reconcile": a, "b_windows": b, "c_thresholds": c, "d_bootstrap": d, "e_power": e,
        "f_confirm": {"tau_ms": tau, "p_max": p_max_by_tau[tau], "runs": f_rows, "all_pass": passes_f[tau],
                      "passes_by_tau": {str(t): passes_f[t] for t in TAU_GRID}},
        "chosen": {"tau_ms": tau, "p_max": p_max_by_tau[tau], "delta_max_ppm": DELTA_MAX_PPM,
                   "eligible_tau_ms": eligible, "power_target_met": bool(meets),
                   "rule": "p_max(tau) = 3 x the (c) bound rounded up to 0.001; tau = the largest grid value passing (d) "
                           "and (f) whose 600 s power at 1% reorders is >= 0.9 on every run and kind; if none, 2 ms"},
        "notes": ["Warm-up: the FIFO rule counts every batch of a run, the 60 s warm-up included, both here and when "
                  "it is applied (validate.fifo_consistency on the whole record)."],
        "runtime_note": RUNTIME_NOTE,
    }


def dumps(res: dict) -> str:
    return json.dumps(res, indent=1) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--measured", default=MEASURED)
    ap.add_argument("--out", default="data/v2/fifo_rule_sizing.json")
    a = ap.parse_args(argv)
    res = build(a.measured)
    (ROOT / a.out).write_text(dumps(res))
    ch = res["chosen"]
    print(f"tau {ch['tau_ms']} ms, p_max {ch['p_max']}, power target met: {ch['power_target_met']}, "
          f"(f) all pass: {res['f_confirm']['all_pass']}")
    for r in res["a_reconcile"]["runs"]:
        print(f"  run {r['run']} {r['gpu']} {r['load']}: delta {r['delta_ppm']:.2f} ppm {r['delta_range_ppm']}, "
              f"reconciled {r['reconciled']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

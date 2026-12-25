"""Offline power analysis and Modal cost for the next simulator-validation runs (plan Task 3). CPU only, no Modal calls.

Each condition (GPU, load, us-west) is tested by TOST on the mean paired log ratio over k independent containers
(validate.equivalence_over_runs). One container runs both loads in sequence, each load phase a 60 s warm-up then L
measured minutes, so it gives one value to each of its GPU's two conditions. Per-container SD of the log ratio:
sqrt(within(L)^2 + between^2), where within(L) is the existing runs' paired within-run SE scaled to L minutes and
between is the spread of the sweep containers' handler level. The search picks, per GPU, the cheapest (L, k) on the
grid whose power at true ratio 1 meets the per-condition target on both loads; with none, the GPU is flagged
`infeasible` and its best grid point and that point's cost are reported (Review Focus 5: never capped silently).

Usage:
  python -m analysis.validation_power [--measured data/measured/bge-reranker-v2-m3.json]
      [--profiles data/v2/profiles_measured.json] [--out data/v2/validation_power.json]
"""
from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from modal_profiling import build_profiles as B
from modal_profiling import plan as P
from modal_profiling import specs as S
from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parents[1]
L_GRID = (5, 10, 15, 20, 30)  # measured minutes per load phase, after the warm-up
K_GRID = tuple(range(3, 21))  # independent containers per GPU
WARMUP_S = V.WARMUP_S  # 60 s, excluded per load phase
REGION = "us-west"
TOKENS, K_PAIRS = 256, 20  # the validation shape: rerank-std
MIN_CONTAINERS = 3
FAMILIES = {  # name -> (GPUs, per-condition power target); a family needs every (GPU, load) condition to pass
    "m10": (S.DEFAULT_GPUS, 0.80 ** (1 / 10)),
    "m6": (("T4", "L4", "A10"), 0.80 ** (1 / 6)),
    "m4": (("T4", "L4"), 0.80 ** (1 / 4)),
    "per_condition_0.80": (S.DEFAULT_GPUS, 0.80),
}
_ERF = np.frompyfunc(math.erf, 1, 1)


def _phi(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.asarray(_ERF(np.asarray(x, dtype=float) / math.sqrt(2)), dtype=float))


@functools.lru_cache(maxsize=None)
def tost_power(se_mean: float, df: int | None, mu: float = 0.0, margin: tuple = V.EQ_MARGIN_LOG,
               alpha: float = V.TOST_ALPHA, n_grid: int = 2001) -> float:
    """P(TOST pass) for a mean with true SE `se_mean` and true offset `mu`, decided as in equivalence_over_runs: the
    interval mean +- t(1 - alpha, df) * s / sqrt(k) inside `margin`, s the sample SD on df = k - 1.

    Exact under normal per-run values (the t-based TOST power, Owen 1965; Lakens 2017): the mean and s are independent,
    so the power is the normal-mean pass probability integrated over s^2 ~ sigma^2 chi2(df) / df (trapezoid rule).
    df=None is the k -> infinity limit: the normal approximation with the z critical value."""
    lo, hi = margin
    if df is None:
        z = NormalDist().inv_cdf(1 - alpha)
        return float(max(0.0, _phi((hi - z * se_mean - mu) / se_mean) - _phi((lo + z * se_mean - mu) / se_mean)))
    c, w = V.t_ppf(1 - alpha, df), 12 * math.sqrt(2 * df)
    v = np.linspace(max(1e-9, df - w), df + w + 40, n_grid)
    pdf = np.exp((df / 2 - 1) * np.log(v) - v / 2 - (df / 2) * math.log(2) - math.lgamma(df / 2))
    half = c * se_mean * np.sqrt(v / df)
    p = np.clip(_phi((hi - half - mu) / se_mean) - _phi((lo + half - mu) / se_mean), 0, None)
    return float(np.trapezoid(p * pdf, v) / np.trapezoid(pdf, v))


def within_se(se: float, window_s: float, L: float) -> float:
    """Within-run SE scaled from a run that scored `window_s` seconds after warm-up to L scored minutes (1/sqrt(T))."""
    return se * math.sqrt(window_s / (L * 60))


def container_seconds(L: float) -> float:
    """Billed seconds of one validation container running both loads at L measured minutes: the runner's validate item
    (P.VALIDATE_BILLED_S: two boots, host calibration, O1 calls, 20 s slack per load, each load VALIDATION_S long)
    with each load phase lengthened to the 60 s warm-up plus L minutes."""
    return P.VALIDATE_BILLED_S + len(S.VALIDATION_LOADS) * (WARMUP_S + 60 * L - S.VALIDATION_S)


def usd_per_container_s(gpu: str) -> float:
    """USD per billed second of a validate item pinned to us-west: GPU class and CPU driver both at the region
    multiplier, from the runner's own cost formula (P.Item.cost_usd is linear in its VALIDATE_BILLED_S seconds)."""
    return P.Item("validate", gpu, S.PRIMARY_MODEL, pin=REGION).cost_usd() / P.VALIDATE_BILLED_S


def plan(within_se_120s: dict, between_sd: dict, rates: dict, prices: dict, *, target: float = 0.80,
         gpus=None) -> dict:
    """Cheapest (L, k) per GPU meeting `target` power on both loads.

    within_se_120s: {gpu: {load: {"se", "window_s", "source"}}}, the paired within-run SE of the existing runs (window_s
    scored seconds). between_sd: {gpu: {"sd", "source", ...}}. rates: {gpu: {load: arrival rps}} (scored requests per
    run are reported). prices: {gpu: USD per container-second}."""
    gpus = tuple(gpus or within_se_120s)
    out, total, powers = {}, 0.0, []
    for g in gpus:
        b = between_sd[g]["sd"]
        cells = []
        for L in L_GRID:
            for k in K_GRID:
                sd = {ld: math.sqrt(within_se(w["se"], w["window_s"], L) ** 2 + b ** 2)
                      for ld, w in within_se_120s[g].items()}
                pw = {ld: tost_power(s / math.sqrt(k), k - 1) for ld, s in sd.items()}
                cells.append({"L_min": L, "k": k, "power": pw, "min_power": min(pw.values()), "per_run_sd": sd,
                              "cost_usd": k * container_seconds(L) * prices[g]})
        ok = [c for c in cells if c["min_power"] >= target]
        best = (min(ok, key=lambda c: (c["cost_usd"], c["k"])) if ok else
                max(cells, key=lambda c: (c["min_power"], -c["cost_usd"])))
        L, k = best["L_min"], best["k"]
        out[g] = {**best, "infeasible": not ok, "status": "ok" if ok else "infeasible at budget",
                  "target_power": target,
                  "within_se_at_L": {ld: within_se(w["se"], w["window_s"], L) for ld, w in within_se_120s[g].items()},
                  "within_source": {ld: w["source"] for ld, w in within_se_120s[g].items()},
                  "between_sd": b, "between_source": between_sd[g]["source"],
                  "scored_requests_per_run": {ld: r * L * 60 for ld, r in rates[g].items()},
                  "container_seconds": container_seconds(L), "usd_per_container_s": prices[g],
                  "container_hours": k * container_seconds(L) / 3600}
        total += best["cost_usd"]
        powers += list(best["power"].values())
    return {"target_power": target, "n_conditions": len(powers), "gpus": out, "total_usd": total,
            "infeasible": any(v["infeasible"] for v in out.values()),
            "family_power_if_independent": float(np.prod(powers))}


# ------------------------------------------------------------------------------------------------- inputs from data
def size_weights(entries: list[dict]) -> dict[int, int]:
    """Back-to-back batches per size after warm-up, summed over the runs (profile_check's n_batches)."""
    w: dict[int, int] = {}
    for e in entries:
        for s, p in V.profile_check(e, {1: 1.0, 2: 2.0})["per_size"].items():  # the table is irrelevant to n_batches
            w[int(s)] = w.get(int(s), 0) + p["n_batches"]
    return dict(sorted(w.items()))


def between_sd(doc: dict, weights: dict[int, int], tokens: int = TOKENS, k: int = K_PAIRS) -> dict:
    """Between-host SD of the log handler level per GPU across its sweep containers. A container's level: the mean log
    of its handler median table (the B x k keys measured by every container of that GPU, B <= VALIDATION_BATCH,
    linearly interpolated) at each in-run batch size, weighted by `weights`. Fewer than 3 containers: the largest SD
    across GPUs, labelled."""
    sizes, ws = list(weights), np.array(list(weights.values()), dtype=float)
    out = {}
    for g, gd in doc.get("gpus", {}).items():
        curves = [B.container_curve(c, tokens) for c in gd.get("containers", [])]
        keys = [b for b in S.BATCH_KEYS if b <= S.VALIDATION_BATCH and curves and all(b * k in cu for cu in curves)]
        lv = [float(np.sum(ws * np.log([V.interp({b: cu[b * k] for b in keys}, s) for s in sizes])) / ws.sum())
              for cu in curves] if keys else []
        out[g] = {"n_containers": len(lv), "keys": keys,
                  "sd": float(np.std(lv, ddof=1)) if len(lv) >= MIN_CONTAINERS else None, "source": "own"}
    own = {g: v["sd"] for g, v in out.items() if v["sd"] is not None}
    worst = max(own, key=own.get)
    for g, v in out.items():
        if v["sd"] is None:
            v.update(sd=own[worst], source=f"fallback: largest SD across GPUs ({worst}); {v['n_containers']} container(s)")
    return out


def measured_within(entries_by_gpu: dict[str, list[dict]]) -> dict:
    """Paired within-run SE per (GPU, load) from validate.paired_log_ratio; the largest if a load has several runs."""
    out: dict = {}
    for g, entries in entries_by_gpu.items():
        for e in entries:
            r = V.paired_log_ratio(e)
            if r["excluded"]:
                continue
            ld, cur = str(e["load"]), out.setdefault(g, {}).get(str(e["load"]))
            if cur is None or r["se"] > cur["se"]:
                out[g][ld] = {"se": r["se"], "window_s": r["window_s"], "source": "measured",
                              "log_ratio": r["log_ratio"], "n_requests": r["n_requests"], "n_blocks": r["n_blocks"]}
    return out


def borrow_within(within: dict, gpus) -> dict:
    """GPUs without paired runs borrow, per load, the largest within-run SE (at a common window) among the measured
    GPUs, labelled "borrowed from <GPU>"."""
    out = {g: dict(v) for g, v in within.items()}
    for g in gpus:
        if g in out:
            continue
        out[g] = {}
        for ld in {ld for v in within.values() for ld in v}:
            src = max((h for h in within if ld in within[h]),
                      key=lambda h: within[h][ld]["se"] * math.sqrt(within[h][ld]["window_s"]))
            w = within[src][ld]
            out[g][ld] = {"se": w["se"], "window_s": w["window_s"], "source": f"borrowed from {src}"}
    return out


def build(measured: str = "data/measured/bge-reranker-v2-m3.json",
          profiles: str = "data/v2/profiles_measured.json") -> dict:
    doc = json.loads((ROOT / measured).read_text())
    entries = {g: [e for e in gd.get("validation", []) if e.get("pinned_region") == REGION and e.get("batches")]
               for g, gd in doc["gpus"].items()}
    entries = {g: v for g, v in entries.items() if v}
    within = borrow_within(measured_within(entries), S.DEFAULT_GPUS)
    weights = size_weights([e for v in entries.values() for e in v])
    between = between_sd(doc, weights)
    prof = json.loads((ROOT / profiles).read_text())["rerank-std"]["gpus"]
    rates = {g: {str(ld): ld * V.capacity_rps({int(b): v for b, v in prof[g]["latency_ms"].items()}, S.VALIDATION_BATCH)
                 for ld in S.VALIDATION_LOADS} for g in S.DEFAULT_GPUS}
    prices = {g: usd_per_container_s(g) for g in S.DEFAULT_GPUS}
    fams = {name: plan(within, between, rates, prices, target=t, gpus=gs) for name, (gs, t) in FAMILIES.items()}
    return {
        "inputs": {
            "measured": measured, "profiles": profiles, "region": REGION, "model": S.PRIMARY_MODEL,
            "shape": {"tokens": TOKENS, "k_pairs": K_PAIRS},
            "within_se": within, "between_sd": {g: between[g] for g in S.DEFAULT_GPUS}, "size_weights": weights,
            "rates_rps": rates, "usd_per_container_s": prices,
            "container_seconds_formula": "VALIDATE_BILLED_S + 2 * (60 + 60 L - VALIDATION_S)",
            "validate_billed_s": P.VALIDATE_BILLED_S, "validation_s": S.VALIDATION_S, "warmup_s": WARMUP_S,
            "grid": {"L_min": list(L_GRID), "k": list(K_GRID)},
            "margin_log": list(V.EQ_MARGIN_LOG), "alpha": V.TOST_ALPHA,
            "existing_runs_counted_toward_k": 0,
        },
        "method": ("power at true ratio 1: t-based TOST power (k - 1 df), exact over the sample SD by quadrature; "
                   "per-run SD sqrt(within(L)^2 + between^2); within(L) = within * sqrt(window_s / (60 L))"),
        "notes": [
            "Old seed-7 entries share one arrival trace and are not counted toward k for new runs.",
            "Borrowed within-run SEs (A10, L40S, A100-40GB) are conservative: a faster GPU at the same load serves "
            "more requests per minute (rates_rps), so its own within-run SE would be smaller. Not modelled.",
            "Between-host SD is the spread of the sweep containers' handler level (all regions, primary model). With "
            "in-run calibration the host's speed is an input of the mechanism check, so this overstates its "
            "between-host SD; for the end-to-end (profile) check queueing amplifies it, so it may understate.",
            "Family power assumes independent conditions; the two loads of a GPU share containers.",
        ],
        "families": fams,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--measured", default="data/measured/bge-reranker-v2-m3.json")
    ap.add_argument("--profiles", default="data/v2/profiles_measured.json")
    ap.add_argument("--out", default="data/v2/validation_power.json")
    a = ap.parse_args(argv)
    res = build(a.measured, a.profiles)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=False) + "\n")
    for name, f in res["families"].items():
        print(f"{name}: target {f['target_power']:.4f}  total ${f['total_usd']:.2f}  infeasible={f['infeasible']}  "
              f"family power {f['family_power_if_independent']:.3f}")
        for g, v in f["gpus"].items():
            print(f"  {g:10s} L={v['L_min']:2d} k={v['k']:2d} power " +
                  " ".join(f"{ld}:{p:.3f}" for ld, p in v["power"].items()) + f"  ${v['cost_usd']:.2f}  {v['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

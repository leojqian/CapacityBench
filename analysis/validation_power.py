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
K_EXTRAP_MAX = 10_000  # search bound for the extrapolated k of an infeasible GPU
WARMUP_S = V.WARMUP_S  # 60 s, excluded per load phase
REGION = "us-west"
TOKENS, K_PAIRS = 256, 20  # the validation shape: rerank-std
MIN_CONTAINERS = 3
POTVIN_B_ALPHA = 0.0294  # Potvin et al. (2008) Method B: the per-side alpha at both looks of a two-stage TOST
REGISTERED_VARIANT = "L10_potvinB"  # the registered B1.8a design (family m10)
# Planned containers added to the power k so that the simulated two-stage false-PASS rate is <= 0.05 per GPU under the
# B1.8a cap (analysis.two_stage_sim, `k_search` in data/v2/two_stage_sim.json). GPUs not listed add none.
POTVIN_B_TYPEI_INCREMENT: dict[str, int] = {}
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
    """Billed seconds of one validation container running both loads at L measured minutes: the B1.8a booking formula
    (P.b18a_billed_s: Fixed's life from @enter, including its idle time through the driver's boot, O1Noop's boot and
    the O1 calls, plus Fixed's and O1Noop's boots and O1Noop's calls) with each load phase the 60 s warm-up plus L min."""
    return P.b18a_billed_s(WARMUP_S + 60 * L)


def usd_per_container_s(gpu: str) -> float:
    """USD per billed second of a validate item pinned to us-west: GPU class and CPU driver both at the region
    multiplier, from the runner's own cost formula (P.Item.cost_usd is linear in its VALIDATE_BILLED_S seconds)."""
    return P.Item("validate", gpu, S.PRIMARY_MODEL, pin=REGION).cost_usd() / P.VALIDATE_BILLED_S


def _cell(within: dict, b: float, L: float, k: int, price: float, alpha: float = V.TOST_ALPHA) -> dict:
    sd = {ld: math.sqrt(within_se(w["se"], w["window_s"], L) ** 2 + b ** 2) for ld, w in within.items()}
    pw = {ld: tost_power(s / math.sqrt(k), k - 1, alpha=alpha) for ld, s in sd.items()}
    return {"L_min": L, "k": k, "power": pw, "min_power": min(pw.values()), "per_run_sd": sd,
            "cost_usd": k * container_seconds(L) * price}


def extrapolate_k(within: dict, b: float, price: float, target: float, l_grid=L_GRID, k_max: int = K_EXTRAP_MAX,
                  alpha: float = V.TOST_ALPHA):
    """Cheapest point beyond the k grid (k > max K_GRID, up to k_max) meeting `target` on both loads, over l_grid.
    Power rises with k, so the smallest k per L is found by doubling then bisection. None if k_max is not enough."""
    found = []
    for L in l_grid:
        meets = lambda k: _cell(within, b, L, k, price, alpha)["min_power"] >= target  # noqa: E731
        lo, hi = K_GRID[-1], K_GRID[-1] + 1
        while hi <= k_max and not meets(hi):
            lo, hi = hi, min(2 * hi, k_max + 1)
        if hi > k_max:
            continue
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if meets(mid) else (mid, hi)
        found.append(_cell(within, b, L, hi, price, alpha))
    if not found:
        return None
    return {**min(found, key=lambda c: (c["cost_usd"], c["k"])), "label": "extrapolated beyond the k grid"}


def plan(within_se_120s: dict, between_sd: dict, rates: dict, prices: dict, *, target: float = 0.80,
         gpus=None, l_grid=L_GRID, alpha: float = V.TOST_ALPHA) -> dict:
    """Cheapest (L, k) per GPU meeting `target` power on both loads.

    within_se_120s: {gpu: {load: {"se", "window_s", "source"}}}, the paired within-run SE of the existing runs (window_s
    scored seconds). between_sd: {gpu: {"sd", "source", ...}}. rates: {gpu: {load: arrival rps}} (scored requests per
    run are reported). prices: {gpu: USD per container-second}. alpha: the TOST's per-side level. An infeasible GPU
    reports its best grid point (the total counts that point) and, separately, `extrapolated`: the cheapest k beyond
    the grid that meets the target. total_with_extrapolation_usd counts the extrapolated point instead (None if an
    infeasible GPU has none)."""
    gpus = tuple(gpus or within_se_120s)
    out, total, total_ext, powers = {}, 0.0, 0.0, []
    for g in gpus:
        b, w = between_sd[g]["sd"], within_se_120s[g]
        cells = [_cell(w, b, L, k, prices[g], alpha) for L in l_grid for k in K_GRID]
        ok = [c for c in cells if c["min_power"] >= target]
        best = (min(ok, key=lambda c: (c["cost_usd"], c["k"])) if ok else
                max(cells, key=lambda c: (c["min_power"], -c["cost_usd"])))
        L, k = best["L_min"], best["k"]
        out[g] = {**best, "infeasible": not ok, "status": "ok" if ok else "infeasible at budget",
                  "target_power": target,
                  "within_se_at_L": {ld: within_se(v["se"], v["window_s"], L) for ld, v in w.items()},
                  "within_source": {ld: v["source"] for ld, v in w.items()},
                  "between_sd": b, "between_source": between_sd[g]["source"],
                  "scored_requests_per_run": {ld: r * L * 60 for ld, r in rates[g].items()},
                  "container_seconds": container_seconds(L), "usd_per_container_s": prices[g],
                  "container_hours": k * container_seconds(L) / 3600}
        if not ok:
            out[g]["extrapolated"] = extrapolate_k(w, b, prices[g], target, l_grid, alpha=alpha)
        ex = best if ok else out[g]["extrapolated"]
        total_ext = None if total_ext is None or ex is None else total_ext + ex["cost_usd"]
        total += best["cost_usd"]
        powers += list(best["power"].values())
    return {"target_power": target, "n_conditions": len(powers), "gpus": out, "total_usd": total,
            "total_with_extrapolation_usd": total_ext,
            "infeasible": any(v["infeasible"] for v in out.values()),
            "family_power_if_independent": float(np.prod(powers))}


def register_k(fam: dict, within: dict, between: dict, prices: dict, increment: dict, alpha: float) -> dict:
    """The registered k of a plan() family: per GPU, k_power (the power k) plus k_typeI_increment planned containers,
    with power and cost recomputed at that k (L unchanged). Totals and family power follow the registered k."""
    gpus, old_total = {}, fam["total_usd"]
    for g, c in fam["gpus"].items():
        inc = int(increment.get(g, 0))
        cell = _cell(within[g], between[g]["sd"], c["L_min"], c["k"] + inc, prices[g], alpha) if inc else {}
        k = c["k"] + inc
        gpus[g] = {**c, **cell, "k_power": c["k"], "k_typeI_increment": inc,
                   "container_hours": k * container_seconds(c["L_min"]) / 3600}
    total = sum(c["cost_usd"] for c in gpus.values())
    ext = fam["total_with_extrapolation_usd"]
    return {**fam, "gpus": gpus, "total_usd": total,
            "total_with_extrapolation_usd": None if ext is None else ext - old_total + total,
            "family_power_if_independent": float(np.prod([p for c in gpus.values() for p in c["power"].values()]))}


def _gammainc_lower(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x), series (fine for the small df used here)."""
    if x <= 0:
        return 0.0
    term = total = 1.0 / a
    n = 0
    while abs(term) > 1e-16 * abs(total) and n < 10_000:
        n += 1
        term *= x / (a + n)
        total += term
    return min(1.0, total * math.exp(-x + a * math.log(x) - math.lgamma(a)))


def chi2_ppf(q: float, df: int) -> float:
    """Chi-square quantile by bisection on P(df / 2, x / 2) (scipy is not a dependency)."""
    lo, hi = 0.0, df + 100 * math.sqrt(2 * df) + 100
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _gammainc_lower(df / 2, mid / 2) < q else (lo, mid)
    return (lo + hi) / 2


def sd_ucl(sd: float, n: int, conf: float = 0.80) -> float:
    """One-sided upper confidence limit of an SD from n values: sd * sqrt((n - 1) / chi2_{1 - conf, n - 1})."""
    return sd * math.sqrt((n - 1) / chi2_ppf(1 - conf, n - 1))


# ------------------------------------------------------------------------------------------------- inputs from data
def size_weights(entries: list[dict]) -> dict[int, int]:
    """Back-to-back batches per size after warm-up, summed over the runs (profile_check's n_batches). Inherits
    profile_check's in-run table: sizes with fewer than INRUN_MIN_BATCHES (5) batches in a run are dropped there."""
    w: dict[int, int] = {}
    for e in entries:
        for s, p in V.profile_check(e, {1: 1.0, 2: 2.0})["per_size"].items():  # the table is irrelevant to n_batches
            w[int(s)] = w.get(int(s), 0) + p["n_batches"]
    return dict(sorted(w.items()))


def between_sd(doc: dict, weights: dict[int, int], tokens: int = TOKENS, k: int = K_PAIRS, region_ok=None) -> dict:
    """Between-host SD of the log handler level per GPU across its sweep containers (only those whose region passes
    `region_ok`, if given). A container's level: the mean log of its handler median table (the B x k keys measured by
    every container of that GPU, B <= VALIDATION_BATCH, linearly interpolated) at each in-run batch size, weighted by
    `weights`. Fewer than 3 containers: the largest SD across GPUs, labelled. n_used: the containers behind the SD."""
    sizes, ws = list(weights), np.array(list(weights.values()), dtype=float)
    out = {}
    for g, gd in doc.get("gpus", {}).items():
        cs = [c for c in gd.get("containers", []) if region_ok is None or region_ok(c.get("region") or "")]
        curves = [B.container_curve(c, tokens) for c in cs]
        keys = [b for b in S.BATCH_KEYS if b <= S.VALIDATION_BATCH and curves and all(b * k in cu for cu in curves)]
        lv = [float(np.sum(ws * np.log([V.interp({b: cu[b * k] for b in keys}, s) for s in sizes])) / ws.sum())
              for cu in curves] if keys else []
        ok = len(lv) >= MIN_CONTAINERS
        out[g] = {"n_containers": len(lv), "n_used": len(lv) if ok else None, "keys": keys,
                  "sd": float(np.std(lv, ddof=1)) if ok else None, "source": "own"}
    own = {g: v["sd"] for g, v in out.items() if v["sd"] is not None}
    worst = max(own, key=own.get) if own else None
    for g, v in out.items():
        if v["sd"] is None and worst is not None:
            v.update(sd=own[worst], n_used=out[worst]["n_used"],
                     source=f"fallback: largest SD across GPUs ({worst}); {v['n_containers']} container(s)")
    return out


def north_america(region: str) -> bool:
    return region.startswith(("us-", "ca-"))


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
        for ld in sorted({ld for v in within.values() for ld in v}):  # sorted: hash-seed independent order
            src = max((h for h in within if ld in within[h]),
                      key=lambda h: within[h][ld]["se"] * math.sqrt(within[h][ld]["window_s"]))
            w = within[src][ld]
            out[g][ld] = {"se": w["se"], "window_s": w["window_s"], "source": f"borrowed from {src}"}
    return out


def build(measured: str = "data/measured/bge-reranker-v2-m3.json",
          profiles: str = "data/v2/profiles_measured.json") -> dict:
    doc = json.loads((ROOT / measured).read_text())
    entries = {g: [e for e in gd.get("validation", []) if e.get("pinned_region") == REGION and e.get("batches")
                   and e.get("protocol") != S.B18A_PROTOCOL]  # the sizing inputs: the legacy runs, never B1.8a ones
               for g, gd in doc["gpus"].items()}
    entries = {g: v for g, v in entries.items() if v}
    within = borrow_within(measured_within(entries), S.DEFAULT_GPUS)
    weights = size_weights([e for v in entries.values() for e in v])
    between = between_sd(doc, weights)
    prof = json.loads((ROOT / profiles).read_text())["rerank-std"]["gpus"]
    rates = {g: {str(ld): ld * V.capacity_rps({int(b): v for b, v in prof[g]["latency_ms"].items()}, S.VALIDATION_BATCH)
                 for ld in S.VALIDATION_LOADS} for g in S.DEFAULT_GPUS}
    prices = {g: usd_per_container_s(g) for g in S.DEFAULT_GPUS}
    variants = {}
    for name, desc, w, b, lg, alpha in _variants(doc, weights, within, between):
        fams = {f: plan(w, b, rates, prices, target=t, gpus=gs, l_grid=lg, alpha=alpha)
                for f, (gs, t) in FAMILIES.items()}
        if name == REGISTERED_VARIANT:
            fams["m10"] = register_k(fams["m10"], w, b, prices, POTVIN_B_TYPEI_INCREMENT, alpha)
        variants[name] = {
            "description": desc, "l_grid": list(lg), "alpha": alpha,
            "between_sd": {g: b[g] for g in S.DEFAULT_GPUS}, "within_se": w,
            "summary": {f: {"total_usd": v["total_usd"],
                            "total_with_extrapolation_usd": v["total_with_extrapolation_usd"],
                            "infeasible": v["infeasible"],
                            "L_min": {g: c["L_min"] for g, c in v["gpus"].items()},
                            "k": {g: c["k"] for g, c in v["gpus"].items()}} for f, v in fams.items()},
            "families": fams}
        if name == REGISTERED_VARIANT:
            m10 = fams["m10"]["gpus"]
            variants[name]["summary"]["m10"].update(
                k_power={g: c["k_power"] for g, c in m10.items()},
                k_typeI_increment={g: c["k_typeI_increment"] for g, c in m10.items()},
                budget_usd=S.B18A_BUDGET_USD, headroom_usd=S.B18A_BUDGET_USD - fams["m10"]["total_usd"])
    return {
        "inputs": {
            "measured": measured, "profiles": profiles, "region": REGION, "model": S.PRIMARY_MODEL,
            "shape": {"tokens": TOKENS, "k_pairs": K_PAIRS},
            "within_se": within, "between_sd": {g: between[g] for g in S.DEFAULT_GPUS}, "size_weights": weights,
            "rates_rps": rates, "usd_per_container_s": prices,
            "container_seconds_formula": "plan.b18a_billed_s(60 + 60 L): CAL_BILLED_S + BOOT_S / 2 + BOOT_S + 20 "
                                         "+ 2 * (60 + 60 L + B18A_DRAIN_S) + 2 * BOOT_S + 20",
            "container_seconds_L10": container_seconds(10), "warmup_s": WARMUP_S,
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
            "Between-host SDs are point estimates from 3-7 containers (L4 and A10: 3, so df = 2) used as if known; "
            "variant sd_ucl80 sizes k at their 80% one-sided upper confidence limit. An internal-pilot re-estimate "
            "rule belongs in the pre-registration.",
        ],
        "variants": variants,
    }


def _variants(doc: dict, weights: dict, within: dict, between: dict):
    """(name, description, within SEs, between SDs, L grid, per-side alpha) of each registered sensitivity variant
    (Ruling P6)."""
    a = V.TOST_ALPHA
    yield "base", "as measured: between-host SD over all regions, the full L grid", within, between, L_GRID, a
    na = between_sd(doc, weights, region_ok=north_america)
    na = {g: (dict(na[g], source="own, us-*/ca-* containers") if na[g]["n_containers"] >= MIN_CONTAINERS else
              dict(between[g], source=f"fallback: base (all regions); {na[g]['n_containers']} us-*/ca-* container(s)"))
          for g in between}
    yield ("north_america_hosts", "between-host SD from us-*/ca-* sweep containers only (base value, labelled, with "
           "fewer than 3)", within, na, L_GRID, a)
    yield "L10", "L fixed at 10 measured minutes per load", within, between, (10,), a
    x2 = {g: {ld: dict(v, se=2 * v["se"], source=v["source"] + ", x2") for ld, v in w.items()} for g, w in within.items()}
    yield "se_x2", "within-run SEs doubled", x2, between, L_GRID, a
    ucl = {g: dict(v, sd=sd_ucl(v["sd"], v["n_used"]), sd_point=v["sd"], source=v["source"] + ", 80% one-sided UCL")
           for g, v in between.items()}
    yield ("sd_ucl80", "between-host SD at its 80% one-sided chi-square upper confidence limit, "
           "sd * sqrt((n - 1) / chi2_{0.20, n - 1}), n = containers used", within, ucl, L_GRID, a)
    yield "L10_sd_ucl80", "sd_ucl80 with L fixed at 10 measured minutes (the registered L)", within, ucl, (10,), a
    yield ("L10_potvinB", "L10 at Potvin Method B's alpha = 0.0294 per side (a 94.12% interval), the level of both "
           "looks of the two-stage procedure", within, between, (10,), POTVIN_B_ALPHA)


def dumps(res: dict) -> str:
    return json.dumps(res, indent=1) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--measured", default="data/measured/bge-reranker-v2-m3.json")
    ap.add_argument("--profiles", default="data/v2/profiles_measured.json")
    ap.add_argument("--out", default="data/v2/validation_power.json")
    a = ap.parse_args(argv)
    res = build(a.measured, a.profiles)
    Path(a.out).write_text(dumps(res))
    for vname, var in res["variants"].items():
        print(f"== {vname}: {var['description']}")
        for name, f in var["families"].items():
            print(f"{name}: target {f['target_power']:.4f}  total ${f['total_usd']:.2f}  infeasible={f['infeasible']}  "
                  f"family power {f['family_power_if_independent']:.3f}")
            for g, v in f["gpus"].items():
                print(f"  {g:10s} L={v['L_min']:2d} k={v['k']:2d} power " +
                      " ".join(f"{ld}:{p:.3f}" for ld, p in v["power"].items()) + f"  ${v['cost_usd']:.2f}  {v['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

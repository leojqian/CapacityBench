"""Monte Carlo of the registered two-look validation procedure (Potvin et al. 2008, Method B), offline, $0, no Modal.

Per (GPU, load) condition, each container gives r ~ N(mu, sd_g^2 + within_se_{g,load}^2); the two loads of one
container are drawn independently. Containers run round-robin across GPUs (T4, L4, A10, L40S, A100-40GB), container 1
on each GPU, then container 2, ... (prereg B1.8a addendum item 2). The procedure, as ruled for this study:
- NONEQUIV (terminal): at any usable k >= 3, the 90% t interval of mean r lies wholly outside [log 0.90, log 1.10].
- First look, at the planned k: TOST at alpha 0.0294 per side; PASS stops that condition.
- Otherwise, per GPU with a condition neither PASS nor NONEQUIV: re-estimate the between-host SD as the larger over
  its two loads of sqrt(max(0, s_c^2 - w_c^2)) (B1.8a top-up step 1). If the power at the planned k at that SD already
  meets 0.80^(1/10) (alpha 0.0294), the first look is final: FAIL. Else the required k is the smallest meeting it; a
  GPU whose required k exceeds 20 gets no top-up ("underpowered", FAIL). The top-up is max(2, required - planned),
  with total k at most 3 x planned. All GPUs' top-ups run together only if planned cost + top-up cost <= budget_usd;
  otherwise none runs and those conditions FAIL.
- Second look: TOST on all values at alpha 0.0294: PASS, else FAIL (NONEQUIV still checked at every top-up k).
- Abort: the session stops when conditions on 2 or more GPUs are NONEQUIV. It only stops spending; a condition not
  decided by then stays "pending_at_abort".

Usage:
  python -m analysis.two_stage_sim [--n-draws 100000] [--out data/v2/two_stage_sim.json]
"""
from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path

import numpy as np

from analysis import validation_power as vp
from capacitybench.schema import derive_seed
from modal_profiling import specs as S
from modal_profiling import validate as V

GPUS = tuple(S.DEFAULT_GPUS)  # the round-robin order
LOADS = tuple(str(ld) for ld in S.VALIDATION_LOADS)
ALPHA = vp.POTVIN_B_ALPHA  # both looks
NE_ALPHA = V.TOST_ALPHA  # the 90% interval of the NONEQUIV rule
TARGET = 0.80 ** (1 / 10)  # per-condition power, family m10
K_GRID_MAX = vp.K_GRID[-1]  # 20: a GPU needing more is underpowered
TOPUP_MIN, TOPUP_MULT = 2, 3
L_MIN = 10
CHUNK = 25_000
SD_GRID = (0.02, 0.05, 0.08, 0.10, 0.15)
MU_GRID = (math.log(0.90), 0.0, math.log(1.10))
FALSE_PASS_LIMIT = 0.05  # per GPU, in the capped arm: above it, one planned container is added (Task 1b)


def prices_l10() -> dict[str, float]:
    """USD per validation container at L = 10 per GPU (container_seconds(10) x the us-west per-second price)."""
    return {g: vp.container_seconds(L_MIN) * vp.usd_per_container_s(g) for g in GPUS}


@functools.lru_cache(maxsize=None)
def _t(q: float, df: int) -> float:
    return V.t_ppf(q, df)


@functools.lru_cache(maxsize=None)
def _bstar(within: tuple[float, ...], k: int) -> float:
    """Largest between-host SD at which the alpha-0.0294 TOST power at k containers meets TARGET on every load (within
    SEs `within`); -inf if none. Power falls as the SD rises, so `b_hat <= _bstar` is `power(b_hat) >= TARGET`."""
    def meets(b: float) -> bool:
        return all(vp.tost_power(math.sqrt(w * w + b * b) / math.sqrt(k), k - 1, alpha=ALPHA) >= TARGET
                   for w in within)

    if not meets(1e-9):
        return -math.inf
    lo, hi = 1e-9, 1.0
    while meets(hi):
        lo, hi = hi, 2 * hi
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if meets(mid) else (lo, mid)
    return lo


def _running(x: np.ndarray):
    """Mean and SE of the mean over the first k values along the last axis, k = 1..K (SE NaN at k = 1)."""
    k = np.arange(1, x.shape[-1] + 1, dtype=float)
    mean = np.cumsum(x, axis=-1) / k
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.clip((np.cumsum(x * x, axis=-1) - k * mean ** 2) / (k - 1), 0, None)
    return mean, np.sqrt(var / k), np.sqrt(var)


def _crit(alpha: float, kmax: int) -> np.ndarray:
    """t(1 - alpha, k - 1) for k = 1..kmax (NaN for k < 3: not testable)."""
    return np.array([_t(1 - alpha, k - 1) if k >= 3 else np.nan for k in range(1, kmax + 1)])


def _first(mask: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """First k in [lo, hi] (1-based, along the last axis) where mask is True; inf where none."""
    sub = mask[..., lo - 1:hi]
    any_ = sub.any(axis=-1)
    return np.where(any_, sub.argmax(axis=-1) + lo, np.inf)


def _chunk(rng, kp: dict, sd: dict, within: dict, mu: dict, n: int, budget: float, prices: dict, planned: float):
    gpus, ng = list(kp), len(kp)
    lo_m, hi_m = V.EQ_MARGIN_LOG
    t_dec = (max(kp.values()) + 1) * ng  # end of the planned stage: the top-up decision
    big = t_dec + ng  # top-up container j of GPU index gi is at big + j * ng + gi
    per = {}
    for gi, g in enumerate(gpus):
        kmax = TOPUP_MULT * kp[g]
        scale = np.array([math.sqrt(sd[g] ** 2 + within[g][ld] ** 2) for ld in LOADS])
        x = mu[g] + scale[None, :, None] * rng.standard_normal((n, len(LOADS), kmax))
        mean, se, s = _running(x)
        c90, cb = _crit(NE_ALPHA, kmax), _crit(ALPHA, kmax)
        with np.errstate(invalid="ignore"):
            ne = (mean + c90 * se < lo_m) | (mean - c90 * se > hi_m)
            ps = (mean - cb * se > lo_m) & (mean + cb * se < hi_m)
        k0 = kp[g]
        ne1 = _first(ne, 3, k0)  # (n, loads)
        pass1 = ps[..., k0 - 1] & np.isinf(ne1)
        pend1 = ~pass1 & np.isinf(ne1)
        w = np.array([within[g][ld] for ld in LOADS])
        b_hat = np.sqrt(np.clip(s[..., k0 - 1] ** 2 - w ** 2, 0, None)).max(axis=1)
        wt = tuple(float(v) for v in w)
        ks = np.arange(k0, K_GRID_MAX + 1)
        bst = np.array([_bstar(wt, int(k)) for k in ks])
        ok = b_hat[:, None] <= bst[None, :]  # (n, k0..20)
        needs = pend1.any(axis=1) & ~ok[:, 0]
        req = np.where(ok.any(axis=1), ks[ok.argmax(axis=1)], np.inf)
        underpowered = needs & np.isinf(req)
        total = np.clip(np.where(np.isinf(req), k0, req), k0 + TOPUP_MIN, TOPUP_MULT * k0)
        extra = np.where(needs & ~underpowered, total - k0, 0).astype(int)
        per[g] = dict(gi=gi, k0=k0, ne=ne, ps=ps, ne1=ne1, pass1=pass1, pend1=pend1, extra=extra)
    # planned stage: abort at the second GPU's first NONEQUIV container
    t_ne1 = np.stack([np.where(np.isinf(p["ne1"].min(axis=1)), np.inf, p["ne1"].min(axis=1) * ng + p["gi"])
                      for p in per.values()], axis=1)
    a0 = np.sort(t_ne1, axis=1)[:, 1]
    reached = a0 > t_dec
    cost = sum(per[g]["extra"] * prices[g] for g in gpus)
    wanted = cost > 0
    run = reached & wanted & (planned + cost <= budget)
    refused = reached & wanted & ~run
    # top-up stage
    t_ne = t_ne1.copy()
    for p in per.values():
        k0, ex = p["k0"], np.where(run, p["extra"], 0)
        kf = k0 + ex
        idx = np.arange(1, p["ne"].shape[-1] + 1)
        in_top = (idx > k0)[None, None, :] & (idx[None, None, :] <= kf[:, None, None])
        ne2 = _first(p["ne"] & in_top & p["pend1"][..., None], k0 + 1, p["ne"].shape[-1])
        p.update(ex=ex, kf=kf, ne2=ne2)
        t2 = np.where(np.isinf(ne2), np.inf, big + (ne2 - k0) * ng + p["gi"])
        t_ne[:, p["gi"]] = np.minimum(t_ne[:, p["gi"]], t2.min(axis=1))
    abort = np.sort(t_ne, axis=1)[:, 1]
    counts, all_pass, mean_extra = {}, np.ones(n, dtype=bool), {}
    for g, p in per.items():
        gi, k0, ex = p["gi"], p["k0"], p["ex"]
        t_ne_c = np.minimum(np.where(np.isinf(p["ne1"]), np.inf, p["ne1"] * ng + gi),
                            np.where(np.isinf(p["ne2"]), np.inf, big + (p["ne2"] - k0) * ng + gi))
        nonequiv = np.isfinite(t_ne_c) & (t_ne_c <= abort[:, None])
        pass_a = p["pass1"] & (k0 * ng + gi <= abort)[:, None]
        topped = (ex > 0)[:, None] & p["pend1"] & np.isinf(p["ne2"])
        t_final = (big + ex * ng + gi)[:, None]
        at_final = p["ps"][np.arange(n)[:, None], np.arange(len(LOADS))[None, :], (p["kf"] - 1)[:, None]]
        pass_b = topped & at_final & (t_final <= abort[:, None])
        fail_b = topped & ~at_final & (t_final <= abort[:, None])
        fail_a = p["pend1"] & (ex == 0)[:, None] & (t_dec <= abort)[:, None]
        state_pass = pass_a | pass_b
        fail = (fail_a | fail_b) & ~nonequiv
        for li, ld in enumerate(LOADS):
            counts[f"{g}:{ld}"] = np.array([state_pass[:, li].sum(), nonequiv[:, li].sum(), fail[:, li].sum()])
        all_pass &= state_pass.all(axis=1)
        ran = np.where(np.isinf(abort), ex, np.clip(np.floor((abort - big - gi) / ng), 0, ex))
        mean_extra[g] = float(np.where(run, ran, 0).sum())
    return dict(counts=counts, family=int(all_pass.sum()), abort=int(np.isfinite(abort).sum()),
                run=int(run.sum()), refused=int(refused.sum()), extra=mean_extra)


def simulate(k_planned: dict[str, int], sd: dict[str, float], mu: float | dict[str, float], n_draws: int, seed: int,
             budget_usd: float, prices: dict, *, within_se: dict | None = None) -> dict:
    """Rates of the procedure in the module docstring over n_draws studies. sd: between-host SD per GPU; mu: the true
    mean of r, one value for every GPU or one per GPU; within_se: {gpu: {load: SE of r}} (default 0). Per condition
    "GPU:load": pass, nonequiv, fail and pending_at_abort (they sum to 1); family_pass (all conditions PASS);
    false_abort (2+ GPUs NONEQUIV: the session's abort rate, a false abort when mu is inside the margin); mean_extra_k
    per GPU (top-up containers run, per study); topup_rate (the top-up ran); topup_refused_by_cap (a top-up was wanted
    but planned + top-up cost exceeded budget_usd)."""
    kp = {g: int(k_planned[g]) for g in GPUS if g in k_planned}
    within = within_se or {g: {ld: 0.0 for ld in LOADS} for g in kp}
    planned = sum(kp[g] * prices[g] for g in kp)
    mus = {g: float(mu[g] if isinstance(mu, dict) else mu) for g in kp}
    rng = np.random.default_rng(seed)
    tot = None
    for start in range(0, n_draws, CHUNK):
        c = _chunk(rng, kp, sd, within, mus, min(CHUNK, n_draws - start), budget_usd, prices, planned)
        if tot is None:
            tot = c
        else:
            tot = dict(counts={k: tot["counts"][k] + v for k, v in c["counts"].items()},
                       **{k: tot[k] + c[k] for k in ("family", "abort", "run", "refused")},
                       extra={g: tot["extra"][g] + v for g, v in c["extra"].items()})
    n = float(n_draws)
    conds = {}
    for key, cnt in tot["counts"].items():
        p, ne, f = (float(v) for v in cnt)
        conds[key] = {"pass": p / n, "nonequiv": ne / n, "fail": f / n, "pending_at_abort": (n - p - ne - f) / n}
    return {"mu": mus if isinstance(mu, dict) else float(mu), "n_draws": n_draws, "seed": seed,
            "budget_usd": budget_usd, "planned_usd": planned,
            "conditions": conds, "family_pass": tot["family"] / n, "false_abort": tot["abort"] / n,
            "mean_extra_k": {g: v / n for g, v in tot["extra"].items()}, "topup_rate": tot["run"] / n,
            "topup_refused_by_cap": tot["refused"] / n}


def _false_pass_cells(k: dict, sds: list, within: dict, prices: dict, seed: int, n_draws: int, arm: str,
                      budget: float) -> list[dict]:
    """Per GPU under test (both loads) at each margin edge, every other GPU at mu = 0, over the sd settings."""
    b_out, cells = None if math.isinf(budget) else budget, []
    for name, sd in sds:
        for g in GPUS:
            for e in (m for m in MU_GRID if m != 0.0):
                r = simulate(k, sd, {h: e if h == g else 0.0 for h in GPUS}, n_draws, seed, budget, prices,
                             within_se=within)
                cond = {ld: r["conditions"][f"{g}:{ld}"] for ld in LOADS}
                cells.append({"arm": arm, "budget_usd": b_out, "gpu": g, "sd": name, "edge_mu": e,
                              "pass": {ld: c["pass"] for ld, c in cond.items()},
                              "nonequiv": {ld: c["nonequiv"] for ld, c in cond.items()},
                              "pending_at_abort": {ld: c["pending_at_abort"] for ld, c in cond.items()},
                              "false_abort": r["false_abort"], "topup_rate": r["topup_rate"],
                              "mean_extra_k": r["mean_extra_k"][g]})
    return cells


def _fp_max(cells: list[dict]) -> dict[str, float]:
    return {g: max(v for c in cells if c["gpu"] == g for v in c["pass"].values()) for g in GPUS}


def search_k(k_power: dict, sds: list, within: dict, prices: dict, seed: int, n_draws: int, budget: float,
             limit: float = FALSE_PASS_LIMIT):
    """The registered k: start at k_power; while any GPU's false_pass_max in the arm at `budget` exceeds `limit`, add
    one planned container to each such GPU and re-simulate every cell (stops early if such a GPU reaches the k grid
    bound). Returns (k, the search steps, the last step's false-PASS cells)."""
    k, steps = dict(k_power), []
    while True:
        cells = _false_pass_cells(k, sds, within, prices, seed, n_draws, "capped", budget)
        fpm = _fp_max(cells)
        over = [g for g in GPUS if fpm[g] > limit]
        steps.append({"k": dict(k), "planned_usd": sum(k[g] * prices[g] for g in GPUS), "false_pass_max": fpm,
                      "over_0.05": over})
        if not over or any(k[g] >= K_GRID_MAX for g in over):
            return k, steps, cells
        k = {g: k[g] + (g in over) for g in GPUS}


def study(n_draws: int, power_doc: dict) -> dict:
    var = power_doc["variants"][vp.REGISTERED_VARIANT]
    fam = var["families"]["m10"]["gpus"]
    k_power = {g: fam[g]["k_power"] for g in GPUS}
    within = {g: {ld: fam[g]["within_se_at_L"][ld] for ld in LOADS} for g in GPUS}
    prices, seed = prices_l10(), derive_seed("two_stage_sim", "stability", 0)
    sds = [("planned", {g: var["between_sd"][g]["sd"] for g in GPUS})] + [(s, {g: s for g in GPUS}) for s in SD_GRID]
    arms = {"capped": S.B18A_BUDGET_USD, "uncapped": math.inf}
    k, search, capped = search_k(k_power, sds, within, prices, seed, n_draws, arms["capped"])
    fp_cells = capped + _false_pass_cells(k, sds, within, prices, seed, n_draws, "uncapped", arms["uncapped"])
    results = []
    for arm, budget in arms.items():
        for name, sd in sds:
            for mu in MU_GRID:  # every GPU at mu: joint power and false abort (mu = 0), abort behaviour (edges)
                r = simulate(k, sd, mu, n_draws, seed, budget, prices, within_se=within)
                results.append({"scenario": "joint_power" if mu == 0.0 else "abort_behaviour_all_gpus_at_edge",
                                "arm": arm, "sd": name, "sd_by_gpu": sd, **r,
                                "budget_usd": None if math.isinf(budget) else budget})
    false_pass = {arm: _fp_max([c for c in fp_cells if c["arm"] == arm]) for arm in arms}
    over = [{"arm": c["arm"], "gpu": c["gpu"], "load": ld, "sd": c["sd"], "edge_mu": c["edge_mu"], "pass": v}
            for c in fp_cells for ld, v in c["pass"].items() if v > FALSE_PASS_LIMIT]
    worst = {}
    for o in over:
        key = (o["arm"], o["gpu"])
        if key not in worst or o["pass"] > worst[key]["pass"]:
            worst[key] = o
    rulings = [f"Ruling: false-PASS rate above 0.05 for {o['gpu']} in the {o['arm']} arm: {o['pass']:.4f} (worst cell: "
               f"load {o['load']}, sd {o['sd']}, mu {o['edge_mu']:.4f}); alpha not changed here (Task 8 registers "
               f"the response)" for o in worst.values()]
    return {
        "inputs": {"variant": vp.REGISTERED_VARIANT, "family": "m10", "k": k, "within_se_at_L10": within,
                   "prices_usd_per_container": prices, "planned_usd": sum(k[g] * prices[g] for g in GPUS),
                   "arms": {a: (None if math.isinf(b) else b) for a, b in arms.items()}, "alpha": ALPHA,
                   "nonequiv_alpha": NE_ALPHA, "target_power": TARGET, "k_grid_max": K_GRID_MAX,
                   "topup_min": TOPUP_MIN, "topup_max_multiple": TOPUP_MULT, "margin_log": list(V.EQ_MARGIN_LOG),
                   "sd_grid": ["planned", *SD_GRID], "mu_grid": list(MU_GRID), "false_pass_limit": FALSE_PASS_LIMIT,
                   "n_draws": n_draws, "seed": seed, "seed_source": 'derive_seed("two_stage_sim", "stability", 0)'},
        "notes": [
            "sd is the between-host SD: 'planned' is L10_potvinB's per-GPU between_sd (the sizing proxy), a number is "
            "the same SD for every GPU. Each container's r has variance sd^2 + within^2, within the L10_potvinB "
            "within-run SE at L = 10 of its (GPU, load).",
            "Modelling: the two loads of a container are drawn independently. They share a host, so in practice they "
            "are positively correlated; independence is conservative for the abort rate (two independent chances).",
            "Every cell uses the same seed (common random numbers).",
            "Arms: capped is the B1.8a validation budget cap (specs.B18A_BUDGET_USD: planned runs plus any top-up, "
            "all or none); uncapped (budget_usd null) is a sensitivity in which every top-up runs.",
            "k_search: the registered k. It starts at L10_potvinB's power k (k_power); while any GPU's capped-arm "
            "false_pass_max exceeds false_pass_limit, one planned container is added to each such GPU and every "
            "capped false-PASS cell is re-simulated. The decision uses the point estimate (Monte Carlo SE below). "
            "inputs.k is the final step; every other figure is at that k.",
            "false_pass_cells: the GPU under test (both loads) at a margin edge and every other GPU at mu = 0, so the "
            "2-GPU abort essentially never censors the GPU under test. false_pass_max and false_pass_over_0.05 come "
            "from these cells only, per arm. The abort can still fire through two GPUs at mu = 0 (false_abort and "
            "pending_at_abort are stored per cell).",
            "results: every GPU at the same mu. Scenario joint_power (mu = 0) gives family_pass and the false-abort "
            "rate; scenario abort_behaviour_all_gpus_at_edge shows the abort when every GPU is off by the margin. Its "
            "pass rates are censored by the abort and are not the false-PASS figure.",
            "false_abort is the rate of the 2-GPU NONEQUIV abort; it is a false abort only at mu = 0.",
            "The abort stops spending: conditions undecided when it fires are pending_at_abort, and a top-up that "
            "was not reached does not run. Top-up cost is checked against the cap at the price sheet.",
            "false_pass_max: per arm and GPU, the largest PASS rate over its loads, every sd and both margin edges "
            f"(Monte Carlo SE at 0.05: {math.sqrt(0.05 * 0.95 / n_draws):.5f}).",
        ],
        "k_power": k_power, "k_typeI_increment": {g: k[g] - k_power[g] for g in GPUS}, "k_search": search,
        "false_pass_max": false_pass, "false_pass_over_0.05": over, "rulings": rulings,
        "false_pass_cells": fp_cells, "results": results,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-draws", type=int, default=100_000)
    ap.add_argument("--power", default="data/v2/validation_power.json")
    ap.add_argument("--out", default="data/v2/two_stage_sim.json")
    a = ap.parse_args(argv)
    res = study(a.n_draws, json.loads((vp.ROOT / a.power).read_text()))
    (vp.ROOT / a.out).write_text(json.dumps(res, indent=1) + "\n")
    for st in res["k_search"]:
        print(f"search k {st['k']} ${st['planned_usd']:.2f} max {st['false_pass_max']} over {st['over_0.05']}")
    print(f"planned ${res['inputs']['planned_usd']:.2f}, k {res['inputs']['k']}")
    for r in res["results"]:
        print(f"budget {r['budget_usd']} sd {r['sd']} mu {r['mu']:+.4f} {r['scenario']}: "
              f"family_pass {r['family_pass']:.4f} "
              f"abort {r['false_abort']:.4f} topup {r['topup_rate']:.4f} refused {r['topup_refused_by_cap']:.4f}  "
              f"max pass {max(v['pass'] for v in r['conditions'].values()):.4f}")
    print("false_pass_max", res["false_pass_max"])
    for line in res["rulings"]:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

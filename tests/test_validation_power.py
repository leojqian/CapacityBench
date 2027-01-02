"""Offline power analysis and cost for the validation runs (analysis/validation_power.py). No Modal calls."""
import math
from statistics import NormalDist

import numpy as np
import pytest

from analysis import validation_power as vp
from modal_profiling import plan as P
from modal_profiling import specs as S
from modal_profiling import validate as V
from tests.jsoncmp import assert_json_close

SYM = (math.log(1 / 1.1), math.log(1.1))


def _within(se=0.03, gpus=("T4",)):
    return {g: {str(load): {"se": se, "window_s": 60.0, "source": "measured"} for load in S.VALIDATION_LOADS}
            for g in gpus}


def _between(sd=0.04, gpus=("T4",)):
    return {g: {"sd": sd, "n_containers": 5, "source": "own"} for g in gpus}


def _rates(gpus=("T4",)):
    return {g: {str(load): 3.0 * load for load in S.VALIDATION_LOADS} for g in gpus}


def _prices(gpus=("T4",)):
    return {g: vp.usd_per_container_s(g) for g in gpus}


def test_power_monotone_in_k():
    sd_run = 0.06
    pw = [vp.tost_power(sd_run / math.sqrt(k), k - 1) for k in range(3, 21)]
    assert all(b >= a for a, b in zip(pw, pw[1:]))
    assert pw[0] < 0.5 < pw[-1]


def test_power_exact_value():
    # k -> infinity, normal approximation: SE 0.033 gives ~0.80 at the log-symmetric +-10% margin (Lakens 2017; the
    # literature report's 3.3% figure) ...
    assert vp.tost_power(0.033, None, margin=SYM) == pytest.approx(0.80, abs=0.02)
    # ... and the closed form at the registered margin [log 0.90, log 1.10]
    z, lo, hi = NormalDist().inv_cdf(0.95), *V.EQ_MARGIN_LOG
    closed = NormalDist().cdf((hi - z * 0.033) / 0.033) - NormalDist().cdf((lo + z * 0.033) / 0.033)
    assert vp.tost_power(0.033, None) == pytest.approx(closed, abs=1e-9)
    # the t-based power tends to the normal limit as df grows
    assert vp.tost_power(0.033, 10_000) == pytest.approx(vp.tost_power(0.033, None), abs=0.005)


def test_power_matches_monte_carlo_tost():
    """The t-based power equals the pass rate of equivalence_over_runs' rule (mean +- t * s / sqrt(k)) at small k."""
    k, sd_run = 4, 0.05
    x = np.random.default_rng(0).normal(0.0, sd_run, size=(200_000, k))
    m, se = x.mean(1), x.std(1, ddof=1) / math.sqrt(k)
    c = V.t_ppf(1 - V.TOST_ALPHA, k - 1)
    lo, hi = V.EQ_MARGIN_LOG
    mc = float(np.mean((m - c * se > lo) & (m + c * se < hi)))
    assert vp.tost_power(sd_run / math.sqrt(k), k - 1) == pytest.approx(mc, abs=0.005)


def test_within_se_scales_with_scored_seconds():
    # Ruling: the existing runs scored 60 s after warm-up, so L measured minutes scale the SE by sqrt(60 / (L * 60))
    assert vp.within_se(0.06, 60.0, 10) == pytest.approx(0.06 / math.sqrt(10))
    assert vp.within_se(0.06, 60.0, 1) == pytest.approx(0.06)


def test_infeasible_flag():
    out = vp.plan(_within(0.05), _between(0.5), _rates(), _prices(), target=0.95)
    g = out["gpus"]["T4"]
    assert g["infeasible"] is True and out["infeasible"] is True
    assert g["status"] == "infeasible at budget"
    best = max(vp.tost_power(math.sqrt((vp.within_se(0.05, 60, L) ** 2 + 0.25) / k), k - 1)
               for L in vp.L_GRID for k in vp.K_GRID)  # both loads share the SE here
    assert g["min_power"] == pytest.approx(best) and g["min_power"] < 0.95
    assert g["cost_usd"] == pytest.approx(g["k"] * vp.container_seconds(g["L_min"]) * vp.usd_per_container_s("T4"))
    assert out["total_usd"] == pytest.approx(g["cost_usd"])


def test_feasible_cheapest():
    out = vp.plan(_within(0.03), _between(0.04), _rates(), _prices(), target=0.80)
    g = out["gpus"]["T4"]
    assert g["infeasible"] is False and g["status"] == "ok"
    assert all(p >= 0.80 for p in g["power"].values())
    cheaper = [(L, k) for L in vp.L_GRID for k in vp.K_GRID
               if k * vp.container_seconds(L) < g["k"] * vp.container_seconds(g["L_min"])]
    for L, k in cheaper:  # nothing cheaper on the grid meets the target on both loads
        se = math.sqrt((vp.within_se(0.03, 60, L) ** 2 + 0.04 ** 2) / k)
        assert vp.tost_power(se, k - 1) < 0.80


def test_cost_uses_plan_prices(monkeypatch):
    # a container is the B1.8a booking formula at load phases of 60 + 60 L seconds (task 3 fix round 1, I3)
    for L in vp.L_GRID:
        assert vp.container_seconds(L) == pytest.approx(P.b18a_billed_s(vp.WARMUP_S + 60 * L))
    assert vp.container_seconds(10) == pytest.approx(P.b18a_billed_s()) and P.b18a_billed_s() == 1700
    item = P.Item("validate", "L4", S.PRIMARY_MODEL, pin="us-west")
    assert vp.usd_per_container_s("L4") * P.VALIDATE_BILLED_S == pytest.approx(item.cost_usd())
    b18a = P.b18a_item("L4", 0)
    assert vp.usd_per_container_s("L4") * vp.container_seconds(10) == pytest.approx(b18a.cost_usd())
    before = vp.usd_per_container_s("T4")
    monkeypatch.setitem(S.GPU_PRICE_PER_S, "T4", 2 * S.GPU_PRICE_PER_S["T4"])
    assert vp.usd_per_container_s("T4") - before == pytest.approx(S.GPU_PRICE_PER_S["T4"] / 2 * S.REGION_MULT_PINNED)


def test_between_sd_fallback_labelled():
    def cont(level):
        return {"shapes": {"256": {"points": {str(b * 20): {"handler": {"median": level * b}} for b in S.BATCH_KEYS}}}}

    doc = {"gpus": {"T4": {"containers": [cont(100), cont(110), cont(120)]},
                    "A10": {"containers": [cont(50), cont(60)]}}}
    sds = vp.between_sd(doc, {1: 1, 2: 3})
    assert sds["T4"]["source"] == "own" and sds["T4"]["n_containers"] == 3
    assert sds["T4"]["sd"] == pytest.approx(float(np.std(np.log([100, 110, 120]), ddof=1)))
    assert sds["A10"]["source"].startswith("fallback") and sds["A10"]["sd"] == pytest.approx(sds["T4"]["sd"])


def test_borrowed_within_se_labelled():
    w = vp.borrow_within({"T4": {"0.5": {"se": 0.06, "window_s": 60.0, "source": "measured"},
                                 "0.8": {"se": 0.02, "window_s": 60.0, "source": "measured"}},
                          "L4": {"0.5": {"se": 0.03, "window_s": 60.0, "source": "measured"},
                                 "0.8": {"se": 0.03, "window_s": 60.0, "source": "measured"}}}, ("T4", "L4", "A10"))
    assert w["A10"]["0.5"]["se"] == 0.06 and w["A10"]["0.8"]["se"] == 0.03
    assert w["A10"]["0.5"]["source"] == "borrowed from T4" and w["T4"]["0.5"]["source"] == "measured"


def test_infeasible_reports_extrapolated_k():
    out = vp.plan(_within(0.05), _between(0.5), _rates(), _prices(), target=0.95)
    ex = out["gpus"]["T4"]["extrapolated"]
    assert ex["label"] == "extrapolated beyond the k grid" and ex["k"] > vp.K_GRID[-1]
    assert ex["min_power"] >= 0.95
    assert vp._cell(_within(0.05)["T4"], 0.5, ex["L_min"], ex["k"] - 1, _prices()["T4"])["min_power"] < 0.95
    assert ex["cost_usd"] == pytest.approx(ex["k"] * vp.container_seconds(ex["L_min"]) * vp.usd_per_container_s("T4"))
    assert out["total_usd"] == pytest.approx(out["gpus"]["T4"]["cost_usd"])  # the total stays at the grid point
    assert "extrapolated" not in vp.plan(_within(0.03), _between(0.04), _rates(), _prices())["gpus"]["T4"]


def test_sd_ucl_chi2():
    # df = 2: chi2 cdf is 1 - exp(-x / 2), so chi2_{0.20, 2} = -2 ln 0.8 and the factor is sqrt(2 / that) ~ 2.117
    assert vp.chi2_ppf(0.20, 2) == pytest.approx(-2 * math.log(0.8), rel=1e-9)
    assert vp.sd_ucl(0.042, 3) == pytest.approx(0.042 * math.sqrt(2 / (-2 * math.log(0.8))), rel=1e-9)
    x = np.random.default_rng(1).chisquare(6, 400_000)
    assert float(np.mean(x < vp.chi2_ppf(0.20, 6))) == pytest.approx(0.20, abs=0.003)


def test_between_sd_region_filter():
    def cont(level, region):
        return {"region": region,
                "shapes": {"256": {"points": {str(b * 20): {"handler": {"median": level * b}} for b in S.BATCH_KEYS}}}}

    doc = {"gpus": {"T4": {"containers": [cont(100, "us-west"), cont(104, "us-east"), cont(108, "ca-central"),
                                          cont(150, "ap-southeast")]}}}
    sds = vp.between_sd(doc, {1: 1}, region_ok=vp.north_america)
    assert sds["T4"]["n_containers"] == 3 and sds["T4"]["n_used"] == 3
    assert sds["T4"]["sd"] == pytest.approx(float(np.std(np.log([100, 104, 108]), ddof=1)))


def test_build_regenerates_committed_json():
    import json
    from pathlib import Path

    committed = (Path(vp.ROOT) / "data" / "v2" / "validation_power.json").read_text()
    assert_json_close(json.loads(vp.dumps(vp.build())), json.loads(committed))


def test_total_with_extrapolation_uses_extrapolated_k_where_infeasible():
    gpus = ("T4", "L4")
    between = {"T4": {"sd": 0.5, "source": "own"}, "L4": {"sd": 0.04, "source": "own"}}
    out = vp.plan(_within(0.05, gpus), between, _rates(gpus), _prices(gpus), target=0.95)
    t4, l4 = out["gpus"]["T4"], out["gpus"]["L4"]
    assert t4["infeasible"] and not l4["infeasible"]
    assert out["total_usd"] == pytest.approx(t4["cost_usd"] + l4["cost_usd"])  # the grid total is unchanged
    assert out["total_with_extrapolation_usd"] == pytest.approx(t4["extrapolated"]["cost_usd"] + l4["cost_usd"])
    ok = vp.plan(_within(0.03), _between(0.04), _rates(), _prices())
    assert ok["total_with_extrapolation_usd"] == ok["total_usd"]


def test_committed_summary_carries_total_with_extrapolation():
    import json
    from pathlib import Path

    doc = json.loads((Path(vp.ROOT) / "data" / "v2" / "validation_power.json").read_text())
    for var in doc["variants"].values():
        for name, fam in var["families"].items():
            assert var["summary"][name]["total_with_extrapolation_usd"] == fam["total_with_extrapolation_usd"]
    m10 = doc["variants"]["sd_ucl80"]["families"]["m10"]
    t4 = m10["gpus"]["T4"]
    assert m10["total_with_extrapolation_usd"] == pytest.approx(
        m10["total_usd"] - t4["cost_usd"] + t4["extrapolated"]["cost_usd"])


def test_committed_l10_ucl_variant_fixes_l_at_10():
    import json
    from pathlib import Path

    doc = json.loads((Path(vp.ROOT) / "data" / "v2" / "validation_power.json").read_text())
    var, ucl = doc["variants"]["L10_sd_ucl80"], doc["variants"]["sd_ucl80"]
    assert var["l_grid"] == [10] and var["between_sd"] == ucl["between_sd"]
    for fam in var["families"].values():
        for g in fam["gpus"].values():
            assert g["L_min"] == 10 and (g.get("extrapolated") is None or g["extrapolated"]["L_min"] == 10)


def test_plan_threads_alpha():
    w, b = _within(0.03), _between(0.04)
    out = vp.plan(w, b, _rates(), _prices(), target=0.978, l_grid=(10,), alpha=0.0294)
    g = out["gpus"]["T4"]
    se = math.sqrt(vp.within_se(0.03, 60, 10) ** 2 + 0.04 ** 2) / math.sqrt(g["k"])
    assert g["min_power"] == pytest.approx(vp.tost_power(se, g["k"] - 1, alpha=0.0294))
    k05 = vp.plan(w, b, _rates(), _prices(), target=0.978, l_grid=(10,))["gpus"]["T4"]["k"]
    assert g["k"] > k05  # the stricter alpha needs more containers


def test_l10_potvinB_variant_uses_alpha_0294():
    import json
    from pathlib import Path

    doc = json.loads((Path(vp.ROOT) / "data" / "v2" / "validation_power.json").read_text())
    var, l10 = doc["variants"]["L10_potvinB"], doc["variants"]["L10"]
    assert var["alpha"] == vp.POTVIN_B_ALPHA == 0.0294 and l10["alpha"] == V.TOST_ALPHA
    assert var["l_grid"] == [10] and var["between_sd"] == l10["between_sd"]
    m10 = var["families"]["m10"]
    for g, c in m10["gpus"].items():
        assert c["k"] >= l10["families"]["m10"]["gpus"][g]["k"]
        assert set(c) >= {"k", "cost_usd", "power"} and c["L_min"] == 10
        assert c["infeasible"] or c["min_power"] >= 0.80 ** (1 / 10)
    s = var["summary"]["m10"]
    assert s["total_usd"] == pytest.approx(m10["total_usd"])
    assert s["total_with_extrapolation_usd"] == m10["total_with_extrapolation_usd"]


def test_l10_potvinB_registered_k_has_typeI_increments():
    import json
    from pathlib import Path

    doc = json.loads((Path(vp.ROOT) / "data" / "v2" / "validation_power.json").read_text())
    var = doc["variants"]["L10_potvinB"]
    m10, s = var["families"]["m10"], var["summary"]["m10"]
    target = 0.80 ** (1 / 10)
    for g, c in m10["gpus"].items():
        assert c["k"] == c["k_power"] + c["k_typeI_increment"] == s["k"][g]
        assert c["k_typeI_increment"] == vp.POTVIN_B_TYPEI_INCREMENT.get(g, 0) >= 0
        assert s["k_power"][g] == c["k_power"] and s["k_typeI_increment"][g] == c["k_typeI_increment"]
        w, b = var["within_se"][g], var["between_sd"][g]["sd"]
        price = vp.usd_per_container_s(g)
        # k_power is the smallest k meeting the power target at alpha 0.0294
        assert vp._cell(w, b, 10, c["k_power"], price, vp.POTVIN_B_ALPHA)["min_power"] >= target
        assert vp._cell(w, b, 10, c["k_power"] - 1, price, vp.POTVIN_B_ALPHA)["min_power"] < target
        assert c["cost_usd"] == pytest.approx(c["k"] * vp.container_seconds(10) * price)
        assert c["min_power"] == pytest.approx(vp._cell(w, b, 10, c["k"], price, vp.POTVIN_B_ALPHA)["min_power"])
    assert m10["total_usd"] == pytest.approx(sum(c["cost_usd"] for c in m10["gpus"].values()))
    assert s["total_usd"] == pytest.approx(m10["total_usd"])
    assert s["budget_usd"] == S.B18A_BUDGET_USD
    assert s["headroom_usd"] == pytest.approx(S.B18A_BUDGET_USD - s["total_usd"]) and s["headroom_usd"] > 0


def test_register_k_recomputes_power_and_cost():
    gpus = ("T4", "L4")
    w, b, pr = _within(0.03, gpus), _between(0.04, gpus), _prices(gpus)
    fam = vp.plan(w, b, _rates(gpus), pr, target=0.978, l_grid=(10,), alpha=vp.POTVIN_B_ALPHA)
    reg = vp.register_k(fam, w, b, pr, {"L4": 2}, vp.POTVIN_B_ALPHA)
    t4, l4 = reg["gpus"]["T4"], reg["gpus"]["L4"]
    assert t4 == {**fam["gpus"]["T4"], "k_power": fam["gpus"]["T4"]["k"], "k_typeI_increment": 0}
    assert l4["k_power"] == fam["gpus"]["L4"]["k"]
    assert l4["k"] == l4["k_power"] + 2 == l4["k_power"] + l4["k_typeI_increment"]
    assert l4["cost_usd"] == pytest.approx(l4["k"] * vp.container_seconds(10) * pr["L4"])
    cell = vp._cell(w["L4"], 0.04, 10, l4["k"], pr["L4"], vp.POTVIN_B_ALPHA)
    assert l4["min_power"] == pytest.approx(cell["min_power"]) and l4["power"] == cell["power"]
    assert l4["container_hours"] == pytest.approx(l4["k"] * vp.container_seconds(10) / 3600)
    assert reg["total_usd"] == pytest.approx(t4["cost_usd"] + l4["cost_usd"]) and reg["total_usd"] > fam["total_usd"]
    assert reg["total_with_extrapolation_usd"] == pytest.approx(reg["total_usd"])
    assert reg["family_power_if_independent"] > fam["family_power_if_independent"]

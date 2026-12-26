"""B1.8a PIT synthetic null and power study (prerequisites Task 5). No Modal."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from analysis import pit_null as N
from modal_profiling import specs as S
from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parent.parent
SMALL = {"k": {"T4": 2, "L4": 2}, "duration_s": 120.0}  # 2 per condition: T needs n - 1 >= 1


def test_generator_is_the_lanes_simulator():
    """A pseudo-measured run is validate.simulate on the same arrivals and jitter; its batch records are that run."""
    rng = np.random.default_rng(4)
    g = N.gpu_params()["L4"]
    arr = np.asarray(V.poisson_arrivals(6.0, 120.0, 9))
    jit = rng.normal(0, 5.0, len(arr))
    lat, batches = N.simulate_run(arr, g["cal_ms"], g["gap_ms"], g["nonblocking_ms"], jit)
    table = V.host_table(g["cal_ms"], g["gap_ms"])
    assert np.array_equal(lat, V.simulate(list(arr), table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS,
                                          g["nonblocking_ms"], jitter_ms=jit))
    b = np.asarray(batches)
    assert b[:, 2].sum() == len(arr) and np.all(b[:, 1] > b[:, 0])
    assert np.all(b[1:, 0] >= b[:-1, 1] + g["gap_ms"] / 1000 - 1e-9)  # the blocking gap after every handler


def test_phase_drift_and_startup_offset():
    """Phase l runs the table times f exp(e_l), e_0.8 - e_0.5 ~ N(mu, s^2): container_drift (in-run medians) recovers
    mu and s across containers. The start-up timings are the table times f plus one stored offset, the same ms at
    every size (so the ratio is largest at small b), one per container, and they set the arrival rate."""
    g, h = N.gpu_params()["T4"], N.host_params()
    d = []
    for c in range(80):
        pair = N.synthetic_container("T4", c, np.random.SeedSequence(5, spawn_key=(c,)), 0.05, 0.2, g, h, 120.0, f"t:{c}")
        x = V.container_drift(list(pair.values()), 0.0)
        if x is not None:
            d.append(x)
        st = {int(b): v for b, v in pair[0.5]["host"]["cal_ms"].items()}
        assert pair[0.8]["host"] == pair[0.5]["host"]  # one container, one start-up
        f = (st[16] - st[1]) / (g["cal_ms"][16] - g["cal_ms"][1])
        off = st[1] - f * g["cal_ms"][1]
        assert min(abs(off - o) for o in h["startup_offsets_ms"]) < 1e-6
        assert all(st[b] == pytest.approx(f * g["cal_ms"][b] + off) for b in st)
        cap = V.capacity_rps(V.host_table(st, g["gap_ms"]), S.VALIDATION_BATCH)
        assert pair[0.8]["rate_rps"] == pytest.approx(0.8 * cap)
    assert len(d) > 60 and np.std(d, ddof=1) == pytest.approx(0.2, rel=0.25)
    assert np.mean(d) == pytest.approx(0.05, abs=0.06)


def test_host_params_from_the_stored_runs():
    """The stored us-west pairs (T4, L4): the phase drift mu-hat, s-hat (validate.phase_drift, in-run medians only),
    each run's start-up minus in-run offset, the chosen start-up form and the leave-one-size-out residuals."""
    h = N.host_params()
    doc = json.loads((ROOT / N.MEASURED).read_text())
    ds = []
    for gpu in ("T4", "L4"):
        es = sorted((e for e in doc["gpus"][gpu]["validation"] if not e.get("protocol")  # as N._us_west_pairs
                     and e.get("pinned_region") == "us-west" and e.get("batches")), key=lambda e: e["load"])
        a, b = (V.inrun_handler_table(e, V.WARMUP_S) for e in es)
        ds.append(np.mean([np.log(b[k] / a[k]) for k in sorted(set(a) & set(b))]))
    pd = h["phase_drift"]
    assert pd["gpus"] == ["T4", "L4"] and pd["n_containers"] == 2
    assert pd["mu_hat"] == pytest.approx(np.mean(ds), abs=1e-12) and pd["s_hat"] == pytest.approx(np.std(ds, ddof=1))
    st = h["startup"]
    assert len(h["startup_offsets_ms"]) == 4 and all(o > 0 for o in h["startup_offsets_ms"])
    assert set(st["winners"].values()) <= {"additive", "affine"} and len(st["winners"]) == 4
    for r in st["runs"]:
        assert r["fit"]["form"] == ("affine" if r["fit"]["loo_rmse"]["affine"] is not None
                                    and r["fit"]["loo_rmse"]["affine"] < r["fit"]["loo_rmse"]["additive"] else "additive")
        assert len(r["loo"]) == len(r["sizes"])
    assert st["loo_range"]["affine"][0] <= st["loo_range"]["affine"][1]
    assert h["jitter_sd_ms"] > 0 and 0 <= h["jitter_phi"] < 1


def _crossfit_pits(n_containers, perturb=None, warmup_s=0.0, duration_s=60.0):
    gpus, out = sorted(N.gpu_params()), []
    h = N.host_params()
    for c in range(n_containers):
        gpu = gpus[c % len(gpus)]
        pair = N.synthetic_container(gpu, c, np.random.SeedSequence(99, spawn_key=(c,)), 0.0, 0.0, N.gpu_params()[gpu],
                                     h, duration_s, f"pit_null:test:{c}")
        lines = {ld: V.clock_line(e) for ld, e in pair.items()}  # fitted once per record, as apply_b18 does
        for ld, other in ((0.5, 0.8), (0.8, 0.5)):
            cal = V.crossfit_calibration(pair[other], warmup_s, lines[other])
            cal = N.perturb(cal, perturb) if perturb else cal
            out.append(V.pit_from_calibration(pair[ld], cal, warmup_s=warmup_s, fifo=lines[ld])["pit"])
    return np.array(out)


@pytest.mark.parametrize("n_runs", [pytest.param(2000, marks=pytest.mark.skipif(
    not os.environ.get("CB_SLOW"), reason="2,000 runs take about 60 s (over the ~30 s suite limit): CB_SLOW=1")), 500])
def test_randomised_pit_uniform_on_null(n_runs):
    """2,000 simulator-generated runs (1,000 containers x 2 loads; 500 in the default suite), each scored by the
    cross-fitted randomised PIT: every decile of u inside its 99% binomial band. A 10% slow service table on the
    simulated side fails the check."""
    u = _crossfit_pits(n_runs // 2)
    lo, hi = V.binomial_band(len(u), 0.1, 0.99)
    counts = np.histogram(u, bins=10, range=(0, 1))[0]
    assert len(u) == n_runs and np.all((lo <= counts) & (counts <= hi)), counts
    bad = _crossfit_pits(50, perturb="table+10")
    lo, hi = V.binomial_band(len(bad), 0.1, 0.99)
    assert not np.all((lo <= (c := np.histogram(bad, bins=10, range=(0, 1))[0])) & (c <= hi))


def test_binomial_band():
    # exact (rational arithmetic): lo = min x with P(X <= x) >= 0.005, hi = min x with P(X <= x) >= 0.995
    assert V.binomial_band(2000, 0.1, 0.99) == (166, 235)
    assert V.binomial_band(300, 0.1, 0.99) == (17, 44) and V.binomial_band(10, 0.5, 0.99) == (1, 9)


def test_perturbations_change_the_simulated_side_only():
    cal = {"cal_ms": {1: 100.0, 2: 150.0}, "gap_ms": 50.0, "nonblocking_ms": 3.0, "resid": np.array([-2.0, 0.0, 4.0]),
           "block": 2, "n_busy_gaps": 9}
    t = N.perturb(cal, "table-10")
    assert t["cal_ms"] == {1: pytest.approx(90.0), 2: pytest.approx(135.0)} and t["gap_ms"] == 50.0
    assert N.perturb(cal, "gap+20")["gap_ms"] == pytest.approx(60.0)
    j = N.perturb(cal, "jitter*1.25")
    assert np.allclose(j["resid"], cal["resid"] * 1.25) and j["cal_ms"] == cal["cal_ms"]
    assert cal["cal_ms"] == {1: 100.0, 2: 150.0} and N.perturb(cal, "null") is cal
    assert set(N.SCENARIOS) == {"null", "table+10", "table-10", "jitter*0.75", "jitter*1.25", "gap+20", "gap-20"}
    with pytest.raises(ValueError):
        N.perturb(cal, "table+11")


def test_pit_null_deterministic():
    a = N.study(20, 0.013, 0.013, "null", seed=11, **SMALL)
    b = N.study(20, 0.013, 0.013, "null", seed=11, **SMALL)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    for key in ("T", "pooled", "per_load", "n_values", "pair_corr_u", "phase_drift_estimates", "startup_scale_flags",
                "startup_forms", "drift_law_flags"):
        assert key in a
    assert a["n_studies"] == 20 and a["n_values"] == 8 and 0 <= a["pooled"]["fail_rate_ad_textbook"] <= 1
    assert set(a["per_load"]) == {"0.5", "0.8"} and a["per_load"]["0.5"]["quantile"] == 0.975
    assert a["drift_law_flags"] == 0  # 4 containers: each sees 3 others
    assert N.study(20, 0.013, 0.013, "null", seed=12, **SMALL)["T"] != a["T"]
    assert a["mu"] == 0.013 and a["s"] == 0.013 and a["startup_scale_flags"] == 0


def test_pit_null_worker_count_independent():
    one = N.study(4, 0.013, 0.0, "gap+20", seed=3, workers=1, **SMALL)
    two = N.study(4, 0.013, 0.0, "gap+20", seed=3, workers=2, **SMALL)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)


def test_study_seeds_are_disjoint_from_real_runs():
    pair = N.synthetic_container("T4", 0, np.random.SeedSequence(0), 0.0, 0.0, N.gpu_params()["T4"], N.host_params(),
                                 120.0, N.pit_base(0, "null", 0.0, 0.0, 0, "T4", 0))
    bases = {e["pit_seed_base"] for e in pair.values()}
    real = {V.b18a_seeds(g, ld, j)[1] for g in S.DEFAULT_GPUS for ld in S.VALIDATION_LOADS for j in range(40)}
    assert len(bases) == 2 and all(b.startswith("pit_null:") for b in bases) and not bases & real
    assert all(e["protocol"] == S.B18A_PROTOCOL and e["requests"] and e["batches"] for e in pair.values())


def _fake_arm(t95):
    per = {"ad_q": 3.0, "ks_d_q": 0.2, "area_q": 0.1, "fail_rate_ks_textbook": 0.02}
    return {"T": {"q95": t95}, "pooled": dict(per), "per_load": {"0.5": dict(per), "0.8": dict(per)},
            "k": {"T4": 2, "L4": 2}, "n_values": 8}


def test_registered_values_rules():
    """T critical = the largest arm q95, registered only if every arm lies within 20% of it; the report-only
    reference values come from the (0, 0) arm."""
    null = {N.arm_key(m, s): _fake_arm(t) for (m, s), t in zip(N.ARMS, (0.35, 0.33, 0.36, 0.34, 0.30))}
    r = N.registered_values(null)
    assert r["dispersion"]["T_critical"] == 0.36 and not r["dispersion"]["needs_context"]
    assert r["dispersion"]["full_design_df"] == 4 and r["dispersion"]["df_scale"] == 0.36 / V.dispersion_q95(4)
    assert r["diagnostics"]["ad_critical"] == 3.0 and r["diagnostics"]["source_arm"] == [0.0, 0.0]
    assert r["diagnostics"]["use_synthetic_critical"] is False
    null[N.arm_key(0.0, 0.026)] = _fake_arm(0.25)  # 31% below the max
    bad = N.registered_values(null)
    assert bad["dispersion"]["T_critical"] is None and bad["dispersion"]["needs_context"]
    assert bad["dispersion"]["df_scale"] is None


def test_chi2_theory_matches_the_synthetic_null():
    """At the full-design df, the chi-square theory Q95 of |ln(chi^2_df / df)| agrees with the (0, 0) arm's synthetic
    q95 of T within its Monte Carlo error (1,000 studies: SE = sqrt(0.05 x 0.95 / 1000) / density at the quantile,
    the density from the theory distribution)."""
    d = json.loads((ROOT / "data" / "v2" / "pit_null.json").read_text())
    reg, ref = d["registered"]["dispersion"], d["null"][N.arm_key(*N.REFERENCE_ARM)]
    df = reg["full_design_df"]
    assert df == ref["n_values"] - 2 * len(ref["k"]) == 54
    theory = V.dispersion_q95(df)
    x = np.abs(np.log(np.random.default_rng(1).chisquare(df, 1_000_000) / df))
    dens = np.mean(np.abs(x - theory) < 0.005) / 0.01
    se = np.sqrt(0.05 * 0.95 / ref["n_studies"]) / dens
    assert abs(theory - ref["T"]["q95"]) < 2 * se
    assert reg["chi2_q95_full_design_df"] == theory and reg["df_scale"] == pytest.approx(reg["T_critical"] / theory)


def test_registered_values_in_json():
    """data/v2/pit_null.json: T critical per the rule over the five drift arms; the diagnostics' reference values
    from the (0, 0) arm; power at the power arm; pooled_pit and dispersion_check read them."""
    d = json.loads((ROOT / "data" / "v2" / "pit_null.json").read_text())
    null, reg = d["null"], d["registered"]
    assert set(null) == {N.arm_key(m, s) for m, s in N.ARMS} and {x["n_studies"] for x in null.values()} == {1000}
    assert reg["dispersion"] == N.registered_values(null)["dispersion"]
    assert reg["diagnostics"] == N.registered_values(null)["diagnostics"]
    assert set(d["power"]) == set(N.SCENARIOS) - {"null"} and {x["n_studies"] for x in d["power"].values()} == {500}
    assert all((x["mu"], x["s"]) == N.POWER_ARM for x in d["power"].values())
    assert all(0 <= x["at_registered"]["pooled_ad_reject"] <= 1 for x in list(null.values()) + list(d["power"].values()))
    assert d["inputs"]["k"] == V.planned_containers() and d["inputs"]["phase_s"] == S.B18A_PHASE_S
    assert d["inputs"]["phase_drift"] == N.host_params()["phase_drift"]
    r = V.pooled_pit([{"container": 0, "load": 0.5, "pit": 0.3}])
    assert r["pooled"]["ad_reference_critical"] == reg["diagnostics"]["ad_critical"]
    if reg["dispersion"]["T_critical"] is not None:
        rows = [{"gpu": "T4", "container": i, "load": 0.5, "pit": u} for i, u in enumerate((0.2, 0.5, 0.7))]
        got = V.dispersion_check(rows, {("T4", 0.5)})  # df = 3 values - 1 condition
        assert got["T_critical"] == V.dispersion_critical(2, reg) > got["T_critical_full_design"]
        assert got["T_critical_full_design"] == reg["dispersion"]["T_critical"]

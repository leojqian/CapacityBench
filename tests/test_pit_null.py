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
SMALL = {"k": {"T4": 1, "L4": 1}, "duration_s": 120.0}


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


def test_phase_speed_and_startup_offset():
    """Phase l runs the table times f exp(e_l), e_l ~ N(0, s_d^2 / 2): the SD of a container's log speed difference
    between its phases is s_d. The start-up timings are the table times f and one stored start-up / in-run ratio, the
    same at every size, and they set the arrival rate."""
    g, h = N.gpu_params()["T4"], N.host_params()
    ratios = [r["startup_over_inrun"] for r in h["startup_ratios"]]
    d, seen = [], set()
    for c in range(80):
        pair = N.synthetic_container("T4", c, np.random.SeedSequence(5, spawn_key=(c,)), 0.2, g, h, 90.0, f"t:{c}")
        t = {ld: V.inrun_handler_table(e, 0.0) for ld, e in pair.items()}
        if set(t[0.5]) & set(t[0.8]):
            d.append(np.mean([np.log(t[0.8][k] / t[0.5][k]) for k in set(t[0.5]) & set(t[0.8])]))
        st = {int(b): v for b, v in pair[0.5]["host"]["cal_ms"].items()}
        assert pair[0.8]["host"] == pair[0.5]["host"]  # one container, one start-up
        fo = st[1] / g["cal_ms"][1]
        assert all(st[b] / g["cal_ms"][b] == pytest.approx(fo) for b in st)
        cap = V.capacity_rps(V.host_table(st, g["gap_ms"]), S.VALIDATION_BATCH)
        assert pair[0.8]["rate_rps"] == pytest.approx(0.8 * cap)
        if t[0.5]:
            f = V.startup_scale(pair[0.5]["host"]["cal_ms"], t[0.5])[0]  # in-run / start-up = exp(e_l) / ratio
            seen.add(min(ratios, key=lambda r: abs(np.log(r * f))))
    assert len(d) > 60 and np.std(d) == pytest.approx(0.2, rel=0.25)
    assert len(seen) >= 3  # the ratio is drawn from the stored ones


def test_s_d_hat_from_the_paired_runs():
    """s_d-hat: per stored us-west container (T4, L4), the mean over the batch sizes both phases ran in-run of
    log(median at 0.8 / at 0.5); the zero-mean RMS over the containers. And the start-up ratios and residual bias."""
    h = N.host_params()
    doc = json.loads((ROOT / N.MEASURED).read_text())
    ds = []
    for gpu in ("T4", "L4"):
        es = sorted((e for e in doc["gpus"][gpu]["validation"] if e.get("pinned_region") == "us-west"
                     and e.get("batches")), key=lambda e: e["load"])
        a, b = (V.inrun_handler_table(e, V.WARMUP_S) for e in es)
        ds.append(np.mean([np.log(b[k] / a[k]) for k in sorted(set(a) & set(b))]))
    assert [c["gpu"] for c in h["s_d_per_container"]] == ["T4", "L4"] and h["s_d_n_containers"] == 2
    assert h["s_d_hat"] == pytest.approx(float(np.sqrt(np.mean(np.square(ds)))), abs=1e-12)
    assert 0.005 < h["s_d_hat"] < 0.05 and "sqrt(mean d^2)" in h["s_d_method"]
    assert len(h["startup_ratios"]) == 4 and all(1.0 < r["startup_over_inrun"] < 1.25 for r in h["startup_ratios"])
    rb = h["residual_bias"]
    assert rb["per_size"] and rb["rescaled_range"][0] <= rb["rescaled_range"][1]
    assert h["jitter_sd_ms"] > 0 and 0 <= h["jitter_phi"] < 1


def _crossfit_pits(n_containers, perturb=None, warmup_s=0.0, duration_s=60.0):
    gpus, out = sorted(N.gpu_params()), []
    h = N.host_params()
    for c in range(n_containers):
        gpu = gpus[c % len(gpus)]
        pair = N.synthetic_container(gpu, c, np.random.SeedSequence(99, spawn_key=(c,)), 0.0, N.gpu_params()[gpu], h,
                                     duration_s, f"pit_null:test:{c}")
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
    a = N.study(20, 0.02, "null", seed=11, **SMALL)
    b = N.study(20, 0.02, "null", seed=11, **SMALL)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    for key in ("fail_rate_ks_textbook", "fail_rate_ad_textbook", "ad_q95", "ks_d_q95", "fallback", "n_values",
                "pair_corr_u", "startup_scale_flags"):
        assert key in a
    assert a["n_studies"] == 20 and a["n_values"] == 4 and 0 <= a["fail_rate_ad_textbook"] <= 1
    assert N.study(20, 0.02, "null", seed=12, **SMALL)["ad_quantiles"] != a["ad_quantiles"]
    assert a["s_d"] == 0.02 and a["startup_scale_flags"] == 0


def test_pit_null_worker_count_independent():
    one = N.study(4, 0.05, "gap+20", seed=3, workers=1, **SMALL)
    two = N.study(4, 0.05, "gap+20", seed=3, workers=2, **SMALL)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)


def test_study_seeds_are_disjoint_from_real_runs():
    pair = N.synthetic_container("T4", 0, np.random.SeedSequence(0), 0.0, N.gpu_params()["T4"], N.host_params(),
                                 120.0, N.pit_base(0, "null", 0.0, 0, "T4", 0))
    bases = {e["pit_seed_base"] for e in pair.values()}
    real = {V.b18a_seeds(g, ld, j)[1] for g in S.DEFAULT_GPUS for ld in S.VALIDATION_LOADS for j in range(40)}
    assert len(bases) == 2 and all(b.startswith("pit_null:") for b in bases) and not bases & real
    assert all(e["protocol"] == S.B18A_PROTOCOL and e["requests"] and e["batches"] for e in pair.values())


def test_registered_critical_in_json():
    """data/v2/pit_null.json: the registered AD critical value is the largest synthetic-null 95th percentile over
    s_d in {0, s_d-hat, 2 s_d-hat}, the KS critical D likewise; use_synthetic_critical is set when textbook KS
    false-fails above 7.5% at any s_d; and pooled_pit reads them when no critical value is given."""
    d = json.loads((ROOT / "data" / "v2" / "pit_null.json").read_text())
    null, sd = d["null"], d["inputs"]["s_d_hat"]["s_d_hat"]
    assert len(null) == 3 and {s["n_studies"] for s in null.values()} == {1000}
    assert sorted(s["s_d"] for s in null.values()) == [0.0, sd, 2 * sd] == sorted(d["inputs"]["s_d_values"])
    best = max(null.values(), key=lambda s: s["ad_q95"])
    reg = d["registered"]
    assert reg["ad_critical"] == best["ad_q95"] and reg["source_s_d"] == best["s_d"]
    assert reg["ks_critical_d"] == max(s["ks_d_q95"] for s in null.values())
    assert reg["use_synthetic_critical"] == any(s["fail_rate_ks_textbook"] > 0.075 for s in null.values())
    assert set(d["power"]) == set(N.SCENARIOS) - {"null"} and {s["n_studies"] for s in d["power"].values()} == {500}
    assert all(0 <= s["power_registered"] <= 1 and s["s_d"] == sd for s in d["power"].values())
    assert all(s["pair_corr_u"] is not None for s in null.values())
    assert d["inputs"]["k"] == V.planned_containers() and d["inputs"]["phase_s"] == S.B18A_PHASE_S
    assert d["inputs"]["startup"]["residual_bias"] == N.host_params()["residual_bias"]
    r = V.pooled_pit([{"container": 0, "load": 0.5, "pit": 0.3}])
    assert r["ad_critical"] == reg["ad_critical"]
    assert r["ks"]["basis"] == ("synthetic" if reg["use_synthetic_critical"] else "textbook")

"""B1.8 validation (TOST, pooled PIT), the input-plane and wait_ms probes, the out-of-sample gap report. No Modal."""
import json
from pathlib import Path

import numpy as np
import pytest

from capacitybench.schema import derive_seed
from modal_profiling import plan as P
from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "modal_profiling" / "profile_modal.py").read_text()


# ------------------------------------------------------------------ TOST
def test_tost_pass_and_fail():
    rng = np.random.default_rng(0)
    tight = 100 + rng.normal(0, 2, 2000)  # measured p95 replicates, 2% spread
    r = V.tost(100.0, tight)
    assert r["ok_tost"] and r["p_lower"] < 0.05 and r["p_upper"] < 0.05
    assert not V.tost(100.0, 100 + rng.normal(0, 10, 2000))["ok_tost"]  # unbiased but too noisy to show equivalence
    biased = V.tost(115.0, tight)  # sim 15% above the measurement
    assert not biased["ok_tost"] and biased["p_upper"] > 0.05 and biased["p_lower"] < 0.05
    assert not V.tost(85.0, tight)["ok_tost"]
    assert V.tost(100.0, tight)["margin"] == 0.10 and V.tost(100.0, tight)["alpha"] == 0.05


def test_block_bootstrap_resamples_10s_blocks():
    t = np.arange(0, 120, 0.1)  # 1200 requests, 12 blocks of 10 s
    lat = np.where(t < 60, 100.0, 200.0)  # first half fast, second half slow
    boot = V.block_bootstrap_p95(t, lat, block_s=10.0, n_boot=2000, seed=0)
    assert boot.shape == (2000,) and set(np.unique(boot)) <= {100.0, 200.0}
    # whole blocks move together: a replicate is 100 only if at most 5% of requests (< 1 block) are slow
    assert np.array_equal(boot, V.block_bootstrap_p95(t, lat, block_s=10.0, n_boot=2000, seed=0))  # deterministic
    assert 0.0 < np.mean(boot == 100.0) < 0.01


# ------------------------------------------------------------------ PIT and the family-wise KS rule
def test_ks_uniform_exact_distribution():
    assert V.ks_uniform([0.5])["D"] == pytest.approx(0.5) and V.ks_uniform([0.5])["p"] == pytest.approx(1.0)
    assert V.ks_uniform([0.875])["p"] == pytest.approx(0.25)  # n = 1: P(D >= d) = 2 (1 - d)
    rng = np.random.default_rng(1)
    obs = V.ks_uniform([0.05, 0.1, 0.6, 0.65])
    sims = np.sort(rng.random((40000, 4)), axis=1)
    i = np.arange(1, 5)
    d = np.maximum((i / 4 - sims).max(axis=1), (sims - (i - 1) / 4).max(axis=1))
    assert obs["p"] == pytest.approx(np.mean(d >= obs["D"]), abs=0.01)


def test_pit_pooling_uniform_pass():
    ok = V.pooled_pit([0.1, 0.35, 0.5, 0.7, 0.9])
    assert ok["ok"] and ok["n"] == 5 and ok["p"] > 0.05 and ok["alpha"] == 0.05
    bad = V.pooled_pit([0.0, 0.0, 0.01, 0.02])  # every measurement below the simulated band
    assert not bad["ok"] and bad["p"] < 0.05


def _entry(rate=3.0, seed=7, gap=150.0, cal=None, o1=120.0, with_requests=False):
    """A validation record produced by the lane's own simulator, with container-clock batches (offset 500 s)."""
    cal = cal or {"1": 100.0, "2": 180.0, "4": 340.0, "8": 650.0, "16": 1270.0}
    arr = V.poisson_arrivals(rate, S.VALIDATION_S, seed)
    table = V.host_table(cal, gap)
    lat, batches, i, free, n = [], [], 0, 0.0, len(arr)
    while i < n:  # same rule as V.simulate, keeping the batch records
        t_full = arr[i + S.VALIDATION_BATCH - 1] if i + S.VALIDATION_BATCH - 1 < n else float("inf")
        start = max(free, min(t_full, arr[i] + S.VALIDATION_WAIT_MS / 1000))
        j = max(i + 1, min(int(np.searchsorted(arr, start, side="right")), i + S.VALIDATION_BATCH))
        h = V.interp({int(k): v for k, v in cal.items()}, j - i) / 1000
        batches.append([500 + start, 500 + start + h, j - i])
        end = start + V.interp(table, j - i) / 1000
        lat += [(end - arr[k]) * 1000 for k in range(i, j)]
        free, i = end, j
    e = {"load": 0.5, "rate_rps": rate, "n": n, "seed": seed, "measured_p95_ms": V.p95(lat), "ok": True,
         "batches": batches, "host": {"cal_ms": cal}, "overheads": {"o1_driver_ms": o1}}
    if with_requests:
        e["requests"] = [[a, x] for a, x in zip(arr, lat)]
    return e


def test_busy_gaps_and_reconstruction_recover_the_simulated_run():
    e = _entry()
    arr = V.poisson_arrivals(e["rate_rps"], S.VALIDATION_S, e["seed"])
    gaps = V.busy_gaps_ms(arr, e["batches"])
    assert len(gaps) > 20 and np.allclose(gaps, 150.0)  # back-to-back batches show exactly the blocking gap
    t, lat, src = V.measured_requests(e, arr)
    assert src == "batch_reconstruction" and V.p95(lat) == pytest.approx(e["measured_p95_ms"])
    e2 = _entry(with_requests=True)
    assert V.measured_requests(e2, arr)[2] == "requests"
    with pytest.raises(ValueError):
        V.measured_requests({**e, "batches": e["batches"][:-1]}, arr)  # batch sizes must cover every request


FAST = {"1": 20.0, "2": 25.0, "4": 35.0, "8": 55.0, "16": 95.0}  # ~2400 requests in 120 s: a tight bootstrap interval


def test_mechanism_check_conditions_on_the_hosts_in_run_gap():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    m = V.mechanism_check(e)
    assert m["host_gap_ms"] == pytest.approx(30.0) and m["rel_error"] == pytest.approx(0.0, abs=1e-9)
    assert m["ok_tost"] and m["n_boot"] == 2000 and m["block_s"] == 10.0 and m["latency_source"] == "batch_reconstruction"
    lo, hi = m["boot_interval_90"]
    assert lo <= m["measured_p95_ms"] <= hi
    # with a requests list the same check runs on the stored per-request latencies
    assert V.mechanism_check(_entry(gap=150.0, with_requests=True))["latency_source"] == "requests"
    # a different gap than the host's own moves the simulated p95 and fails the equivalence test
    slow = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    slow["host"] = {"cal_ms": {k: v + 40.0 for k, v in FAST.items()}}
    assert not V.mechanism_check(slow, calibration="startup")["ok_tost"]


# ------------------------------------------------------------------ in-run calibration and the profile check
def _chain(spec, monkeypatch):
    """A hand-built run: batches back to back, given as (scheduled start s, size, handler ms). Each batch's requests
    arrive when the previous batch starts (the first batch's 10 ms before it), so every batch after the first queued
    behind its predecessor. Container clock = schedule + 1000 s (+ 10 ms offset)."""
    arr, batches, prev = [], [], None
    for start, size, h in spec:
        t = start - 0.01 if prev is None else prev
        arr += [t + 1e-4 * i for i in range(size)]
        batches.append([1000 + start, 1000 + start + h / 1000, size])
        prev = start
    monkeypatch.setattr(V, "poisson_arrivals", lambda rate, dur, seed: list(arr))
    return {"rate_rps": 1.0, "seed": 0, "batches": batches}


def test_inrun_table_excludes_warmup(monkeypatch):
    warm = [(1.0 + 0.5 * i, 1, 300.0) for i in range(20)]  # start-up clocks: slow, all before 60 s
    run = [(61.0 + 0.5 * i, 1, 100.0) for i in range(10)]
    e = _chain(warm + run, monkeypatch)
    assert V.inrun_handler_table(e) == {1: pytest.approx(100.0)}
    assert V.inrun_handler_table(e, warmup_s=0)[1] == pytest.approx(300.0)  # without the cut the warm-up dominates


def test_inrun_table_min_count(monkeypatch):
    first = [(61.0, 3, 100.0)]  # starts the chain; not back to back with anything, so never counted
    ones = [(61.5 + 0.5 * i, 1, 100.0) for i in range(5)]
    twos = [(64.0 + 0.5 * i, 2, 180.0) for i in range(4)]
    e = _chain(first + ones + twos, monkeypatch)
    assert V.inrun_handler_table(e) == {1: pytest.approx(100.0)}  # size 2 has 4 batches: omitted; size 3 has none


def test_profile_check_ratio(monkeypatch):
    run = [(61.0 + 0.5 * i, 1 + i % 2, 100.0 * (1 + i % 2)) for i in range(21)]  # sizes 1 and 2, 100 ms per request
    e = _chain(run, monkeypatch)
    inrun = V.inrun_handler_table(e)
    assert inrun == {1: pytest.approx(100.0), 2: pytest.approx(200.0)}
    r = V.profile_check(e, {1: 110.0, 2: 220.0, 4: 440.0})  # the sweep table, blocking overhead already removed
    assert r["weighted_log_ratio"] == pytest.approx(np.log(1.1))
    assert {s: v["ratio"] for s, v in r["per_size"].items()} == {1: pytest.approx(1.1), 2: pytest.approx(1.1)}
    assert r["batch_weighted_log_ratio"] == pytest.approx(np.log(1.1)) and r["n_sizes"] == 2
    # requests-weighted: each size counts by the requests it served (n_batches x size); batch-weighted: by n_batches
    r2 = V.profile_check(e, {1: 100.0, 2: 220.0})
    n1, n2 = r2["per_size"][1]["n_batches"], r2["per_size"][2]["n_batches"]
    assert (n1, n2) == (10, 10)
    assert r2["weighted_log_ratio"] == pytest.approx(2 * n2 * np.log(1.1) / (n1 + 2 * n2))
    assert r2["batch_weighted_log_ratio"] == pytest.approx(n2 * np.log(1.1) / (n1 + n2))
    assert r2["batch_weighted_ratio"] == pytest.approx(np.exp(r2["batch_weighted_log_ratio"]))
    # an empty in-run table (every batch inside the warm-up) is explicit, not a silent NaN
    empty = V.profile_check(e, {1: 110.0, 2: 220.0}, warmup_s=1e6)
    assert empty["n_sizes"] == 0 and empty["per_size"] == {} and np.isnan(empty["batch_weighted_log_ratio"])


def test_mechanism_threads_warmup_to_the_inrun_table(monkeypatch):
    seen = []
    real = V.inrun_handler_table

    def spy(entry, warmup_s=V.WARMUP_S):
        seen.append(warmup_s)
        return real(entry, warmup_s)

    monkeypatch.setattr(V, "inrun_handler_table", spy)
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    assert V.mechanism_check(e, n_boot=10)["warmup_s"] == 60.0
    assert V.mechanism_check(e, n_boot=10, warmup_s=30.0)["warmup_s"] == 30.0
    assert seen == [60.0, 30.0]


def test_mechanism_inrun_default():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    e["host"] = {"cal_ms": {k: v + 40.0 for k, v in FAST.items()}}  # start-up calibration slower than the run itself
    m = V.mechanism_check(e)
    assert m["calibration"] == "inrun" and m["ok_tost"] and abs(m["rel_error"]) < 0.02
    s = V.mechanism_check(e, calibration="startup")
    assert s["calibration"] == "startup" and not s["ok_tost"] and s["rel_error"] > 0.10
    with pytest.raises(ValueError):
        V.mechanism_check(e, calibration="sweep")


def test_pit_uses_stability_seeds(monkeypatch):
    seen = []
    real = V.poisson_arrivals

    def spy(rate, dur, seed):
        seen.append(seed)
        return real(rate, dur, seed)

    e = _entry()
    monkeypatch.setattr(V, "poisson_arrivals", spy)
    pit = V.pit_value(e)
    assert seen[0] == e["seed"]  # the measured run's own arrivals (gaps and jitter come from it)
    assert seen[1:] == [derive_seed("validate", "stability", i) for i in range(200)]
    assert 0.0 <= pit["pit"] <= 1.0 and pit["n_draws"] == 200 and pit["jitter_n"] > 0
    with pytest.raises(ValueError):
        V.pit_value(e, n_draws=199)  # B1.8: at least 200 draws


def test_apply_b18_keeps_the_point_check_as_ok_point():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    e["ok"] = False  # the old point verdict
    V.apply_b18(e)
    assert e["ok_point"] is False and e["ok"] is e["mechanism"]["ok_tost"] is True and "pit" in e["pit"]


def test_b18_report_on_us_west_entries_and_family_verdict():
    doc = {"gpus": {"T4": {"validation": [{"pinned_region": "us", "load": 0.5}, {**_entry(), "pinned_region": "us-west"}]},
                    "L4": {"validation": [{**_entry(rate=4.0, gap=140.0), "pinned_region": "us-west"}]}}}
    rep = V.b18_report(doc)
    assert [(c["gpu"], c["index"]) for c in rep["conditions"]] == [("T4", 1), ("L4", 0)]  # entries without batches skipped
    assert rep["family"]["n"] == 2 and set(rep["family"]) >= {"D", "p", "ok"}
    assert rep["old_point_rule"]["failed_gpus"] == [] and rep["b18_ok"] == (rep["all_tost_ok"] and rep["family"]["ok"])


# ------------------------------------------------------------------ out-of-sample gaps
def test_out_of_sample_gap_report():
    r = V.gap_report({"a": 130.0, "b": 160.0, "c": 110.0, "d": 150.0})
    assert r["n"] == 4 and r["n_outside"] == 2 and r["share_outside"] == 0.5 and r["expected_share"] == 0.20
    assert r["bounds_ms"] == [111.0, 159.0] and sorted(r["outside"]) == ["b", "c"]
    doc = {"gpus": {
        "L40S": {"overhead": {"o3": {"blocking_ms": 130.0, "where": {"o3": ["us-west"], "o3_container_ids": ["new-1"]}}}},
        "A10": {"overhead": {"o3": {"blocking_ms": 126.2, "where": {"o3": ["us-west"],
                                                                     "o3_container_ids": [sorted(V.PREREG_GAP_CONTAINERS)[0]]}}}},
        "T4": {"overhead": {"o3": {"blocking_ms": 84.0, "where": {"o3": ["us-east"], "o3_container_ids": ["east"]}}},
               "validation": [{**_entry(), "pinned_region": "us-west", "where": {"fixed": {"container_ids": ["host-1"]}}}]}}}
    gaps = V.new_uswest_gaps(doc)
    assert set(gaps) == {"o3 L40S new-1", "validation T4 host-1"} and gaps["validation T4 host-1"] == pytest.approx(150.0)
    assert len(V.PREREG_GAP_CONTAINERS) == 9


# ------------------------------------------------------------------ probes
def test_inputplane_clumped_flag():
    rng = np.random.default_rng(3)
    pois = np.cumsum(rng.exponential(1 / 50, 3000))
    pois = pois[pois < 60]
    s = V.inputplane_stats(pois)
    assert not s["clumped"] and s["not_contradicted"] is False
    assert s["idc_10ms"] == pytest.approx(1.0, abs=0.15) and s["share_sub_ms"] == pytest.approx(1 - np.exp(-0.05), abs=0.02)
    ticked = np.ceil(pois / 0.05) * 0.05 + rng.exponential(0.0003, len(pois))  # released every 50 ms
    c = V.inputplane_stats(np.sort(ticked))
    assert c["clumped"] and c["not_contradicted"] is True and c["idc_10ms"] > 1.5 and c["share_sub_ms"] > 0.15
    assert set(c) >= {"idc_10ms", "idc_1s", "share_sub_ms", "n"}
    # both thresholds are strict and both must hold
    assert V.clumped(1.51, 0.16) and not V.clumped(1.5, 0.9) and not V.clumped(9.0, 0.15)


def test_probe_costs():
    for kind in ("probe_inputplane", "waitprobe"):
        it = P.Item(kind, "CPU", "none")
        c = it.cost_usd()
        assert 0.0 < c <= 0.15
        assert P.probe_plan(kind).cost_usd() == pytest.approx(c)
    assert P.Item("probe_inputplane", "CPU", "none").cost_usd() == pytest.approx(P.probe_cost_usd("probe_inputplane"))


def test_probe_cli_dry_run_and_commands(capsys):
    from modal_profiling import run_plan

    for flag, kind in (("inputplane", "probe_inputplane"), ("wait", "waitprobe")):
        assert run_plan.main(["--probe", flag, "--budget-usd", "0.25", "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert f"profile_modal.py::{kind}" in out and "region_exp" in out and "CB_GPU" not in out
    assert runner.item_wall_limit_s(P.Item("waitprobe", "CPU", "none"), 0.2) > S.SCHEDULE_TIMEOUT_S


def test_probe_entrypoints_and_container_settings():
    assert "def probe_inputplane(" in SRC and "def waitprobe(" in SRC
    sink = SRC[SRC.index("def inputplane_sink") - 400:SRC.index("def inputplane_sink")]
    assert "@modal.concurrent(" in sink and "max_containers=1" in SRC[SRC.index("_PROBE = dict("):SRC.index("def inputplane_sink")]
    ip = SRC[SRC.index("def probe_inputplane("):SRC.index("def waitprobe(")]
    assert "INPUTPLANE_RPS" in SRC and S.INPUTPLANE_RPS == 50 and S.INPUTPLANE_S == 60
    assert "V.inputplane_stats" in ip and "not_contradicted" in SRC
    assert S.WAITPROBE_WAITS_MS == (10, 100) and S.WAITPROBE_BLOCKS >= 3
    wp = SRC[SRC.index("def wait_driver"):SRC.index("# ----", SRC.index("def wait_driver"))]
    assert "V.gap_stats" in wp and "median_gap_ms" in wp


def test_validation_records_requests_and_ok_is_the_tost_verdict():
    body = SRC[SRC.index("def _validation_body"):SRC.index("def _plan()")]
    assert '"requests"' in body  # per-request [scheduled arrival s, latency ms] for the block bootstrap
    val = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    assert "V.apply_b18(" in val and val.index("V.apply_b18(") < val.index("runner.merge_measurement(")


def test_post_check_still_reads_ok(tmp_path):
    """R13: abort.check_validation keeps reading `ok`, which is now the TOST verdict; ok_point is ignored."""
    e = {**_entry(), "ok": True, "ok_point": False}
    doc = {"model": S.PRIMARY_MODEL, "gpus": {"T4": {"validation": [e, e]}, "L4": {"validation": [e, e]}}}
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(doc))
    runner.post_checks(P.Item("validate", "T4", S.PRIMARY_MODEL), tmp_path)  # no abort: ok is True everywhere

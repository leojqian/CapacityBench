"""B1.8 validation (TOST, pooled PIT), the input-plane and wait_ms probes, the out-of-sample gap report. No Modal."""
import json
from pathlib import Path

import numpy as np
import pytest

from capacitybench.schema import derive_seed
from modal_profiling import abort as A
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
    ok = V.pooled_pit_ks([0.1, 0.35, 0.5, 0.7, 0.9])  # the B1.8 family rule (legacy records)
    assert ok["ok"] and ok["n"] == 5 and ok["p"] > 0.05 and ok["alpha"] == 0.05
    bad = V.pooled_pit_ks([0.0, 0.0, 0.01, 0.02])  # every measurement below the simulated band
    assert not bad["ok"] and bad["p"] < 0.05


def _entry(rate=3.0, seed=7, gap=150.0, cal=None, o1=120.0, with_requests=False, jitter_sd=0.0, duration_s=None):
    """A validation record produced by the lane's own simulator, with container-clock batches (offset 500 s).
    jitter_sd > 0 adds a normal per-batch handler jitter (ms) to the batch records and the latencies alike.
    duration_s (stored) replaces the legacy 120 s trace."""
    jrng = np.random.default_rng(11)
    cal = cal or {"1": 100.0, "2": 180.0, "4": 340.0, "8": 650.0, "16": 1270.0}
    arr = V.poisson_arrivals(rate, duration_s or S.VALIDATION_S, seed)
    table = V.host_table(cal, gap)
    lat, batches, i, free, n = [], [], 0, 0.0, len(arr)
    while i < n:  # same rule as V.simulate, keeping the batch records
        t_full = arr[i + S.VALIDATION_BATCH - 1] if i + S.VALIDATION_BATCH - 1 < n else float("inf")
        start = max(free, min(t_full, arr[i] + S.VALIDATION_WAIT_MS / 1000))
        j = max(i + 1, min(int(np.searchsorted(arr, start, side="right")), i + S.VALIDATION_BATCH))
        jit = float(jrng.normal(0, jitter_sd)) / 1000 if jitter_sd else 0.0
        h = V.interp({int(k): v for k, v in cal.items()}, j - i) / 1000 + jit
        batches.append([500 + start, 500 + start + h, j - i])
        end = start + V.interp(table, j - i) / 1000 + jit
        lat += [(end - arr[k]) * 1000 for k in range(i, j)]
        free, i = end, j
    e = {"load": 0.5, "rate_rps": rate, "n": n, "seed": seed, "measured_p95_ms": V.p95(lat), "ok": True,
         "batches": batches, "host": {"cal_ms": cal}, "overheads": {"o1_driver_ms": o1}}
    if duration_s:
        e["duration_s"] = duration_s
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

    def spy(entry, warmup_s=V.WARMUP_S, line=None):
        seen.append(warmup_s)
        return real(entry, warmup_s, line)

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
    pit = V.pit_value(e, calibration="inrun")  # the legacy B1.8 PIT
    assert seen[0] == e["seed"] and set(seen[:-200]) == {e["seed"]}  # the run's own arrivals (gaps and jitter)
    assert seen[-200:] == [derive_seed("validate", "stability", i) for i in range(200)]
    assert 0.0 <= pit["pit"] <= 1.0 and pit["n_draws"] == 200 and pit["jitter_n"] > 0
    with pytest.raises(ValueError):
        V.pit_value(e, n_draws=199, calibration="inrun")  # B1.8: at least 200 draws


def test_apply_b18_keeps_the_point_check_as_ok_point():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    e["ok"] = False  # the old point verdict
    V.apply_b18(e)
    assert e["ok_point"] is False and e["ok"] is None  # not decided per run: the family verdict is gpu_verdicts
    assert "ok_tost" in e["mechanism"] and "pit" in e["pit"] and abs(e["paired"]["log_ratio"]) < 0.02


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


def test_probe_cli_dry_run_and_commands(capsys, monkeypatch, tmp_path):
    from modal_profiling import run_plan

    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")  # never the live ledger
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


def test_post_check_reads_the_family_verdict_not_ok(tmp_path):
    """abort.check_validation gets its GPU list from gpu_verdicts; per-run ok and ok_point are ignored."""
    doc = _paired_doc({"T4": [0.0, 0.01, -0.01], "L4": [0.0, 0.02, -0.02]})
    for g in doc["gpus"].values():
        for e in g["validation"]:
            e["ok"] = False  # a stale per-run flag must not abort
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(doc))
    runner.post_checks(P.Item("validate", "T4", S.PRIMARY_MODEL), tmp_path)


# ------------------------------------------------------------------ paired, multi-run equivalence (redesign Task 2)
def test_paired_ratio_exact_sim_near_zero():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)  # produced by the simulator itself
    r = V.paired_log_ratio(e, n_sim=20, n_boot=200)
    assert not r["excluded"] and r["trace"] == "reconstructed" and r["calibration"] == "inrun"
    assert abs(r["log_ratio"]) < 0.02 and r["warmup_s"] == 60.0 and r["window_s"] == pytest.approx(60.0)
    assert r["n_sim"] == 20 and r["n_boot"] == 200 and r["block_s"] == 10.0 and r["n_blocks"] == 6
    lo, hi = r["interval_90"]
    assert lo <= r["log_ratio"] <= hi
    assert V.paired_log_ratio(_entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0, with_requests=True),
                              n_sim=5, n_boot=50)["trace"] == "requests"
    # with per-batch jitter in the run, the replications resample it: still near zero, and the SE is no longer trivial
    j = V.paired_log_ratio(_entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0, jitter_sd=4.0), n_sim=50, n_boot=200)
    assert j["jitter_n"] > 100 and abs(j["log_ratio"]) < 0.05 and j["se"] > 0


def test_paired_ratio_uses_the_stability_seeds_for_jitter(monkeypatch):
    from capacitybench import schema

    seen, real = [], schema.derive_seed

    def spy(*parts):
        seen.append(parts)
        return real(*parts)

    monkeypatch.setattr(schema, "derive_seed", spy)
    V.paired_log_ratio(_entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0), n_sim=7, n_boot=20)
    assert seen == [("validate", "stability", i) for i in range(7)]


def test_paired_se_smaller_than_unpaired():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0, with_requests=True)
    r = V.paired_log_ratio(e, n_sim=20, n_boot=400)
    assert r["se"] < r["se_unpaired"] and r["se_unpaired"] > 0  # exact run: every paired resample gives ratio 1
    rng = np.random.default_rng(5)  # measured latencies with independent per-request noise around the simulated ones
    noisy = {**e, "requests": [[a, x * float(np.exp(rng.normal(0, 0.03)))] for a, x in e["requests"]]}
    rn = V.paired_log_ratio(noisy, n_sim=20, n_boot=400)
    assert 0 < rn["se"] < rn["se_unpaired"]


def test_paired_rejects_a_window_under_60s_and_accepts_exactly_60s():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    with pytest.raises(ValueError, match="leaves 59 s after the 61 s warm-up"):
        V.paired_log_ratio(e, n_sim=2, n_boot=10, warmup_s=61.0)
    with pytest.raises(ValueError, match="at least 60 s"):
        V.mechanism_check(e, n_boot=10, warmup_s=61.0)
    with pytest.raises(ValueError, match="at least 60 s"):
        V.pit_value({**e, "duration_s": 100.0, "n": len(V.poisson_arrivals(e["rate_rps"], 100.0, e["seed"]))})
    assert V.paired_log_ratio(e, n_sim=2, n_boot=10)["window_s"] == pytest.approx(60.0)  # 120 s run: exactly 60 s left
    # a shorter warm-up is an explicit, labelled option (sensitivity), never a silent default
    assert V.paired_log_ratio(e, n_sim=2, n_boot=10, warmup_s=30.0)["warmup_s"] == 30.0


def test_paired_flags_an_infeasible_fifo_reconstruction():
    e = _entry(rate=3.0)
    arr = V.poisson_arrivals(e["rate_rps"], S.VALIDATION_S, e["seed"])
    assert V.fifo_slack_ms(arr, e["batches"]) >= 0  # simulator-made: feasible
    k = len(e["batches"]) // 2
    e["batches"][k] = [e["batches"][k][0] + 0.5, e["batches"][k][1] + 0.5, e["batches"][k][2]]  # starts 0.5 s late
    r = V.paired_log_ratio(e, n_sim=2, n_boot=10)
    assert r["excluded"] and r["reason"] == "fifo" and "FIFO" in r["detail"] and r["fifo_slack_ms"] < -V.FIFO_TOL_MS
    eq = V.equivalence_over_runs([r] + [{"log_ratio": x, "excluded": False} for x in (0.0, 0.01, -0.01)])
    assert eq["k"] == 3 and eq["n_excluded"] == 1 and eq["excluded_reasons"] == ["fifo"] and "FIFO" in eq["excluded_details"][0]


# ------------------------------------------------------------------ FIFO consistency fitted with skew (prerequisites Task 4)
def _fifo_run(rate, duration_s, delta_ppm, seed, wait_ms=10.0, handler_ms=(20.0, 2.0), start_delay_ms=0.3):
    """A FIFO batch queue (max S.VALIDATION_BATCH, wait_ms) on the client's schedule clock. Batch times are recorded on
    a container clock 500 s ahead that runs delta_ppm fast, each start late by U(0, start_delay_ms) (batch formation
    precedes the handler start), rounded to 0.1 ms like the stored records. Returns (arrivals s, batches, upper slack
    s per batch against the true offset line)."""
    import bisect

    rng = np.random.default_rng(seed)
    a = np.cumsum(rng.exponential(1 / rate, int(rate * duration_s * 1.3) + 50))
    arr = a[a < duration_s].tolist()
    n, mb = len(arr), S.VALIDATION_BATCH
    i, free, rows = 0, 0.0, []
    while i < n:
        t_full = arr[i + mb - 1] if i + mb - 1 < n else float("inf")
        start = max(free, min(t_full, arr[i] + wait_ms / 1000))
        j = max(i + 1, min(bisect.bisect_right(arr, start), i + mb))
        h = (handler_ms[0] + handler_ms[1] * (j - i)) / 1000
        rows.append((start, start + h, j - i, arr[j - 1]))
        free, i = start + h, j
    s, e, k, last = (np.array(c) for c in zip(*rows))
    s = s + rng.uniform(0, start_delay_ms, len(s)) / 1000
    clock = lambda t: np.round(500 + t * (1 + delta_ppm * 1e-6), 4)  # noqa: E731
    cs = clock(s)
    batches = [[x, y, int(z)] for x, y, z in zip(cs.tolist(), clock(e).tolist(), k)]
    return arr, batches, cs - last - (500 + delta_ppm * 1e-6 * last)


def _glitch(batches, slack, p, tau_ms, rng, only=None):
    """Each batch (or each batch in `only`), with probability p, has its start recorded early by its own upper slack +
    tau + 0.1 + Exp(1) ms: a timestamp glitch that misses the true offset line by more than tau."""
    hit = np.flatnonzero(rng.random(len(batches)) < p) if only is None else sorted(only)
    out = [list(b) for b in batches]
    for k in hit:
        out[k][0] -= slack[k] + (tau_ms + 0.1 + rng.exponential(1.0)) / 1000
    return out


def test_clopper_pearson_bounds():
    for n in (1, 50, 1200):
        assert V.cp_lower(0, n) == 0.0 and V.cp_upper(n, n) == 1.0
        assert V.cp_upper(0, n, conf=0.95) == pytest.approx(1 - 0.05 ** (1 / n), rel=1e-9)  # I_p(1, n) = 1 - (1-p)^n
        assert V.cp_lower(n, n, conf=0.99) == pytest.approx(0.01 ** (1 / n), rel=1e-9)
    lo, k, n = V.cp_lower(12, 1200), 12, 1200  # P(X >= 12 | p = lo) = 0.01
    tail = sum(np.exp(np.sum(np.log(np.arange(n - j + 1, n + 1))) - np.sum(np.log(np.arange(1, j + 1)))
                      + j * np.log(lo) + (n - j) * np.log1p(-lo)) for j in range(k, n + 1))
    assert tail == pytest.approx(0.01, rel=1e-6) and 0 < lo < k / n < V.cp_upper(k, n)


def test_fifo_fit_recovers_skew():
    arr, b, _ = _fifo_run(rate=20.0, duration_s=600.0, delta_ppm=20.0, seed=3)
    assert V.fifo_slack_ms(arr, b) < -V.FIFO_TOL_MS  # the old min/max rule excludes this clean, drifting run
    r = V.fifo_consistency(arr, b, tau_ms=2.0, p_max=0.01)
    assert abs(r["delta_ppm"] - 20.0) < 1.0 and abs(r["theta0_ms"] - 500_000) < 1.0
    assert r["share"] == 0.0 and r["cp_lower_99"] == 0.0 and not r["excluded"] and r["review_flags"] == []
    assert r["n_batches"] == len(b) and r["tau_ms"] == 2.0 and r["p_max"] == 0.01 and r["delta_max_ppm"] == 100.0
    assert V.fifo_slack_ms(arr, b) < r["min_max_slack_detrended_ms"] < 0.5  # diagnostic: the old statistic, detrended
    neg = V.fifo_consistency(*_fifo_run(rate=20.0, duration_s=600.0, delta_ppm=-35.0, seed=4)[:2], tau_ms=2.0, p_max=0.01)
    assert abs(neg["delta_ppm"] + 35.0) < 1.0 and not neg["excluded"]
    # the skew is bounded: at 150 ppm the fit stops at 100 ppm and the remaining 50 ppm (30 ms) cannot be absorbed
    far = V.fifo_consistency(*_fifo_run(rate=20.0, duration_s=600.0, delta_ppm=150.0, seed=5)[:2], tau_ms=2.0, p_max=0.01)
    assert far["delta_ppm"] == pytest.approx(100.0, abs=0.01) and far["excluded"] and "skew_gt_50ppm" in far["review_flags"]


def test_fifo_reorders_flagged():
    from analysis import fifo_rule_sizing as F

    arr, b, _ = _fifo_run(rate=20.0, duration_s=600.0, delta_ppm=10.0, seed=6)
    bad, ks = F.inject(b, "swap", 0.02, np.random.default_rng(0))
    m = len(ks)
    assert m == int(np.ceil(0.02 * len(b) - 1e-9)) and [x[:2] for x in bad] == [x[:2] for x in b]  # only sizes move
    assert sum(x[2] for x in bad) == len(arr) and sum(x[2] != y[2] for x, y in zip(bad, b)) == 2 * m
    r = V.fifo_consistency(arr, bad, tau_ms=2.0, p_max=0.01)
    assert r["excluded"] and r["cp_lower_99"] > 0.01 and r["share"] > 0.01
    assert not V.fifo_consistency(arr, b, tau_ms=2.0, p_max=0.01)["excluded"]
    moved, ks2 = F.inject(b, "move", 0.02, np.random.default_rng(1))
    assert len(ks2) == m and sum(x[2] for x in moved) == len(arr) and max(x[2] for x in moved) <= S.VALIDATION_BATCH


def test_fifo_flags_a_clock_step_and_clustered_violators():
    arr, b, slack = _fifo_run(rate=20.0, duration_s=600.0, delta_ppm=0.0, seed=7)
    stepped = [[x[0] + (0.010 if x[0] - b[0][0] >= 300 else 0.0), x[1], x[2]] for x in b]  # a 10 ms step at 300 s
    r = V.fifo_consistency(arr, stepped, tau_ms=2.0, p_max=0.01)
    assert "window_step" in r["review_flags"] and r["max_window_departure_ms"] > 2.0
    rng = np.random.default_rng(8)
    early = [k for k, x in enumerate(b) if x[0] - b[0][0] < 60]  # glitches only in the first 60 s window
    rc = V.fifo_consistency(arr, _glitch(b, slack, 1.0, 2.0, rng, only=rng.choice(early, 12, replace=False)),
                            tau_ms=2.0, p_max=0.01)
    assert rc["n_violating"] == 12 and "clustered" in rc["review_flags"] and not rc["excluded"]
    spread = np.linspace(0, len(b) - 1, 12).astype(int)
    rs = V.fifo_consistency(arr, _glitch(b, slack, 1.0, 2.0, rng, only=spread), tau_ms=2.0, p_max=0.01)
    assert rs["n_violating"] == 12 and rs["review_flags"] == []


def test_fifo_rate_flat_with_length():
    """The same per-batch glitch rate at 120 s and 600 s: the share rule's exclusion probability moves by at most 0.02
    over 500 seeded synthetic runs (each length), at a rate below p_max and at p_max; the old min/max rule's does not."""
    tau, p_max, reps = 2.0, 0.01, 500
    excl = {(L, p): 0 for L in (120.0, 600.0) for p in (0.002, p_max)}
    old = {L: 0 for L in (120.0, 600.0)}
    for i in range(reps):
        seed = derive_seed("fifo_rule_sizing", "stability", i)
        for li, L in enumerate((120.0, 600.0)):
            arr, b, slack = _fifo_run(rate=3.0, duration_s=L, delta_ppm=10.0,
                                      seed=np.random.SeedSequence(seed, spawn_key=(li, 0)))
            for pi, p in enumerate((0.002, p_max)):
                g = _glitch(b, slack, p, tau, np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(li, 1 + pi))))
                excl[(L, p)] += V.fifo_consistency(arr, g, tau_ms=tau, p_max=p_max)["excluded"]
                if p == 0.002:
                    old[L] += V.fifo_slack_ms(arr, g) < -V.FIFO_TOL_MS
    rate = {k: v / reps for k, v in excl.items()}
    for p in (0.002, p_max):
        assert abs(rate[(120.0, p)] - rate[(600.0, p)]) <= 0.02 and max(rate[(120.0, p)], rate[(600.0, p)]) <= 0.02
    assert old[600.0] / reps - old[120.0] / reps > 0.2  # the extreme-value rule grows with length


def _b18a(e, base="validate:T4:0.5:0"):
    return {**e, "protocol": S.B18A_PROTOCOL, "pit_seed_base": base}


def test_paired_uses_the_share_rule_for_b18a_entries_only():
    e = _entry(rate=3.0)
    k = len(e["batches"]) // 2
    e["batches"][k] = [e["batches"][k][0] + 0.5, e["batches"][k][1] + 0.5, e["batches"][k][2]]  # one batch 0.5 s late
    legacy = V.paired_log_ratio(e, n_sim=2, n_boot=10)
    assert legacy["excluded"] and "fifo" not in legacy  # the registered B1.8 rule, unchanged
    r = V.paired_log_ratio(_b18a(e), n_sim=2, n_boot=10)
    assert not r["excluded"] and r["fifo_slack_ms"] == legacy["fifo_slack_ms"]  # the old slack stays as a diagnostic
    assert r["fifo"]["n_violating"] == 1 and r["fifo"]["tau_ms"] == S.B18A_FIFO_TAU_MS
    assert r["fifo"]["p_max"] == S.B18A_FIFO_PMAX and json.loads(json.dumps(r["fifo"])) == r["fifo"]
    drift = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)  # a container clock 40 ppm fast: 4.8 ms over 120 s
    t0 = drift["batches"][0][0]
    drift["batches"] = [[s + 40e-6 * (s - t0), x + 40e-6 * (x - t0), n] for s, x, n in drift["batches"]]
    assert V.paired_log_ratio(drift, n_sim=2, n_boot=10)["excluded"]
    d = V.paired_log_ratio(_b18a(drift), n_sim=2, n_boot=10)
    assert not d["excluded"] and abs(d["fifo"]["delta_ppm"] - 40.0) < 5.0


@pytest.mark.parametrize("kind,shift", [("swap", 1.7e6), ("swap", 1.7e9), ("move", 1.7e6), ("move", 1.7e9)])
def test_fifo_consistency_does_not_depend_on_the_container_clock_origin(kind, shift):
    """Shifting every batch time by 1.7e6 s (a monotonic clock) or 1.7e9 s (an epoch clock) leaves the rule's result
    unchanged: the counts, bounds, decision and flags exactly, the fitted values to the float64 spacing of the shifted
    clock (2.4e-7 s at 1.7e9 s)."""
    from analysis import fifo_rule_sizing as F

    r = F.stored_runs()[0]
    bad, _ = F.inject(r["batches"], kind, 0.03, np.random.default_rng(4))
    far = [[x[0] + shift, x[1] + shift, x[2]] for x in bad]
    a, b = (V.fifo_consistency(r["arrivals"], x, tau_ms=2.0, p_max=0.009) for x in (bad, far))
    assert a["n_violating"] > 0  # the windows hold violators: the case that lost precision
    for k in ("n_batches", "n_violating", "share", "cp_lower_99", "excluded", "review_flags"):
        assert a[k] == b[k], k
    assert b["theta0_ms"] - shift * 1000 == pytest.approx(a["theta0_ms"], abs=0.01)
    assert b["delta_ppm"] == pytest.approx(a["delta_ppm"], abs=0.05)
    for k in ("max_window_departure_ms", "min_max_slack_detrended_ms"):
        assert b[k] == pytest.approx(a[k], abs=0.01), k
    assert b["objective_ms"] == pytest.approx(a["objective_ms"], rel=1e-6, abs=0.01)


def test_b18a_analysis_reads_a_skewed_clock_on_its_fitted_line():
    """A 660 s B1.8a phase and its twin on a container clock 30 ppm fast (~20 ms by the end) classify the same busy
    pairs (at most 0.5% differ: pairs within ~0.1 ms of the fitted line's error), give the same blocking gap (within
    0.05 ms) and the same paired r (within 0.005). The single constant offset, read on the twin, does not."""
    e = _b18a(_entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0, duration_s=660.0))
    t0 = e["batches"][0][0]
    twin = {**e, "batches": [[s + 30e-6 * (s - t0), x + 30e-6 * (x - t0), n] for s, x, n in e["batches"]]}
    arr = V.run_trace(e)[0]
    la, lb = V.clock_line(e, arr), V.clock_line(twin, arr)
    assert abs(lb["delta_ppm"] - la["delta_ppm"] - 30.0) < 0.5 and not la["excluded"] and not lb["excluded"]
    ba, bb = V._busy(arr, e["batches"], la)[2], V._busy(arr, twin["batches"], lb)[2]
    assert ba.sum() > 1000 and np.mean(ba != bb) <= 0.005
    assert np.mean(V._busy(arr, twin["batches"])[2] != V._busy(arr, e["batches"])[2]) > 0.02  # the twin bites
    pa, pb = (V.paired_log_ratio(x, n_sim=3, n_boot=20) for x in (e, twin))
    assert pb["host_gap_ms"] == pytest.approx(pa["host_gap_ms"], abs=0.05)
    assert abs(pb["n_busy_gaps"] - pa["n_busy_gaps"]) <= 0.005 * pa["n_busy_gaps"]
    assert pb["log_ratio"] == pytest.approx(pa["log_ratio"], abs=0.005)
    assert V.inrun_handler_table(twin, line=lb) == pytest.approx(V.inrun_handler_table(e, line=la), abs=0.05)


def test_legacy_records_keep_the_constant_offset():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    assert V.clock_line(e) is None
    arr = V.run_trace(e)[0]
    b, sizes, first, off = V._fifo(arr, e["batches"])
    assert isinstance(off, float) and off == float(np.min(b[:, 0] - np.asarray(arr)[first + sizes - 1]))


def test_paired_excludes_a_reordered_b18a_run_with_a_registered_reason():
    from analysis import fifo_rule_sizing as F

    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    e["batches"], _ = F.inject(e["batches"], "swap", 0.2, np.random.default_rng(2))
    r = V.paired_log_ratio(_b18a(e), n_sim=2, n_boot=10)
    assert r["excluded"] and r["reason"] == "fifo" and r["reason"] in S.B18A_REASONS and r["fifo"]["excluded"]
    assert "FIFO" in r["detail"] and "p_max" in r["detail"] and "log_ratio" not in r


def test_requests_are_sorted_once_and_counted():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0, with_requests=True)
    shuffled = {**e, "requests": list(reversed(e["requests"]))}
    arr, _, src = V.run_trace(shuffled)
    t, lat, _ = V.measured_requests(shuffled, arr)
    assert src == "requests" and list(t) == arr and list(lat) == [x for _, x in e["requests"]]
    with pytest.raises(ValueError, match="requests"):
        V.run_trace({**e, "requests": e["requests"][:-1]})  # the record sent n


def test_old_entry_ignores_validation_s(monkeypatch):
    """A record written before duration_s was stored keeps its own 120 s trace when the run length changes."""
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    before = (V.paired_log_ratio(e, n_sim=5, n_boot=50), V.mechanism_check(e, n_boot=50), V.inrun_handler_table(e))
    monkeypatch.setattr(S, "VALIDATION_S", 600)
    after = (V.paired_log_ratio(e, n_sim=5, n_boot=50), V.mechanism_check(e, n_boot=50), V.inrun_handler_table(e))
    assert after == before
    assert V.run_trace({**e, "duration_s": 120})[1] == 120
    with pytest.raises(ValueError, match="requests"):
        V.run_trace({**e, "duration_s": 600})  # the record's n contradicts a 600 s trace


def test_mechanism_inrun_excludes_warmup_from_the_measured_p95():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    arr = V.poisson_arrivals(e["rate_rps"], S.VALIDATION_S, e["seed"])
    t, lat, _ = V.measured_requests(e, arr)
    m = V.mechanism_check(e, n_boot=10)
    assert m["measured_p95_ms"] == pytest.approx(V.p95(lat[t >= 60.0]))
    assert V.mechanism_check(e, n_boot=10, calibration="startup")["measured_p95_ms"] == e["measured_p95_ms"]


def test_t_quantile_matches_tables():
    for df, q in ((1, 6.313752), (2, 2.919986), (5, 2.015048), (19, 1.729133)):
        assert V.t_ppf(0.95, df) == pytest.approx(q, abs=1e-5)
    assert V.t_ppf(0.975, 10) == pytest.approx(2.228139, abs=1e-5)


def _ratios(xs):
    return [{"log_ratio": float(x), "excluded": False} for x in xs]


def test_equivalence_not_testable_k2():
    for xs in ([], [0.0], [0.0, 0.01]):
        r = V.equivalence_over_runs(_ratios(xs))
        assert r["verdict"] == "not_testable" and r["k"] == len(xs) and r["oc"] is None and r["interval"] is None


def test_equivalence_pass_and_fail():
    z = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
    z = (z - z.mean()) / z.std(ddof=1)  # mean 0, SD 1 exactly
    ok = V.equivalence_over_runs(_ratios(0.03 * z))
    assert ok["verdict"] == "pass" and ok["k"] == 6 and ok["between_run_sd"] == pytest.approx(0.03)
    assert ok["se"] == pytest.approx(0.03 / np.sqrt(6)) and ok["df"] == 5 and ok["confidence"] == pytest.approx(0.90)
    c = V.t_ppf(0.95, 5)
    assert ok["interval"] == [pytest.approx(-c * ok["se"]), pytest.approx(c * ok["se"])]
    assert ok["margin_log"] == [pytest.approx(np.log(0.9)), pytest.approx(np.log(1.1))]
    bad = V.equivalence_over_runs(_ratios(0.15 + 0.03 * z))
    assert bad["verdict"] == "fail" and bad["mean_log_ratio"] == pytest.approx(0.15)
    noisy = V.equivalence_over_runs(_ratios(0.15 * z))  # unbiased but too spread out to show equivalence
    assert noisy["verdict"] == "fail"


def test_oc_monotone():
    z = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
    r = V.equivalence_over_runs(_ratios(0.04 * (z - z.mean()) / z.std(ddof=1)))
    oc = r["oc"]
    assert list(oc) == ["0.85", "0.90", "0.95", "1.00", "1.05", "1.10", "1.15"]
    p = [oc[k] for k in oc]
    assert all(0.0 <= x <= 1.0 for x in p)
    assert p[0] <= p[1] <= p[2] <= p[3] and p[3] >= p[4] >= p[5] >= p[6]
    assert p[3] > 0.8 and p[0] < 0.05 and p[6] < 0.05


def _paired_doc(gpu_ratios):
    return {"model": S.PRIMARY_MODEL, "gpus": {g: {"validation": [
        {"protocol": "B1.8a", "load": 0.5, "ok": None, "ok_point": False, "duration_s": S.B18A_PHASE_S,
         "where": {"fixed": {"container_ids": [f"c{i}"], "regions": ["us-west"]}},
         "paired": {"log_ratio": x, "excluded": False}} for i, x in enumerate(xs)]}
        for g, xs in gpu_ratios.items()}}


def test_gpu_verdict_none_never_aborts(tmp_path):
    item = P.Item("validate", "T4", S.PRIMARY_MODEL)
    path = tmp_path / f"{S.PRIMARY_MODEL}.json"
    doc = _paired_doc({"T4": [0.5, 0.6], "L4": [0.5, 0.6]})  # far outside the margin, but k = 2: not testable
    assert V.gpu_verdicts(doc) == {"T4": None, "L4": None}
    path.write_text(json.dumps(doc))
    runner.post_checks(item, tmp_path)  # None never aborts
    legacy = {"gpus": {"T4": {"validation": [{"ok": False}] * 4}, "L4": {"validation": [{"ok": False}] * 4}}}
    assert V.gpu_verdicts(legacy) == {"T4": None, "L4": None}  # runs without a paired result are not decided here
    three = _paired_doc({"T4": [0.0, 0.01, -0.01], "L4": [0.3, 0.32, 0.31]})
    assert V.gpu_verdicts(three) == {"T4": None, "L4": False}  # T4 pending below its planned k; L4 NONEQUIV
    assert V.gpu_verdicts(three, V.condition_verdicts(three, {"T4": 3, "L4": 3})) == {"T4": True, "L4": False}
    path.write_text(json.dumps(_paired_doc({"T4": [0.3, 0.32, 0.31], "L4": [0.3, 0.32, 0.31]})))
    with pytest.raises(runner.A.AbortRule):
        runner.post_checks(item, tmp_path)  # two GPUs NONEQUIV: the abort rule fires


def test_dry_runs_use_temp_ledger(monkeypatch, tmp_path):
    from modal_profiling import run_plan

    full = tmp_path / "full.json"
    full.write_text(json.dumps({"total_usd": S.TOTAL_CAP_USD - 0.01, "sessions": []}))
    monkeypatch.setattr(runner, "LEDGER_PATH", full)
    assert runner.ledger_total() == pytest.approx(S.TOTAL_CAP_USD - 0.01)  # the path is read at call time, not bound as a default
    with pytest.raises(P.BudgetExceeded):
        run_plan.main(["--pilot", "--budget-usd", "6", "--dry-run"])
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "absent.json")
    assert run_plan.main(["--pilot", "--budget-usd", "6", "--dry-run"]) == 0


def test_b18_report_reads_ok_point():
    e = {**_entry(), "pinned_region": "us-west", "ok": None, "ok_point": False}
    rep = V.b18_report({"gpus": {"T4": {"validation": [e]}}})
    assert rep["conditions"][0]["ok_point"] is False and rep["old_point_rule"]["failed_gpus"] == ["T4"]


def _cond_doc(spec, protocol="B1.8a"):
    """spec: {gpu: [(container id, load, log ratio), ...]}; one entry per (host, load), region us-west.
    protocol None: legacy entries (no stamp)."""
    stamp = {"protocol": protocol, "duration_s": S.B18A_PHASE_S} if protocol else {}
    return {"model": S.PRIMARY_MODEL, "gpus": {g: {"validation": [
        {**stamp, "load": load, "ok": None, "pinned_region": "us-west",
         "where": {"fixed": {"container_ids": [cid], "regions": ["us-west"]}},
         "paired": {"log_ratio": x, "excluded": False}} for cid, load, x in rows]} for g, rows in spec.items()}}


def test_conditions_group_by_load_and_host():
    two_runs = _cond_doc({"T4": [(c, load, 0.0) for c in ("h1", "h2") for load in (0.5, 0.8)]})
    cv = V.condition_verdicts(two_runs)
    assert sorted(cv) == ["T4 load=0.5", "T4 load=0.8"]
    assert all(c["verdict"] == "not_testable" and c["k"] == 2 for c in cv.values())  # 2 runs x 2 loads: not k = 4
    assert V.gpu_verdicts(two_runs) == {"T4": None}
    hosts = [(f"h{i}", 0.002 * (i - 4.5)) for i in range(10)]  # 10 hosts, -15% at load 0.5 and +15% at load 0.8
    opposite = _cond_doc({"T4": [(c, load, (-0.15 if load == 0.5 else 0.15) + d) for c, d in hosts for load in (0.5, 0.8)]})
    assert V.equivalence_over_runs([{"log_ratio": e["paired"]["log_ratio"]} for e in
                                    opposite["gpus"]["T4"]["validation"]])["verdict"] == "pass"  # pooled k = 20 would pass
    assert {c["verdict"] for c in V.condition_verdicts(opposite).values()} == {"fail"}
    assert V.gpu_verdicts(opposite) == {"T4": False}  # both conditions NONEQUIV
    reused = _cond_doc({"T4": [("h1", 0.5, 0.0), ("h1", 0.5, 0.04), ("h2", 0.5, 0.01), ("h3", 0.5, -0.01)]})
    c = V.condition_verdicts(reused)["T4 load=0.5"]
    assert c["k"] == 3 and c["hosts"] == ["h1", "h2", "h3"] and c["mean_log_ratio"] == pytest.approx((0.02 + 0.01 - 0.01) / 3)  # h1 averaged to 0.02
    mixed = _cond_doc({"T4": [(c, 0.5, 0.0) for c in ("h1", "h2", "h3")] + [(c, 0.8, 0.0) for c in ("h1", "h2")]})
    assert V.gpu_verdicts(mixed) == {"T4": None}  # one condition passes, one is not testable


def test_latest_run_analysis_error_or_exclusion_stops_the_plan(tmp_path, capsys):
    """Legacy (unstamped) runs keep the old stop; a B1.8a run's single error or exclusion is replaced once instead."""
    item = P.Item("validate", "T4", S.PRIMARY_MODEL)
    path = tmp_path / f"{S.PRIMARY_MODEL}.json"
    rows = {"T4": [(c, load, 0.0) for c in ("h1", "h2") for load in S.VALIDATION_LOADS]}
    path.write_text(json.dumps(_cond_doc(rows)))
    runner.post_checks(item, tmp_path)
    out = capsys.readouterr().out
    assert "T4 load=0.5" in out and "PENDING" in out and "not_testable" in out and "excluded_reasons" in out
    for proto in (None, "B1.8a"):
        doc = _cond_doc(rows, protocol=proto)
        err = json.loads(json.dumps(doc))
        err["gpus"]["T4"]["validation"][-1] = {**({"protocol": proto} if proto else {}), "load": 0.8, "ok": None,
                                               "b18_error": "ValueError('boom')"}
        path.write_text(json.dumps(err))
        exc = json.loads(json.dumps(doc))
        exc["gpus"]["T4"]["validation"][-1]["paired"] = (  # legacy entries keep their free text; B1.8a: a registered cause
            {"excluded": True, "reason": "FIFO reconstruction infeasible by 9 ms"} if proto is None else
            {"excluded": True, "reason": "fifo", "detail": "FIFO reconstruction infeasible by 9 ms"})
        if proto is None:
            with pytest.raises(runner.A.AbortRule, match="B1.8 analysis failed"):
                runner.post_checks(item, tmp_path)
            path.write_text(json.dumps(exc))
            with pytest.raises(runner.A.AbortRule, match="FIFO"):
                runner.post_checks(item, tmp_path)
        else:
            runner.post_checks(item, tmp_path)  # one error: no stop
            path.write_text(json.dumps(exc))
            runner.post_checks(item, tmp_path)  # one exclusion: no stop
    old = _cond_doc(rows, protocol=None)
    old["gpus"]["T4"]["validation"][0]["b18_error"] = "old"  # an earlier run's error is evidence, not the latest run
    path.write_text(json.dumps(old))
    runner.post_checks(item, tmp_path)


def test_validation_run_seed_varies_per_run():
    assert V.next_run([]) == (0, derive_seed("validate", "run", 0))
    legacy = [{"seed": 7, "load": 0.5}, {"seed": 7, "load": 0.8}]
    assert V.next_run(legacy) == (0, derive_seed("validate", "run", 0))  # old entries keep seed 7 and no run_index
    assert V.next_run(legacy + [{"run_index": 0}, {"run_index": 0}])[0] == 1
    assert V.next_run([{"run_index": 3}]) == (4, derive_seed("validate", "run", 4))
    val = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    assert "V.next_run(" in val and '"run_index"' in val and "seed: int = -1" in val



# ------------------------------------------------------------------ B1.8a condition states (validation prerequisites Task 2)
def _b18a_entry(i, load, x, region="us-west", se=0.02, **kw):
    """One B1.8a load phase of container i: protocol stamp, recorded host and region, a paired log ratio."""
    return {"protocol": "B1.8a", "load": load, "ok": None, "container_index": i, "pinned_region": "us-west",
            "duration_s": S.B18A_PHASE_S, "where": {"fixed": {"container_ids": [f"c{i}"], "regions": [region]}},
            "paired": {"log_ratio": float(x), "se": se, "excluded": False}, **kw}


def _b18a_doc(spec):
    """spec: {gpu: [(container index, load, log ratio[, region]), ...]}."""
    return {"model": S.PRIMARY_MODEL, "gpus": {g: {"validation": [_b18a_entry(*row) for row in rows]}
                                               for g, rows in spec.items()}}


def _z(k):
    z = np.linspace(-1, 1, k)
    return (z - z.mean()) / z.std(ddof=1)  # mean 0, SD 1 exactly


def test_b18a_constants():
    from analysis import validation_power as vp

    assert S.B18A_ALPHA == 0.0294 == vp.POTVIN_B_ALPHA and S.B18A_REGION == "us-west" and S.B18A_PROTOCOL == "B1.8a"
    assert S.B18A_REASONS == ("did_not_start", "wrong_gpu", "loadgen_error", "incomplete_trace", "fifo", "region",
                              "schedule_timeout", "count_mismatch", "clock", "container_change")
    # count_mismatch: deviation 2026-12-26; clock and container_change: addendum 3 (exact attribution)
    pj = json.loads((ROOT / "data" / "v2" / "validation_power.json").read_text())["variants"]["L10_potvinB"]
    assert pj["alpha"] == S.B18A_ALPHA and V.planned_containers() == pj["summary"]["m10"]["k"]
    assert V.planned_containers() == {"T4": 13, "L4": 6, "A10": 5, "L40S": 4, "A100-40GB": 4}


def test_pending_never_aborts(tmp_path):
    """An exact simulator at 3 containers per GPU, between-host SD 0.08: the TOST has not passed, nothing is decided."""
    rng = np.random.default_rng(0)
    gpus = ("T4", "L4", "A10", "L40S")
    doc = _b18a_doc({g: [(i, ld, rng.normal(0.0, 0.08)) for i in range(3) for ld in S.VALIDATION_LOADS] for g in gpus})
    cv = V.condition_verdicts(doc)
    assert len(cv) == 8 and all(c["k"] == 3 for c in cv.values())
    for g in gpus:  # no GPU's TOST passes yet (the old rule, fail at any k >= 3, aborted here)
        assert not all(c["verdict"] == "pass" for c in cv.values() if c["gpu"] == g)
    assert "pass" in {c["verdict"] for c in cv.values()}  # an interim pass by chance is not decided either
    assert {c["state"] for c in cv.values()} == {"PENDING"} and not any(c["awaiting_topup"] for c in cv.values())
    assert V.gpu_verdicts(doc, cv) == {g: None for g in gpus}
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(doc))
    runner.post_checks(P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us-west"), tmp_path)  # does not raise


def test_nonequiv_two_gpus_aborts(tmp_path):
    item = P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us-west")
    off = [(i, ld, 0.30 + 0.01 * i) for i in range(3) for ld in S.VALIDATION_LOADS]  # 90% interval wholly above ln 1.10
    good = [(i, ld, 0.01 * (i - 1)) for i in range(3) for ld in S.VALIDATION_LOADS]
    one = _b18a_doc({"T4": off, "L4": good})
    cv = V.condition_verdicts(one)
    assert {c["state"] for k, c in cv.items() if k.startswith("T4")} == {"NONEQUIV"}
    assert all(c["noneq_interval"][0] > np.log(1.10) for k, c in cv.items() if k.startswith("T4"))
    assert V.gpu_verdicts(one, cv) == {"T4": False, "L4": None}
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(one))
    runner.post_checks(item, tmp_path)  # one NONEQUIV GPU: no abort
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(_b18a_doc({"T4": off, "L4": off, "A10": good})))
    with pytest.raises(runner.A.AbortRule, match="NONEQUIV"):
        runner.post_checks(item, tmp_path)


def test_pass_at_planned_k_uses_0294():
    k, sd = 4, 0.02
    st = V.condition_state(_ratios(sd * _z(k)), planned_k=k, topped_up=False)
    assert st["state"] == "PASS" and st["alpha"] == 0.0294 and st["confidence"] == pytest.approx(0.9412)
    se = sd / np.sqrt(k)
    assert st["interval"][1] - st["interval"][0] == pytest.approx(2 * V.t_ppf(1 - 0.0294, k - 1) * se)
    assert st["noneq_interval"][1] - st["noneq_interval"][0] == pytest.approx(2 * V.t_ppf(0.95, k - 1) * se)
    assert V.condition_state(_ratios(sd * _z(k)), planned_k=k + 1, topped_up=False)["state"] == "PENDING"  # below plan
    # inside the margin at the 90% level, not at the 94.12% level: not PASS; too noisy for the first look to be final
    mid = V.condition_state(_ratios(0.075 * _z(k)), planned_k=k, topped_up=False)
    assert V.equivalence_over_runs(_ratios(0.075 * _z(k)))["verdict"] == "pass" and mid["verdict"] == "fail"
    assert mid["state"] == "PENDING" and mid["awaiting_topup"] and mid["power_at_sd"] < V.B18A_TARGET


def test_fail_after_topup():
    k = 4
    st = V.condition_state(_ratios(0.075 * _z(k)), planned_k=k, topped_up=True)
    assert st["state"] == "FAIL" and st["state_reason"] == "equivalence not demonstrated" and not st["awaiting_topup"]
    assert V.condition_state(_ratios(0.02 * _z(k)), planned_k=k, topped_up=True)["state"] == "PASS"
    # Potvin B: not PASS at the planned k, yet already powered at the observed SD, so the first look is final
    tight = V.condition_state(_ratios(0.09 + 0.01 * _z(k)), planned_k=k, topped_up=False)
    assert tight["verdict"] == "fail" and tight["power_at_sd"] >= V.B18A_TARGET
    assert tight["state"] == "FAIL" and tight["state_reason"] == "equivalence not demonstrated"
    assert V.condition_state(_ratios([0.0, 0.01]), planned_k=k, topped_up=True)["state"] == "FAIL"  # not testable


def test_non_uswest_is_excluded_not_a_condition():
    rows = [(i, ld, 0.01 * (i - 1)) for i in range(3) for ld in S.VALIDATION_LOADS]
    rows += [(3, ld, 0.0, "ap-southeast") for ld in S.VALIDATION_LOADS]
    doc = _b18a_doc({"T4": rows})
    doc["gpus"]["T4"]["validation"].append({"load": 0.5, "ok": None, "seed": 7, "pinned_region": "us-west",
                                            "paired": {"log_ratio": 0.5, "excluded": False}})  # legacy: never counted
    cv = V.condition_verdicts(doc)
    assert sorted(cv) == ["T4 load=0.5", "T4 load=0.8"]
    for c in cv.values():
        assert c["k"] == 3 and c["n_excluded"] == 1 and c["excluded_reasons"] == ["region"]
        assert c["mean_log_ratio"] == pytest.approx(0.0)
    assert "region" in S.B18A_REASONS


def _err_entry(i, load):
    return {"protocol": "B1.8a", "load": load, "ok": None, "container_index": i, "pinned_region": "us-west",
            "duration_s": S.B18A_PHASE_S, "where": {"fixed": {"container_ids": [f"c{i}"], "regions": ["us-west"]}},
            "b18_error": "ValueError('boom')"}


def test_second_analysis_error_stops(tmp_path):
    first = [{**_err_entry(0, ld), "gpu": "T4"} for ld in S.VALIDATION_LOADS]  # one container, both loads
    runner.A.check_analysis_errors(first)  # one container with an analysis error: replaced once, no stop
    repl = {**_err_entry(13, 0.5), "gpu": "T4"}  # its replacement (index planned k + 0) errors too
    with pytest.raises(runner.A.AbortRule, match="analysis error"):
        runner.A.check_analysis_errors(first + [repl])
    item = P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us-west")
    path = tmp_path / f"{S.PRIMARY_MODEL}.json"
    doc = _b18a_doc({"T4": [(i, ld, 0.0) for i in range(1, 3) for ld in S.VALIDATION_LOADS]})
    doc["gpus"]["T4"]["validation"] += [_err_entry(0, ld) for ld in S.VALIDATION_LOADS]
    path.write_text(json.dumps(doc))
    runner.post_checks(item, tmp_path)  # the latest run's single analysis error is not a stop under B1.8a
    assert V.STOP_KEY not in json.loads(path.read_text())
    doc["gpus"]["L4"] = {"validation": [_err_entry(0, 0.5)]}  # a second container, on another GPU
    path.write_text(json.dumps(doc))
    with pytest.raises(runner.A.AbortRule, match="analysis error"):
        runner.post_checks(item, tmp_path)
    stop = json.loads(path.read_text())[V.STOP_KEY]
    assert stop["reason"] == "analysis_errors" and stop["containers"] == [["T4", 0], ["L4", 0]]


def test_error_stop_marks_short_conditions_not_passed():
    pk = V.planned_containers()
    doc = _b18a_doc({"T4": [(i, ld, 0.0) for i in range(3) for ld in S.VALIDATION_LOADS],
                     "L4": [(i, ld, 0.01 * z) for i, z in enumerate(_z(pk["L4"])) for ld in S.VALIDATION_LOADS]})
    assert V.gpu_verdicts(doc) == {"T4": None, "L4": True}
    doc[V.STOP_KEY] = {"reason": "analysis_errors", "containers": [["T4", 0], ["L4", 0]]}
    cv = V.condition_verdicts(doc)
    t4 = [c for c in cv.values() if c["gpu"] == "T4"]
    assert len(t4) == 2 and all(c["state"] == "FAIL" and c["state_reason"] == "stopped_short" for c in t4)
    assert {c["state"] for c in cv.values() if c["gpu"] == "L4"} == {"PASS"}  # at its planned k: decided as usual
    assert sorted(cv) == sorted(f"{g} load={ld}" for g in pk for ld in S.VALIDATION_LOADS)  # never-run GPUs too
    assert V.gpu_verdicts(doc, cv) == {"T4": False, "L4": True, "A10": False, "L40S": False, "A100-40GB": False}


def test_first_look_is_decided_per_gpu():
    """As in analysis/two_stage_sim.py: the first look is final only if every load of the GPU is powered at the GPU's
    re-estimated between-host SD (the larger over its loads); otherwise its not-PASS conditions await the top-up."""
    k, z = 4, _z(4)
    tight = [(i, 0.5, 0.09 + 0.01 * z[i]) for i in range(k)]  # offset, not PASS, powered on its own
    noisy = [(i, 0.8, 0.075 * z[i]) for i in range(k)]
    alone = V.condition_state([{"log_ratio": x, "se": 0.02} for _, _, x in tight], k, False)
    assert alone["state"] == "FAIL" and alone["power_at_sd"] >= V.B18A_TARGET
    cv = V.condition_verdicts(_b18a_doc({"T4": tight + noisy}), {"T4": k})
    assert cv["T4 load=0.5"]["state"] == "PENDING" and cv["T4 load=0.5"]["awaiting_topup"]
    assert cv["T4 load=0.8"]["state"] == "PENDING" and cv["T4 load=0.8"]["awaiting_topup"]
    both = V.condition_verdicts(_b18a_doc({"T4": tight + [(i, 0.8, x) for i, _, x in tight]}), {"T4": k})
    assert {c["state"] for c in both.values()} == {"FAIL"}
    only = V.condition_verdicts(_b18a_doc({"T4": tight}), {"T4": k})  # the other load not yet at its planned k
    assert only["T4 load=0.5"]["state"] == "PENDING"


def test_nonequiv_is_terminal(tmp_path):
    """NONEQUIV at k = 3, then ten containers near -0.03 bring the 94.12% interval inside the margin by T4's planned
    k = 13: the condition stays NONEQUIV (the reviewer's probe), and its GPU still counts toward the 2-GPU abort."""
    xs = [0.12, 0.125, 0.13] + [-0.03 + 0.005 * (i - 4.5) for i in range(10)]
    st = V.condition_state(_ratios(xs), planned_k=13, topped_up=False)
    assert V.equivalence_over_runs(_ratios(xs), alpha=S.B18A_ALPHA)["verdict"] == "pass"  # PASS if judged on all 13
    assert st["state"] == "NONEQUIV" and st["noneq_at_k"] == 3 and st["noneq_interval"][0] > np.log(1.10)
    assert V.condition_state(_ratios(xs), planned_k=13, topped_up=True)["state"] == "NONEQUIV"
    assert V.condition_state(_ratios(xs[3:]), planned_k=10, topped_up=False)["noneq_at_k"] is None
    # run order is container_index, not the stored order: the same entries appended in reverse still hit at k = 3
    rows = [(i, ld, x) for i, x in enumerate(xs) for ld in S.VALIDATION_LOADS]
    doc = _b18a_doc({"T4": rows[::-1], "L4": rows})
    cv = V.condition_verdicts(doc)
    assert all(c["state"] == "NONEQUIV" and c["noneq_at_k"] == 3 for c in cv.values())
    assert cv["T4 load=0.5"]["hosts"][:3] == ["c0", "c1", "c2"]
    assert V.gpu_verdicts(doc, cv) == {"T4": False, "L4": False}
    unindexed = json.loads(json.dumps(doc))
    for g in unindexed["gpus"].values():
        for e in g["validation"]:
            del e["container_index"]
    ucv = V.condition_verdicts(unindexed)  # stored order: T4 was stored reversed, so its first prefixes are in range
    assert ucv["T4 load=0.5"]["noneq_at_k"] is None and ucv["L4 load=0.5"]["noneq_at_k"] == 3
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(doc))
    with pytest.raises(runner.A.AbortRule, match="NONEQUIV"):
        runner.post_checks(P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us-west"), tmp_path)


# ------------------------------------------------------------------ B1.8a seeds, legacy, usable containers (prerequisites Task 3)
def test_legacy_entries_never_pool():
    """Seed-7 entries and 120 s entries without `protocol` stay readable by b18_report, byte for byte, and never enter
    a B1.8a condition; B1.8a entries never enter b18_report's pooled family."""
    seed7 = [{**_entry(rate=3.0), "load": ld, "pinned_region": "us-west", "ok": None, "ok_point": True,
              "paired": {"log_ratio": 0.4, "excluded": False}} for ld in S.VALIDATION_LOADS]
    run120 = [{**_entry(rate=3.0, seed=derive_seed("validate", "run", 0)), "load": ld, "duration_s": 120.0,
               "run_index": 0, "pinned_region": "us-west", "ok": None, "ok_point": False,
               "where": {"fixed": {"container_ids": ["old"], "regions": ["us-west"]}},
               "paired": {"log_ratio": 0.4, "excluded": False}} for ld in S.VALIDATION_LOADS]
    legacy = {"model": S.PRIMARY_MODEL, "gpus": {"T4": {"validation": seed7 + run120}}}
    before = json.dumps(V.b18_report(legacy), sort_keys=True)
    assert len(json.loads(before)["conditions"]) == 4
    assert V.condition_verdicts(legacy) == {} and V.gpu_verdicts(legacy) == {"T4": None}
    mixed = json.loads(json.dumps(legacy))
    mixed["gpus"]["T4"]["validation"] += [{**_entry(rate=3.0, seed=11), **_b18a_entry(i, ld, 0.01 * (i - 1))}
                                          for i in range(3) for ld in S.VALIDATION_LOADS]  # with batches, us-west
    assert json.dumps(V.b18_report(mixed), sort_keys=True) == before
    cv = V.condition_verdicts(mixed, {"T4": 3})
    assert all(c["k"] == 3 and c["hosts"] == ["c0", "c1", "c2"] and c["mean_log_ratio"] == pytest.approx(0.0)
               for c in cv.values())


def test_seeds_distinct_by_gpu_and_load():
    seeds = {}
    for g in S.DEFAULT_GPUS:
        for ld in S.VALIDATION_LOADS:
            for j in range(25):
                arrival, base = V.b18a_seeds(g, ld, j)
                assert arrival == derive_seed(f"validate:r2:{g}:{ld}", "run", j)  # addendum item 9, round tag: addendum 3
                assert base == f"validate:r2:{g}:{ld}:{j}"  # addendum item 8(b): draw i is derive_seed(base, "stability", i)
                assert arrival != derive_seed(f"validate:{g}:{ld}", "run", j)  # never a pilot seed
                seeds[(g, ld, j)] = arrival
    assert len(set(seeds.values())) == len(seeds)  # no two (gpu, load, run_index) share an arrival seed
    assert not set(seeds.values()) & ({derive_seed("validate", "run", j) for j in range(25)} | {7})  # nor a legacy seed
    pit = [derive_seed(V.b18a_seeds(g, ld, j)[1], "stability", i)
           for g in S.DEFAULT_GPUS for ld in S.VALIDATION_LOADS for j in range(3) for i in range(200)]
    assert len(set(pit)) == len(pit) and not set(pit) & {derive_seed("validate", "stability", i) for i in range(200)}
    idx, per_load = V.next_run([{"run_index": 3}], gpu="L4", container_index=7)  # run_index = container_index
    assert idx == 7 and per_load == {ld: V.b18a_seeds("L4", ld, 7) for ld in S.VALIDATION_LOADS}
    assert V.next_run([{"run_index": 3}]) == (4, derive_seed("validate", "run", 4))  # legacy runs keep their rule
    val = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    for k in ('"protocol"', '"container_index"', '"pit_seed_base"', "V.next_run(prior, gpu=GPU, container_index="):
        assert k in val
    body = SRC[SRC.index("def _validation_body"):SRC.index("def _plan()")]
    assert 'spec.get("duration_s", specs.VALIDATION_S)' in body and 'spec["seeds"]' in body


def test_exclusion_at_one_load_drops_the_container():
    """Controller ruling 3: one container is one replicate across its two loads, so an exclusion (or an analysis
    error) at one load also drops its other load; registered causes only, free text in `detail` (ruling 4)."""
    rows = [(i, ld, 0.01 * (i - 1)) for i in range(4) for ld in S.VALIDATION_LOADS]
    doc = _b18a_doc({"T4": rows})
    e = next(x for x in doc["gpus"]["T4"]["validation"] if x["container_index"] == 3 and x["load"] == 0.8)
    e["paired"] = {"excluded": True, "reason": "fifo", "detail": "FIFO reconstruction infeasible by 9 ms"}
    cv = V.condition_verdicts(doc, {"T4": 4})
    for c in cv.values():
        assert c["k"] == 3 and c["n_excluded"] == 1 and c["excluded_reasons"] == ["fifo"]
        assert c["excluded_details"] == ["FIFO reconstruction infeasible by 9 ms"] and c["mean_log_ratio"] == pytest.approx(0)
    err = _b18a_doc({"T4": rows})
    err["gpus"]["T4"]["validation"] = [x for x in err["gpus"]["T4"]["validation"]
                                       if not (x["container_index"] == 3 and x["load"] == 0.5)] + [_err_entry(3, 0.5)]
    assert all(c["k"] == 3 and c["n_excluded"] == 0 for c in V.condition_verdicts(err, {"T4": 4}).values())
    e["paired"]["reason"] = "FIFO reconstruction infeasible by 9 ms"  # a free-text B1.8a reason is refused
    with pytest.raises(ValueError, match="registered"):
        V.condition_verdicts(doc, {"T4": 4})


def test_short_gpu_is_analysed_with_its_usable_containers():
    """B1.8a top-up step 3: once every planned container and its one replacement have run, the GPU is analysed with
    the usable containers it has; below 3 it is not testable."""
    z = _z(4)
    rows = [(i, ld, 0.01 * z[[0, 3, 4, 5].index(i)] if i in (0, 3, 4, 5) else 0.0, "us-west" if i in (0, 3, 4, 5) else "eu-west")
            for i in range(6) for ld in S.VALIDATION_LOADS]  # T4 planned 5: 1 and 2 excluded, replacement 5 usable
    cv = V.condition_verdicts(_b18a_doc({"T4": rows}), {"T4": 5})
    assert {c["state"] for c in cv.values()} == {"PENDING"}  # replacement 6 not run yet
    rows += [(6, ld, 0.0, "eu-west") for ld in S.VALIDATION_LOADS]  # the second replacement is excluded too
    cv = V.condition_verdicts(_b18a_doc({"T4": rows}), {"T4": 5})
    assert {c["state"] for c in cv.values()} == {"PASS"}
    assert all(c["k"] == c["planned_k"] == 4 and c["registered_k"] == 5 and c["replacements_exhausted"] for c in cv.values())
    assert V.gpu_verdicts(_b18a_doc({"T4": rows}), cv) == {"T4": True}


# ------------------------------------------------------------------ Task 5: randomised cross-fitted PIT, AD primary
B18_REPORT_SHA = "8c520e95981b5a23ae69b49de8283a0bba129c624beb19f5be2201cab1a44ef1"  # before Task 5 (HEAD 5fb4200)


def _scalar_poisson(rate, dur, seed):
    """The pre-Task-5 poisson_arrivals loop, kept here as the reference."""
    rng, t, out = np.random.default_rng(seed), 0.0, []
    while True:
        t += rng.exponential(1 / rate)
        if t >= dur:
            return out
        out.append(t)


def test_poisson_arrivals_equal_the_scalar_loop(monkeypatch):
    rng = np.random.default_rng(5)
    for s in range(40):
        rate, dur = float(rng.uniform(0.5, 40)), float(rng.choice([60.0, 120.0, 660.0]))
        assert V.poisson_arrivals(rate, dur, s) == _scalar_poisson(rate, dur, s)
    monkeypatch.setattr(V, "_ARRIVAL_CHUNK", 7)  # several chunks: the running sum continues across them exactly
    assert V.poisson_arrivals(9.0, 120.0, 3) == _scalar_poisson(9.0, 120.0, 3)
    assert V.poisson_arrivals(9.0, 0.0, 3) == []


def test_simulate_many_equals_simulate():
    rng = np.random.default_rng(8)
    table = V.host_table(FAST, 30.0)
    for trial in range(6):
        rate = float(rng.uniform(5, 120))
        arrs = [np.asarray(V.poisson_arrivals(rate, 60.0, int(rng.integers(1 << 30)))) for _ in range(4)] + [np.array([])]
        jit = [rng.normal(0, 3.0, len(a) + 3) for a in arrs]
        many = V.simulate_many(arrs, table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, 2.5, jit)
        plain = V.simulate_many(arrs, table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, 2.5)
        for a, j, m, p in zip(arrs, jit, many, plain):
            assert np.array_equal(m, V.simulate(list(a), table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, 2.5, j))
            assert np.array_equal(p, V.simulate(list(a), table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, 2.5))


def test_ad_matches_reference_values():
    import math

    assert V.anderson_darling_uniform([0.5]) == pytest.approx(-1 + 2 * math.log(2), abs=1e-9)
    # n = 2: A^2 = -2 - [1 (ln .25 + ln(1 - .75)) + 3 (ln .75 + ln(1 - .25))] / 2 = -2 - ln .25 - 3 ln .75
    assert V.anderson_darling_uniform([0.75, 0.25]) == pytest.approx(-2 - math.log(0.25) - 3 * math.log(0.75), abs=1e-9)
    # n = 6, term by term with the textbook formula: 2.9185998809480864
    assert V.anderson_darling_uniform([0.97, 0.02, 0.5, 0.03, 0.98, 0.05]) == pytest.approx(2.9185998809480864, abs=1e-9)
    assert V.anderson_darling_uniform([0.0, 0.5]) == float("inf") == V.anderson_darling_uniform([0.5, 1.0])
    assert V.AD_TEXTBOOK_CRITICAL == 2.492  # Stephens (1974), case 0, 5%
    with pytest.raises(ValueError):
        V.anderson_darling_uniform([])


def test_jitter_block_length_rule():
    rng = np.random.default_rng(3)
    assert V.jitter_block_len(rng.normal(size=2000)) == 1  # lag-1 ACF already below 2 / sqrt(n)
    x = np.zeros(4000)
    for t in range(1, len(x)):
        x[t] = 0.6 * x[t - 1] + rng.normal()
    b = V.jitter_block_len(x)  # AR(1) 0.6: the ACF 0.6^k falls below 2/sqrt(4000) = 0.032 at k = 7
    assert 5 <= b <= 9
    assert V.jitter_block_len(np.cumsum(rng.normal(size=3000))) == V.PIT_BLOCK_MAX == 50  # capped
    assert V.jitter_block_len(np.zeros(40)) == 1 and V.jitter_block_len(np.array([1.0, 2.0])) == 1
    blocks = V.block_jitter(np.arange(100.0), 1000, np.random.default_rng(0), 10)
    assert len(blocks) == 1000 and np.all(np.diff(blocks.reshape(100, 10), axis=1) == 1)  # moving blocks of 10


def _pair(slow=1.0, rate=(20.0, 32.0), seeds=(7, 8), **kw):
    """Load 0.5 and load 0.8 of one container (legacy format: no clock line). slow scales the 0.8 phase's host."""
    a = {**_entry(rate=rate[0], seed=seeds[0], gap=30.0, cal=FAST, o1=10.0, **kw), "load": 0.5}
    b = {**_entry(rate=rate[1], seed=seeds[1], gap=30.0, cal={k: v * slow for k, v in FAST.items()}, o1=10.0, **kw),
         "load": 0.8}
    return a, b


def test_crossfit_uses_other_load():
    a, b = _pair()
    r = V.pit_value(a, other=b, seed_base="t5")
    t, lat, _ = V.measured_requests(a, V.run_trace(a)[0])
    assert r["calibration"] == "crossfit" and not r["excluded"] and 0 < r["pit"] < 1
    assert r["measured_p95_ms"] == V.p95(lat[t >= 60.0])  # this load is scored ...
    assert r["jitter_n"] == len(V._inrun_jitter(b, 60.0))  # ... with the other load's residuals
    assert r["pit"] == pytest.approx((r["rank"] + r["v"] * (r["ties"] + 1)) / 201)
    slow_a, slow_b = _pair(slow=1.4)  # the other load's host 40% slower: every draw above the measured p95
    assert V.pit_value(slow_a, other=slow_b, seed_base="t5")["pit"] < 1 / 201
    fast_a, fast_b = _pair(slow=0.6)
    assert V.pit_value(fast_a, other=fast_b, seed_base="t5")["pit"] > 200 / 201
    assert V.pit_value(slow_b, other=slow_a, seed_base="t5")["pit"] > 200 / 201  # and the reverse direction
    miss = V.pit_value(a, seed_base="t5")  # no other load: excluded with a registered cause
    assert miss["excluded"] and miss["reason"] == "incomplete_trace" in S.B18A_REASONS and miss["pit"] is None
    assert "0.5" in miss["detail"] and "cross-fit" in miss["detail"]
    with pytest.raises(ValueError):
        V.pit_value(a, other=b, calibration="sweep")


def test_startup_fit_chooses_additive_or_affine_by_leave_one_size_out():
    inrun = {1: 20.0, 2: 25.0, 4: 35.0}
    add = V.startup_fit({str(b): v + 10.0 for b, v in inrun.items()} | {"8": 65.0}, inrun)  # a fixed cost per shape
    assert add["form"] == "additive" and add["loo_rmse"]["additive"] == 0.0 and add["a_ms"] == 10.0
    assert add["beta"] == 1.0 and not add["flag"] and add["sizes"] == [1, 2, 4]
    aff = V.startup_fit({str(b): 5.0 + 1.2 * v for b, v in inrun.items()}, inrun)
    assert aff["form"] == "affine" and aff["loo_rmse"]["affine"] < 1e-12 < aff["loo_rmse"]["additive"]
    assert aff["a_ms"] == pytest.approx(5.0) and aff["beta"] == pytest.approx(1.2)
    two = V.startup_fit({"1": 31.0, "2": 36.0}, inrun)  # 2 shared sizes: the affine form cannot be scored
    assert two["form"] == "additive" and two["loo_rmse"]["affine"] is None and two["a_ms"] == 11.0
    only_affine = V.startup_fit({"1": 3, "2": 5, "4": 30}, {1: 2, 2: 4, 4: 8})  # the additive LOO is degenerate
    assert only_affine["loo_rmse"]["additive"] is None and only_affine["loo_rmse"]["affine"] is not None
    assert only_affine["form"] == "affine"
    one = V.startup_fit({"1": 31.0, "8": 70.0}, inrun)
    assert one["flag"] and one["form"] is None and "need 2" in one["reason"]
    bad = V.startup_fit({"1": 31.0, "2": 36.0, "16": 5.0}, inrun)  # a = 11 ms above the 16 timing: no rescale
    assert bad["flag"] and "non-positive" in bad["reason"]


def test_crossfit_maps_the_startup_timings_to_inrun_speed():
    """Cross-fitting uses the calibrating phase's in-run medians wherever they exist and maps its start-up timings to
    in-run speed elsewhere: a start-up 12 ms slow per shape gives back the same table; no fit: raw and flagged."""
    import copy

    a, b = _pair()
    ref = V.crossfit_calibration(b)
    slow = copy.deepcopy(b)
    slow["host"]["cal_ms"] = {k: v + 12.0 for k, v in b["host"]["cal_ms"].items()}
    got = V.crossfit_calibration(slow)
    assert not got["startup_scale_flag"] and got["startup_fit"]["sizes"] == [1, 2, 4]
    assert got["startup_fit"]["a_ms"] == pytest.approx(ref["startup_fit"]["a_ms"] + 12.0, abs=0.05)
    assert {8, 16} <= set(got["cal_ms"]) and got["cal_ms"] == pytest.approx(ref["cal_ms"], rel=2e-3)
    inrun = V.inrun_handler_table(b)
    assert all(got["cal_ms"][k] == v for k, v in inrun.items())  # in-run timings first
    none = copy.deepcopy(b)
    none["host"]["cal_ms"] = {"8": 55.0 * 1.15, "16": 95.0 * 1.15}  # no size in the in-run table
    nc = V.crossfit_calibration(none)
    assert nc["startup_scale_flag"] and nc["startup_fit"]["form"] is None and nc["cal_ms"][16] == pytest.approx(95.0 * 1.15)
    r = V.pit_value(a, other=none, seed_base="t5")
    assert r["startup_scale_flag"] is True and r["startup_fit"]["flag"]


def test_simulate_many_takes_one_table_per_trace():
    arrs = [V.poisson_arrivals(20.0, 60.0, s) for s in (1, 2)]
    tabs = [V.host_table(FAST, 30.0), V.host_table({k: v * 1.3 for k, v in FAST.items()}, 30.0)]
    got = V.simulate_many([np.asarray(a) for a in arrs], tabs, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, 3.0)
    for a, t, g in zip(arrs, tabs, got):
        assert np.array_equal(g, np.asarray(V.simulate(a, t, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, 3.0)))


def test_pit_draws_carry_the_drift_law():
    """Each PIT draw scales the cross-fitted handler times by exp(+-d), d ~ N(mu, s^2) of the other containers: + when
    the lower load calibrates the higher. s = 0 is a plain rescale; a flagged law is no drift."""
    a, b = _pair()
    ca, cb = V.crossfit_calibration(a), V.crossfit_calibration(b)
    law = {"mu": 0.05, "s": 0.0, "n": 5, "flag": False}
    up = V.pit_from_calibration(b, ca, seed_base="t5", drift=law)  # 0.5 calibrates 0.8: times exp(+0.05)
    assert up["pit"] == V.pit_from_calibration(b, {**ca, "cal_ms": {k: v * np.exp(0.05) for k, v in ca["cal_ms"].items()}},
                                               seed_base="t5")["pit"]
    down = V.pit_from_calibration(a, cb, seed_base="t5", drift=law)  # 0.8 calibrates 0.5: times exp(-0.05)
    assert down["pit"] == V.pit_from_calibration(a, {**cb, "cal_ms": {k: v * np.exp(-0.05) for k, v in cb["cal_ms"].items()}},
                                                 seed_base="t5")["pit"]
    flagged = {"mu": None, "s": None, "n": 2, "flag": True}
    plain = V.pit_from_calibration(b, ca, seed_base="t5")
    assert V.pit_from_calibration(b, ca, seed_base="t5", drift=flagged)["pit"] == plain["pit"]
    wide = {"mu": 0.0, "s": 0.05, "n": 5, "flag": False}
    w1, w2 = (V.pit_from_calibration(b, ca, seed_base="t5", drift=wide) for _ in range(2))
    assert w1 == w2 and w1["draw_p95_ms"] != plain["draw_p95_ms"] and w1["drift"] == wide
    assert V.pit_value(b, other=a, seed_base="t5", drift=law)["pit"] == up["pit"]


def test_drift_law_and_container_drift():
    assert V.drift_law([0.01, None, 0.02]) == {"mu": None, "s": None, "n": 2, "flag": True}
    law = V.drift_law([0.01, 0.02, 0.03])
    assert law["mu"] == pytest.approx(0.02) and law["s"] == pytest.approx(0.01) and law["n"] == 3 and not law["flag"]
    a, b = _pair(slow=1.1)
    d = V.container_drift([b, a])
    assert d == pytest.approx(np.log(1.1), abs=0.01)
    b2 = dict(b, host={"cal_ms": {k: v * 3 for k, v in b["host"]["cal_ms"].items()}})
    assert V.container_drift([a, b2]) == d  # in-run timings only, never start-up
    pd = V.phase_drift([[a, b], [a, b2], [a, b]])
    assert pd["n_containers"] == 3 and pd["mu_hat"] == pytest.approx(d) and pd["s_hat"] == pytest.approx(0.0, abs=1e-12)


def test_crossfit_other_must_be_the_same_containers_other_load():
    a, b = _pair()
    with pytest.raises(ValueError, match="same container"):
        V.pit_value(a, other=dict(b, load=0.5), seed_base="t5")  # the same load
    with pytest.raises(ValueError, match="same container"):
        V.pit_value(dict(a, container_index=0), other=dict(b, container_index=1), seed_base="t5")


def test_inrun_pit_is_the_legacy_rule():
    """calibration="inrun" (and "startup") keep the B1.8 PIT: the plain share, i.i.d. jitter, seeds "validate"."""
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0, jitter_sd=3.0)
    r = V.pit_value(e, calibration="inrun")
    assert set(r) == {"pit", "warmup_s", "n_draws", "jitter_n", "jitter_sd_ms", "draw_p95_ms"}
    assert r["pit"] * 200 == pytest.approx(round(r["pit"] * 200))  # r / M, not randomised
    st = V.pit_value(e, calibration="startup")
    assert set(st) == set(r) and st["pit"] * 200 == pytest.approx(round(st["pit"] * 200))


def test_legacy_b18_report_byte_for_byte():
    import hashlib

    doc = json.loads((ROOT / "data" / "measured" / "bge-reranker-v2-m3.json").read_text())
    rep = V.b18_report(doc)
    assert hashlib.sha256(json.dumps(rep, sort_keys=True).encode()).hexdigest() == B18_REPORT_SHA
    assert rep["family"] == {"n": 4, "D": 0.37, "p": pytest.approx(0.53647528), "alpha": 0.05, "ok": True}


def test_pit_seed_base_wiring(monkeypatch):
    """B1.8a: PIT draw i and jitter replication i of the paired ratio use derive_seed(pit_seed_base, "stability", i);
    legacy entries keep the shared base "validate"; a B1.8a record without its base is refused."""
    a, b = (_b18a(x) for x in _pair(with_requests=True))  # stored requests: run_trace draws no arrivals
    base = "validate:T4:0.5:3"
    a["pit_seed_base"], b["pit_seed_base"] = base, "validate:T4:0.8:3"
    arrivals, jit = [], []
    real_arr, real_rng = V._arrivals, V._jitter_rng
    monkeypatch.setattr(V, "_arrivals", lambda rate, dur, s: arrivals.append(s) or real_arr(rate, dur, s))
    monkeypatch.setattr(V, "_jitter_rng", lambda s: jit.append(s) or real_rng(s))
    r = V.pit_value(a, other=b)
    want = [derive_seed(base, "stability", i) for i in range(200)]
    assert arrivals == want and jit == want and r["seed_base"] == base
    assert V.pit_value(a, other=b, seed_base="validate")["pit"] != r["pit"]  # the base matters
    jit.clear()
    p = V.paired_log_ratio(a, n_sim=5, n_boot=20)
    assert jit == want[:5] and p["seed_base"] == base and p["jitter_block"] >= 1
    jit.clear()
    legacy = V.paired_log_ratio(_pair()[0], n_sim=5, n_boot=20)  # legacy: inline "validate" seeds, i.i.d. jitter
    assert jit == [] and "seed_base" not in legacy
    with pytest.raises(ValueError, match="pit_seed_base"):
        V.pit_value({k: v for k, v in a.items() if k != "pit_seed_base"}, other=b)
    with pytest.raises(ValueError, match="pit_seed_base"):
        V.paired_log_ratio({k: v for k, v in a.items() if k != "pit_seed_base"}, n_sim=2, n_boot=10)


def _pit_rows(us):
    return [{"container": c, "load": ld, "pit": u} for c, pair in enumerate(us) for ld, u in zip(S.VALIDATION_LOADS, pair)]


def test_norm_ppf_known_quantiles():
    known = {0.975: 1.959963984540054, 0.95: 1.6448536269514722, 0.9: 1.2815515655446004, 0.3: -0.5244005127080407,
             0.5: 0.0, 0.001: -3.090232306167813, 1e-6: -4.753424308822899, 0.01: -2.3263478740408408}
    got = V.norm_ppf(list(known))
    assert np.all(np.abs(got - np.array(list(known.values()))) < 1e-9)
    p = np.linspace(0.001, 0.999, 999)
    assert np.allclose(V.norm_ppf(p), -V.norm_ppf(1 - p), atol=1e-9, rtol=0)
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError):
            V.norm_ppf([bad])


def test_u_pooled_area():
    assert V.u_pooled_area([0.5]) == pytest.approx(0.25) and V.u_pooled_area([0.25, 0.75]) == pytest.approx(0.125)
    assert V.u_pooled_area(np.linspace(0.0005, 0.9995, 1000)) < 0.001


def _disp_rows(z_by_cond):
    from math import erfc, sqrt

    return [{"gpu": g, "container": f"{g}:{i}", "load": ld, "pit": 0.5 * erfc(-z / sqrt(2))}
            for (g, ld), zs in z_by_cond.items() for i, z in enumerate(zs)]


def test_dispersion_statistic_is_location_free():
    rng = np.random.default_rng(3)
    z = {("T4", 0.5): rng.standard_normal(13), ("T4", 0.8): rng.standard_normal(13), ("L4", 0.5): rng.standard_normal(6)}
    base = V.dispersion_statistic(_disp_rows(z))
    shifted = V.dispersion_statistic(_disp_rows({k: v + c for (k, v), c in zip(z.items(), (0.7, -0.4, 1.1))}))
    assert shifted["T"] == pytest.approx(base["T"], abs=1e-9) and base["df"] == 12 + 12 + 5
    ss = sum(float(np.sum((v - v.mean()) ** 2)) for v in z.values())
    assert base["v"] == pytest.approx(ss / 29) and base["T"] == pytest.approx(abs(np.log(ss / 29)))
    wide = V.dispersion_statistic(_disp_rows({k: 1.5 * v for k, v in z.items()}))
    assert wide["v"] == pytest.approx(2.25 * base["v"], rel=1e-9) and wide["direction"] == "predictive too narrow"
    assert V.dispersion_statistic(_disp_rows({k: 0.5 * v for k, v in z.items()}))["direction"] == "predictive too wide"


def test_dispersion_check_is_gatekept_and_never_decides():
    rng = np.random.default_rng(4)
    rows = _disp_rows({("T4", 0.5): rng.standard_normal(13), ("T4", 0.8): 3 * rng.standard_normal(13)})
    reg = {"dispersion": {"T_critical": 0.36, "df_scale": 1.05}}
    one = V.dispersion_check(rows, {("T4", 0.5)}, reg)  # only the TOST-passed condition is tested
    assert one["evaluated"] and one["conditions"] == [("T4", 0.5)] and one["df"] == 12 and one["decides"] is False
    assert one["T_critical"] == pytest.approx(V.dispersion_q95(12) * 1.05) and one["T_critical_full_design"] == 0.36
    assert one["claim"] == V.DISPERSION_CLAIMS[one["pass"]]
    both = V.dispersion_check(rows, {("T4", 0.5), ("T4", 0.8)}, reg)
    assert not both["pass"] and both["direction"] == "predictive too narrow" and both["claim"] == V.DISPERSION_CLAIMS[False]
    assert V.dispersion_check(rows, set(), reg) == {"evaluated": False, "decides": False,
                                                     "reason": "no condition passed the TOST"}
    with pytest.raises(RuntimeError, match="no registered dispersion"):
        V.dispersion_check(rows, {("T4", 0.5)}, {"dispersion": {"T_critical": None, "df_scale": None}})


def test_dispersion_critical_depends_on_df():
    """T_crit(df) = Q95(|ln(chi^2_df / df)|) x df_scale: equal to the registered value at the full-design df, and
    larger as df falls (a smaller gatekept subset spreads T wider under the null)."""
    reg = V.pit_null_registered()
    d = reg["dispersion"]
    assert d["full_design_df"] == 2 * (sum(V.planned_containers().values()) - len(V.planned_containers()))
    assert V.dispersion_critical(d["full_design_df"], reg) == pytest.approx(d["T_critical"], rel=1e-12)
    crit = [V.dispersion_critical(df, reg) for df in (54, 40, 26, 12, 5, 2, 1)]
    assert all(a < b for a, b in zip(crit, crit[1:]))
    assert V.dispersion_q95(54) == V.dispersion_q95(54) == d["chi2_q95_full_design_df"]  # fixed seed
    x = np.random.default_rng(0).chisquare(54, 200_000)  # an independent check of the Monte Carlo quantile
    assert V.dispersion_q95(54) == pytest.approx(np.quantile(np.abs(np.log(x / 54)), 0.95), abs=0.003)
    for bad in (0, 2.5):
        with pytest.raises(ValueError):
            V.dispersion_q95(bad)


def test_b18a_secondary_reads_the_tost_verdicts(monkeypatch):
    def rec(ci, ld, u):
        return {"protocol": S.B18A_PROTOCOL, "container_index": ci, "load": ld, "pit": {"pit": u},
                "paired": {"log_ratio": 0.0, "se": 0.02, "excluded": False},
                "where": {"fixed": {"container_ids": [f"h{ci}"], "regions": ["us-west"]}}}

    doc = {"gpus": {"T4": {"validation": [rec(ci, ld, 0.2 + 0.25 * ci + 0.05 * (ld == 0.8))
                                          for ci in range(3) for ld in S.VALIDATION_LOADS]}}}
    monkeypatch.setattr(V, "condition_verdicts", lambda d, k=None: {
        "T4 load=0.5": {"gpu": "T4", "load": 0.5, "state": "PASS"},
        "T4 load=0.8": {"gpu": "T4", "load": 0.8, "state": "FAIL"}})
    r = V.b18a_secondary(doc, registered={"dispersion": {"T_critical": 5.0, "df_scale": 1.0}})
    assert r["evaluated"] and r["conditions"] == [("T4", 0.5)] and r["df"] == 2 and r["pass"]
    assert r["T_critical"] == V.dispersion_q95(2)  # at the gatekept subset's df


def _diag(flag=False, ad=12.0, ks=0.4):
    per = {str(ld): ad for ld in S.VALIDATION_LOADS}
    return {"diagnostics": {"ad_critical": ad, "ks_critical_d": ks, "use_synthetic_critical": flag,
                            "per_load_ad_critical": per, "per_load_ks_critical_d": {k: 0.5 for k in per}}}


def test_pit_diagnostics_never_average_and_report_per_load():
    us = [(0.02, 0.98), (0.1, 0.9), (0.2, 0.8), (0.97, 0.03), (0.05, 0.95), (0.85, 0.15)]  # pair means all 0.5
    r = V.pooled_pit(_pit_rows(us), registered=_diag())
    flat = [u for pair in us for u in pair]
    p = r["pooled"]
    assert r["n"] == 12 and r["n_containers"] == 6 and p["ad"] == pytest.approx(V.anderson_darling_uniform(flat))
    assert p["ks"]["D"] == pytest.approx(V.ks_uniform(flat)["D"]) and p["area"] == pytest.approx(V.u_pooled_area(flat))
    assert p["ad"] != pytest.approx(V.anderson_darling_uniform([0.5] * 6))  # what averaging would test
    lo = r["per_load"]["0.5"]
    assert lo["n"] == 6 and lo["ad"] == pytest.approx(V.anderson_darling_uniform([x[0] for x in us]))
    assert lo["mean_u_minus_half"] == pytest.approx(np.mean([x[0] for x in us]) - 0.5)
    assert lo["ks"]["alpha"] == 0.025 and lo["ad_textbook_critical"] == V.AD_TEXTBOOK_CRITICAL_025
    assert r["role"] == "report_only" and r["decides"] is False and "ok" not in r and "flag" not in r
    assert sum(p["histogram"]["counts"]) == 12 and len(p["histogram"]["band_99"]) == 2
    with pytest.raises(ValueError, match="never average"):
        V.pooled_pit(_pit_rows(us) + [{"container": 0, "load": 0.5, "pit": 0.4}], registered=_diag())
    with pytest.raises(ValueError):
        V.pooled_pit([0.1, 0.5], registered=_diag())  # bare values carry no container: refused


def test_pit_diagnostics_read_the_registered_values(tmp_path, monkeypatch):
    p = tmp_path / "pit_null.json"
    p.write_text(json.dumps({"registered": _diag(ad=1.75)}))
    monkeypatch.setattr(V, "PIT_NULL_JSON", str(p))
    r = V.pooled_pit(_pit_rows(np.random.default_rng(1).random((5, 2))))
    assert r["pooled"]["ad_reference_critical"] == 1.75 and r["critical_source"] == str(p)


@pytest.mark.parametrize("flag", [False, True])
def test_pit_diagnostics_ks_reads_use_synthetic_critical(flag):
    """KS is judged at the textbook 5% value unless use_synthetic_critical is true; then against the reference D."""
    bad = _pit_rows(np.random.default_rng(2).random((32, 2)) * 0.7)  # AD ~10, KS D ~0.32: textbook KS fails
    r = V.pooled_pit(bad, registered=_diag(flag))
    ks = r["pooled"]["ks"]
    assert not r["pooled"]["ad_reference_reject"] and r["pooled"]["ad_reject_textbook"]
    assert ks["reject_textbook"] and ks["D"] < 0.4
    assert ks["reference_reject"] is (not flag) and ks["basis"] == ("synthetic" if flag else "textbook")
    assert ks["critical_d"] == (0.4 if flag else None)
    assert V.pooled_pit(bad, registered=_diag(flag, ad=5.0))["pooled"]["ad_reference_reject"]


def test_legacy_ks_family_is_kept():
    ok = V.pooled_pit_ks([0.1, 0.35, 0.5, 0.7, 0.9])
    assert ok == {**V.ks_uniform([0.1, 0.35, 0.5, 0.7, 0.9]), "alpha": 0.05, "ok": True}


def _rec_on(x, ci, ld, host):
    return {**_b18a(x), "container_index": ci, "run_index": ci, "load": ld, "pinned_region": "us-west",
            "pit_seed_base": V.b18a_seeds("T4", ld, ci)[1], "regions": {"gpu_region": "us-west"},
            "where": {"fixed": {"container_ids": [host], "regions": ["us-west"]}}}


def test_analyse_b18a_passes_the_other_load(tmp_path, monkeypatch):
    """analyse_b18a hands each B1.8a record its container's other load: the cross-fitted PIT is deferred to the
    whole-validation pass (analyse_b18a_pit), and a container whose other load is missing is excluded with reason
    incomplete_trace."""
    import functools

    monkeypatch.setattr(V, "paired_log_ratio", functools.partial(V.paired_log_ratio, n_sim=3, n_boot=20))
    a, b = _pair()
    lone = _pair(seeds=(17, 18))[0]
    doc = {"model": S.PRIMARY_MODEL, "gpus": {"T4": {"validation": [_rec_on(a, 0, 0.5, "c0"), _rec_on(b, 0, 0.8, "c0"),
                                                                    _rec_on(lone, 1, 0.5, "c1")]}}}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(doc))
    assert runner.analyse_b18a(path) == 3
    out = json.loads(path.read_text())["gpus"]["T4"]["validation"]
    assert out[0]["pit"]["deferred"] and out[1]["pit"]["deferred"] and out[0]["pit"]["pit"] is None
    assert out[2]["pit"]["excluded"] and out[2]["pit"]["reason"] == "incomplete_trace"
    stamped = [{**e, "duration_s": S.B18A_PHASE_S} for e in out]  # 120 s traces; only 660 s phases count
    cont = V.b18a_containers({"gpus": {"T4": {"validation": stamped}}}, "T4")
    assert cont[0]["status"] == "usable" and cont[1]["status"] == "excluded" and cont[1]["reason"] == "incomplete_trace"
    assert runner.analyse_b18a_pit(path) == 2  # container 0's two phases; the lone phase is not a pair
    out = json.loads(path.read_text())["gpus"]["T4"]["validation"]
    assert out[0]["pit"]["calibration"] == "crossfit" and 0 < out[0]["pit"]["pit"] < 1
    assert out[0]["pit"]["jitter_n"] == len(V._inrun_jitter(b, 60.0, V.clock_line(_b18a(b))))
    assert out[0]["pit"]["drift"] == {"mu": None, "s": None, "n": 0, "flag": True}  # no other container
    assert out[2]["pit"]["reason"] == "incomplete_trace"


def test_b18a_pits_leave_one_container_out(monkeypatch):
    """b18a_pits gives each container the drift law of the OTHER containers (container_drift, in-run only)."""
    pairs = [_pair(slow=s, seeds=(7 + i, 30 + i)) for i, s in enumerate((1.0, 1.02, 1.05, 1.01))]
    recs = [{**_rec_on(x, ci, ld, f"h{ci}"), "paired": {"log_ratio": 0.0, "se": 0.02, "excluded": False}}
            for ci, pr in enumerate(pairs) for x, ld in zip(pr, S.VALIDATION_LOADS)]
    doc = {"gpus": {"T4": {"validation": recs}}}
    seen = []
    real = V.pit_value
    monkeypatch.setattr(V, "pit_value", lambda e, *a, drift=None, **k: seen.append((e["container_index"], drift)) or
                        real(e, *a, drift=drift, **k))
    assert V.b18a_pits(doc) == 8
    ds = [V.container_drift(list(pr)) for pr in pairs]
    for ci, law in seen:
        others = [d for j, d in enumerate(ds) if j != ci]
        assert law["n"] == 3 and law["mu"] == pytest.approx(np.mean(others)) and not law["flag"]
        assert law["s"] == pytest.approx(np.std(others, ddof=1))
    assert all(0 < e["pit"]["pit"] < 1 for e in recs)


def test_analyse_b18a_refuses_duplicate_load_phases(tmp_path, monkeypatch):
    """Two B1.8a records of one container, host and load: analyse_b18a raises instead of keeping one of them. A
    resumed container (its stale partial phase on the crashed host, both phases on the new host) cross-fits within
    the new host."""
    import functools

    monkeypatch.setattr(V, "paired_log_ratio", functools.partial(V.paired_log_ratio, n_sim=3, n_boot=20))
    a, b = _pair()
    stale = _pair(seeds=(17, 18))[0]
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"model": S.PRIMARY_MODEL,
                                "gpus": {"T4": {"validation": [_rec_on(a, 0, 0.5, "h1"), _rec_on(stale, 0, 0.5, "h1")]}}}))
    with pytest.raises(ValueError, match="two B1.8a records of container 0 load 0.5 on host h1"):
        runner.analyse_b18a(path)
    path.write_text(json.dumps({"model": S.PRIMARY_MODEL, "gpus": {"T4": {"validation": [
        _rec_on(stale, 0, 0.5, "h0"), _rec_on(a, 0, 0.5, "h1"), _rec_on(b, 0, 0.8, "h1")]}}}))
    assert runner.analyse_b18a(path) == 3
    out = json.loads(path.read_text())["gpus"]["T4"]["validation"]
    assert out[0]["pit"]["excluded"] and out[0]["pit"]["reason"] == "incomplete_trace"  # no other phase on h0
    assert out[2]["pit"]["deferred"]
    assert runner.analyse_b18a_pit(path) == 2
    out = json.loads(path.read_text())["gpus"]["T4"]["validation"]
    assert out[2]["pit"]["jitter_n"] == len(V._inrun_jitter(a, 60.0, V.clock_line(_b18a(a))))  # h1's 0.5 phase


def test_b18a_containers_group_by_host():
    """A stale partial phase from a failed host never excludes the resumed container: the complete host group is the
    container, the other listed in `superseded`; two complete host groups of one index raise."""
    def rec(ci, ld, host, **kw):
        return {"protocol": S.B18A_PROTOCOL, "container_index": ci, "load": ld, "duration_s": S.B18A_PHASE_S,
                "paired": {"log_ratio": 0.01, "se": 0.02, "excluded": False},
                "where": {"fixed": {"container_ids": [host], "regions": ["us-west"]}}, **kw}

    stale = rec(0, 0.5, "h0", pit={"pit": None, "excluded": True, "reason": "incomplete_trace", "detail": "x"})
    doc = {"gpus": {"T4": {"validation": [stale, rec(0, 0.5, "h1"), rec(0, 0.8, "h1"), rec(1, 0.5, "h2"),
                                          rec(1, 0.8, "h2")]}}}
    cont = V.b18a_containers(doc, "T4")
    assert cont[0]["status"] == "usable" and cont[0]["label"] == "h1" and cont[0]["superseded"] == ["h0"]
    assert cont[0]["complete"] and len(cont[0]["loads"][0.5]) == 1 and cont[1]["superseded"] == []
    only_stale = {"gpus": {"T4": {"validation": [stale]}}}
    c = V.b18a_containers(only_stale, "T4")[0]
    assert c["status"] == "excluded" and not c["complete"]  # before the rerun: the partial phase stands
    twice = {"gpus": {"T4": {"validation": [rec(0, ld, h) for h in ("h1", "h3") for ld in S.VALIDATION_LOADS]}}}
    with pytest.raises(ValueError, match="complete B1.8a records on 2 hosts"):
        V.b18a_containers(twice, "T4")


# ------------------------------------------------------------------ B1.8a end-to-end check and top-up (prerequisites Task 6)
def test_end_to_end_uses_profile_not_inrun(monkeypatch):
    """The end-to-end r replays the run's trace with the graded profile (its table, blocking overhead and gap model)
    in place of the host's in-run calibration: nothing in it is read off the scored run's batches or start-up
    timings."""
    from capacitybench.schema import GapModel
    from capacitybench.sim import gap_table

    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    prof = V.host_table(FAST, 30.0)  # blocking folded in, as the graded latency_ms table holds it
    r = V.end_to_end_check(e, prof, 30.0, None, n_boot=50)
    assert not r["excluded"] and r["decides"] is False and r["log_ratio"] == pytest.approx(0.0, abs=1e-9)
    assert r["n_sim"] == 1 and r["nonblocking_ms"] == 0.0 and r["gap_model"] is None

    def boom(*a, **k):
        raise AssertionError("in-run calibration read")

    for name in ("_inrun", "_inrun_jitter", "inrun_handler_table", "_conditional", "_handler_cal", "busy_gaps_ms"):
        monkeypatch.setattr(V, name, boom)
    slow_host = {**e, "host": {"cal_ms": {k: 3 * v for k, v in FAST.items()}}}
    assert V.end_to_end_check(slow_host, prof, 30.0, None, n_boot=50)["log_ratio"] == r["log_ratio"]
    assert V.end_to_end_check(e, {b: 1.2 * v for b, v in prof.items()}, 30.0, None, n_boot=50)["log_ratio"] > 0.1
    # with a gap model: handler = profile - blocking, plus the gap of container i in the trace seed's table (B1.4)
    gm = GapModel(median_ms=30.0, lo_ms=20.0, cap_ms=45.0)
    g = V.end_to_end_check(e, prof, 30.0, gm, n_sim=3, n_boot=50)
    arr = V.run_trace(e)[0]
    keep = np.asarray(arr) >= V.WARMUP_S
    want = np.mean([V.p95(np.asarray(V.simulate(arr, {b: v - 30.0 + x for b, v in prof.items()}, S.VALIDATION_BATCH,
                                                 S.VALIDATION_WAIT_MS))[keep]) for x in gap_table(gm, e["seed"])[:3]])
    assert g["n_sim"] == 3 and g["sim_p95_ms"] == pytest.approx(want) and g["gap_model"] == gm.model_dump()
    # with a handler model too: h(b) * m_i + g_i, m_i container i's multiplier (sim.handler_table), as the grader
    from capacitybench.schema import HandlerModel
    from capacitybench.sim import handler_table

    hm = HandlerModel(sigma_log=0.1)
    gh = V.end_to_end_check(e, prof, 30.0, gm, n_sim=3, n_boot=50, handler_model=hm)
    want = np.mean([V.p95(np.asarray(V.simulate(arr, {b: (v - 30.0) * m + x for b, v in prof.items()},
                                                 S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS))[keep])
                    for x, m in zip(gap_table(gm, e["seed"])[:3], handler_table(hm, e["seed"])[:3])])
    assert gh["sim_p95_ms"] == pytest.approx(want) and gh["handler_model"] == hm.model_dump()


def test_end_to_end_reads_b18a_records_on_the_clock_line(monkeypatch):
    """A B1.8a record (here on a container clock 30 ppm fast) is read on its fitted clock line, as paired_log_ratio
    reads it; a record its FIFO rule excludes gives no end-to-end value."""
    from analysis import fifo_rule_sizing as F

    e = _b18a(_entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0, duration_s=660.0))
    t0 = e["batches"][0][0]
    twin = {**e, "batches": [[s + 30e-6 * (s - t0), x + 30e-6 * (x - t0), n] for s, x, n in e["batches"]]}
    prof = V.host_table(FAST, 30.0)
    calls = []
    real = V.clock_line
    monkeypatch.setattr(V, "clock_line", lambda x, arr=None: calls.append(1) or real(x, arr))
    a, b = (V.end_to_end_check(x, prof, 30.0, None, n_boot=20) for x in (e, twin))
    assert len(calls) == 2 and not b["excluded"]
    assert b["measured_p95_ms"] == V.paired_log_ratio(twin, n_sim=2, n_boot=20)["measured_p95_ms"]
    assert b["log_ratio"] == pytest.approx(a["log_ratio"], abs=0.005)
    bad = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    bad["batches"], _ = F.inject(bad["batches"], "swap", 0.2, np.random.default_rng(2))
    x = V.end_to_end_check(_b18a(bad), prof, 30.0, None, n_boot=20)
    assert x["excluded"] and x["reason"] == "fifo" and "log_ratio" not in x


def _pj(tmp_path, k):
    p = tmp_path / "power.json"
    p.write_text(json.dumps({"variants": {V.POWER_VARIANT: {"summary": {"m10": {"k": k}}}}}))
    return str(p)


def _rows(xs, i0=0, loads=S.VALIDATION_LOADS):
    """One container per value from index i0, at every load in `loads`."""
    return [(i0 + i, ld, float(x)) for i, x in enumerate(xs) for ld in loads]


# At k = 4 with within-run SE 0.02 (mean 0 unless shifted): AWAIT is not PASS and too noisy for the first look to be
# final (required k 12 = 3 x 4); NEAR needs k 5 (+1, raised to the +2 minimum); MID needs 17, capped at 3 x 4 = 12;
# WIDE needs 28 > 20 (underpowered).
def _await(k=4):
    return 0.075 * _z(k)


def _near():
    return 0.05 + 0.035 * _z(4)


def test_topup_min_two(tmp_path):
    pk = {"T4": 4, "L4": 4}
    doc = _b18a_doc({"T4": _rows(_near()), "L4": _rows(0.01 * _z(4))})
    cv = V.condition_verdicts(doc, pk)
    assert all(c["state"] == "PENDING" and c["awaiting_topup"] for c in cv.values() if c["gpu"] == "T4")
    assert {c["state"] for c in cv.values() if c["gpu"] == "L4"} == {"PASS"}
    top = V.topup_plan(doc, _pj(tmp_path, pk), S.B18A_BUDGET_USD, 0.0)
    t4 = top["gpus"]["T4"]
    assert top["decided"] and top["runs"] and top["extra_k"] == {"T4": 2}
    assert t4["status"] == "topup" and t4["required_k"] == 5 and t4["extra_k"] == 2 and t4["start_index"] == 4
    assert t4["between_sd_hat"] == pytest.approx(max(c["between_sd_hat"] for c in cv.values() if c["gpu"] == "T4"))
    assert top["gpus"]["L4"]["status"] == "none" and top["gpus"]["L4"]["extra_k"] == 0
    assert t4["cost_usd"] == pytest.approx(2 * P.b18a_item("T4", 4).cost_usd()) == top["cost_usd"]
    assert [(i.gpu, i.container_index) for i in P.b18a_topup_plan(top).items] == [("T4", 4), ("T4", 5)]


def test_topup_drops_k_gt_20(tmp_path):
    """Required k > 20 (the grid): "underpowered", no top-up and no top-up cost. A required k above 3 x planned k
    (but <= 20) is topped up to 3 x planned k, as analysis/two_stage_sim.py and the plan's cap (controller ruling
    P6-1)."""
    from analysis import validation_power as vp

    pk = {"T4": 4, "L4": 4, "A10": 4}
    doc = _b18a_doc({"T4": _rows(0.12 * _z(4)), "L4": _rows(0.09 * _z(4)), "A10": _rows(_await())})
    top = V.topup_plan(doc, _pj(tmp_path, pk), S.B18A_BUDGET_USD, 0.0)
    g = top["gpus"]
    assert top["extra_k"] == {"T4": "underpowered", "L4": 8, "A10": 8}
    assert g["T4"]["status"] == "underpowered" and g["L4"]["status"] == g["A10"]["status"] == "topup"
    assert g["T4"]["required_k"] is None and "20" in g["T4"]["reason"] and g["T4"]["cost_usd"] == 0.0
    assert g["L4"]["required_k"] == 17 and g["L4"]["extra_k"] == 8  # total 12 = 3 x planned, not 17
    assert g["A10"]["required_k"] == 12 and top["runs"]
    assert top["cost_usd"] == pytest.approx(8 * vp.container_seconds(10) * (vp.usd_per_container_s("L4")
                                                                          + vp.usd_per_container_s("A10")))
    items = P.b18a_topup_plan(top).items
    assert sorted((i.gpu, i.container_index) for i in items) == sorted((h, j) for h in ("L4", "A10")
                                                                        for j in range(4, 12))
    w = g["A10"]["within_se_rms"]  # the required k is the smallest meeting the target on both loads (Task 1's power)
    for k, ok in ((11, False), (12, True)):
        assert all(V._potvin_power(w[str(ld)], g["A10"]["between_sd_hat"], k) >= V.B18A_TARGET
                   for ld in S.VALIDATION_LOADS) is ok


def test_topup_all_or_none(tmp_path):
    """Every remaining top-up runs only if it fits in specs.B18A_BUDGET_USD minus the billed spend; otherwise none
    does, even when one GPU's alone would fit."""
    pk = {"T4": 4, "L4": 4}
    pj = _pj(tmp_path, pk)
    doc = _b18a_doc({"T4": _rows(_await()), "L4": _rows(_near())})
    full = V.topup_plan(doc, pj, None, 0.0)
    assert full["budget_usd"] == S.B18A_BUDGET_USD and full["runs"] and full["extra_k"] == {"T4": 8, "L4": 2}
    cost, l4 = full["cost_usd"], full["gpus"]["L4"]["cost_usd"]
    assert len(P.b18a_topup_plan(full).items) == 10
    over = V.topup_plan(doc, pj, S.B18A_BUDGET_USD, S.B18A_BUDGET_USD - cost + 0.01)  # the total exceeds the cap
    assert over["decided"] and not over["runs"] and over["remaining_usd"] > l4  # L4's alone would fit: still none
    assert P.b18a_topup_plan(over).items == []
    assert over["gpus"]["T4"]["status"] == over["gpus"]["L4"]["status"] == "refused"
    assert V.topup_plan(doc, pj, S.B18A_BUDGET_USD, S.B18A_BUDGET_USD - cost - 1e-6)["runs"]  # at the cap: runs


def test_topup_waits_for_the_first_look_and_skips_not_testable(tmp_path):
    pk = {"T4": 4, "L4": 4}
    pj = _pj(tmp_path, pk)
    short = _b18a_doc({"T4": _rows(_await()), "L4": _rows(_await()[:3])})  # L4 short of its planned k
    top = V.topup_plan(short, pj, None, 0.0)
    assert not top["decided"] and not top["runs"] and P.b18a_topup_plan(top).items == []
    assert "L4 load=0.5" in top["reason"]
    # L4: two region exclusions, both replacements excluded too: 2 usable containers, NOT_TESTABLE, no top-up
    l4 = _rows(_await()[:2]) + [(i, ld, 0.0, "eu-west") for i in range(2, 6) for ld in S.VALIDATION_LOADS]
    doc = _b18a_doc({"T4": _rows(_await()), "L4": l4})
    assert {c["state"] for c in V.condition_verdicts(doc, pk).values() if c["gpu"] == "L4"} == {"NOT_TESTABLE"}
    top = V.topup_plan(doc, pj, None, 0.0)
    assert top["gpus"]["L4"]["status"] == "not_testable" and top["gpus"]["L4"]["cost_usd"] == 0.0
    assert top["extra_k"] == {"T4": 8} and top["cost_usd"] == top["gpus"]["T4"]["cost_usd"]
    stopped = {**doc, V.STOP_KEY: {"reason": "analysis_errors"}}
    assert not V.topup_plan(stopped, pj, None, 0.0)["decided"]
    with pytest.raises(ValueError, match="one stage"):
        V.topup_plan({**doc, V.TOPUP_KEY: top}, pj, None, 0.0)


def test_condition_verdicts_wire_topped_up(tmp_path):
    """The stored top-up record decides topped_up: a condition awaiting a planned top-up is PENDING until its planned
    plus top-up k (never FAIL before), then PASS or FAIL; a condition that passed at the first look stays PASS; a top-up
    refused by the cap ends its conditions that did not pass as FAIL ("topup_refused"), an underpowered GPU's as FAIL
    ("underpowered"). A capped top-up (required 17 at planned 4: total 12) is decided at 12."""
    pk = {"T4": 4, "L4": 4}
    pj = _pj(tmp_path, pk)
    rows = _rows(0.01 * _z(4), loads=(0.5,)) + _rows(_await(), loads=(0.8,))
    doc = _b18a_doc({"T4": rows, "L4": _rows(_near())})
    top = V.topup_plan(doc, pj, None, 0.0)
    assert top["extra_k"] == {"T4": 8, "L4": 2}
    doc[V.TOPUP_KEY] = top
    cv = V.condition_verdicts(doc, pk)
    assert cv["T4 load=0.5"]["state"] == "PASS" and cv["T4 load=0.5"]["topup"] == "topup"
    for key in ("T4 load=0.8", "L4 load=0.5"):
        c = cv[key]
        assert c["state"] == "PENDING" and not c["awaiting_topup"] and not c["topped_up"]
    assert cv["T4 load=0.8"]["planned_k"] == 12 and cv["L4 load=0.5"]["planned_k"] == 6
    t4 = doc["gpus"]["T4"]["validation"]
    t4 += [_b18a_entry(i, ld, 0.3 if ld == 0.5 else 0.002 * (i - 7.5))
           for i in range(4, 11) for ld in S.VALIDATION_LOADS]
    assert V.condition_verdicts(doc, pk)["T4 load=0.8"]["state"] == "PENDING"  # 11 of 12: still pending
    t4 += [_b18a_entry(11, ld, 0.3 if ld == 0.5 else 0.0) for ld in S.VALIDATION_LOADS]
    l4 = doc["gpus"]["L4"]["validation"]
    l4 += [_b18a_entry(i, ld, 0.12) for i in (4, 5) for ld in S.VALIDATION_LOADS]
    cv = V.condition_verdicts(doc, pk)
    assert cv["T4 load=0.5"]["state"] == "PASS" and cv["T4 load=0.5"]["k"] == 4  # the top-up values do not enter it
    assert cv["T4 load=0.8"]["state"] == "PASS" and cv["T4 load=0.8"]["k"] == 12 and cv["T4 load=0.8"]["topped_up"]
    assert all(cv[f"L4 load={ld}"]["state"] == "FAIL" and cv[f"L4 load={ld}"]["k"] == 6 for ld in S.VALIDATION_LOADS)
    assert cv["L4 load=0.5"]["state_reason"] == "equivalence not demonstrated" and cv["L4 load=0.5"]["topped_up"]
    assert V.gpu_verdicts(doc, cv) == {"T4": True, "L4": False}
    # a top-up container outside us-west whose replacement is excluded too: analysed with the 11 usable it has
    ex = _b18a_doc({"T4": rows + _rows(0.002 * _z(7), i0=4) + [(i, ld, 0.0, "eu-west") for i in (11, 12)
                                                                for ld in S.VALIDATION_LOADS], "L4": _rows(_near())})
    ex[V.TOPUP_KEY] = top
    c = V.condition_verdicts(ex, pk)["T4 load=0.8"]
    assert c["k"] == 11 and c["n_excluded"] == 2 and c["state"] == "PASS"
    # refused by the cap: decided now; what did not pass is "topup_refused"
    doc2 = _b18a_doc({"T4": rows, "L4": _rows(_near())})
    doc2[V.TOPUP_KEY] = V.topup_plan(doc2, pj, S.B18A_BUDGET_USD, S.B18A_BUDGET_USD)
    cv = V.condition_verdicts(doc2, pk)
    assert cv["T4 load=0.5"]["state"] == "PASS"
    for key in ("T4 load=0.8", "L4 load=0.5", "L4 load=0.8"):
        assert cv[key]["state"] == "FAIL" and cv[key]["state_reason"] == "topup_refused" and cv[key]["topped_up"]
        assert cv[key]["topup"] == "refused"
    doc3 = _b18a_doc({"T4": _rows(0.12 * _z(4)), "L4": _rows(0.01 * _z(4))})
    doc3[V.TOPUP_KEY] = V.topup_plan(doc3, pj, None, 0.0)
    cv = V.condition_verdicts(doc3, pk)
    assert {(c["state"], c["state_reason"], c["topup"]) for c in cv.values() if c["gpu"] == "T4"} == \
        {("FAIL", "underpowered", "underpowered")}
    assert {c["state"] for c in cv.values() if c["gpu"] == "L4"} == {"PASS"}
    # capped: MID needs 17 at planned 4; the top-up runs to 12 and the condition is decided there, not at 17
    mid = _b18a_doc({"T4": _rows(0.09 * _z(4)), "L4": _rows(0.01 * _z(4))})
    mid[V.TOPUP_KEY] = V.topup_plan(mid, pj, None, 0.0)
    assert mid[V.TOPUP_KEY]["gpus"]["T4"]["extra_k"] == 8
    mid["gpus"]["T4"]["validation"] += [_b18a_entry(i, ld, 0.0) for i in range(4, 11) for ld in S.VALIDATION_LOADS]
    assert V.condition_verdicts(mid, pk)["T4 load=0.5"]["state"] == "PENDING"  # 11 of 12
    mid["gpus"]["T4"]["validation"] += [_b18a_entry(11, ld, 0.0) for ld in S.VALIDATION_LOADS]
    c = V.condition_verdicts(mid, pk)["T4 load=0.5"]
    assert c["k"] == 12 and c["planned_k"] == 12 and c["topped_up"] and c["state"] in ("PASS", "FAIL")


def test_stop_fails_a_condition_awaiting_topup(tmp_path):
    """Under a session stop the top-up can never run, so a condition at its planned k awaiting it is FAIL: after an
    analysis-error stop, and after the 2-GPU NONEQUIV abort (which post_checks records as a stop)."""
    pk = {"T4": 4, "L4": 4}
    doc = _b18a_doc({"T4": _rows(_await()), "L4": _rows(0.01 * _z(4))})
    assert {c["state"] for c in V.condition_verdicts(doc, pk).values() if c["gpu"] == "T4"} == {"PENDING"}
    doc[V.STOP_KEY] = {"reason": "analysis_errors", "containers": [["T4", 0], ["L4", 1]]}
    cv = V.condition_verdicts(doc, pk)
    assert {(c["state"], c["state_reason"]) for c in cv.values() if c["gpu"] == "T4"} == \
        {("FAIL", "stopped_awaiting_topup")}
    assert {c["state"] for c in cv.values() if c["gpu"] == "L4"} == {"PASS"}
    # a top-up planned and not run when the session stops: short of its planned plus top-up k
    planned = _b18a_doc({"T4": _rows(_await()), "L4": _rows(0.01 * _z(4))})
    planned[V.TOPUP_KEY] = V.topup_plan(planned, _pj(tmp_path, pk), None, 0.0)
    planned[V.STOP_KEY] = {"reason": "analysis_errors"}
    assert {c["state_reason"] for c in V.condition_verdicts(planned, pk).values() if c["gpu"] == "T4"} == \
        {"stopped_short"}
    # the 2-GPU NONEQUIV abort, at the registered planned k (T4 13): T4 at its planned k awaits a top-up
    off = _rows([0.30, 0.31, 0.32])
    abort = _b18a_doc({"T4": _rows(0.06 + 0.09 * _z(13)), "A10": off, "L40S": off})
    cv = V.condition_verdicts(abort)
    assert all(cv[f"T4 load={ld}"]["state"] == "PENDING" and cv[f"T4 load={ld}"]["awaiting_topup"]
               for ld in S.VALIDATION_LOADS)
    path = tmp_path / f"{S.PRIMARY_MODEL}.json"
    path.write_text(json.dumps(abort))
    with pytest.raises(runner.A.AbortRule, match="NONEQUIV"):
        runner.post_checks(P.b18a_item("L40S", 2), tmp_path)
    stored = json.loads(path.read_text())
    assert stored[V.STOP_KEY] == {"reason": "nonequiv_abort", "gpus": ["A10", "L40S"],
                                  "last_index": {"T4": 12, "A10": 2, "L40S": 2}}  # the freeze point (final review)
    cv = V.condition_verdicts(stored)
    assert {(cv[f"T4 load={ld}"]["state"], cv[f"T4 load={ld}"]["state_reason"]) for ld in S.VALIDATION_LOADS} == \
        {("FAIL", "stopped_awaiting_topup")}
    assert {cv[f"A10 load={ld}"]["state"] for ld in S.VALIDATION_LOADS} == {"NONEQUIV"}


def test_b18a_analysis_from_the_stored_file(tmp_path, monkeypatch, capsys):
    """One call on a stored validation file computes what a session that ended early left deferred: the cross-fitted
    PITs, the gatekept dispersion test at its subset's df, the report-only diagnostics, the phase drift, the end-to-end
    check per record and the top-up. It works on a copy and changes no TOST verdict, state or GPU verdict."""
    import copy

    from capacitybench.schema import GapModel

    pairs = [_pair(slow=s, seeds=(7 + i, 30 + i), rate=(4.0, 6.4), duration_s=float(S.B18A_PHASE_S))
             for i, s in enumerate((1.0, 1.02, 1.05))]  # 660 s phases, at a fifth of the rate
    recs = [{**_rec_on(x, ci, ld, f"h{ci}"), "paired": {"log_ratio": 0.001 * ci, "se": 0.02, "excluded": False},
             "pit": {"pit": None, "calibration": "crossfit", "excluded": False, "deferred": True}}
            for ci, pr in enumerate(pairs) for x, ld in zip(pr, S.VALIDATION_LOADS)]
    doc = {"model": S.PRIMARY_MODEL, "gpus": {"T4": {"validation": recs}}}
    before = copy.deepcopy(doc)
    pk = {"T4": 3}
    pj = _pj(tmp_path, pk)
    prof = tmp_path / "profiles.json"
    prof.write_text(json.dumps({"rerank-std": {"gap_model": {"median_ms": 30.0, "lo_ms": 20.0, "cap_ms": 45.0},
                                               "gpus": {"T4": {"latency_ms": V.host_table(FAST, 30.0),
                                                               "overhead_blocking_ms": 30.0}}}}))
    reg = V.pit_null_registered()
    r = V.b18a_analysis(doc, pj, str(prof), reg, spent_usd=5.0, n_sim=2, n_boot=20)
    assert doc == before and json.loads(json.dumps(r))  # the stored file is never changed; the report is JSON
    cv = V.condition_verdicts(doc, pk)
    assert r["conditions"] == cv and r["gpu_verdicts"] == V.gpu_verdicts(doc, cv) == {"T4": True}
    assert len(r["pits"]) == 6 and all(0 < row["pit"] < 1 for row in r["pits"])
    sec = r["secondary"]
    assert sec["evaluated"] and sec["decides"] is False and sec["df"] == 4
    assert sec["T_critical"] == V.dispersion_critical(4, reg)
    assert r["diagnostics"]["decides"] is False and r["diagnostics"]["n"] == 6
    assert r["phase_drift"]["n_containers"] == 3
    assert len(r["end_to_end"]) == 6 and all(not x["excluded"] and x["decides"] is False and x["n_sim"] == 2
                                              for x in r["end_to_end"].values())
    summ = r["end_to_end_summary"]["T4 load=0.5"]
    assert summ["k"] == 3 and summ["decides"] is False and summ["alpha"] == S.B18A_ALPHA
    assert r["topup"]["decided"] and r["topup"]["gpus"]["T4"]["status"] == "none" and r["topup"]["spent_usd"] == 5.0
    assert all(x["gap_model"] == {**GapModel().model_dump(), "median_ms": 30.0, "lo_ms": 20.0, "cap_ms": 45.0}
               and x["handler_model"] is None for x in r["end_to_end"].values())  # the grader's loader's objects
    # a graded profile without models (as profiles_measured.json): no gap model, the folded table, one replication,
    # never a default GapModel()
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"rerank-std": {"gpus": {"T4": {"latency_ms": V.host_table(FAST, 30.0),
                                                                "overhead_blocking_ms": 30.0}}}}))
    nb = V.b18a_analysis(doc, pj, str(bare), reg, spent_usd=5.0, n_sim=2, n_boot=20)["end_to_end"]
    assert all(x["gap_model"] is None and x["handler_model"] is None and x["n_sim"] == 1 for x in nb.values())
    assert abs(nb["T4:0:h0 load=0.5"]["log_ratio"]) < 0.01  # container 0 at load 0.5 ran on that table
    assert not V.b18a_analysis(doc, pj, str(prof), reg, n_sim=2, n_boot=20)["topup"]["decided"]
    stored = {**doc, V.TOPUP_KEY: r["topup"]}  # a stored decision is reported as stored, never re-estimated
    assert V.b18a_analysis(stored, pj, str(prof), reg, n_sim=2, n_boot=20)["topup"] == \
        {**r["topup"], "stored": True}
    # the CLI flag on the report entry point
    path = tmp_path / "m.json"
    path.write_text(json.dumps(doc))
    seen = {}
    monkeypatch.setattr(V, "b18a_analysis", lambda d, *a, **k: seen.update(doc=d, args=a, kw=k) or {"ok": 1})
    assert V.main(["--b18a", str(path), "--power", pj, "--profiles", str(prof), "--spent-usd", "5"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": 1} and seen["doc"] == doc
    assert seen["args"] == (pj, str(prof)) and seen["kw"] == {"budget_usd": None, "spent_usd": 5.0}


# ------------------------------------------------------------- final review fix wave: wrong_gpu and the 660 s filter
@pytest.mark.parametrize("label, name", [
    ("T4", "Tesla T4"), ("L4", "NVIDIA L4"), ("A10", "NVIDIA A10"), ("A10", "NVIDIA A10G"), ("L40S", "NVIDIA L40S"),
    ("A100-40GB", "NVIDIA A100-SXM4-40GB"), ("A100-40GB", "NVIDIA A100-PCIE-40GB")])
def test_gpu_name_matches_the_plan_label(label, name):
    assert V.gpu_name_matches(label, name)


@pytest.mark.parametrize("label, name", [
    ("A10", "NVIDIA A100-SXM4-40GB"), ("A100-40GB", "NVIDIA A10"), ("A100-40GB", "NVIDIA A10G"),
    ("A100-40GB", "NVIDIA A100-SXM4-80GB"), ("A100-40GB", "NVIDIA A100 80GB PCIe"), ("L4", "NVIDIA L40S"),
    ("L40S", "NVIDIA L4"), ("T4", "NVIDIA L4"), ("L4", "Tesla T4")])
def test_gpu_name_mismatch(label, name):
    assert not V.gpu_name_matches(label, name)


def test_analyse_b18a_excludes_a_wrong_gpu_before_r(tmp_path, monkeypatch):
    """Final review item 4 (ruling): a container whose nvidia-smi name is not the plan's GPU is excluded with reason
    wrong_gpu before its r is computed, and replaced once; a missing name is flagged, not excluded."""
    calls = []
    monkeypatch.setattr(V, "apply_b18", lambda e, other=None: calls.append(e["container_index"]) or
                        e.update(paired={"log_ratio": 0.0, "se": 0.02, "excluded": False}) or e)

    def rec(ci, ld, name):
        fp = {"fp_before": {"name": name}} if name else {"fp_before": {}}
        return {"protocol": S.B18A_PROTOCOL, "container_index": ci, "run_index": ci, "load": ld,
                "duration_s": S.B18A_PHASE_S, "host": fp,
                "where": {"fixed": {"container_ids": [f"h{ci}"], "regions": ["us-west"]}}}

    path = tmp_path / f"{S.PRIMARY_MODEL}.json"
    vals = [rec(0, ld, "NVIDIA A100-SXM4-40GB") for ld in S.VALIDATION_LOADS]  # an A100 answered for an A10
    vals += [rec(1, ld, "NVIDIA A10") for ld in S.VALIDATION_LOADS] + [rec(2, ld, None) for ld in S.VALIDATION_LOADS]
    path.write_text(json.dumps({"gpus": {"A10": {"validation": vals}}}))
    runner.analyse_b18a(path)
    doc = json.loads(path.read_text())
    assert calls == [1, 1, 2, 2]  # never analysed: excluded before r
    a10 = doc["gpus"]["A10"]["validation"]
    assert [(e["excluded"], e["reason"]) for e in a10[:2]] == [(True, "wrong_gpu")] * 2
    assert "A100-SXM4-40GB" in a10[0]["detail"] and "paired" not in a10[0]
    assert all(e.get("gpu_name_missing") for e in a10[4:]) and not any(e.get("excluded") for e in a10[2:])
    cont = V.b18a_containers(doc, "A10")
    assert cont[0]["status"] == "excluded" and cont[0]["reason"] == "wrong_gpu" and cont[2]["status"] == "usable"
    assert [(i.gpu, i.container_index) for i in P.b18a_replacements(doc, {"A10": 3})] == [("A10", 3)]


def test_analyse_b18a_excludes_a_count_mismatch_before_r(tmp_path, monkeypatch):
    """Deviation 2026-12-26 (during the run): a B1.8a phase whose batch sizes do not cover exactly the requests the
    client sent, or whose stored request rows are not n, is excluded with reason count_mismatch before r, together
    with its container's other unanalysed load phase, and the container is replaced once. A record already stored
    with the FIFO assignment's count error is reclassified, its error kept as superseded_b18_error, so the
    analysis-error stop no longer counts it; an already analysed sibling phase is left as it is. Phases whose counts
    match (with or without stored request rows) are analysed as before. apply_b18 is stubbed for speed only."""
    calls = []
    monkeypatch.setattr(V, "apply_b18", lambda e, other=None: calls.append((e["container_index"], e["load"])) or
                        e.update(paired={"log_ratio": 0.0, "se": 0.02, "excluded": False}) or e)

    def rec(ci, ld, n, sizes, rows=None, **extra):
        r = {"protocol": S.B18A_PROTOCOL, "container_index": ci, "run_index": ci, "load": ld, "gpu": "A10",
             "duration_s": S.B18A_PHASE_S, "host": {"fp_before": {"name": "NVIDIA A10"}}, "n": n,
             "requests": [[i * 0.1, 100.0] for i in range(n if rows is None else rows)],
             "batches": [[i * 1.0, i * 1.0 + 0.5, s] for i, s in enumerate(sizes)],
             "where": {"fixed": {"container_ids": [f"h{ci}"], "regions": ["us-west"]}}, **extra}
        return r

    err = "ValueError('batch sizes cover 7 requests, the run sent 5')"
    analysed = {"log_ratio": 0.03, "se": 0.01, "excluded": False}
    no_rows = rec(3, 0.8, 5, [2, 3])
    del no_rows["requests"]
    vals = [rec(0, 0.5, 5, [2, 3], paired=analysed),  # the real A10 case: 0.5 analysed, then 0.8 errored
            rec(0, 0.8, 5, [2, 3, 2], ok=None, ok_point=True, b18_error=err),
            rec(1, 0.5, 5, [2, 3]), rec(1, 0.8, 6, [2, 3]),  # fresh: 0.8 executed one input fewer than sent
            rec(2, 0.5, 5, [2, 3], rows=4), rec(2, 0.8, 5, [2, 3]),  # fresh: batches match, one request row missing
            rec(3, 0.5, 5, [2, 3]), no_rows]  # counts match; one phase stored without request rows
    path = tmp_path / f"{S.PRIMARY_MODEL}.json"
    path.write_text(json.dumps({"gpus": {"A10": {"validation": vals}}}))
    assert runner.analyse_b18a(path) == 7  # 5 count_mismatch exclusions + container 3's 2 analysed phases
    doc = json.loads(path.read_text())
    a10 = doc["gpus"]["A10"]["validation"]
    assert calls == [(3, 0.5), (3, 0.8)]  # no phase of a mismatched container is analysed
    assert [e.get("reason") for e in a10] == [None] + ["count_mismatch"] * 5 + [None, None]
    assert a10[0]["paired"] == analysed and not a10[0].get("excluded")  # an analysed sibling is left as it is
    assert "b18_error" not in a10[1] and a10[1]["superseded_b18_error"] == err
    assert "7 requests" in a10[1]["detail"] and "client sent 5" in a10[1]["detail"]
    assert "4 rows" in a10[4]["detail"] and "other load phase" in a10[2]["detail"] and "other load phase" in a10[5]["detail"]
    assert not any("paired" in e for e in a10[1:6])
    assert A.analysis_error_containers(a10) == []
    cont = V.b18a_containers(doc, "A10")
    assert [(cont[i]["status"], cont[i]["reason"]) for i in range(3)] == [("excluded", "count_mismatch")] * 3
    assert cont[3]["status"] == "usable"
    assert [(i.gpu, i.container_index) for i in P.b18a_replacements(doc, {"A10": 4})] == [
        ("A10", 4), ("A10", 5), ("A10", 6)]
    assert runner.analyse_b18a(path) == 0  # idempotent


def test_only_660s_b18a_phases_enter_a_condition():
    """Final review minor (ruling): b18a_containers reads only protocol B1.8a records of 660 s phases."""
    short = [{**_b18a_entry(i, ld, 0.0), "duration_s": S.VALIDATION_S} for i in range(3) for ld in S.VALIDATION_LOADS]
    doc = {"gpus": {"T4": {"validation": short}}}
    assert V.b18a_containers(doc, "T4") == {} and V.condition_verdicts(doc, {"T4": 3}) == {}
    doc["gpus"]["T4"]["validation"] += [_b18a_entry(3, ld, 0.0) for ld in S.VALIDATION_LOADS]
    assert list(V.b18a_containers(doc, "T4")) == [3]


def test_b18a_diagnostic_errors_never_make_a_container_unusable(monkeypatch):
    """Final review minor: apply_b18 computes a B1.8a record's paired ratio first and guards each diagnostic (the
    mechanism check, the PIT) on its own, so a diagnostic that raises is stored in that diagnostic and never becomes
    b18_error (which would make the container unusable and count toward the error stop). Legacy records keep their
    behaviour."""
    def boom(*a, **k):
        raise ValueError("no back-to-back batches")

    monkeypatch.setattr(V, "clock_line", lambda e, *a: None)
    monkeypatch.setattr(V, "paired_log_ratio", lambda e, **k: {"log_ratio": 0.01, "se": 0.02, "excluded": False})
    rec = {"protocol": S.B18A_PROTOCOL, "ok": False, "pit_seed_base": "validate:T4:0.5:0", "load": 0.5}
    for broken in ("mechanism_check", "pit_value"):
        with monkeypatch.context() as m:
            m.setattr(V, broken, boom)
            if broken == "pit_value":
                m.setattr(V, "mechanism_check", lambda e, **k: {"ok": True})
            out = V.apply_b18(dict(rec))  # other None: the PIT path that raises
        assert out["paired"]["log_ratio"] == 0.01 and out["ok"] is None and "b18_error" not in out
        diag = out["mechanism" if broken == "mechanism_check" else "pit"]
        assert "no back-to-back batches" in diag["error"]
    with monkeypatch.context() as m:  # legacy: unchanged, the error still propagates
        m.setattr(V, "mechanism_check", boom)
        with pytest.raises(ValueError):
            V.apply_b18({"ok": False, "load": 0.5})

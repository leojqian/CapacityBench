"""analysis/tierc_analysis.py: the tier (c) confirmatory analysis (replay, the per-GPU UUID primary, the container
sensitivity, the claims, the report-only rescale). Every test reads the synthetic B1.8a file of
tests/test_inrun_rebuild.py relabelled as tier (c) at W = 20; none reads a real tier (c) file (none exists)."""
import copy
import functools
import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path

import pytest

from analysis import tierc_analysis as TA  # before test_inrun_rebuild: the frozen build_profiles import cycle
from analysis import rebuild_tiers as RT
from capacitybench.generate_v2 import V2_REARM_MS
from capacitybench.schema import GapModel
from modal_profiling import specs as S
from modal_profiling import tierc as TC
from modal_profiling import validate as V
import test_inrun_rebuild as TI  # tests/ is on sys.path

NAMES = {"T4": "Tesla T4", "L4": "NVIDIA L4"}
PLANNED = {"T4": 3, "L4": 3}
LOADS = S.VALIDATION_LOADS


# ----------------------------------------------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def _base(w_ms: float, heavy: bool = False) -> str:
    """The synthetic file at W = w_ms without the heavy gap tail on T4 container 2 (a deliberate departure from the
    model, for Task 4's estimators; tier (a)'s precedent, tests/test_rebuild_tiers.py _tail_free_doc); with it if
    `heavy` (the negative control)."""
    if heavy:
        return TI._build("base", w_ms)[0]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(TI, "HEAVY", None)
        return TI._build.__wrapped__("base", w_ms)[0]


def _tierc_doc(w_ms: float = 20.0, uuids: dict | None = None, heavy: bool = False) -> dict:
    """The synthetic file relabelled "tierc": each record gets its tierc_check (tierc.check_record), a host with
    fp_before.uuid (default distinct per container; `uuids` maps (gpu, container_index) to another), cal_ms, the
    stamped B = 16 and W = 20, and its load_order (ruling R9)."""
    doc = json.loads(_base(w_ms, heavy))
    for gpu, g in doc["gpus"].items():
        h = TI.true_h(gpu)
        for e in g["validation"]:
            ci = e["container_index"]
            uuid = (uuids or {}).get((gpu, ci), f"GPU-{gpu}-{ci}")
            for k in ("paired", "pit_seed_base"):
                e.pop(k)
            fp = {"name": NAMES[gpu], "uuid": uuid}
            first = TC.first_load(ci)
            e.update(protocol=S.TIERC_PROTOCOL, max_batch=16, wait_ms=20,
                     load_order=[first] + [ld for ld in LOADS if ld != first],
                     host={"cal_ms": {str(b): h[b] for b in (1, 4, 16)}, "fp_before": fp, "fp_after": dict(fp)})
            TC.check_record(e)
            assert "tierc_check" in e
    return doc


def _truth_profiles(scale: float = 1.0) -> dict:
    """A rebuilt-profile file (profiles_rebuilt.json's shape) from the synthetic truth: h'(b) = h(b) + (g1_gpu -
    g_common) + gamma (b - 1), times `scale`; g_common the median of g1; nb = NB_TRUE."""
    v = TI.VARIANTS["base"]
    gc = statistics.median(p[3] for p in v.values())
    gpus, inrun = {}, {}
    for gpu, (_, _, gamma, g1) in v.items():
        h = TI.true_h(gpu)
        gpus[gpu] = {"latency_ms": {str(b): scale * (h[b] + (g1 - gc) + gamma * (b - 1)) for b in h},
                     "overhead_blocking_ms": gc}
        inrun[gpu] = {"gamma": gamma}
    return {"rerank-std": {"gpus": gpus, "nonblocking_overhead_ms": TI.NB_TRUE,
                           "gap_model": {"family": "log_t", "median_ms": gc, "scale": 0.1, "df": 8.0,
                                         "lo_ms": 0.6 * gc, "cap_ms": 1.5 * gc},
                           "provenance": {"inrun": {"g_common": gc, "gpus": inrun, "sweep_h_ms": TI.SWEEP_H}}}}


def _write(path: Path, obj) -> str:
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _stamp(doc: dict, sha: str) -> dict:
    """Every record stamped with the profiles_sha256 it ran with, as profile_modal stamps it."""
    for g in doc["gpus"].values():
        for e in g["validation"]:
            e["profiles_sha256"] = sha
    return doc


def _truth_prof(scale: float = 1.0) -> dict:
    """tierc.profile_inputs' output on _truth_profiles(scale)."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "profiles_rebuilt.json"
        return TC.profile_inputs(p, expected_sha256=_write(p, _truth_profiles(scale)))


def _set_log_ratios(monkeypatch, values):
    """Stub validate.end_to_end_check: log_ratio values[(gpu, container_index, load)] (or values(gpu, ci, load));
    sim_p95_ms is the table's h'(16), so the rescale elasticity is exactly 1. Asserts the pinned replay arguments."""
    calls = []

    def e2e(entry, profile_table, blocking_ms, gap_model, **k):
        assert entry["protocol"] == S.B18A_PROTOCOL  # read through the view
        assert k["accounting"] == "v2b" and k["max_batch"] == 16 and k["wait_ms"] == 20
        assert k["rearm_ms"] == V2_REARM_MS and k["fifo"] is not None and k["fifo"]["exact"]
        assert isinstance(gap_model, GapModel)
        _, gpu, ci = entry["container_ids"][0].split("-")
        key = (gpu, int(ci), entry["load"])
        calls.append((key, k.get("n_boot")))
        lr = values(*key) if callable(values) else values[key]
        return {"excluded": False, "log_ratio": lr, "sim_p95_ms": float(profile_table[16]), "measured_p95_ms": 1.0,
                "n_requests": 1, "accounting": "v2b", "max_batch": k["max_batch"], "wait_ms": k["wait_ms"]}

    monkeypatch.setattr(TA.V, "end_to_end_check", e2e)
    return calls


def _per(values_by_cond: dict):
    """values(gpu, ci, load) from {(gpu, load): [log r of container 0, 1, 2]}."""
    return lambda gpu, ci, load: values_by_cond[(gpu, load)][ci]


@pytest.fixture(scope="module")
def truth():
    doc = TA.prepare(_tierc_doc())
    return doc, TA.results(doc, _truth_prof(), planned_k=PLANNED)


# ------------------------------------------------------------------------------------------------------- tests
def test_replay_equals_end_to_end_check_on_a_relabelled_copy(truth, monkeypatch):
    doc, res = truth
    prof = _truth_prof()
    runs = res["runs"]
    assert len(runs) == 12
    for r in runs:
        e = next(x for x in doc["gpus"][r["gpu"]]["validation"]
                 if (x["container_index"], x["load"]) == (r["container"], r["load"]))
        hand = {**copy.deepcopy(e), "protocol": S.B18A_PROTOCOL, "paired": copy.deepcopy(e["tierc_check"])}
        ref = V.end_to_end_check(hand, prof["tables"][r["gpu"]], prof["blocking_ms"][r["gpu"]],
                                 GapModel(**prof["gap_model"]), accounting="v2b", max_batch=16, wait_ms=20,
                                 rearm_ms=V2_REARM_MS, nonblocking_ms=prof["nb"])
        assert r["log_ratio"] == ref["log_ratio"] and r["sim_p95_ms"] == ref["sim_p95_ms"]
        assert r["wait_ms"] == 20 and r["max_batch"] == 16
        assert r["uuid"] == f"GPU-{r['gpu']}-{r['container']}" and r["load_order"] == e["load_order"]
    # prepare is idempotent and computes no r
    monkeypatch.setattr(TA.V, "end_to_end_check", lambda *a, **k: pytest.fail("prepare computed r"))
    raw = _tierc_doc()
    for g in raw["gpus"].values():
        for e in g["validation"]:
            del e["tierc_check"]  # pending: prepare runs the run-time step (the clock check) on it
    once = TA.prepare(raw)
    assert all("tierc_check" in e for g in once["gpus"].values() for e in g["validation"])
    assert TA.prepare(once) == once
    assert not any(k in e for g in once["gpus"].values() for e in g["validation"] for k in ("paired", "log_ratio"))


def test_refuses_a_record_stamped_with_another_batching(monkeypatch):
    _set_log_ratios(monkeypatch, lambda *k: 0.0)
    doc = _tierc_doc()
    doc["gpus"]["L4"]["validation"][3]["wait_ms"] = 10
    with pytest.raises(ValueError, match="wait_ms"):
        TA.results(doc, _truth_prof(), planned_k=PLANNED)


def test_truth_profile_is_centred(truth):
    _, res = truth
    conds = res["conditions"]
    assert sorted(conds) == ["L4 load=0.5", "L4 load=0.8", "T4 load=0.5", "T4 load=0.8"]
    for c in conds.values():
        p = c["primary"]
        assert p["k"] == 3 and abs(p["mean_log_ratio"]) < 0.02
        assert p["outcome3"] in ("pass", "fail", "inconclusive")
        assert c["k_containers"] == c["k_uuid"] == 3 and c["k_eff"] == 3.0 and c["stopped_short"] is False
        assert 0 < c["measured_utilisation"] < 1


def test_claim_mapping(monkeypatch):
    _set_log_ratios(monkeypatch, _per({("T4", 0.5): [0.01, -0.01, 0.0], ("T4", 0.8): [0.02, 0.0, 0.01],
                                       ("L4", 0.8): [0.05, 0.12, 0.0], ("L4", 0.5): [0.30, 0.31, 0.29]}))
    res = TA.results(_tierc_doc(), _truth_prof(), planned_k=PLANNED)
    out3 = {c: v["primary"]["outcome3"] for c, v in res["conditions"].items()}
    assert out3 == {"T4 load=0.5": "pass", "T4 load=0.8": "pass", "L4 load=0.8": "inconclusive", "L4 load=0.5": "fail"}
    cl = res["claims"]
    assert cl["conditions"]["T4 load=0.5"]["claim"] == cl["conditions"]["T4 load=0.8"]["claim"] == "established"
    assert "reason" not in cl["conditions"]["T4 load=0.5"]
    assert cl["conditions"]["L4 load=0.8"] == {"claim": "not_established", "reason": "inconclusive",
                                               "outcome3": "inconclusive"}
    assert cl["conditions"]["L4 load=0.5"]["reason"] == "fail"
    assert cl["gpus"] == {"T4": "established", "L4": "not_established"}
    assert cl["headline"] == {"primary": "all_tasks", "secondary_excludes_oracle_gpus": ["L4"]}
    sr = res["sensitivity_rescale"]
    assert sorted(sr["gpus"]) == ["L4"]  # report-only, for the not-established GPUs
    l4 = sr["gpus"]["L4"]
    for ld, m in ((0.5, 0.30), (0.8, 0.17 / 3)):
        x = l4["loads"][str(ld)]
        assert x["elasticity"] == pytest.approx(1.0) and x["factor"] == pytest.approx(math.exp(-m))
    assert l4["factor"] == pytest.approx(math.exp(-(0.30 + 0.17 / 3) / 2))


def test_shifted_profile_moves_back():
    doc = TA.prepare(_tierc_doc())
    res = TA.results(doc, _truth_prof(1.15), planned_k=PLANNED)
    sr = res["sensitivity_rescale"]["gpus"]
    assert sorted(sr) == ["L4", "T4"]  # a 15% shift establishes neither
    for gpu, s in sr.items():
        for ld in LOADS:
            x = s["loads"][str(ld)]
            assert x["mean_log_ratio"] > 0 and x["elasticity"] > 0
        # observed once against the generator: T4 0.9010, L4 0.8962 (mean log r 0.40-0.53, elasticity 3.4-6.6). Not
        # 1 / 1.15 = 0.8696: the elasticity is local, taken at the shifted h', where queueing makes the p95 steeper
        assert 0.88 < s["factor"] < 0.92


def test_uuid_repeats(monkeypatch):
    vals = {("T4", ld): [0.02, 0.04, -0.01] for ld in LOADS} | {("L4", ld): [0.0, 0.01, -0.01] for ld in LOADS}
    _set_log_ratios(monkeypatch, _per(vals))
    res = TA.results(_tierc_doc(uuids={("T4", 1): "GPU-T4-0"}), _truth_prof(), planned_k=PLANNED)
    for ld in LOADS:
        c = res["conditions"][f"T4 load={ld}"]
        assert c["primary"]["k"] == 2 and c["primary"]["outcome3"] == "not_testable"
        assert res["claims"]["conditions"][f"T4 load={ld}"]["reason"] == "not_testable"
        assert c["container_sensitivity"]["k"] == 3 and c["container_sensitivity"]["outcome3"] != "not_testable"
        assert c["k_containers"] == 3 and c["k_uuid"] == 2 and c["k_eff"] == pytest.approx(9 / 5)
        assert c["uuid_sizes"] == {"GPU-T4-0": 2, "GPU-T4-2": 1}
        unit = next(u for u in c["units"] if u["unit"] == "GPU-T4-0")
        assert unit["log_ratio"] == pytest.approx(0.03) and unit["containers"] == [0, 1]
        assert c["primary"]["mean_log_ratio"] == pytest.approx((0.03 - 0.01) / 2)
    assert res["conditions"]["L4 load=0.5"]["k_uuid"] == 3


def test_missing_uuid_is_its_own_unit(monkeypatch):
    _set_log_ratios(monkeypatch, lambda *k: 0.0)
    doc = _tierc_doc()
    for e in doc["gpus"]["L4"]["validation"]:
        if e["container_index"] == 2:
            del e["host"]
    res = TA.results(TA.prepare(doc), _truth_prof(), planned_k=PLANNED)
    for ld in LOADS:
        c = res["conditions"][f"L4 load={ld}"]
        assert c["k_uuid"] == 3 and "missing:ta-L4-2" in c["uuid_sizes"]
        assert c["uuid_missing"] == ["missing:ta-L4-2"]
        assert next(u for u in c["units"] if u["unit"] == "missing:ta-L4-2")["uuid_missing"] is True
    run = next(r for r in res["runs"] if (r["gpu"], r["container"]) == ("L4", 2))
    assert run["uuid"] is None and run["uuid_missing"] is True
    assert res["conditions"]["T4 load=0.5"]["uuid_missing"] == []


def test_stop_freezes_and_marks_stopped_short(monkeypatch):
    calls = _set_log_ratios(monkeypatch, lambda *k: 0.0)
    doc = _tierc_doc()
    doc[V.STOP_KEY] = {"reason": "owner", "note": "x", "last_index": {"T4": 1, "L4": 2}}
    res = TA.results(doc, _truth_prof(), planned_k={"T4": 5, "L4": 3})
    assert {(g, ci) for (g, ci, _), _ in calls if g == "T4"} == {("T4", 0), ("T4", 1)}  # container 2 never replayed
    for ld in LOADS:
        t4, l4 = res["conditions"][f"T4 load={ld}"], res["conditions"][f"L4 load={ld}"]
        assert t4["k_containers"] == 2 and t4["primary"]["outcome3"] == "not_testable" and t4["stopped_short"] is True
        assert res["claims"]["conditions"][f"T4 load={ld}"] == {"claim": "not_established", "reason": "stopped_short",
                                                               "outcome3": "not_testable"}
        assert l4["k_containers"] == 3 and l4["stopped_short"] is False and l4["primary"]["outcome3"] == "pass"
        assert res["claims"]["conditions"][f"L4 load={ld}"]["claim"] == "established"
    assert res["claims"]["gpus"] == {"T4": "not_established", "L4": "established"}


def test_refuses_an_incomplete_run(tmp_path, monkeypatch):
    _set_log_ratios(monkeypatch, lambda *k: 0.0)
    doc = _tierc_doc()
    with pytest.raises(TA.IncompleteRun, match="T4"):
        TA.results(doc, _truth_prof(), planned_k={"T4": 5, "L4": 3})
    m, prof, cal = tmp_path / "m.json", tmp_path / "profiles.json", tmp_path / "cal.json"
    sha = _write(prof, _truth_profiles())
    _write(m, _stamp(doc, sha))
    monkeypatch.setattr(S, "TIERC_PROFILES_SHA256", sha)
    monkeypatch.setattr(S, "TIERC_CALIBRATION_SHA256", _write(cal, json.loads(_base(10.0))))
    out = tmp_path / "res.json"
    assert TA.main([str(m), "--out", str(out), "--profiles", str(prof), "--calibration", str(cal)]) == 2  # T4 12
    assert not out.exists()


def test_alpha_is_0p05(truth):
    _, res = truth
    for c in res["conditions"].values():
        assert c["primary"]["confidence"] == 0.90 and c["primary"]["alpha"] == S.TIERC_ALPHA
        assert c["container_sensitivity"]["confidence"] == 0.90


def _hand_record():
    """Five batches on a container clock 500 s ahead: starts 30, 100, 200, 300, 400 s (client), handlers 40, 50,
    100, 150, 200 ms; one request each, sent 10 ms before its batch starts, replied 2 ms after it ends. The batch at
    30 s is in the warm-up, so the utilisation is (50 + 100 + 150 + 200) ms / 600 s."""
    starts, hs = (30.0, 100.0, 200.0, 300.0, 400.0), (40.0, 50.0, 100.0, 150.0, 200.0)
    batches, rows = [], []
    for k, (st, h) in enumerate(zip(starts, hs)):
        batches.append([500.0 + st, 500.0 + st + h / 1000, 1, k + 1])
        rows.append([st - 0.01, round(10.0 + h + 2.0, 3), k + 1, st - 0.01, 1_000_000 + k])
    return {"protocol": S.B18A_PROTOCOL, "attribution": "exact", "duration_s": 660, "n": 5, "reply_mismatch": 0,
            "batches": batches, "requests": rows}


def test_utilisation_on_a_hand_record():
    e = _hand_record()
    line = V.clock_line(e)
    assert line["exact"] and not line["excluded"]
    assert TA.utilisation(e, line) == pytest.approx(0.5 / 600, rel=1e-9)


def test_cli_is_deterministic_and_checks_hashes(tmp_path, monkeypatch):
    _set_log_ratios(monkeypatch, _per({(g, ld): [0.01, -0.01, 0.0] for g in PLANNED for ld in LOADS}))
    monkeypatch.setattr(S, "TIERC_K", dict(PLANNED))
    m, prof, cal = tmp_path / "m.json", tmp_path / "profiles.json", tmp_path / "cal.json"
    prof_sha, cal_sha = _write(prof, _truth_profiles()), _write(cal, json.loads(_base(10.0)))
    _write(m, _stamp(_tierc_doc(), prof_sha))
    with monkeypatch.context() as mp:
        mp.setattr(S, "TIERC_PROFILES_SHA256", prof_sha)
        mp.setattr(S, "TIERC_CALIBRATION_SHA256", cal_sha)
        outs = []
        for i in range(2):
            o = tmp_path / "out" / f"res{i}.json"
            assert TA.main([str(m), "--out", str(o), "--profiles", str(prof), "--calibration", str(cal)]) == 0
            outs.append(o.read_bytes())
        assert outs[0] == outs[1]
        res = json.loads(outs[0])
        assert res["inputs"]["measured"] == {"name": "m.json", "sha256": RT.sha256(m)}
        assert res["inputs"]["profiles"] == {"name": "profiles.json", "sha256": prof_sha}
        assert res["inputs"]["calibration"] == {"name": "cal.json", "sha256": cal_sha}
        assert res["inputs"]["rule"] == TA.RULE == "tierc-r3"
        assert res["inputs"]["replay"] == {"accounting": "v2b", "max_batch": 16, "wait_ms": 20,
                                           "rearm_ms": V2_REARM_MS, "nonblocking_ms": TI.NB_TRUE}
        assert res["claims"]["gpus"] == {"T4": "established", "L4": "established"}
        assert res["diagnostics"]["decides"] is False and res["b4_report"]["decides"] is False
        assert sorted(res["diagnostics"]["gpus"]) == ["L4", "T4"]
        assert str(tmp_path) not in outs[0].decode()
        # a calibration file other than the registered one
        bad = tmp_path / "bad.json"
        _write(bad, {"x": 1})
        o = tmp_path / "bad_out.json"
        assert TA.main([str(m), "--out", str(o), "--profiles", str(prof), "--calibration", str(bad)]) == 2
        assert not o.exists()
    # the real registered constant against a temp profiles file
    o = tmp_path / "real.json"
    assert S.TIERC_PROFILES_SHA256 == "ff8806a4183d02bfe5d595181d98afe64d0c4002dab64e8ada19c18aed76feaf"
    assert TA.main([str(m), "--out", str(o), "--profiles", str(prof), "--calibration", str(cal)]) == 2
    assert not o.exists()


# ------------------------------------------------------------------- Task 5a review Minors (folded in by Task 5b)
def _cli_inputs(tmp_path, monkeypatch, doc, stamp=True):
    """Measured, profiles and calibration files in tmp_path, the registered sha256 constants patched to them."""
    m, prof, cal = tmp_path / "m.json", tmp_path / "profiles.json", tmp_path / "cal.json"
    prof_sha = _write(prof, _truth_profiles())
    _write(m, _stamp(doc, prof_sha) if stamp else doc)
    monkeypatch.setattr(S, "TIERC_K", dict(PLANNED))
    monkeypatch.setattr(S, "TIERC_PROFILES_SHA256", prof_sha)
    monkeypatch.setattr(S, "TIERC_CALIBRATION_SHA256", _write(cal, json.loads(_base(10.0))))
    return [str(m), "--profiles", str(prof), "--calibration", str(cal)], prof_sha


def test_cli_refuses_an_unreplayable_record(tmp_path, monkeypatch, capsys):
    """M1: an error other than IncompleteRun (here a replay error) is a refusal naming the record: exit 2, nothing
    written; the record is not excluded."""
    def boom(gpu, ci, load):
        if (gpu, ci, load) == ("L4", 1, 0.8):
            raise IndexError("no request after the warm-up")
        return 0.0

    _set_log_ratios(monkeypatch, boom)
    args, _ = _cli_inputs(tmp_path, monkeypatch, _tierc_doc())
    out = tmp_path / "res.json"
    assert TA.main(args + ["--out", str(out)]) == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "L4 container 1 load 0.8" in err and "no request after the warm-up" in err and "nothing written" in err


def test_run_time_exclusions_are_listed(monkeypatch):
    """M2 (and fix round 1, Minors 2-3): per condition, the containers excluded at run time with their reasons
    (run_time_excluded), and those whose run-time step stored an error, with its message (run_time_errors);
    disclosure only."""
    _set_log_ratios(monkeypatch, lambda *k: 0.0)
    doc = _tierc_doc()
    for g in doc["gpus"].values():
        for e in g["validation"]:
            del e["tierc_check"]  # pending: prepare applies the run-time exclusions
            if (e["host"]["fp_before"]["name"], e["container_index"]) == ("Tesla T4", 1):
                e["host"]["fp_before"]["name"] = "NVIDIA A10G"
            if e["container_ids"] == ["ta-L4-2"]:
                e["where"]["fixed"]["regions"] = ["us-east"]
            if e["container_ids"] == ["ta-L4-1"] and e["load"] == 0.5:
                e["reply_mismatch"] = 1  # the run-time step raises: b18_error on this phase only
    doc[V.STOP_KEY] = {"reason": "owner", "note": "x", "last_index": {"T4": 2, "L4": 2}}
    res = TA.results(TA.prepare(doc), _truth_prof(), planned_k=PLANNED)
    for ld in LOADS:
        t4, l4 = res["conditions"][f"T4 load={ld}"], res["conditions"][f"L4 load={ld}"]
        assert [(x["container"], x["host"], x["reason"]) for x in t4["run_time_excluded"]] == [
            (1, "ta-T4-1", "wrong_gpu")]
        assert "A10G" in t4["run_time_excluded"][0]["detail"]
        assert [(x["container"], x["reason"]) for x in l4["run_time_excluded"]] == [(2, "region")]
        assert t4["run_time_errors"] == []
        (err,) = l4["run_time_errors"]
        assert (err["container"], err["host"], [x["load"] for x in err["errors"]]) == (1, "ta-L4-1", [0.5])
        assert "another request" in err["errors"][0]["error"]
        assert "excluded" not in t4  # a list under that name would read as a boolean elsewhere
        assert t4["k_containers"] == 2 and l4["k_containers"] == 1
    assert res["claims"]["gpus"] == {"T4": "not_established", "L4": "not_established"}  # k = 2: not_testable
    clean = TA.results(TA.prepare(_tierc_doc()), _truth_prof(), planned_k=PLANNED)
    assert all(c["run_time_excluded"] == [] == c["run_time_errors"] for c in clean["conditions"].values())


def test_hostless_missing_uuid_containers_stay_apart(monkeypatch):
    """M3: a container with no UUID and no host id is its own unit, missing:c<container_index>."""
    _set_log_ratios(monkeypatch, lambda *k: 0.0)
    doc = _tierc_doc()
    for e in doc["gpus"]["L4"]["validation"]:
        if e["container_index"] in (1, 2):
            del e["host"]
            del e["where"]["fixed"]["container_ids"]
    res = TA.results(doc, _truth_prof(), planned_k=PLANNED)
    for ld in LOADS:
        c = res["conditions"][f"L4 load={ld}"]
        assert c["k_uuid"] == 3 and c["uuid_missing"] == ["missing:c1", "missing:c2"]
        assert c["uuid_sizes"] == {"GPU-L4-0": 1, "missing:c1": 1, "missing:c2": 1}


def test_cli_refuses_a_record_run_with_another_profile(tmp_path, monkeypatch, capsys):
    """M4: every usable record's stamped profiles_sha256 must be the profile file's; a mismatch or a missing stamp is
    a refusal (exit 2, nothing written)."""
    _set_log_ratios(monkeypatch, lambda *k: 0.0)
    doc = _tierc_doc()
    args, sha = _cli_inputs(tmp_path, monkeypatch, doc)
    doc = _stamp(doc, sha)
    doc["gpus"]["T4"]["validation"][2]["profiles_sha256"] = "0" * 64
    _write(Path(args[0]), doc)
    out = tmp_path / "res.json"
    assert TA.main(args + ["--out", str(out)]) == 2 and not out.exists()
    e = doc["gpus"]["T4"]["validation"][2]
    err = capsys.readouterr().err
    assert f"T4 container {e['container_index']} load {e['load']}" in err and "0" * 64 in err and sha in err
    del e["profiles_sha256"]
    _write(Path(args[0]), doc)
    assert TA.main(args + ["--out", str(out)]) == 2 and not out.exists()
    assert "None" in capsys.readouterr().err


def test_heavy_gap_tail_is_a_negative_control():
    """M5: with the heavy gap tail on T4 container 2 (synthetic_b18a_doc's default), the v2b replay (constant gap)
    is faster than measured there: that container's unit log r is clearly negative at both loads, and the other
    containers, whose data are unchanged, give exactly their tail-free values. (Observed by the Task 5a reviewer and
    again here: -0.225 at load 0.5 and -0.188 at 0.8, against -0.072 and -0.080 tail-free. The others reach |log r|
    0.09 tail-free through the host effects, so a +-0.05 band around 0 could not hold.)"""
    prof = _truth_prof()
    on = TA.results(TA.prepare(_tierc_doc(heavy=True)), prof, planned_k=PLANNED)["conditions"]
    off = TA.results(TA.prepare(_tierc_doc()), prof, planned_k=PLANNED)["conditions"]
    for ld in LOADS:
        for gpu in PLANNED:
            u_on = {u["unit"]: u["log_ratio"] for u in on[f"{gpu} load={ld}"]["units"]}
            u_off = {u["unit"]: u["log_ratio"] for u in off[f"{gpu} load={ld}"]["units"]}
            for unit, x in u_on.items():
                if unit == "GPU-T4-2":
                    assert x < -0.1 and x < u_off[unit] - 0.05, (ld, x, u_off[unit])
                else:
                    assert x == u_off[unit], (ld, unit)


def test_cli_refuses_an_unreadable_profile(tmp_path, monkeypatch, capsys):
    """Fix round 1, Minor 1: a failure reading the profile inputs is a named refusal (exit 2), not a traceback."""
    args, _ = _cli_inputs(tmp_path, monkeypatch, _tierc_doc())

    def bad(*a, **k):
        raise KeyError("rerank-std")

    monkeypatch.setattr(TA.TC, "profile_inputs", bad)
    out = tmp_path / "res.json"
    assert TA.main(args + ["--out", str(out)]) == 2 and not out.exists()
    assert "KeyError" in capsys.readouterr().err

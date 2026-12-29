"""analysis/rebuild_tiers.py: tiers (a) and (b) of the rebuilt rerank-std profile (design revision 3.1, D5),
report-only. Every test reads the synthetic B1.8a file of tests/test_inrun_rebuild.py; none reads the real one."""
import copy
import json
import math

import pytest

import test_inrun_rebuild as TI  # tests/ is on sys.path
from analysis import rebuild_tiers as RT
from modal_profiling import validate as V
from test_inrun_rebuild import SWEEP_H, synthetic_b18a_doc


def _tail_free_doc() -> dict:
    """The base synthetic file without the heavy gap tail on T4 container 2, so the simulator is the truth on every
    container (the tail is a deliberate departure from the model, for Task 4's estimator tests)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(TI, "HEAVY", None)
        return json.loads(TI._build.__wrapped__("base")[0])


@pytest.fixture(scope="module")
def perfect():
    return RT.tiers(_tail_free_doc(), sweep=SWEEP_H)


def _spy(monkeypatch, log_ratio=lambda gpu, load: 0.0):
    """Record every rebuild call (select, key_floor) and stub the end-to-end replay: its sim_p95_ms carries the index
    of the rebuild call whose table it was given, and log_ratio(gpu, load) sets the ratio."""
    calls, real = [], RT.IR.rebuild

    def rebuild(doc, *a, select=None, key_floor=3, sweep=None, extrapolate_top=False, **k):
        assert sweep is not None  # every fold gets the sweep explicitly; none reads a file
        out = real(doc, *a, select=select, key_floor=key_floor, sweep=sweep, extrapolate_top=extrapolate_top, **k)
        calls.append({"select": select, "key_floor": key_floor, "extrapolate_top": extrapolate_top,
                      "tables": [g["latency_ms"] for g in out["gpus"].values()]})  # references, kept alive
        return out

    def e2e(entry, profile_table, blocking_ms, gap_model, **k):
        assert k["accounting"] == "v2b" and k["max_batch"] == 16 and k["wait_ms"] == 10
        idx = next(i for i, c in enumerate(calls) if any(profile_table is t for t in c["tables"]))
        return {"excluded": False, "log_ratio": log_ratio(entry["_gpu"], entry["load"]), "sim_p95_ms": float(idx),
                "measured_p95_ms": 1.0, "n_requests": 1}

    monkeypatch.setattr(RT.IR, "rebuild", rebuild)
    monkeypatch.setattr(RT.V, "end_to_end_check", e2e)
    return calls


def _tagged(doc):
    for gpu, g in doc["gpus"].items():
        for e in g["validation"]:
            e["_gpu"] = gpu
    return doc


def _phases(doc):
    return [(gpu, ci, load, e.get("session")) for (gpu, ci, _), pr in V._b18a_pairs(doc).items() for load, e in pr.items()]


def test_tier_a_on_perfect_synthetic_is_near_zero(perfect):
    a = perfect["a"]
    assert sorted(a["conditions"]) == ["L4 load=0.5", "L4 load=0.8", "T4 load=0.5", "T4 load=0.8"]
    for c in a["conditions"].values():
        assert c["k"] == 3 and abs(c["mean_log_ratio"]) < 0.02
        assert c["outcome3"] in ("pass", "fail", "inconclusive")
    assert a["stop_a"] is False
    b = perfect["b"]
    assert sorted(b["loco"]["conditions"]) == sorted(a["conditions"])
    assert sorted(b["cross_load"]["conditions"]) == ["L4 load=0.8", "T4 load=0.8"]
    assert isinstance(b["go_no_go"], bool)


def test_output_is_deterministic(perfect):
    again = RT.tiers(_tail_free_doc(), sweep=SWEEP_H)
    assert RT.dumps(again) == RT.dumps(perfect)


def test_loco_refits_without_the_held_out_container(monkeypatch):
    doc = _tagged(synthetic_b18a_doc())
    calls = _spy(monkeypatch)
    out = RT.tiers(doc, sweep=SWEEP_H)
    phases = _phases(doc)
    runs = [r for c in out["b"]["loco"]["conditions"].values() for r in c["runs"]]
    assert len(runs) == len(phases) == 12
    for r in runs:
        sel = calls[int(r["sim_p95_ms"])]["select"]
        kept = {(g, ci) for g, ci, ld, s in phases if sel(g, ci, ld, s)}
        assert (r["gpu"], r["container"]) not in kept  # the held-out container, at either load, is not in the fit
        assert kept == {(g, ci) for g, ci, _, _ in phases} - {(r["gpu"], r["container"])}  # everything else is
    # tier (a) uses the full-data rebuild (no select)
    a_runs = [r for c in out["a"]["conditions"].values() for r in c["runs"]]
    assert {calls[int(r["sim_p95_ms"])]["select"] for r in a_runs} == {None}
    # cross-load: the load-0.8 phases are predicted from a fit on load 0.5 only
    for c in out["b"]["cross_load"]["conditions"].values():
        for r in c["runs"]:
            call = calls[int(r["sim_p95_ms"])]
            sel = call["select"]
            assert r["load"] == 0.8 and {ld for g, ci, ld, s in phases if sel(g, ci, ld, s)} == {0.5}
            assert call["extrapolate_top"] is True  # only the cross-load fit extrapolates above its top key
    assert [c["extrapolate_top"] for c in calls].count(True) == 1


def test_fold_floor_min_3_k_minus_1(monkeypatch):
    assert [RT.fold_floor(k) for k in (2, 3, 4, 5, 13)] == [1, 2, 3, 3, 3]
    doc = _tagged(synthetic_b18a_doc())
    for e in [x for x in doc["gpus"]["T4"]["validation"] if x["container_index"] == 0]:  # T4 gets a 4th container
        e4 = copy.deepcopy(e)
        e4["container_index"] = 3
        e4["container_ids"] = e4["where"]["fixed"]["container_ids"] = ["ta-T4-3"]
        doc["gpus"]["T4"]["validation"].append(e4)
    calls = _spy(monkeypatch)
    out = RT.tiers(doc, sweep=SWEEP_H)
    folds = out["b"]["loco"]["folds"]
    assert len(folds) == 7 and {f["held_out"][0]: f["key_floor"] for f in folds} == {"T4": 3, "L4": 2}
    phases = _phases(doc)
    for f in folds:  # the floor is the one passed to the rebuild that leaves out exactly that container
        gpu, ci = f["held_out"][:2]
        call = next(c for c in calls if c["select"] is not None
                    and {(g, i) for g, i, ld, s in phases if not c["select"](g, i, ld, s)} == {(gpu, ci)})
        assert call["key_floor"] == f["key_floor"]
    assert [c["key_floor"] for c in calls if c["select"] is None] == [3] and out["b"]["cross_load"]["key_floor"] == 3


def test_loso_not_testable_with_one_session(monkeypatch):
    doc = _tagged(synthetic_b18a_doc())
    _spy(monkeypatch)
    out = RT.tiers(doc, sweep=SWEEP_H)  # the synthetic file, like the real one, stores no session
    loso = out["b"]["loso"]
    assert {c["outcome3"] for c in loso["conditions"].values()} == {"not_testable"}
    assert loso["folds"] == []
    for gpu, g in doc["gpus"].items():  # T4 spans two sessions; L4 all in one
        for e in g["validation"]:
            e["session"] = "r1" if gpu == "L4" or e["container_index"] == 0 else "r2"
    calls = _spy(monkeypatch)
    out = RT.tiers(doc, sweep=SWEEP_H)
    loso = out["b"]["loso"]
    assert loso["conditions"]["L4 load=0.5"]["outcome3"] == "not_testable"
    assert loso["conditions"]["T4 load=0.5"]["k"] == 3  # every T4 container predicted once, by the fold without its session
    assert sorted((f["gpu"], f["session"], f["key_floor"], f["error"]) for f in loso["folds"]) == [
        ("T4", "r1", 2, None), ("T4", "r2", 1, None)]
    phases = _phases(doc)
    for r in loso["conditions"]["T4 load=0.8"]["runs"]:
        sel = calls[int(r["sim_p95_ms"])]["select"]
        assert all(not sel(g, ci, ld, s) for g, ci, ld, s in phases if s == r["session"])
        assert all(sel(g, ci, ld, s) for g, ci, ld, s in phases if s != r["session"])
    # a fold that cannot be fitted (one container left in all: no gap scale) is reported, its phases excluded
    for gpu, g in doc["gpus"].items():
        for e in g["validation"]:
            e["session"] = "r2" if (gpu, e["container_index"]) == ("T4", 2) else "r1"
    _spy(monkeypatch)
    loso = RT.tiers(doc, sweep=SWEEP_H)["b"]["loso"]
    bad = next(f for f in loso["folds"] if f["session"] == "r1")
    assert bad["error"] and loso["conditions"]["T4 load=0.5"]["excluded_reasons"] == ["fold_error", "fold_error"]


def test_stop_flags(monkeypatch):
    doc = _tagged(synthetic_b18a_doc())
    _spy(monkeypatch, lambda gpu, load: math.log(1.07) if (gpu, load) == ("L4", 0.8) else 0.0)
    out = RT.tiers(doc, sweep=SWEEP_H)
    assert out["a"]["stop_a"] is False and out["a"]["stop_a_conditions"] == []  # 7% is inside +-10%
    assert out["b"]["go_no_go"] is True  # ... and outside +-5%, in LOCO and cross-load
    assert out["b"]["go_no_go_conditions"] == {"cross_load": ["L4 load=0.8"], "loco": ["L4 load=0.8"]}
    _spy(monkeypatch, lambda gpu, load: math.log(0.88) if (gpu, load) == ("T4", 0.5) else 0.0)
    out = RT.tiers(doc, sweep=SWEEP_H)
    assert out["a"]["stop_a"] is True and out["a"]["stop_a_conditions"] == ["T4 load=0.5"]
    assert out["b"]["go_no_go_conditions"] == {"cross_load": [], "loco": ["T4 load=0.5"]}
    _spy(monkeypatch, lambda gpu, load: math.log(1.04))
    out = RT.tiers(doc, sweep=SWEEP_H)
    assert out["a"]["stop_a"] is False and out["b"]["go_no_go"] is False and out["b"]["go_no_go_missing"] == []


def _failing_cross_load(monkeypatch):
    """Make the cross-load fit raise (its select keeps only load-0.5 phases); every other fit is untouched."""
    real = RT.IR.rebuild

    def rebuild(doc, *a, select=None, **k):
        if select is not None and not select("T4", 0, 0.8, None) and select("T4", 0, 0.5, None):
            raise ValueError("synthetic cross-load failure")
        return real(doc, *a, select=select, **k)

    monkeypatch.setattr(RT.IR, "rebuild", rebuild)


def test_go_no_go_is_none_when_an_estimate_is_missing(monkeypatch):
    doc = _tagged(synthetic_b18a_doc())
    _spy(monkeypatch)
    _failing_cross_load(monkeypatch)
    out = RT.tiers(doc, sweep=SWEEP_H)
    cl = out["b"]["cross_load"]
    assert cl["error"] == "synthetic cross-load failure" and cl["extrapolation"] is None
    assert all(c["mean_log_ratio"] is None and c["excluded_reasons"] == ["fold_error"] * 3 for c in cl["conditions"].values())
    assert out["b"]["go_no_go"] is None  # nothing outside, but the cross-load arm is missing
    assert out["b"]["go_no_go_missing"] == ["cross_load: L4 load=0.8", "cross_load: T4 load=0.8"]


def test_go_no_go_is_true_when_outside_with_a_missing_estimate(monkeypatch):
    doc = _tagged(synthetic_b18a_doc())
    _spy(monkeypatch, lambda gpu, load: math.log(0.9) if (gpu, load) == ("T4", 0.5) else 0.0)
    _failing_cross_load(monkeypatch)
    out = RT.tiers(doc, sweep=SWEEP_H)
    assert out["b"]["go_no_go"] is True and out["b"]["go_no_go_conditions"]["loco"] == ["T4 load=0.5"]
    assert out["b"]["go_no_go_missing"] == ["cross_load: L4 load=0.8", "cross_load: T4 load=0.8"]


def test_cross_load_fallback_runs_are_tagged_and_excluded(monkeypatch):
    doc = _tagged(synthetic_b18a_doc())
    calls = _spy(monkeypatch)
    real_rows = RT.IR.batch_rows
    monkeypatch.setattr(RT.IR, "batch_rows", lambda d, select=None: [  # T4 container 0: no load-0.5 partial batch
        r for r in real_rows(d, select=select) if not (r["gpu"], r["container"], r["kind"]) == ("T4", 0, "partial_queued")])
    cl = RT.tiers(doc, sweep=SWEEP_H)["b"]["cross_load"]
    assert cl["fallback_containers"] == [["T4", 0]]
    t4 = cl["conditions"]["T4 load=0.8"]
    assert t4["k"] == 2 and t4["excluded_reasons"] == ["fallback_in_sample"]
    fb = [r for r in t4["runs"] if r.get("fallback")]
    assert [r["container"] for r in fb] == [0] and fb[0]["excluded"] is True and "log_ratio" in fb[0]
    sel = calls[int(fb[0]["sim_p95_ms"])]["select"]
    assert sel("T4", 0, 0.8, None) and not sel("T4", 1, 0.8, None)  # the fallback container's load-0.8 phase is in the fit
    assert not any(r.get("fallback") for r in cl["conditions"]["L4 load=0.8"]["runs"])


def test_cli_writes_hashes_and_no_absolute_path(tmp_path, monkeypatch):
    _spy(monkeypatch)
    m = tmp_path / "measured.json"
    m.write_text(json.dumps(_tagged(synthetic_b18a_doc())))
    prof = tmp_path / "profiles_measured.json"
    prof.write_text(json.dumps({"rerank-std": {"gpus": {g: {"latency_ms": {"16": v[16] + 5, "32": v[32] + 5},
                                                             "overhead_blocking_ms": 5} for g, v in SWEEP_H.items()}}}))
    monkeypatch.setattr(RT, "PROFILES_PATH", prof)
    out = tmp_path / "tiers.json"
    assert RT.main([str(m), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["inputs"]["measured"]["sha256"] == RT.sha256(m)
    assert res["inputs"]["profiles_measured"]["sha256"] == RT.sha256(prof)
    assert res["inputs"]["sweep_h_ms"] == {g: {str(b): v for b, v in t.items()} for g, t in SWEEP_H.items()}
    assert res["rearm_ms"] == 61.3 and res["wait_ms"] == 10.0 and res["rule"] == RT.TIERS_RULE
    assert str(tmp_path) not in out.read_text()

"""Tier (c) constants and pure helpers (modal_profiling/tierc.py)."""
import hashlib
import re
import json
from pathlib import Path

import pytest

from capacitybench.schema import derive_seed
from modal_profiling import specs as S
from modal_profiling import tierc as T
from modal_profiling import validate as V
from tests.test_b18a_exact import _exact_run
from tests.test_inrun_rebuild import synthetic_b18a_doc

ROOT = Path(__file__).resolve().parents[1]
GPUS = tuple(S.TIERC_K)
# sha256 of modal_profiling/specs.py after the flip commit, as registered in preregistration Addendum 5 and updated
# by the 2026-12-30 cap raise (Deviations table)
SPECS_POSTFLIP_SHA256 = "f526bed0524436c8ac0e747b48947caa0b6758a433b84de98de6a5d4799ba513"


def test_specs_constants():
    assert S.TOTAL_CAP_USD == 210.0
    # TIERC_READY may be True only in the flip commit: specs.py must then be exactly the bytes Addendum 5 registers
    # (ruling R19). Before the flip, the registered sed must reproduce that hash.
    specs = (ROOT / "modal_profiling" / "specs.py").read_text()
    if S.TIERC_READY is False:
        specs = re.sub(r"(?m)^TIERC_READY = False", "TIERC_READY = True", specs)
    assert hashlib.sha256(specs.encode()).hexdigest() == SPECS_POSTFLIP_SHA256
    assert S.TIERC_K == {"T4": 12, "L4": 12, "A10": 12, "L40S": 6, "A100-40GB": 6}
    assert S.TIERC_B4_K == 4 and S.TIERC_BUDGET_USD == 110.0
    assert S.TIERC_PROFILES_SHA256 == hashlib.sha256((ROOT / S.TIERC_PROFILES).read_bytes()).hexdigest()


def test_seeds_are_registered_and_disjoint():
    assert T.seed("T4", 0.5, 3) == derive_seed("validate:r3:T4:0.5", "run", 3)
    assert T.seed("L40S", 0.8, 1, b4=True) == derive_seed("validate:r3b4:L40S:0.8", "run", 1)
    pair = [T.seed(g, ld, i) for g, k in S.TIERC_K.items() for ld in S.VALIDATION_LOADS for i in range(2 * k)]
    b4 = [T.seed(g, 0.8, i, b4=True) for g in S.TIERC_B4_GPUS for i in range(2 * S.TIERC_B4_K)]
    r2 = [V.b18a_seeds(g, ld, i)[0] for g, k in S.TIERC_K.items() for ld in S.VALIDATION_LOADS for i in range(2 * k)]
    assert len(set(pair)) == len(pair) and len(set(b4)) == len(b4)
    assert not set(pair) & set(r2) and not set(pair) & set(b4) and not set(b4) & set(r2)


RATES = {"T4": (3.1565, 5.0505, None), "L4": (4.8691, 7.7905, None), "A10": (7.3707, 11.7932, None),
         "L40S": (14.6730, 23.4769, 17.3545), "A100-40GB": (18.9798, 30.3676, 21.3919)}


@pytest.fixture(scope="module")
def prof():
    return T.profile_inputs()


def test_rates_from_the_rebuilt_profile(prof):
    for g, (r5, r8, r4) in RATES.items():
        assert prof["rates"][g]["pair"][0.5] == pytest.approx(r5, abs=1e-3)
        assert prof["rates"][g]["pair"][0.8] == pytest.approx(r8, abs=1e-3)
        if r4 is None:
            assert "b4" not in prof["rates"][g]
        else:
            assert prof["rates"][g]["b4"][0.8] == pytest.approx(r4, abs=1e-3)
    assert prof["g_common"] == pytest.approx(71.3167, abs=1e-3) and prof["nb"] == pytest.approx(63.9)
    stored = json.loads((ROOT / S.TIERC_PROFILES).read_text())["rerank-std"]["provenance"]["inrun"]["sweep_h_ms"]
    assert prof["sweep"] == {g: {int(b): v for b, v in t.items()} for g, t in stored.items()}
    assert set(prof["gamma"]) == set(GPUS) and set(prof["blocking_ms"]) == set(GPUS)
    assert prof["gap_model"]["family"] == "log_t" and prof["tables"]["T4"][16] == pytest.approx(2463.096)


def test_profile_inputs_refuse_another_file(tmp_path):
    with pytest.raises(ValueError):
        T.profile_inputs(ROOT / "data/v2/profiles_measured.json")
    raw = (ROOT / S.TIERC_PROFILES).read_bytes()
    bad = tmp_path / "p.json"
    bad.write_bytes(raw[:-2] + b" " + raw[-2:])
    with pytest.raises(ValueError, match=S.TIERC_PROFILES_SHA256):
        T.profile_inputs(bad)
    own = hashlib.sha256(bad.read_bytes()).hexdigest()
    assert T.profile_inputs(bad, expected_sha256=own)["nb"] == 63.9
    with pytest.raises(ValueError):
        T.profile_inputs(bad, expected_sha256=None)


def test_first_load():
    assert [T.first_load(i) for i in range(4)] == [0.5, 0.8, 0.5, 0.8]


def test_driver_spec(prof):
    sp = T.driver_spec("T4", 3, "pair", T.first_load(3), prof)
    assert sp["loads"] == [0.8, 0.5]
    assert sp["rates_rps"] == [prof["rates"]["T4"]["pair"][0.8], prof["rates"]["T4"]["pair"][0.5]]
    assert sp["seeds"] == [T.seed("T4", 0.8, 3), T.seed("T4", 0.5, 3)]
    assert sp["cls"] == "B16W20" and sp["max_batch"] == 16 and sp["o1"] is True
    assert sp["table"]["16"] == pytest.approx(2463.096 + prof["g_common"])
    assert sp["blocking_ms"] == prof["g_common"] and sp["o1_home_ms"] == pytest.approx(prof["g_common"] + 63.9)
    b = T.driver_spec("A100-40GB", 2, "b4", 0.8, prof)
    for k in ("table", "blocking_ms", "o1_home_ms", "seeds", "rates_rps", "loads", "duration_s", "wait_ms",
              "max_batch", "cls", "o1", "legacy_sims"):
        assert k in b
    assert b["duration_s"] == 660 and b["wait_ms"] == 20 and b["max_batch"] == 4 and b["cls"] == "B4W20"
    assert b["o1"] is False and b["legacy_sims"] is False and b["loads"] == [0.8]
    assert b["rates_rps"] == [prof["rates"]["A100-40GB"]["b4"][0.8]]
    assert b["seeds"] == [T.seed("A100-40GB", 0.8, 2, b4=True)]
    with pytest.raises(ValueError):
        T.driver_spec("T4", 0, "b4", 0.8, prof)
    with pytest.raises(ValueError):
        T.driver_spec("T4", 0, "other", 0.5, prof)
    with pytest.raises(ValueError):
        T.driver_spec("T4", 0, "pair", 0.6, prof)


def _rec(protocol, ci=0, **kw):
    return {"protocol": protocol, "container_index": ci, "load": 0.5, "duration_s": 660, "attribution": "exact", "tierc_check": {"n": ci},
            **kw}


def test_view_relabels_only_its_protocol():
    doc = {V.STOP_KEY: {"reason": "x", "last_index": 3},
           "gpus": {"T4": {"validation": [{"protocol": "B1.8a", "container_index": 9},
                                          _rec("tierc", 0), _rec("tierc", 1), _rec("tierc-b4", 2)]}}}
    before = json.dumps(doc)
    v = T.b18a_view(doc)
    assert json.dumps(doc) == before
    recs = v["gpus"]["T4"]["validation"]
    assert [r["container_index"] for r in recs] == [0, 1] and all(r["protocol"] == "B1.8a" for r in recs)
    assert all(r["paired"] == r["tierc_check"] for r in recs) and v[V.STOP_KEY] == doc[V.STOP_KEY]
    v4 = T.b18a_view(doc, S.TIERC_B4_PROTOCOL)
    assert [r["container_index"] for r in v4["gpus"]["T4"]["validation"]] == [2]


def test_view_refuses_non_exact_records():
    legacy = _rec("tierc", 4)
    del legacy["attribution"]
    with pytest.raises(ValueError, match="T4 container 4"):
        T.b18a_view({"gpus": {"T4": {"validation": [legacy]}}})
    skipped = {**legacy, "excluded": True, "reason": "did_not_start"}
    assert T.b18a_view({"gpus": {"T4": {"validation": [skipped]}}})["gpus"]["T4"]["validation"]


def test_clock_line_on_the_view_is_the_exact_line():
    rec = synthetic_b18a_doc()["gpus"]["T4"]["validation"][0]
    rec["protocol"] = "tierc"
    assert V.clock_line(rec) is None  # the trap: an unrelabelled record gets no line
    v = T.b18a_view({"gpus": {"T4": {"validation": [rec]}}})["gpus"]["T4"]["validation"][0]
    line = V.clock_line(v)
    assert line is not None
    ref = V.exact_line({**rec, "protocol": S.B18A_PROTOCOL})
    for k, x in ref.items():
        if isinstance(x, (int, float, bool, str)):
            assert line[k] == x, k


def _tierc_exact(**kw):
    rec, _ = _exact_run(dur=120.0, **kw)
    rec["protocol"] = "tierc"
    return rec


def test_check_record():
    rec = _tierc_exact()
    assert T.check_record(rec) is rec and rec["tierc_check"]["exact"] is True
    assert not ({"paired", "log_ratio", "e2e", "excluded"} & set(rec))
    bad = _tierc_exact()
    bad["reply_mismatch"] = 1
    with pytest.raises(ValueError):
        T.check_record(bad)
    clk = _tierc_exact()
    clk["batches"][5][1] += 0.5  # one batch ends 500 ms after its replies arrived
    T.check_record(clk)
    assert clk["excluded"] is True and clk["reason"] == "clock" and "detail" in clk
    no = _tierc_exact()
    del no["attribution"]
    with pytest.raises(ValueError):
        T.check_record(no)


def test_containers_statuses():
    def e(ci, load, **kw):
        return {"protocol": "tierc", "container_index": ci, "load": load, "duration_s": 660, "attribution": "exact",
                "where": {"fixed": {"container_ids": [f"c{ci}"], "regions": ["us-west"]}}, **kw}

    ents = [e(ci, ld, tierc_check={"n": 1}) for ci in range(4) for ld in (0.5, 0.8)]
    ents[2]["where"]["fixed"]["regions"] = ["eu-west"]  # container 1: excluded
    ents[4].pop("tierc_check")  # container 2: pending
    ents[6].pop("tierc_check")
    ents[6]["b18_error"] = "boom"  # container 3: error
    c = T.containers({"gpus": {"T4": {"validation": ents}}}, "T4")
    assert [c[i]["status"] for i in range(4)] == ["usable", "excluded", "pending", "error"]
    assert c[1]["reason"] == "region"


def test_uuid_of():
    assert T.uuid_of({"host": {"fp_before": {"uuid": "GPU-1"}}}) == "GPU-1"
    assert T.uuid_of({}) is None

"""analysis/tierc_analysis.py, Task 5b: the G4 diagnostics and the B = 4 report. Both are report-only ("decides":
False): nothing in them changes a claim. Every test reads the synthetic B1.8a file of tests/test_inrun_rebuild.py
relabelled as tier (c) (tests/test_tierc_analysis.py _tierc_doc), or a hand record; none reads a real file."""
import copy
import json
import math

import pytest

from analysis import tierc_analysis as TA  # before test_inrun_rebuild: the frozen build_profiles import cycle
from capacitybench.generate_v2 import V2_REARM_MS
from capacitybench.schema import GapModel
from modal_profiling import build_profiles as BP
from modal_profiling import inrun_rebuild as IR
from modal_profiling import plan as P
from modal_profiling import specs as S
from modal_profiling import tierc as TC
from modal_profiling import validate as V
import test_tierc_analysis as TT  # tests/ is on sys.path
import test_inrun_rebuild as TI

PLANNED, LOADS, NAMES = TT.PLANNED, S.VALIDATION_LOADS, TT.NAMES
B4_NAMES = {"L40S": "NVIDIA L40S", "A100-40GB": "NVIDIA A100-SXM4-40GB"}


# ----------------------------------------------------------------------------------------------------- helpers
def _cal_doc(cal16: dict | None = None, uuids: dict | None = None) -> dict:
    """A B1.8a calibration file (the synthetic file at W = 10) whose containers carry host.cal_ms (key "16" from
    cal16[(gpu, ci)], default the true h(16); keys "1" and "4" are junk, so only "16" can be read) and
    fp_before.uuid (uuids[(gpu, ci)], default "CAL-<gpu>-<ci>")."""
    doc = json.loads(TT._base(10.0))
    for gpu, g in doc["gpus"].items():
        for e in g["validation"]:
            ci = e["container_index"]
            fp = {"name": NAMES[gpu], "uuid": (uuids or {}).get((gpu, ci), f"CAL-{gpu}-{ci}")}
            e["host"] = {"cal_ms": {"1": 1e6, "4": -1.0, "16": (cal16 or {}).get((gpu, ci), TI.true_h(gpu)[16])},
                         "fp_before": fp, "fp_after": dict(fp)}
    return doc


def _prof_b4() -> dict:
    """The truth profile with L40S and A100-40GB tables (copies of T4's and L4's), for B = 4 records."""
    prof = copy.deepcopy(TT._truth_prof())
    for new, old in (("L40S", "T4"), ("A100-40GB", "L4")):
        for k in ("tables", "blocking_ms", "gamma"):
            prof[k][new] = copy.deepcopy(prof[k][old])
    return prof


def _as_b4(e: dict, gpu: str, ci: int) -> dict:
    """A tier (c) pair record relabelled as a pending B = 4 record of `gpu` container `ci` (load 0.8, B = 4, W = 20)."""
    e = copy.deepcopy(e)
    host = f"tb-{gpu}-{ci}"
    e.pop("tierc_check", None)
    fp = {"name": B4_NAMES.get(gpu, NAMES.get(gpu)), "uuid": f"GPU-B4-{gpu}-{ci}"}
    e.update(protocol=S.TIERC_B4_PROTOCOL, container_index=ci, max_batch=4, wait_ms=20, load=S.TIERC_B4_LOAD,
             load_order=[S.TIERC_B4_LOAD], container_ids=[host],
             where={"fixed": {"container_ids": [host], "regions": [S.B18A_REGION]}},
             host={**e["host"], "fp_before": fp, "fp_after": dict(fp)})
    return e


def _hand_b4_record() -> dict:
    """A small exact B = 4 record of L40S container 0 on a container clock 500 s ahead (no skew). Batches (client s):
    an anchor of 1 request started the instant it was sent (it pins the clock line at exactly 500 s), three full
    batches of 4 whose 4th member was sent 15, 20 and 25 ms before the batch started (each long after the previous
    handler ended), a partial batch of 2 (90 ms), and a closing anchor. Replies arrive 2 ms after the handler ends.
    Rows after the first batch: 5, of which 3 hold 4 requests."""
    plan = [(100.0, [100.0], 50), (100.2, None, 80), (101.0, None, 80), (102.0, None, 80),
            (103.0, [103.0, 103.01], 50), (104.0, [104.0], 50)]
    delays = {1: 0.015, 2: 0.020, 3: 0.025}
    batches, rows, rid = [], [], 0
    for k, (t0, sends, h) in enumerate(plan):
        if sends is None:
            sends = [t0 + 0.01 * j for j in range(4)]
        start = sends[-1] + delays.get(k, 0.09 if k == 4 else 0.0)
        end = start + h / 1000
        batches.append([round(500.0 + start, 4), round(500.0 + end, 4), len(sends), k + 1])
        for s in sends:
            rows.append([round(s, 6), round((end - s) * 1000 + 2.0, 3), k + 1, round(s, 6), 1_000_000 + rid])
            rid += 1
    host = "tb-L40S-0"
    fp = {"name": B4_NAMES["L40S"], "uuid": "GPU-hand"}
    return {"load": S.TIERC_B4_LOAD, "rate_rps": rid / 660, "n": rid, "seed": 1, "duration_s": 660, "ok": True,
            "protocol": S.TIERC_B4_PROTOCOL, "attribution": "exact", "container_ids": [host], "reply_mismatch": 0,
            "container_index": 0, "max_batch": 4, "wait_ms": 20, "load_order": [S.TIERC_B4_LOAD],
            "batches": batches, "requests": rows, "overheads": {"o1_driver_ms": 70.0},
            "where": {"fixed": {"container_ids": [host], "regions": [S.B18A_REGION]}},
            "host": {"cal_ms": {"16": 1.0}, "fp_before": fp, "fp_after": dict(fp)}}


@pytest.fixture(scope="module")
def prepared():
    return TA.prepare(TT._tierc_doc())


@pytest.fixture(scope="module")
def diag(prepared):
    return TA.diagnostics(prepared, TT._truth_prof(), _cal_doc())


# ------------------------------------------------------------------------------------------------------- tests
def test_diagnostics_are_report_only(prepared, diag, monkeypatch):
    assert diag["decides"] is False
    TT._set_log_ratios(monkeypatch, TT._per({(g, ld): [0.01, -0.01, 0.0] for g in PLANNED for ld in LOADS}))
    prof, cal = TT._truth_prof(), _cal_doc()
    before = copy.deepcopy(prepared)
    without = TA.results(prepared, prof, None, planned_k=PLANNED)
    with_cal = TA.results(prepared, prof, cal, planned_k=PLANNED)
    assert with_cal["claims"] == without["claims"] and with_cal == without
    assert TA.diagnostics(prepared, prof, None)["decides"] is False
    assert TA.b4_report(prepared, prof)["decides"] is False
    assert prepared == before  # neither reads into nor writes to the doc


def test_checks_near_zero_on_the_truth(diag):
    assert sorted(diag["gpus"]) == ["L4", "T4"]
    for gpu, g in diag["gpus"].items():
        c = g["checks"]
        assert "error" not in c, c
        for k in ("check1", "check2", "check2b"):
            assert c[k] is not None and abs(c[k]) < 6.0, (gpu, k, c[k])
        assert sorted(g["containers"]) == ["0", "1", "2"]
        for ci, x in g["containers"].items():
            assert all(0 < x["full_share"][str(ld)] < 1 for ld in LOADS)
            assert x["fill_start_delay_ms"] is not None and x["fill_start_delay_ms"] >= 0
            # the synthetic re-arm is R = 61.3 ms = V2_REARM_MS on both paths (observed 61.1-61.4 busy, 61.2-62.2
            # idle: the clock line sits at the smallest send-to-start, so it absorbs the 2-4 ms forward delay)
            assert x["rearm_extra"]["busy_ms"] == pytest.approx(V2_REARM_MS, abs=3.0), (gpu, ci, x["rearm_extra"])
            assert x["rearm_extra"]["idle_ms"] == pytest.approx(V2_REARM_MS, abs=3.0), (gpu, ci, x["rearm_extra"])
        assert g["fill_start_delay_ms"] is not None
    assert "forward delay" in diag["note"]  # the idle re-arm reads about R (fix round 1, Minor 5)


def test_sweep_is_passed_explicitly(prepared, tmp_path, monkeypatch):
    monkeypatch.setattr(BP, "OUT_PATH", tmp_path / "missing" / "profiles_measured.json")
    rows, phases = IR.collect(TC.b18a_view(prepared), select=lambda g, *_: g == "T4")
    with pytest.raises(FileNotFoundError):  # the patch bites: with no sweep, estimate reads profiles_measured.json
        IR.estimate(rows, phases, rearm_ms=V2_REARM_MS, wait_ms=20)
    d = TA.diagnostics(prepared, TT._truth_prof(), None)
    for g in d["gpus"].values():
        assert "error" not in g["checks"] and g["checks"]["check1"] is not None


def test_cal_drift(prepared):
    x = {g: TI.true_h(g)[16] for g in PLANNED}  # every tier (c) container's start-up h(16)
    t4 = x["T4"] / 1.05
    cal16 = {("T4", 0): 0.90 * t4, ("T4", 1): t4, ("T4", 2): 1.02 * t4,
             ("L4", 0): 0.95 * x["L4"], ("L4", 1): x["L4"], ("L4", 2): 1.10 * x["L4"]}
    doc = copy.deepcopy(prepared)
    for e in doc["gpus"]["T4"]["validation"]:
        if e["container_index"] == 1:
            e["host"]["cal_ms"]["16"] = t4  # at the calibration median
    d = TA.diagnostics(doc, TT._truth_prof(), _cal_doc(cal16, uuids={("T4", 0): "GPU-T4-1"}))
    t4c = d["gpus"]["T4"]["containers"]
    for ci in ("0", "2"):
        c = t4c[ci]["cal_drift"]
        assert c["cal16_ms"] == x["T4"] and c["log_ratio"] == pytest.approx(math.log(1.05)) and c["within_range"] is False
    assert t4c["1"]["cal_drift"]["log_ratio"] == pytest.approx(0.0) and t4c["1"]["cal_drift"]["within_range"] is True
    g = d["gpus"]["T4"]["cal_drift"]
    assert g["median_log_ratio"] == pytest.approx(math.log(1.05)) and g["n_calibration"] == 3
    assert g["calibration_median_ms"] == pytest.approx(t4)
    assert g["calibration_range_ms"] == pytest.approx([0.90 * t4, 1.02 * t4])
    for ci in ("0", "1", "2"):
        c = d["gpus"]["L4"]["containers"][ci]["cal_drift"]
        assert c["log_ratio"] == pytest.approx(0.0) and c["within_range"] is True
    # (f): the calibration's T4 container 0 ran on tier (c) T4 container 1's GPU
    assert d["uuid_overlap"] == [{"uuid": "GPU-T4-1", "tierc": [["T4", 1]], "calibration": [["T4", 0]]}]
    # no calibration file: the drift and the overlap are reported as missing, never raised
    # a GPU with no usable container is an error entry, not a raise
    stopped = copy.deepcopy(doc)
    stopped["gpus"]["L4"]["validation"] = [e for e in stopped["gpus"]["L4"]["validation"] if e["load"] == 0.5]
    assert "no usable" in TA.diagnostics(stopped, TT._truth_prof(), None)["gpus"]["L4"]["error"]
    d0 = TA.diagnostics(doc, TT._truth_prof(), None)
    assert "error" in d0["gpus"]["T4"]["cal_drift"] and "error" in d0["uuid_overlap"]
    assert d0["gpus"]["T4"]["containers"]["0"]["cal_drift"]["log_ratio"] is None
    # a calibration file that cannot be read: an error in (b) and (f), never a raise
    junk = _cal_doc()
    junk["gpus"]["T4"]["validation"][0]["host"]["cal_ms"]["16"] = "n/a"
    dj = TA.diagnostics(doc, TT._truth_prof(), junk)
    assert "cannot be read" in dj["gpus"]["T4"]["cal_drift"]["error"] and "cannot be read" in dj["uuid_overlap"]["error"]


def test_fill_start_delay_on_a_hand_record():
    rec = _hand_b4_record()
    doc = TA.prepare({"gpus": {"L40S": {"validation": [rec]}}})
    assert "tierc_check" in doc["gpus"]["L40S"]["validation"][0]
    line = V.clock_line({**doc["gpus"]["L40S"]["validation"][0], "protocol": S.B18A_PROTOCOL})
    assert line["delta_ppm"] == pytest.approx(0.0, abs=1e-6) and line["theta0_ms"] == pytest.approx(500_000.0, abs=1e-6)
    rep = TA.b4_report(doc, _prof_b4())
    c = rep["gpus"]["L40S"]["containers"]["0"]
    assert c["full_share"] == pytest.approx(3 / 5)
    assert c["n_fill"] == 3 and c["fill_start_delay_ms"] == pytest.approx(20.0, abs=1e-6)
    assert c["measured_p95_ms"] > 0 and c["log_ratio"] is not None
    assert rep["gpus"]["L40S"]["excluded"] == [] and rep["gpus"]["L40S"]["errors"] == []
    # the shared helper on the same rows, by hand: the delay is gap - last over full rows that filled after the end
    rows, _ = IR._phase_rows("L40S", 0, "tb-L40S-0", 0.8, None,
                             {**doc["gpus"]["L40S"]["validation"][0], "protocol": S.B18A_PROTOCOL})
    st = TA.fill_stats(rows, 4)
    assert st["full_share"] == pytest.approx(0.6) and sorted(st["delays_ms"]) == pytest.approx([15.0, 20.0, 25.0])


def test_b4_selection_and_exclusions(monkeypatch):
    pair = TT._tierc_doc()
    src = {(g, e["container_index"]): e for g, x in pair["gpus"].items() for e in x["validation"] if e["load"] == 0.8}
    a0, a1 = _as_b4(src[("T4", 0)], "A100-40GB", 0), _as_b4(src[("T4", 1)], "A100-40GB", 1)
    l0, l1 = _as_b4(src[("L4", 0)], "L40S", 0), _as_b4(src[("L4", 1)], "L40S", 1)
    a0["host"]["fp_before"]["name"] = "NVIDIA A100-SXM4-80GB"  # an 80GB host: wrong_gpu
    l0["batches"][100][1] += 0.3  # a handler ending ~170 ms after its replies arrived: a clock fault
    a2 = _as_b4(src[("T4", 2)], "A100-40GB", 2)
    a2["reply_mismatch"] = 1  # the run-time step raises: an analysis error (b18_error)
    doc = {"gpus": {"T4": pair["gpus"]["T4"], "A100-40GB": {"validation": [a0, a1, a2]},
                    # a tier (c) pair container 0 on L40S, beside the B = 4 container 0: never picked up
                    "L40S": {"validation": [_as_pair(src[("L4", 2)], 0, 0.5), _as_pair(src[("L4", 2)], 0, 0.8),
                                            l0, l1]}}}
    doc = TA.prepare(doc)
    calls = []
    real = V.end_to_end_check

    def spy(entry, *a, **k):
        calls.append((entry["container_ids"][0], k["max_batch"], k["wait_ms"], k["accounting"]))
        return real(entry, *a, **k)

    monkeypatch.setattr(TA.V, "end_to_end_check", spy)
    prof = _prof_b4()
    rep = TA.b4_report(doc, prof)
    assert rep["decides"] is False
    assert sorted(calls) == [("tb-A100-40GB-1", 4, 20, "v2b"), ("tb-L40S-1", 4, 20, "v2b")]
    a, l = rep["gpus"]["A100-40GB"], rep["gpus"]["L40S"]
    assert sorted(a["containers"]) == ["1"] and sorted(l["containers"]) == ["1"]
    assert [(x["container"], x["reason"]) for x in a["excluded"]] == [(0, "wrong_gpu")]
    assert "A100-SXM4-80GB" in a["excluded"][0]["detail"]
    assert [(x["container"], x["reason"]) for x in l["excluded"]] == [(0, "clock")]
    assert [(x["container"], x["stage"]) for x in a["errors"]] == [(2, "run_time")]
    assert "another request" in a["errors"][0]["error"]
    assert l["errors"] == []
    view = TC.b18a_view(doc, S.TIERC_B4_PROTOCOL)
    e = next(x for x in view["gpus"]["L40S"]["validation"] if x["container_index"] == 1)
    ref = real(e, prof["tables"]["L40S"], prof["blocking_ms"]["L40S"], GapModel(**prof["gap_model"]),
               accounting="v2b", max_batch=4, wait_ms=20, rearm_ms=V2_REARM_MS, nonblocking_ms=prof["nb"])
    c = l["containers"]["1"]
    assert c["log_ratio"] == ref["log_ratio"] and c["measured_p95_ms"] == ref["measured_p95_ms"]
    assert c["max_batch"] == 4 and c["wait_ms"] == 20
    for g in (a, l):
        assert g["equivalence"]["label"] == "descriptive" and g["equivalence"]["k"] == 1
        assert g["equivalence"]["outcome3"] == "not_testable"
    assert rep["replay"] == {"accounting": "v2b", "max_batch": 4, "wait_ms": 20, "rearm_ms": V2_REARM_MS,
                             "nonblocking_ms": prof["nb"]}


def _as_pair(e: dict, ci: int, load: float) -> dict:
    """A tier (c) pair record of L40S container `ci` at `load` (prepared already: it keeps its tierc_check)."""
    e = copy.deepcopy(e)
    host = f"tp-L40S-{ci}"
    fp = {"name": B4_NAMES["L40S"], "uuid": f"GPU-pair-L40S-{ci}"}
    e.update(container_index=ci, load=load, container_ids=[host],
             where={"fixed": {"container_ids": [host], "regions": [S.B18A_REGION]}},
             host={**e["host"], "fp_before": fp, "fp_after": dict(fp)})
    return e


def _row(kind, b, gap, smf=None):
    return {"kind": kind, "b": b, "gap_ms": gap, "start_minus_first_ms": smf}


def test_rearm_extra_needs_enough_rows():
    g, gamma, R = 30.0, 1.5, 61.3
    partial = [_row("partial_queued", b, g + R + 20 - gamma * (16 - b)) for b in (2, 4, 6, 8, 10)]
    idle = [_row("idle", 1, 400.0, 20 + R + d) for d in (2.0, 3.0, 4.0)]
    two = [_row("full_queued", 16, g) for _ in range(2)]
    x = TA.rearm_extra(two + partial + idle, gamma)
    assert x["busy_ms"] is None and "2 full-queued" in x["busy_reason"]
    assert x["idle_ms"] == pytest.approx(R + 3.0) and x["n_idle1"] == 3
    x = TA.rearm_extra(two + [_row("full_queued", 16, g)] + partial, gamma)
    assert x["busy_ms"] == pytest.approx(R) and x["busy_reason"] is None
    assert x["n_full_queued"] == 3 and x["n_partial_queued"] == 5
    assert x["idle_ms"] is None and "idle" in x["idle_reason"]
    x = TA.rearm_extra(two + [_row("full_queued", 16, g)] + partial[:4], gamma)
    assert x["busy_ms"] is None and "4 partial-queued" in x["busy_reason"]


def test_missing_key_and_missing_gamma_are_reported(prepared):
    """Fix round 1, Minor 7. (a): a GPU whose handler table misses key 16 (here L4 with 2 containers, below the
    3-container key floor) has checks {"error": ...}; its other diagnostics still compute. (e): a GPU with no gamma in
    the profile has rearm_extra {"error": ...} per container."""
    doc = copy.deepcopy(prepared)
    doc["gpus"]["L4"]["validation"] = [e for e in doc["gpus"]["L4"]["validation"] if e["container_index"] != 2]
    prof = copy.deepcopy(TT._truth_prof())
    del prof["gamma"]["T4"]
    d = TA.diagnostics(doc, prof, None)
    assert "missing key" in d["gpus"]["L4"]["checks"]["error"]
    assert sorted(d["gpus"]["L4"]["containers"]) == ["0", "1"]
    assert d["gpus"]["L4"]["containers"]["0"]["rearm_extra"]["busy_ms"] is not None
    assert "error" not in d["gpus"]["T4"]["checks"]
    for c in d["gpus"]["T4"]["containers"].values():
        assert c["rearm_extra"] == {"error": "no gamma for T4"}


def test_b4_replay_error_never_blocks_the_primary(tmp_path, monkeypatch):
    """Fix round 1, Important 1: a selected B = 4 record whose replay raises is listed in the B = 4 report's errors
    (stage "replay") and withholds that GPU's descriptive TOST; the CLI exits 0 and everything else it writes (results,
    claims, diagnostics) is byte-identical to the run without the B = 4 records."""
    TT._set_log_ratios(monkeypatch, lambda *k: 0.0)
    inner = TA.V.end_to_end_check

    def e2e(entry, *a, **k):
        if k["max_batch"] == 4:
            raise IndexError("b4 replay failed")
        return inner(entry, *a, **k)

    monkeypatch.setattr(TA.V, "end_to_end_check", e2e)
    plain = TT._tierc_doc()
    with_b4 = copy.deepcopy(plain)
    src = [e for e in plain["gpus"]["T4"]["validation"] if e["load"] == 0.8]
    with_b4["gpus"]["T4"]["validation"] += [_as_b4(src[ci], "T4", ci) for ci in (0, 1)]
    outs = {}
    for name, doc in (("plain", plain), ("with_b4", with_b4)):
        (tmp_path / name).mkdir()
        args, _ = TT._cli_inputs(tmp_path / name, monkeypatch, doc)
        o = tmp_path / name / "res.json"
        assert TA.main(args + ["--out", str(o)]) == 0
        outs[name] = json.loads(o.read_text())
    b4 = outs["with_b4"]["b4_report"]["gpus"]["T4"]
    assert [(x["container"], x["stage"]) for x in b4["errors"]] == [(0, "replay"), (1, "replay")]
    assert "b4 replay failed" in b4["errors"][0]["error"] and b4["containers"] == {}
    assert b4["equivalence"] == {"withheld": "replay error on container(s) [0, 1]", "label": "descriptive"}
    assert "T4" not in outs["plain"]["b4_report"]["gpus"]
    rest = {k: {x: v for x, v in o.items() if x not in ("inputs", "b4_report")} for k, o in outs.items()}
    assert TA.RT.dumps(rest["with_b4"]) == TA.RT.dumps(rest["plain"])
    assert outs["with_b4"]["claims"] == outs["plain"]["claims"]


# ------------------------------------------------------------------------------- final review Minors 2 and 7
def _b4_stub(ci: int, reason: str = "schedule_timeout") -> dict:
    """A B = 4 exclusion stub, as runner.record_b18a_exclusion stores one for a tier (c) item (no `ok`)."""
    return {"protocol": S.TIERC_B4_PROTOCOL, "container_index": ci, "run_index": ci, "load": S.TIERC_B4_LOAD,
            "duration_s": S.B18A_PHASE_S, "pinned_region": S.B18A_REGION, "excluded": True, "reason": reason,
            "detail": "x"}


def test_planned_b4_items_come_from_the_plan():
    """Final review Minor 2: on the CLI's planned_k (S.TIERC_K), the B = 4 items the analysis waits for are the plan's
    8: TIERC_B4_K per B = 4 GPU."""
    want = {(it.gpu, it.container_index) for it in P.tierc_plan().items if it.protocol == S.TIERC_B4_PROTOCOL}
    assert want == {(g, j) for g in S.TIERC_B4_GPUS for j in range(S.TIERC_B4_K)} and len(want) == 8
    assert set(TA._b4_unrecorded({}, dict(S.TIERC_K))) == {f"{g} B = 4 container {j}" for g, j in want}
    assert TA._b4_unrecorded({}, {"T4": 12}) == []  # a plan without a B = 4 GPU waits for none


def test_analysis_waits_for_every_b4_item(tmp_path, monkeypatch, capsys):
    """Final review Minor 2: with every pair container done, results() and the CLI still refuse (IncompleteRun; exit
    2, nothing written) until every planned B = 4 item has a stored record of any outcome (usable, excluded or an
    error), or a stop is stored. Here T4 stands in as the B = 4 GPU, so the synthetic pair file is exhausted."""
    TT._set_log_ratios(monkeypatch, lambda *k: 0.0)
    monkeypatch.setattr(S, "TIERC_B4_GPUS", ("T4",))
    assert [(it.gpu, it.container_index) for it in P.tierc_plan().items
            if it.protocol == S.TIERC_B4_PROTOCOL] == [("T4", j) for j in range(S.TIERC_B4_K)]
    pair = TT._tierc_doc()
    src = [e for e in pair["gpus"]["T4"]["validation"] if e["load"] == S.TIERC_B4_LOAD]
    b4 = [_as_b4(src[0], "T4", 0), _as_b4(src[1], "T4", 1), _b4_stub(2)]
    b4[1]["reply_mismatch"] = 1  # its run-time step stores an error
    doc = copy.deepcopy(pair)
    doc["gpus"]["T4"]["validation"] += b4  # container 3 has no record yet
    prepared = TA.prepare(doc)
    assert "b18_error" in next(e for e in prepared["gpus"]["T4"]["validation"]
                               if e.get("protocol") == S.TIERC_B4_PROTOCOL and e["container_index"] == 1)
    assert TA._b4_unrecorded(prepared, PLANNED) == ["T4 B = 4 container 3"]
    with pytest.raises(TA.IncompleteRun, match="T4 B = 4 container 3"):
        TA.results(prepared, TT._truth_prof(), planned_k=PLANNED)
    (tmp_path / "missing").mkdir()
    args, _ = TT._cli_inputs(tmp_path / "missing", monkeypatch, copy.deepcopy(doc))
    out = tmp_path / "missing" / "res.json"
    assert TA.main(args + ["--out", str(out)]) == 2 and not out.exists()
    err = capsys.readouterr().err
    assert "T4 B = 4 container 3" in err and "nothing written" in err
    # every B = 4 item stored (container 3 excluded): it proceeds, and the claims are the pair file's alone
    full = copy.deepcopy(doc)
    full["gpus"]["T4"]["validation"].append(_b4_stub(3, "wrong_gpu"))
    res = TA.results(TA.prepare(full), TT._truth_prof(), planned_k=PLANNED)
    assert res["claims"]["gpus"] == {"T4": "established", "L4": "established"} and res["stopped"] is False
    (tmp_path / "full").mkdir()
    args, _ = TT._cli_inputs(tmp_path / "full", monkeypatch, full)
    out = tmp_path / "full" / "res.json"
    assert TA.main(args + ["--out", str(out)]) == 0
    assert sorted(json.loads(out.read_text())["b4_report"]["gpus"]["T4"]["excluded"],
                  key=lambda x: x["container"])[-1]["container"] == 3
    # a stored stop: it proceeds without container 3
    stopped = copy.deepcopy(doc)
    stopped[V.STOP_KEY] = {"reason": "owner", "note": "x", "last_index": {"T4": 2, "L4": 2}}
    res = TA.results(TA.prepare(stopped), TT._truth_prof(), planned_k=PLANNED)
    assert res["stopped"] is True and res["claims"]["gpus"] == {"T4": "established", "L4": "established"}


def test_b4_report_rows_carry_the_session_id(monkeypatch):
    """Final review Minor 7: tier (c) records store `session_id`; the B = 4 report passes it to _phase_rows."""
    rec = {**_hand_b4_record(), "session_id": "sess-b4"}
    doc = TA.prepare({"gpus": {"L40S": {"validation": [rec]}}})
    seen = []
    real = IR._phase_rows

    def spy(gpu, ci, host, load, session, e):
        seen.append(session)
        return real(gpu, ci, host, load, session, e)

    monkeypatch.setattr(TA.IR, "_phase_rows", spy)
    rep = TA.b4_report(doc, _prof_b4())
    assert seen == ["sess-b4"] and sorted(rep["gpus"]["L40S"]["containers"]) == ["0"]

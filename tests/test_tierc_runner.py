"""Tier (c) runner functions (Task 4a): analysis without r, stops by protocol, spend, budgets, the queue keyed by
protocol, the item command and the preflight. No Modal, no spend: temp dirs and fakes only."""
import copy
import json
import subprocess
import types

import pytest

from modal_profiling import abort as A
from modal_profiling import plan as P
from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import tierc
from modal_profiling import validate as V
from tests.test_b18a_exact import _exact_run

TC, B4 = S.TIERC_PROTOCOL, S.TIERC_B4_PROTOCOL
NAMES = {"T4": "Tesla T4", "L40S": "NVIDIA L40S", "A100-40GB": "NVIDIA A100-SXM4-40GB"}
_RUN = []


def _exact(protocol, gpu, ci, load, host=None, name=None, region="us-west", **kw):
    """An exact tier (c) phase record (120 s of traffic, stamped as a 660 s phase), unanalysed."""
    if not _RUN:
        _RUN.append(_exact_run(dur=120.0)[0])
    rec = copy.deepcopy(_RUN[0])
    host = host or f"{gpu}-c{ci}"
    rec.update(protocol=protocol, container_index=ci, run_index=ci, load=load, duration_s=S.B18A_PHASE_S,
               container_ids=[host], where={"fixed": {"container_ids": [host], "regions": [region]}},
               host={**rec["host"], "fp_before": {"name": name or NAMES[gpu], "uuid": f"GPU-{host}"}})
    rec.pop("ok", None)  # tier (c) records carry no live-sim keys (R21)
    rec.update(kw)
    return rec


def _loads(protocol):
    return (S.TIERC_B4_LOAD,) if protocol == B4 else S.VALIDATION_LOADS


def _write(p, recs):
    doc = {"gpus": {}}
    for gpu, e in recs:
        doc["gpus"].setdefault(gpu, {"gpu": gpu, "validation": []})["validation"].append(e)
    p.write_text(json.dumps(doc))


def _recs(p):
    return [(gpu, e) for gpu, g in json.loads(p.read_text())["gpus"].items() for e in g["validation"]]


def _no_r(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("r was computed on the tier (c) path")
    for f in ("apply_b18", "paired_log_ratio", "end_to_end_check", "condition_verdicts", "b18a_pits", "topup_plan"):
        monkeypatch.setattr(V, f, boom)


# ------------------------------------------------------------------ analyse_b18a by protocol
def test_analyse_tierc_exclusions(tmp_path, monkeypatch):
    b18a = {"protocol": S.B18A_PROTOCOL, "container_index": 0, "load": 0.5, "duration_s": S.B18A_PHASE_S,
            "attribution": "exact", "batches": [[0, 1, 1, 0]], "requests": [], "n": 5}  # pending, and mismatched
    recs = [("L40S", b18a)]
    for proto in (TC, B4):
        for ld in _loads(proto):
            recs += [("L40S", _exact(proto, "L40S", 0, ld)),  # good
                     ("L40S", _exact(proto, "L40S", 2, ld, container_ids=["x", "y"] if ld == 0.8 else ["x"])),
                     ("L40S", _exact(proto, "L40S", 3, ld, region="us-east")),
                     ("A100-40GB", _exact(proto, "A100-40GB", 0, ld, name="NVIDIA A100 80GB PCIe")),
                     ("A100-40GB", _exact(proto, "A100-40GB", 2, ld, reply_mismatch=1))]
            cm = _exact(proto, "L40S", 1, ld)
            if ld == 0.8:  # one phase's rows do not reconcile: the container goes
                cm["requests"] = cm["requests"][:-1]
            clk = _exact(proto, "A100-40GB", 1, ld)
            if ld == 0.8:
                clk["batches"][5][1] += 0.5  # a batch ends 500 ms after its replies arrived
            recs += [("L40S", cm), ("A100-40GB", clk)]
    p = tmp_path / "m.json"
    _write(p, recs)
    recs = _recs(p)  # in the file's order (grouped by GPU)
    _no_r(monkeypatch)

    assert runner.analyse_b18a(p, True, TC) > 0
    after = _recs(p)
    assert all(e == r for (_, e), (_, r) in zip(after, recs) if r["protocol"] != TC)  # B = 4 and B1.8a untouched
    assert runner.analyse_b18a(p, True, B4) > 0
    out = _recs(p)
    assert out[0][1] == b18a  # the B1.8a record: untouched by both
    assert runner.analyse_b18a(p, True, TC) == 0 and runner.analyse_b18a(p, True, B4) == 0  # idempotent

    want = {("L40S", 0): None, ("L40S", 1): "count_mismatch", ("L40S", 2): "container_change",
            ("L40S", 3): "region", ("A100-40GB", 0): "wrong_gpu", ("A100-40GB", 2): None}
    for proto in (TC, B4):
        got = {(g, e["container_index"], e["load"]): e for g, e in out if e["protocol"] == proto}
        for (g, ci), why in want.items():
            for ld in _loads(proto):
                assert got[(g, ci, ld)].get("reason") == why, (proto, g, ci, ld)
        for ld in _loads(proto):
            good = got[("L40S", 0, ld)]
            assert good["tierc_check"]["exact"] is True and not good.get("excluded")
            err = got[("A100-40GB", 2, ld)]
            assert "replies carry" in err["b18_error"] and not err.get("excluded") and "tierc_check" not in err
        assert got[("A100-40GB", 1, 0.8)]["reason"] == "clock"
        assert "80GB" in got[("A100-40GB", 0, 0.8)]["detail"]
        for e in got.values():  # no r, no live-sim key, ever
            assert not ({"paired", "ok", "ok_point", "log_ratio", "e2e", "rel_error", "pit", "mechanism"} & set(e))


def test_analyse_tierc_refuses_a_record_without_exact_attribution(tmp_path):
    e = _exact(TC, "T4", 0, 0.5)
    del e["attribution"]
    p = tmp_path / "m.json"
    _write(p, [("T4", e)])
    with pytest.raises(RuntimeError, match="exact"):
        runner.analyse_b18a(p, True, TC)
    runner.analyse_b18a(p, False, TC)  # without the guard: the check raises, stored as an analysis error
    (_, got), = _recs(p)
    assert "exact attribution" in got["b18_error"] and "tierc_check" not in got
    with pytest.raises(ValueError):
        runner.analyse_b18a(p, protocol="b18a")


# ------------------------------------------------------------------ stops by protocol
def _stub(protocol, ci, load=0.5):
    return {"protocol": protocol, "container_index": ci, "load": load, "duration_s": S.B18A_PHASE_S}


def test_record_stop_last_index_by_protocol(tmp_path):
    p = tmp_path / "m.json"
    _write(p, [("L40S", _stub(TC, i)) for i in range(5)] + [("L40S", _stub(B4, i, 0.8)) for i in range(4)]
           + [("A100-40GB", _stub(B4, i, 0.8)) for i in range(4)] + [("A100-40GB", _stub(TC, i)) for i in range(2)]
           + [("L40S", _stub(S.B18A_PROTOCOL, 9))])
    runner.record_b18a_stop(p, {"reason": "budget"}, protocol=TC)
    stop = json.loads(p.read_text())[V.STOP_KEY]
    assert stop == {"reason": "budget", "last_index": {"L40S": 4, "A100-40GB": 1}}
    runner.record_b18a_stop(p, {"reason": "analysis_errors"}, protocol=TC)  # the first stop stands
    assert json.loads(p.read_text())[V.STOP_KEY] == stop
    q = tmp_path / "b.json"
    _write(q, [("L40S", _stub(TC, 3)), ("L40S", _stub(S.B18A_PROTOCOL, 2))])
    runner.record_b18a_stop(q, {"reason": "budget"})  # the default: B1.8a records only
    assert json.loads(q.read_text())[V.STOP_KEY]["last_index"] == {"L40S": 2}


def test_stop_checks_count_pair_errors_only(tmp_path, monkeypatch, capsys):
    _no_r(monkeypatch)
    p = tmp_path / "m.json"
    _write(p, [("L40S", _exact(B4, "L40S", i, 0.8, reply_mismatch=1)) for i in range(2)]
           + [("L40S", _exact(TC, "L40S", 0, ld)) for ld in S.VALIDATION_LOADS]
           + [("T4", _exact(TC, "T4", 0, 0.5, region="us-east"))])
    runner.tierc_stop_checks(p)  # two B = 4 errors: no stop
    doc = json.loads(p.read_text())
    assert V.STOP_KEY not in doc
    text = capsys.readouterr().out
    counts = json.loads(text.strip().splitlines()[-1])
    assert counts[TC]["L40S"] == {"usable": 1, "excluded": 0, "error": 0, "pending": 0}
    assert counts[TC]["T4"] == {"usable": 0, "excluded": 1, "error": 0, "pending": 0}
    assert counts[B4]["L40S"] == {"usable": 0, "excluded": 0, "error": 2, "pending": 0}
    assert "ratio" not in text and "log_r" not in text
    # two pair containers with an analysis error: the stop, under the tierc protocol, then the abort
    recs = _recs(p) + [("A100-40GB", _exact(TC, "A100-40GB", i, 0.5, reply_mismatch=1)) for i in range(2)]
    _write(p, recs)
    with pytest.raises(A.AbortRule):
        runner.tierc_stop_checks(p)
    stop = json.loads(p.read_text())[V.STOP_KEY]
    assert stop["reason"] == "analysis_errors" and stop["containers"] == [["A100-40GB", 0], ["A100-40GB", 1]]
    assert stop["last_index"] == {"L40S": 0, "T4": 0, "A100-40GB": 1}


def test_owner_stop_record_and_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "TIERC_DIR", tmp_path / "tierc")
    p = runner.measurement_path(S.PRIMARY_MODEL, runner.TIERC_DIR)
    p.parent.mkdir()
    _write(p, [("T4", _stub(TC, 0)), ("T4", _stub(TC, 1)), ("L40S", _stub(B4, 3, 0.8))])
    assert runner.main(["--tierc-owner-stop", "abandoned after a laptop crash"]) == 0
    stop = json.loads(p.read_text())[V.STOP_KEY]
    assert stop == {"reason": "owner", "note": "abandoned after a laptop crash", "last_index": {"T4": 1}}
    assert "owner" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="already"):
        runner.record_tierc_owner_stop(p, "again")
    assert json.loads(p.read_text())[V.STOP_KEY] == stop
    q = tmp_path / "q.json"
    with pytest.raises(ValueError):
        runner.record_tierc_owner_stop(q, "  ")
    assert not q.exists()


def test_owner_stop_unblocks_analysis(tmp_path):
    from analysis import tierc_analysis as TA
    p = tmp_path / "m.json"
    stubs = [("T4", {**_stub(TC, i, ld), "excluded": True, "reason": "did_not_start", "detail": "x"})
             for i in range(2) for ld in S.VALIDATION_LOADS]
    _write(p, stubs)
    prof = tierc.profile_inputs()
    with pytest.raises(TA.IncompleteRun):
        TA.results(TA.prepare(json.loads(p.read_text())), prof, planned_k={"T4": 12})
    runner.record_tierc_owner_stop(p, "abandoned")
    res = TA.results(TA.prepare(json.loads(p.read_text())), prof, planned_k={"T4": 12})
    assert all(res["conditions"][f"T4 load={ld}"]["stopped_short"] for ld in S.VALIDATION_LOADS)


# ------------------------------------------------------------------ spend and caps
def test_tierc_spend(tmp_path, monkeypatch):
    led, m = tmp_path / "ledger.json", tmp_path / "tierc" / "bge-reranker-v2-m3.json"
    where = {"where": {"fixed": {"container_ids": ["c"], "regions": ["us-west"]}}}
    m.parent.mkdir()
    _write(m, [("T4", {**_stub(TC, 0, ld), **where}) for ld in S.VALIDATION_LOADS]  # one container, counted once
           + [("L40S", {**_stub(B4, 1, 0.8), **where}), ("L40S", {**_stub(TC, 1), **where}),
              ("A10", {**_stub(TC, 3), "excluded": True, "reason": "did_not_start"}),  # a stub: no where, 0
              ("T4", {**_stub(S.B18A_PROTOCOL, 0), **where})])  # B1.8a records never count
    stored = (P.tierc_item("T4", 0).cost_usd() + P.tierc_b4_item("L40S", 1).cost_usd()
              + P.tierc_item("L40S", 1).cost_usd())
    assert runner.tierc_stored_usd(m) == pytest.approx(stored, abs=1e-12)
    runner.ledger_add(S.TIERC_SESSION, 0.5, led)
    runner.ledger_add("b18a", 50.0, led)  # b18a rows never count
    runner.ledger_add("other", 9.0, led)
    assert runner.tierc_spent_usd(led, 0.25, m) == pytest.approx(stored + 0.25)
    runner.ledger_add(S.TIERC_SESSION, 10.0, led)  # the ledger now holds more than the stored cost
    assert runner.tierc_spent_usd(led, 0.25, m) == pytest.approx(10.5 + 0.25)
    monkeypatch.setattr(runner, "TIERC_DIR", m.parent)  # measured defaults to TIERC_DIR's file
    assert runner.tierc_spent_usd(led) == pytest.approx(10.5)
    assert runner.tierc_stored_usd(tmp_path / "none.json") == 0.0


def _items():
    """Every tier (c) plan item and one replacement per GPU."""
    return P.tierc_plan().items + [P.tierc_item(g, n) for g, n in S.TIERC_K.items()]


def test_tierc_budget_ok():
    for it in _items():
        c = it.cost_usd()
        assert runner.tierc_budget_ok(it, 110.0 - c), it
        assert not runner.tierc_budget_ok(it, 110.01 - c), it
    assert S.TIERC_BUDGET_USD == 110.0


def test_item_budget_covers_the_child_for_every_tierc_item():
    for it in _items():
        t = S.TIERC_B4_DRIVER_TIMEOUT_S if it.protocol == B4 else S.B18A_DRIVER_TIMEOUT_S
        need = runner.tierc_min_budget_usd(it)
        assert need == pytest.approx((S.B18A_DRIVER_START_S + t + S.B18A_WALL_MARGIN_S) * runner._wall_rate(it))
        b = runner.item_budget(it, 15)
        assert b >= need and b == max(1.5 * it.cost_usd() + 0.05, need)
        assert S.SCHEDULE_TIMEOUT_S + S.B18A_DRIVER_START_S + t < runner.item_wall_limit_s(it, b)
        assert runner.item_budget(it, 15, remaining=0.4) == 0.4 and runner.item_budget(it, 1.0) == 1.0
    a100 = P.tierc_b4_item("A100-40GB", 0)  # Review focus 4: 1.5 x cost + $0.05 is short of the child here
    assert 1.5 * a100.cost_usd() + 0.05 < runner.tierc_min_budget_usd(a100) == runner.item_budget(a100, 15)
    # the driver is counted in the wall rate, at the us-west multiplier
    m = S.region_mult(S.B18A_REGION)
    assert runner._wall_rate(a100) == pytest.approx(P.price_per_s("A100-40GB", m) + P.driver_price_per_s() * m)
    for g in P.B18A_GPU_ORDER:  # B1.8a unchanged
        it = P.b18a_item(g, 0)
        assert runner.item_budget(it, 15) == min(15, 1.5 * it.cost_usd() + 0.05)
        assert runner.item_budget(it, 15, 0.3) == 0.3


# ------------------------------------------------------------------ queue, item_done, command, stubs
def _done(protocol, gpu, ci, **kw):
    return [(gpu, {**_stub(protocol, ci, ld), "attribution": "exact", "tierc_check": {"exact": True},
                   "where": {"fixed": {"container_ids": [f"{gpu}-{ci}"], "regions": ["us-west"]}}, **kw})
            for ld in _loads(protocol)]


def test_tierc_queue(tmp_path):
    out = tmp_path / "tierc"
    m = runner.measurement_path(S.PRIMARY_MODEL, out)
    m.parent.mkdir()
    pk = {"T4": 2, "L40S": 2}
    _write(m, [])
    runner.record_b18a_exclusion(P.tierc_item("T4", 1), "region", "us-east", out)
    runner.record_b18a_exclusion(P.tierc_item("L40S", 0), "did_not_start", "x", out)
    recs = _recs(m) + _done(TC, "L40S", 1)
    _write(m, recs)
    left = [P.tierc_item("T4", 0), P.tierc_b4_item("L40S", 2), P.tierc_b4_item("L40S", 0)]
    q = runner.tierc_queue(list(left), pk, out, set())
    # T4's replacement waits for T4 0; L40S pair 2 joins although L40S B = 4 2 (same gpu and index) is queued
    assert [P.tierc_id(i) for i in q] == [(TC, "T4", 0), (TC, "L40S", 2), (B4, "L40S", 0), (B4, "L40S", 2)]
    assert q == sorted(q, key=P.tierc_key)
    assert q[1].first_load == tierc.first_load(0)
    _write(m, _recs(m) + _done(TC, "T4", 0))
    q = runner.tierc_queue([i for i in left if i.protocol == B4], pk, out, set())
    assert [P.tierc_id(i) for i in q] == [(TC, "T4", 2), (TC, "L40S", 2), (B4, "L40S", 0), (B4, "L40S", 2)]
    assert q[0].first_load == tierc.first_load(1) == 0.8  # inherits the replaced container's order
    q = runner.tierc_queue([], pk, out, {(TC, "T4", 2)})  # tried in this session: not added again
    assert [P.tierc_id(i) for i in q] == [(TC, "L40S", 2)]
    _write(m, _recs(m) + _done(TC, "L40S", 2))
    assert [P.tierc_id(i) for i in runner.tierc_queue([], pk, out, set())] == [(TC, "T4", 2)]


def test_item_done_and_command(tmp_path, monkeypatch):
    out = tmp_path / "tierc"
    m = runner.measurement_path(S.PRIMARY_MODEL, out)
    m.parent.mkdir()
    pair, b4 = P.tierc_item("L40S", 0), P.tierc_b4_item("L40S", 0)
    assert not runner.item_done(pair, out) and not runner.item_done(b4, out)
    _write(m, [("L40S", _stub(TC, 0, 0.5))])
    assert not runner.item_done(pair, out)  # one load of two
    _write(m, _done(TC, "L40S", 0) + [("L40S", {**_stub(B4, 0, 0.8), "duration_s": 120})])
    assert runner.item_done(pair, out) and not runner.item_done(b4, out)  # pair 0 is not B = 4 0; 660 s only
    _write(m, _recs(m) + _done(B4, "L40S", 0))
    assert runner.item_done(b4, out) and not runner.item_done(P.tierc_b4_item("L40S", 1), out)

    monkeypatch.setenv("CB_SESSION_ID", "20261229T050000Z")
    led = tmp_path / "spend_ledger.json"
    for it, variant, fl in ((P.tierc_item("A10", 7, 0.5), "pair", "0.5"), (P.tierc_b4_item("A100-40GB", 3), "b4", "0.8")):
        c = runner.item_command(it, 2.123456, base_dir=out, ledger=led)
        assert c["argv"] == ["modal", "run", "modal_profiling/profile_modal.py::tierc", "--budget-usd", "2.1235",
                             "--out-dir", str(out), "--profiles", str(runner.TIERC_PROFILES),
                             "--container-index", str(it.container_index), "--variant", variant, "--first-load", fl]
        assert c["env"] == {"CB_GPU": it.gpu, "CB_MODEL": S.PRIMARY_MODEL, "CB_DRIVER": "1",
                            "CB_OVERHEAD_REGION": "us-west", "CB_LEDGER": str(led),
                            "CB_SESSION_ID": "20261229T050000Z"}
        assert runner.item_command(it, 1.0, runner.PROFILES_PATH, out, led)["argv"][8].endswith("profiles_rebuilt.json")
    assert runner.TIERC_PROFILES == runner.ROOT / "data" / "v2" / "profiles_rebuilt.json"
    assert runner.TIERC_DIR == runner.MEASURED_DIR / "tierc"
    assert runner.item_command(pair, 1.0, base_dir=out)["env"]["CB_LEDGER"] == str(runner.LEDGER_PATH)
    with pytest.raises(ValueError, match="shared ledger"):
        runner.item_command(pair, 1.0, base_dir=out, ledger=out / "spend_ledger.json")
    with pytest.raises(ValueError, match="out dir .* the B1.8a measured directory"):  # the out dir is what is wrong
        runner.item_command(pair, 1.0)
    monkeypatch.delenv("CB_SESSION_ID")
    assert "CB_SESSION_ID" not in runner.item_command(pair, 1.0, base_dir=out, ledger=led)["env"]
    # B1.8a commands unchanged
    c = runner.item_command(P.b18a_item("T4", 3), 1.0, base_dir=tmp_path, ledger=led)
    assert c["argv"][2] == "modal_profiling/profile_modal.py::validate" and c["argv"][-2:] == ["--container-index", "3"]
    assert "--variant" not in c["argv"] and "CB_SESSION_ID" not in c["env"]


def test_exclusion_stubs(tmp_path):
    out = tmp_path / "tierc"
    runner.record_b18a_exclusion(P.tierc_b4_item("A100-40GB", 2), "wrong_gpu", "NVIDIA A100 80GB PCIe", out)
    runner.record_b18a_exclusion(P.tierc_item("A100-40GB", 1), "wrong_gpu", "NVIDIA A100 80GB PCIe", out)
    m = runner.measurement_path(S.PRIMARY_MODEL, out)
    v = json.loads(m.read_text())["gpus"]["A100-40GB"]["validation"]
    assert [(e["protocol"], e["container_index"], e["load"]) for e in v] == \
        [(B4, 2, 0.8), (TC, 1, 0.5), (TC, 1, 0.8)]
    assert all(e["excluded"] and e["reason"] == "wrong_gpu" and e["pinned_region"] == "us-west" for e in v)
    assert not any({"ok", "ok_point", "paired", "rel_error"} & set(e) for e in v)  # R21: no live-sim key on a stub
    assert runner.item_done(P.tierc_b4_item("A100-40GB", 2), out) and runner.item_done(P.tierc_item("A100-40GB", 1), out)
    assert runner.tierc_stored_usd(m) == 0.0
    assert P.tierc_replacements(json.loads(m.read_text()), {"A100-40GB": 6})[0].container_index == 6


def test_preflight_apps():
    calls = []

    def run(listing):
        def f(argv, **kw):
            calls.append((argv, kw))
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(listing), stderr="")
        return f
    advice = "nothing was run or booked.*scripts/modal_teardown.sh, then check `modal app list`"
    runner.preflight_apps(run=run([]))
    runner.preflight_apps(run=run([{"description": "capacitybench-old", "state": "stopped"}]))
    assert calls[0][0] == ["modal", "app", "list", "--json"] and calls[0][1]["timeout"] == 60
    with pytest.raises(RuntimeError, match=advice) as e:
        runner.preflight_apps(run=run([{"description": "capacitybench-profile", "state": "ephemeral"}]))
    assert "after teardown" not in str(e.value) and "modal app stop" not in str(e.value)  # one instruction only
    with pytest.raises(RuntimeError, match=advice):  # an unreadable listing refuses too
        runner.preflight_apps(run=lambda argv, **kw: types.SimpleNamespace(returncode=1, stdout="", stderr="auth"))


@pytest.mark.parametrize("raw", ['{"apps": []}', '"capacitybench"', "[1, 2]", "null", "not json"])
def test_preflight_refuses_a_listing_that_is_not_a_list_of_apps(raw):
    run = lambda argv, **kw: types.SimpleNamespace(returncode=0, stdout=raw, stderr="")  # noqa: E731
    with pytest.raises(RuntimeError, match="nothing was run or booked.*modal_teardown.sh"):
        runner.preflight_apps(run=run)


def test_preflight_timeout_refuses():
    seen = []

    def run(argv, **kw):
        seen.append(kw.get("timeout"))
        raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
    with pytest.raises(RuntimeError, match="did not answer within 60 s.*nothing was run or booked"):
        runner.preflight_apps(run=run)
    assert seen == [60]


def test_run_sheet_names_the_owner_stop():
    """Final review Minor 3: the README's tier (c) run sheet names the owner stop's command (the runner's own prog and
    flag), says when to use it, and lists `owner` among the stops."""
    from pathlib import Path
    root = Path(runner.__file__).resolve().parent
    text = (root / "README.md").read_text()
    sheet = text[text.index("### Tier (c) confirmatory run"):]
    cmd = "python -m modal_profiling.runner --tierc-owner-stop"
    assert cmd in sheet and "stopped_short" in sheet
    src = (root / "runner.py").read_text()
    assert 'prog="python -m modal_profiling.runner"' in src and '"--tierc-owner-stop"' in src
    stops = sheet[sheet.index("- The stops, which are final"):]
    stops = stops[:stops.index("\n- ")]
    assert "`owner`" in stops

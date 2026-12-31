"""Tier (c) launch rehearsal (Task 4b): the owner's command, `run_plan --tierc --budget-usd 15 [--dry-run]`, driven end
to end through run_plan.main against a fake Modal. No Modal call: TIERC_READY is monkeypatched True (except in the READY
test), the measured dirs and the ledger are a temp dir, and the fake `run` writes tier (c) records through the real
merge_measurement, built as the entrypoint builds them from tierc.driver_spec, prints the entrypoint's cost line and
markers, and fakes the teardown and `modal app list --json`. `caffeinate` is never started: Popen is a spy."""
import copy
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import types

import pytest

from modal_profiling import abort as A
from modal_profiling import plan as P
from modal_profiling import run_plan as RP
from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import tierc
from modal_profiling import validate as V
from tests.test_b18a_exact import _exact_run

PRIOR_TOTAL_USD = 96.2567  # the project ledger total before tier (c)
CENT = 0.005  # cost lines carry 4 decimals and the ledger rounds each row to 4: compare spend to the cent
TC, B4 = S.TIERC_PROTOCOL, S.TIERC_B4_PROTOCOL
NAMES = {"T4": "Tesla T4", "L4": "NVIDIA L4", "A10": "NVIDIA A10G", "L40S": "NVIDIA L40S",
         "A100-40GB": "NVIDIA A100-SXM4-40GB"}
NO_R = ("paired", "log_ratio", "e2e", "rel_error", "sim_p95_ms", "median_table", "ok", "ok_point")
_TEMPLATE = []


def _cost_line(usd):
    return f"CB_COST_USD={usd:.4f}\n"


def _done(out="", rc=0, err=""):
    return types.SimpleNamespace(stdout=out, stderr=err, returncode=rc)


def _arg(argv, flag):
    return argv[argv.index(flag) + 1]


def _phase(proto, gpu, ci, li, spec, env, region="us-west", bad=False):
    """One load phase as the tierc entrypoint stores it: the body's record (spec rate, seed, B and W; exact
    attribution, short synthetic traffic stamped as a 660 s phase; no live-sim key) plus the entrypoint's stamps."""
    if not _TEMPLATE:
        rec = _exact_run(rate=1.0, dur=10.0)[0]  # small: the rehearsal runs ~60 items, each re-read often
        for k in ("ok", "measured_p95_ms", "pit_seed_base"):
            rec.pop(k)
        _TEMPLATE.append(rec)
    host = f"{proto}-{gpu}-{ci}"
    rec = copy.deepcopy(_TEMPLATE[0])
    where = {"fixed": {"container_ids": [host], "regions": [region]},
             "o1noop": None if proto == B4 else {"container_ids": [f"o1-{host}"], "regions": [region]},
             "region_mismatch": False}
    rec.update(load=spec["loads"][li], rate_rps=spec["rates_rps"][li], seed=spec["seeds"][li],
               duration_s=spec["duration_s"], max_batch=spec["max_batch"], wait_ms=spec["wait_ms"], phase_index=li,
               t_start_unix=1.0e9 + li, container_ids=[host], reply_mismatch=1 if bad else 0,
               host_table_ms={k: round(v, 3) for k, v in spec["table"].items()}, where=where,
               host={"cal_ms": rec["host"]["cal_ms"], "fp_before": {"name": NAMES[gpu], "uuid": f"GPU-{host}"},
                     "fp_after": {"name": NAMES[gpu], "uuid": f"GPU-{host}"}},
               client={"where": "modal cpu function", "region": region}, region_mismatch=False,
               regions={"gpu_region": region, "driver_region": region, "driver_config": "us-west",
                        "pinned_region": "us-west", "gpu_driver_mismatch": False},
               pinned_region="us-west", protocol=proto, container_index=ci, run_index=ci,
               variant="b4" if proto == B4 else "pair", load_order=list(spec["loads"]),
               profiles_sha256=S.TIERC_PROFILES_SHA256, session_id=env.get("CB_SESSION_ID"))
    return rec


def _fake_modal(rig, regions=None, schedule=(), wrong=(), crash=None, bad=(), fail=()):
    """The fake `modal run ...::tierc` child, keyed by plan.tierc_id (protocol, gpu, container_index). It stores the
    container's phases (region `regions[key]`, default us-west; an analysis error, a reply mismatch, when in `bad`)
    and books the item's price-sheet cost. In `schedule`: the schedule-timeout marker (rc 1, $0). In `wrong`: the
    probe's wrong-GPU marker (rc 1, the probe's GPU time only). In `fail`: the probe marker, then a driver failure
    (rc 1, the planned cost, as the entrypoint books it). `crash`: KeyboardInterrupt after storing the records."""
    prof = tierc.profile_inputs()

    def child(argv, env):
        assert argv[2] == "modal_profiling/profile_modal.py::tierc"
        gpu, ci, variant = env["CB_GPU"], int(_arg(argv, "--container-index")), _arg(argv, "--variant")
        fl, out_dir = float(_arg(argv, "--first-load")), _arg(argv, "--out-dir")
        proto = B4 if variant == "b4" else TC
        key = (proto, gpu, ci)
        item = P.tierc_b4_item(gpu, ci) if variant == "b4" else P.tierc_item(gpu, ci, fl)
        rig.ran.append(key)
        rig.children.append((list(argv), dict(env)))
        if key in schedule:
            return _done(_cost_line(0.0), 1, runner.SCHEDULE_MARKER)
        if key in wrong:  # the entrypoint books the probe only: t_enter to the marker, plus the boot
            probe = (P.BOOT_S + 20) * P.price_per_s(gpu, S.region_mult(S.B18A_REGION))
            host = {"name": "NVIDIA A100 80GB PCIe", "region": S.B18A_REGION, "container_id": f"ta-{gpu}-{ci}"}
            return _done(_cost_line(probe) + S.B18A_WRONG_GPU_MARKER + json.dumps(host) + "\nRuntimeError: wrong\n", 1)
        if key in fail:
            out = S.B18A_PROBE_MARKER + json.dumps({"region": "us-west", "container_id": f"c-{ci}"}) + "\n"
            return _done(out + _cost_line(item.cost_usd()) + "RuntimeError: the driver died\n", 1)
        spec = tierc.driver_spec(gpu, ci, variant, fl, prof)
        recs = [_phase(proto, gpu, ci, li, spec, env, (regions or {}).get(key, "us-west"), key in bad)
                for li in range(len(spec["loads"]))]
        runner.merge_measurement(runner.measurement_path(S.PRIMARY_MODEL, out_dir), S.PRIMARY_MODEL, gpu,
                                 "validation", recs)
        if key == crash:
            raise KeyboardInterrupt
        marks = "".join(f"{S.B18A_PHASE_MARKER}{ld}\n" for ld in spec["loads"])
        return _done(marks + str([{k: r[k] for k in ("load", "n", "rate_rps")} for r in recs]) + "\n"
                     + _cost_line(item.cost_usd()))
    return child


class _Rig:
    """The owner's terminal: `session(*flags)` runs run_plan.main and returns (rc, stdout, the tierc_ids launched)."""

    def __init__(self, tmp_path, capsys):
        self.dir, self.tdir, self.capsys = tmp_path, tmp_path / "tierc", capsys
        self.ran, self.children, self.calls, self.logs, self.popen = [], [], [], [], []
        self.teardowns, self.apps, self.fake = 0, "[]", None
        self.ledger = tmp_path / "spend_ledger.json"
        self.path = runner.measurement_path(S.PRIMARY_MODEL, self.tdir)

    def run(self, argv, env=None, **kw):
        self.calls.append(list(argv))
        if argv[0] == "bash":
            assert argv[1].endswith("scripts/modal_teardown.sh")
            self.teardowns += 1
            return _done("td")
        if argv[:4] == ["modal", "app", "list", "--json"]:
            return _done(self.apps)
        assert argv[:2] == ["modal", "run"], argv
        return self.fake(argv, env)

    def spy_popen(self, argv, *a, **k):
        self.popen.append(list(argv))
        return types.SimpleNamespace(pid=4242, terminate=lambda: None, wait=lambda *a, **k: 0)

    def session(self, *flags, budget="15"):
        n = len(self.ran)
        self.capsys.readouterr()
        try:
            rc = RP.main(["--tierc", "--budget-usd", budget, *flags])
        finally:
            self.out = self.capsys.readouterr().out
        return rc, self.out, self.ran[n:]

    def doc(self):
        return json.loads(self.path.read_text())

    def spent(self):
        return runner.tierc_spent_usd(self.ledger, measured=self.path)

    def rows(self):
        return json.loads(self.ledger.read_text())["sessions"]

    def modal_runs(self):
        return [c for c in self.calls if c[:2] == ["modal", "run"]]


def _utc(h, m=0):
    return lambda: dt.datetime(2026, 12, 30, h, m, tzinfo=dt.timezone.utc)


@pytest.fixture
def rig(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S, "TIERC_READY", True)  # stubbed runs only
    monkeypatch.setattr(runner, "MEASURED_DIR", tmp_path)
    monkeypatch.setattr(runner, "TIERC_DIR", tmp_path / "tierc")
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    prof = tmp_path / "profiles_measured.json"  # watched: tier (c) never builds or reads it
    shutil.copy2(runner.ROOT / "data" / "v2" / "profiles_measured.json", prof)
    monkeypatch.setattr(runner, "PROFILES_PATH", prof)
    b18a = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)  # watched: the B1.8a file stays untouched
    b18a.write_text(json.dumps({"model": S.PRIMARY_MODEL, "gpus": {"T4": {"gpu": "T4", "validation": [
        {"protocol": S.B18A_PROTOCOL, "container_index": 0, "load": ld, "duration_s": S.B18A_PHASE_S,
         "paired": {"log_ratio": 0.0}} for ld in S.VALIDATION_LOADS]}}}, indent=1))

    def no_profiles(*a, **k):
        raise AssertionError("tier (c) must never build validation profiles")
    monkeypatch.setattr(runner, "build_validation_profiles", no_profiles)
    monkeypatch.setattr(RP, "_utcnow", _utc(6))  # inside the window unless a test moves the clock
    monkeypatch.setenv("CB_SESSION_ID", "rig")  # tierc_main sets it: monkeypatch restores the absence afterwards
    monkeypatch.delenv("CB_SESSION_ID")
    runner.ledger_add("other", PRIOR_TOTAL_USD, tmp_path / "spend_ledger.json")
    r = _Rig(tmp_path, capsys)
    r.watched = {p: p.read_bytes() for p in (prof, b18a)}
    real, real_pf = runner.run_plan, runner.preflight_apps
    monkeypatch.setattr(runner, "run_plan", lambda plan, budget, **kw: real(plan, budget, run=r.run,
                                                                              log=r.logs.append, **kw))
    monkeypatch.setattr(runner, "preflight_apps", lambda run=None: real_pf(run=r.run))
    monkeypatch.setattr(RP.subprocess, "Popen", r.spy_popen)  # never the real caffeinate
    return r


def _ids(items):
    return [P.tierc_id(i) for i in items]


def _plan_order(repl=()):
    """The launch order: the pair items by tierc_key, then the replacements, then the 8 B = 4 items."""
    plan = P.tierc_plan()
    pair = [i for i in plan.items if i.protocol == TC]
    b4 = [i for i in plan.items if i.protocol == B4]
    return _ids(sorted(pair + list(repl), key=P.tierc_key)) + _ids(sorted(b4, key=P.tierc_key))


def _item(key):
    proto, gpu, ci = key
    return P.tierc_b4_item(gpu, ci) if proto == B4 else P.tierc_item(gpu, ci)


def _sessions_until_empty(rig, *flags, limit=12):
    per = []
    for _ in range(limit):
        rc, out, ran = rig.session(*flags)
        assert rc == 0, out
        per.append(ran)
        if "tier (c) queue empty" in out:
            return per
        assert "tier (c) items left: run again" in out
    pytest.fail(f"queue not empty after {limit} sessions")


def _assert_sessions_end_in_order(rig, per, last_first=None):
    """Each session but the last ended at the item the next one starts with: its minimum budget (tierc_min_budget_usd)
    did not fit what the session had left, so it was not launched."""
    ends = [m for m in rig.logs if m.startswith("END of session")]
    firsts = [s[0] if s else last_first for s in per[1:]]
    assert len(ends) == len(firsts)
    for end, key in zip(ends, firsts):
        proto, g, ci = key
        assert end.startswith(f"END of session at {proto} {g} container {ci}:"), end
        assert f"needs ${runner.tierc_min_budget_usd(_item(key)):.2f}" in end
        assert "run again for the next session" in end


def _assert_no_r(rig):
    doc = rig.doc()
    for g in doc["gpus"].values():
        for e in g["validation"]:
            assert not (set(NO_R) & set(e)), e.get("container_index")
    assert V.TOPUP_KEY not in doc
    for p in (rig.tdir / "logs").glob("*.log"):
        assert "rel_error" not in p.read_text()


def _assert_watched_unchanged(rig):
    for p, b in rig.watched.items():
        assert p.read_bytes() == b, p


# ------------------------------------------------------------------ the pass path
def _pass_path(rig):
    plan = P.tierc_plan()
    assert plan.cost_usd() == pytest.approx(66.535, abs=0.001)
    assert len(plan.items) == 56
    rig.fake = _fake_modal(rig, regions={(TC, "T4", 2): "eu-west"}, schedule={(TC, "A10", 0)})

    rc, out, ran = rig.session("--dry-run")  # the owner's first command: costs nothing, launches nothing
    assert (rc, ran) == (0, []) and rig.calls == []
    assert "tier (c) plan tierc: planned cost $66.54 (pair $58.28, B = 4 $8.26); 56 items left, estimate $66.54" in out
    assert (f"tier (c) spend so far $0.00; headroom $110.00 under the $110 cap; project total ${PRIOR_TOTAL_USD:.2f} of "
            "$210; TIERC_READY True; session budget $15.00") in out
    assert not rig.path.exists() and [s["session"] for s in rig.rows()] == ["other"]

    per = _sessions_until_empty(rig)
    ran = [x for s in per for x in s]
    repl = [P.tierc_item("T4", 12, 0.5), P.tierc_item("A10", 12, 0.5)]
    assert ran == _plan_order(repl)
    assert len(per) >= 5
    _assert_sessions_end_in_order(rig, per)
    assert rig.teardowns == len(per)

    booked = sum(_item(k).cost_usd() for k in ran if k != (TC, "A10", 0))
    assert rig.spent() == pytest.approx(booked, abs=CENT) and rig.spent() <= S.TIERC_BUDGET_USD
    rows = rig.rows()
    assert rows[0]["session"] == "other" and {s["session"] for s in rows[1:]} == {S.TIERC_SESSION}
    assert sum(s["usd"] for s in rows[1:]) == pytest.approx(booked, abs=CENT)

    sids = set()
    for argv, env in rig.children:
        assert env["CB_LEDGER"] == str(rig.ledger) and env["CB_OVERHEAD_REGION"] == "us-west"
        assert env["CB_DRIVER"] == "1" and re.fullmatch(r"\d{8}T\d{6}Z", env["CB_SESSION_ID"])
        sids.add(env["CB_SESSION_ID"])
        assert _arg(argv, "--profiles").endswith("profiles_rebuilt.json")
        assert _arg(argv, "--out-dir") == str(rig.tdir)

    prof = tierc.profile_inputs()
    doc = rig.doc()
    assert V.STOP_KEY not in doc
    slot = {("T4", 12): 2, ("A10", 12): 0}  # replacement -> the container it replaced
    seen = set()
    for gpu, g in doc["gpus"].items():
        for e in g["validation"]:
            ci, b4 = e["container_index"], e["protocol"] == B4
            if e.get("reason") == "schedule_timeout":  # the stub: no phase was recorded
                assert (gpu, ci, "where" in e) == ("A10", 0, False)
                continue
            seen.add((e["protocol"], gpu, ci))
            first = S.TIERC_B4_LOAD if b4 else tierc.first_load(slot.get((gpu, ci), ci))
            assert e["load_order"] == ([first] if b4 else [first] + [ld for ld in S.VALIDATION_LOADS if ld != first])
            assert e["seed"] == tierc.seed(gpu, e["load"], ci, b4=b4)
            assert e["rate_rps"] == prof["rates"][gpu]["b4" if b4 else "pair"][e["load"]]
            assert e["host"]["fp_before"]["uuid"] and e["where"]["fixed"]["container_ids"]
            assert e["session_id"] in sids
            assert e.get("tierc_check") or e.get("reason") == "region"
    t4 = [e for e in doc["gpus"]["T4"]["validation"] if e["container_index"] == 12]
    assert [e["load_order"] for e in t4] == [[0.5, 0.8]] * 2  # container 2 is even: 0.5 first
    assert {e["reason"] for e in doc["gpus"]["T4"]["validation"] if e["container_index"] == 2} == {"region"}
    assert seen == set(ran) - {(TC, "A10", 0)}
    _assert_no_r(rig)
    _assert_watched_unchanged(rig)


def test_rehearsal_pass_path(rig):
    _pass_path(rig)


def test_rehearsal_r_is_never_computed(rig, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("r (or a near-r) was computed on the tier (c) path")
    for f in ("end_to_end_check", "apply_b18", "paired_log_ratio", "compare", "simulate", "condition_verdicts",
              "topup_plan", "b18a_pits"):
        monkeypatch.setattr(V, f, boom)
    _pass_path(rig)
    assert list((rig.tdir / "logs").glob("*.log"))


# ------------------------------------------------------------------ the stops
def test_rehearsal_budget_stop(rig):
    """Every pair container lands outside us-west (excluded "region", billed in full) and is replaced once, which
    would cost about $116: tier (c) spend stops within $110 with a budget stop, final for the run and the dry run."""
    plan = P.tierc_plan()
    pairs = [i for i in plan.items if i.protocol == TC]
    rig.fake = _fake_modal(rig, regions={P.tierc_id(i): "eu-west" for i in pairs})
    per = []
    for _ in range(12):
        n = len(rig.ran)
        try:
            rc, out, ran = rig.session()
        except P.BudgetExceeded as e:
            assert "$110 tier (c) cap" in str(e)
            per.append(rig.ran[n:])
            break
        assert rc == 0 and "queue empty" not in out
        per.append(ran)
    else:
        pytest.fail("no budget stop")
    ran = [x for s in per for x in s]
    doc = rig.doc()
    stop = doc[V.STOP_KEY]
    nxt = (stop["protocol"], stop["gpu"], stop["container_index"])
    _assert_sessions_end_in_order(rig, per, last_first=nxt)
    full = _plan_order([P.tierc_item(g, k + j) for g, k in S.TIERC_K.items() for j in range(k)])
    assert ran == full[:len(ran)] and full[len(ran)] == nxt  # run order: the stop came at the next item due
    assert stop["reason"] == "budget" and stop["cap_usd"] == S.TIERC_BUDGET_USD
    assert stop["spent_usd"] == pytest.approx(rig.spent(), abs=CENT) and rig.spent() <= S.TIERC_BUDGET_USD
    assert stop["spent_usd"] + stop["item_usd"] > S.TIERC_BUDGET_USD
    assert rig.spent() == pytest.approx(sum(_item(k).cost_usd() for k in ran), abs=CENT)
    assert all(k[0] == TC for k in ran)
    want = {}
    for gpu, g in doc["gpus"].items():  # last_index: the pair records only
        idx = [e["container_index"] for e in g["validation"] if e["protocol"] == TC]
        if idx:
            want[gpu] = max(idx)
    assert stop["last_index"] == want and want
    assert {s["session"] for s in rig.rows()[1:]} == {S.TIERC_SESSION}
    for flags in ((), ("--dry-run",)):  # the stop is final
        rc, out, ran = rig.session(*flags)
        assert rc == 1 and "tier (c) is stopped: reason budget" in out and ran == []
    _assert_no_r(rig)
    _assert_watched_unchanged(rig)


def test_rehearsal_total_cap_stop(rig):
    """R23. A session the session cap ends (more is left under the total cap) is an END, not a stop; a session the
    $210 project cap ends records a total_cap stop, which is final."""
    first = P.tierc_item("T4", 0)
    need = runner.tierc_min_budget_usd(first)
    assert need == pytest.approx(1.09, abs=0.005) and first.cost_usd() < 1.0 < need  # 1.5 c + 0.05 would fit
    rc, out, ran = rig.session(budget="1")  # the session cap binds: nothing launched, no stop
    assert (rc, ran) == (0, []) and "56 tier (c) items left: run again" in out
    end = [m for m in rig.logs if m.startswith("END of session")]
    assert len(end) == 1 and end[0].startswith("END of session at tierc T4 container 0:")
    assert "run again for the next session" in end[0]
    assert not rig.path.exists() or V.STOP_KEY not in rig.doc()

    rig.ledger.unlink()
    runner.ledger_add("other", S.TOTAL_CAP_USD - 1.0, rig.ledger)  # cap - 2.0 would launch T4 pair 0 ($2.00 left > $1.09)
    assert 1.0 < need < 2.0
    rc, out, ran = rig.session()
    assert ran == [] and rig.modal_runs() == [] and rc == 1 and "tier (c) is stopped: reason total_cap" in out
    stop = rig.doc()[V.STOP_KEY]
    assert (stop["reason"], stop["gpu"], stop["container_index"]) == ("total_cap", "T4", 0)
    assert stop["total_left_usd"] == pytest.approx(1.0, abs=1e-6) and stop["need_usd"] == pytest.approx(need)
    assert stop["last_index"] == {}
    assert "total cap" in [m for m in rig.logs if m.startswith("END of session")][-1]
    rc, out, ran = rig.session()  # final
    assert rc == 1 and "tier (c) is stopped: reason total_cap" in out and ran == []


def test_total_cap_stop_marks_stopped_short(rig, monkeypatch):
    """A total-cap stop after some items leaves every GPU short of its planned k: the analysis runs on the stored
    records and marks them stopped_short (ruling R8). The rig's phases hold 10 s of traffic stamped 660 s, so none
    has a request after the 60 s warm-up to replay: the replay is stubbed (this test reads only stopped_short)."""
    from analysis import tierc_analysis as TA
    monkeypatch.setattr(TA.V, "end_to_end_check", lambda *a, **k: {"excluded": False, "log_ratio": 0.0,
                                                                    "sim_p95_ms": 1.0})
    rig.ledger.unlink()
    runner.ledger_add("other", S.TOTAL_CAP_USD - 5.0, rig.ledger)
    rig.fake = _fake_modal(rig)
    rc, out, ran = rig.session()
    assert rc == 1 and ran == [(TC, "T4", 0), (TC, "L4", 0), (TC, "L40S", 0)]
    assert rig.doc()[V.STOP_KEY]["reason"] == "total_cap"
    res = TA.results(TA.prepare(rig.doc()), tierc.profile_inputs(), planned_k=dict(S.TIERC_K))
    for gpu in S.TIERC_K:
        for ld in S.VALIDATION_LOADS:
            assert res["conditions"][f"{gpu} load={ld}"]["stopped_short"]


def test_item_below_its_minimum_budget_is_not_launched(tmp_path, monkeypatch):
    """Ruling R18 at launch: a tier (c) item launches only if its minimum budget (tierc_min_budget_usd) fits what the
    session has left; 1.5 x cost + $0.05 fitting is not enough (the A100-40GB B = 4 item)."""
    monkeypatch.setattr(S, "TIERC_READY", True)
    it = P.tierc_b4_item("A100-40GB", 0)
    need = runner.tierc_min_budget_usd(it)
    assert 1.5 * it.cost_usd() + 0.05 < 2.0 < need
    calls, logs = [], []

    def run(argv, **kw):
        calls.append(argv)
        return _done("[]") if argv[0] == "modal" else _done("td")
    led = tmp_path / "spend_ledger.json"
    runner.run_plan(P.Plan(S.TIERC_SESSION, [it], {"A100-40GB": 0}), 2.0, run=run, log=logs.append,
                    out_dir=tmp_path / "tierc", ledger=led)
    assert not [c for c in calls if c[:2] == ["modal", "run"]]
    assert any(m.startswith(f"END of session at tierc-b4 A100-40GB container 0: needs ${need:.2f}") for m in logs)


def test_rehearsal_wrong_gpu_a100(rig):
    """A100-40GB pair container 1 lands on an 80 GB host: wrong_gpu stubs for both loads, replaced once by index 6
    (first_load 0.8), the probe booked only. A100-40GB B = 4 item 2 too: one wrong_gpu stub at 0.8, no replacement."""
    rig.fake = _fake_modal(rig, wrong={(TC, "A100-40GB", 1), (B4, "A100-40GB", 2)})
    per = _sessions_until_empty(rig)
    ran = [x for s in per for x in s]
    assert ran == _plan_order([P.tierc_item("A100-40GB", 6, 0.8)])
    _assert_sessions_end_in_order(rig, per)
    doc = rig.doc()
    assert V.STOP_KEY not in doc
    v = doc["gpus"]["A100-40GB"]["validation"]
    pair1 = [e for e in v if (e["protocol"], e["container_index"]) == (TC, 1)]
    assert [(e["load"], e["excluded"], e["reason"]) for e in pair1] == [(ld, True, "wrong_gpu")
                                                                        for ld in S.VALIDATION_LOADS]
    b42 = [e for e in v if (e["protocol"], e["container_index"]) == (B4, 2)]
    assert [(e["load"], e["excluded"], e["reason"]) for e in b42] == [(S.TIERC_B4_LOAD, True, "wrong_gpu")]
    assert "NVIDIA A100 80GB PCIe" in pair1[0]["detail"] and "NVIDIA A100 80GB PCIe" in b42[0]["detail"]
    repl = [e for e in v if (e["protocol"], e["container_index"]) == (TC, 6)]
    assert [e["load_order"] for e in repl] == [[0.8, 0.5]] * 2
    assert not [k for k in ran if k[0] == B4 and k[2] >= S.TIERC_B4_K]
    assert any(m.startswith("EXCLUDED tierc A100-40GB container 1: wrong_gpu") for m in rig.logs)
    assert any(m.startswith("EXCLUDED tierc-b4 A100-40GB container 2: wrong_gpu") for m in rig.logs)
    probe = (P.BOOT_S + 20) * P.price_per_s("A100-40GB", S.region_mult(S.B18A_REGION))
    wrong = {(TC, "A100-40GB", 1), (B4, "A100-40GB", 2)}
    assert rig.spent() == pytest.approx(sum(_item(k).cost_usd() for k in ran if k not in wrong) + 2 * probe,
                                        abs=CENT)
    _assert_no_r(rig)


@pytest.mark.parametrize("case", ["analysed", "analysis_errors"])
def test_rehearsal_crash_resume_and_analysis_errors(rig, case):
    """Ctrl-C after a child stored its records, before run_plan checked them: the item's budget (worst case) is
    booked and the teardown runs; the next session checks those records and runs the stop checks before it buys
    anything, and never buys that container again. With two pair containers in error, it stops before any purchase."""
    crash = (TC, "L40S", 1)
    bad = {(TC, "T4", 0), crash} if case == "analysis_errors" else set()
    inner = _fake_modal(rig, crash=crash, bad=bad)
    seen = []  # at each purchase: the crashed container's stored records

    def crash_recs():
        doc = json.loads(rig.path.read_text()) if rig.path.exists() else {}
        return [e for e in doc.get("gpus", {}).get("L40S", {}).get("validation", [])
                if (e["protocol"], e["container_index"]) == (TC, 1)]

    def fake(argv, env):
        seen.append(crash_recs())
        return inner(argv, env)
    rig.fake = fake
    with pytest.raises(KeyboardInterrupt):
        rig.session()
    first = list(rig.ran)
    assert first == _plan_order()[:len(first)] and first[-1] == crash
    assert rig.calls[-2][0] == "bash" and rig.calls[-1][:3] == ["modal", "app", "list"]  # teardown and check ran
    before = sum(_item(k).cost_usd() for k in first[:-1])
    worst = runner.item_budget(P.tierc_item("L40S", 1), 15.0, 15.0 - before)
    assert worst > 1.5 * P.tierc_item("L40S", 1).cost_usd()
    assert runner.ledger_session_total(S.TIERC_SESSION, rig.ledger) == pytest.approx(before + worst, abs=CENT)
    assert runner.item_done(P.tierc_item("L40S", 1), rig.tdir)
    assert len(crash_recs()) == 2 and not any("tierc_check" in e or "b18_error" in e for e in crash_recs())

    seen.clear()
    if case == "analysis_errors":  # with T4 0's error, the crashed container's error is the second: the run stops
        with pytest.raises(A.AbortRule):
            rig.session()
        assert rig.ran == first and seen == []  # stopped before any purchase
        assert all("b18_error" in e for e in crash_recs())
        stop = rig.doc()[V.STOP_KEY]
        assert stop["reason"] == "analysis_errors" and stop["containers"] == [["T4", 0], ["L40S", 1]]
        rc, out, ran = rig.session("--dry-run")
        assert rc == 1 and "tier (c) is stopped: reason analysis_errors" in out and ran == []
        return
    rc, out, ran = rig.session()
    assert rc == 0 and len(seen[0]) == 2 and all("tierc_check" in e for e in seen[0])  # checked before buying
    assert crash not in ran and ran == _plan_order()[len(first):len(first) + len(ran)]
    rest = [] if "tier (c) queue empty" in out else _sessions_until_empty(rig)
    allran = first + ran + [x for s in rest for x in s]
    assert allran == _plan_order() and len(set(allran)) == len(allran)
    assert V.STOP_KEY not in rig.doc() and rig.spent() <= S.TIERC_BUDGET_USD


def test_rehearsal_preemption_continues_and_is_replaced_once(rig):
    """Spec 04 on tier (c): A100-40GB pair container 1's child prints Modal's preemption line and is stopped there
    (run_child's result, `stopped`): container_change stubs for both loads, booked at elapsed x _wall_rate (about $0
    here) instead of its budget, the session goes on, and the container is replaced once by index 6 (first_load 0.8)."""
    inner, key = _fake_modal(rig), (TC, "A100-40GB", 1)

    def child(argv, env):
        if (env["CB_GPU"], int(_arg(argv, "--container-index")), _arg(argv, "--variant")) == key[1:] + ("pair",):
            rig.ran.append(key)
            res = _done("loading\n", -9, runner.PREEMPTION_MARKER + "\n")
            res.stopped = True
            return res
        return inner(argv, env)

    rig.fake = child
    per = _sessions_until_empty(rig)
    ran = [x for s in per for x in s]
    assert ran == _plan_order([P.tierc_item("A100-40GB", 6, 0.8)])
    v = rig.doc()["gpus"]["A100-40GB"]["validation"]
    pair1 = [e for e in v if (e["protocol"], e["container_index"]) == (TC, 1)]
    assert [(e["load"], e["excluded"], e["reason"]) for e in pair1] == [(ld, True, "container_change")
                                                                        for ld in S.VALIDATION_LOADS]
    assert any(m.startswith("PREEMPTED tierc A100-40GB container 1") for m in rig.logs)
    assert rig.spent() == pytest.approx(sum(_item(k).cost_usd() for k in ran if k != key), abs=CENT)
    _assert_no_r(rig)

def test_rehearsal_runtime_failures_stop(rig):
    rig.fake = _fake_modal(rig, fail={(TC, "T4", 0), (TC, "L4", 0)})
    with pytest.raises(A.AbortRule, match="failed at runtime"):
        rig.session()
    assert rig.ran == [(TC, "T4", 0), (TC, "L4", 0)]
    stop = rig.doc()[V.STOP_KEY]
    assert stop["reason"] == "runtime_failures" and stop["containers"] == [["T4", 0, TC], ["L4", 0, TC]]  # protocol listed
    assert {e["reason"] for g in rig.doc()["gpus"].values() for e in g["validation"]} == {"did_not_start"}
    rc, out, ran = rig.session()
    assert rc == 1 and "tier (c) is stopped: reason runtime_failures" in out and ran == []


# ------------------------------------------------------------------ the guards
def test_ready_guard(rig, monkeypatch):
    monkeypatch.setattr(S, "TIERC_READY", False)
    rc, out, ran = rig.session("--dry-run")  # the controller can register the cost before READY
    assert rc == 0 and "planned cost $66.54" in out and "TIERC_READY False" in out
    rc, out, ran = rig.session()
    assert rc != 0 and "TIERC_READY" in out and ran == [] and rig.calls == [] and rig.popen == []
    assert [s["session"] for s in rig.rows()] == ["other"] and not rig.tdir.exists()
    with pytest.raises(RuntimeError, match="TIERC_READY"):  # run_plan refuses a tier (c) item by itself too
        runner.run_plan(P.tierc_plan(), 15.0, out_dir=rig.tdir, ledger=rig.ledger)
    assert rig.calls == [] and [s["session"] for s in rig.rows()] == ["other"]


@pytest.mark.parametrize("flags", [["--b18a"], ["--topup"], ["--resume"], ["--pilot"], ["--no-teardown"],
                                   ["--gpus", "T4"], ["--session", "1"]])
def test_flags_are_exclusive(flags, monkeypatch):
    called = []
    monkeypatch.setattr(RP, "tierc_main", lambda a: called.append(a) or 0)
    monkeypatch.setattr(RP, "b18a_main", lambda a: called.append(a) or 0)
    with pytest.raises(SystemExit) as e:
        RP.main(["--tierc", "--budget-usd", "15", *flags])
    assert e.value.code == 2 and called == []


def test_preflight_refuses_a_live_app(rig):
    rig.ledger.unlink()
    rig.ledger.with_suffix(".lock").unlink()  # the fixture's seed row
    rig.apps = json.dumps([{"description": "capacitybench-profile", "state": "ephemeral"}])
    rig.fake = _fake_modal(rig)
    rc, out, ran = rig.session()
    assert rc == 1 and ran == [] and rig.modal_runs() == [] and rig.teardowns == 0 and rig.popen == []
    assert "nothing was run or booked" in out
    assert not rig.ledger.exists() and not list(rig.dir.rglob("*.lock")) and not rig.tdir.exists()


def test_caffeinate_on_darwin_only(rig, monkeypatch):
    rig.fake = _fake_modal(rig)
    monkeypatch.setattr(sys, "platform", "darwin")
    rc, out, ran = rig.session("--dry-run")
    assert rc == 0 and rig.popen == []
    rc, out, ran = rig.session(budget="1")  # a real session that ends before its first item
    assert rc == 0 and ran == [] and rig.popen == [["caffeinate", "-dimsu", "-w", str(os.getpid())]]
    monkeypatch.setattr(sys, "platform", "linux")
    rig.popen.clear()
    rc, out, ran = rig.session(budget="1")
    assert rc == 0 and rig.popen == []


@pytest.mark.parametrize("hour, warned", [(15, True), (6, False)])
def test_window_warning(rig, monkeypatch, hour, warned):
    monkeypatch.setattr(RP, "_utcnow", _utc(hour))
    rc, out, ran = rig.session("--dry-run")
    assert rc == 0 and ("outside the tier (c) window" in out) == warned


def test_gitignore_covers_the_tierc_dir():
    def ignored(p):
        r = subprocess.run(["git", "check-ignore", "-q", p], cwd=runner.ROOT, capture_output=True)
        assert r.returncode in (0, 1), r.stderr
        return r.returncode == 0
    for p in ("data/measured/tierc/x.lock", "data/measured/tierc/x.tmp", "data/measured/tierc/logs/a.log",
              "data/measured/tierc/bge-reranker-v2-m3.session.lock"):
        assert ignored(p), p
    assert not ignored("data/measured/tierc/bge-reranker-v2-m3.json")

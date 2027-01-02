"""B1.8a launch rehearsal (launch plan Task 3): the owner's commands, `run_plan --b18a [--topup] --budget-usd 15
[--dry-run]`, driven end to end through run_plan.main against a fake Modal. No Modal call: READY is monkeypatched
True, the measured dir and ledger are a temp dir, and the fake `run` writes synthetic B1.8a records through the real
merge_measurement (the record builders and fake-run helpers of tests/test_modal_profiling.py), prints the entrypoint's
cost line and markers, and fakes the teardown and `modal app list --json` calls of run_plan's `finally`."""
import json

import numpy as np
import pytest

from modal_profiling import abort as A
from modal_profiling import plan as P
from modal_profiling import run_plan as RP
from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import validate as V
from test_modal_profiling import _b18a_fake, _b18a_rec, _Done, _pending_rec  # tests/ is on sys.path

PRIOR_TOTAL_USD = 46.5045  # the project ledger total at the launch plan: the $110 total cap does not bind
SESSION = ["--b18a", "--budget-usd", "15"]
CENT = 0.005  # cost lines carry 4 decimals and the ledger rounds each session to 4: compare spend to the cent
L40S_Z = np.array([-1.5, -0.5, 0.5, 1.5]) / np.std([-1.5, -0.5, 0.5, 1.5], ddof=1)


def _cost_line(usd):
    return f"CB_COST_USD={usd:.4f}\n"


def _fake_modal(out_dir, ran, ratio=lambda g, ci: 0.0, regions=None, schedule=(), wrong=(), crash=None,
                pending=False):
    """A fake `run` for run_plan. Each `modal run ...::validate --container-index N` child books its price-sheet cost
    (plan.b18a_item(...).cost_usd()) and stores both load phases of container N, analysed with paired log ratio
    `ratio(gpu, N)` (unanalysed when `pending`), in GPU region `regions[(gpu, N)]` (default us-west). A (gpu, N) in
    `schedule` prints the schedule-timeout marker (rc 1, $0); in `wrong` the probe's wrong-GPU marker (rc 1, the
    probe's GPU time only); `crash` raises KeyboardInterrupt after storing that container's records. Teardown and
    `modal app list --json` go to _b18a_fake."""
    base = _b18a_fake(out_dir, [])

    def run(argv, env=None, **kw):
        if argv[:2] != ["modal", "run"]:
            return base(argv, env=env, **kw)
        gpu, ci = env["CB_GPU"], int(argv[argv.index("--container-index") + 1])
        assert argv[2].endswith("::validate") and env["CB_OVERHEAD_REGION"] == S.B18A_REGION and env["CB_DRIVER"] == "1"
        ran.append((gpu, ci))
        if (gpu, ci) in schedule:
            return _Done(_cost_line(0.0), 1, runner.SCHEDULE_MARKER)
        if (gpu, ci) in wrong:  # the entrypoint books the probe only: t_enter to the marker, plus the boot
            probe = (P.BOOT_S + 20) * P.price_per_s(gpu, S.region_mult(S.B18A_REGION))
            host = {"name": "NVIDIA A100 80GB PCIe", "region": S.B18A_REGION, "container_id": f"ta-{gpu}-{ci}"}
            out = _cost_line(probe) + S.B18A_WRONG_GPU_MARKER + json.dumps(host) + "\nRuntimeError: wrong GPU\n"
            return _Done(out, 1)
        recs = _pending_rec(gpu, ci) if pending else [
            {**r, "paired": {**r["paired"], "log_ratio": float(ratio(gpu, ci))}}
            for r in _b18a_rec(gpu, ci, (regions or {}).get((gpu, ci), S.B18A_REGION))]
        runner.merge_measurement(runner.measurement_path(S.PRIMARY_MODEL, out_dir), S.PRIMARY_MODEL, gpu,
                                 "validation", recs)
        if (gpu, ci) == crash:
            raise KeyboardInterrupt
        return _Done(_cost_line(P.b18a_item(gpu, ci).cost_usd()))
    return run


class _Rig:
    """The owner's terminal: `session(*flags)` runs run_plan.main and returns (rc, stdout, the (gpu, ci) launched)."""

    def __init__(self, tmp_path, capsys):
        self.dir, self.capsys, self.ran, self.logs, self.fake = tmp_path, capsys, [], [], None
        self.ledger = tmp_path / "spend_ledger.json"
        self.path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)

    def session(self, *flags):
        n = len(self.ran)
        self.capsys.readouterr()
        try:
            rc = RP.main([*SESSION, *flags])
        finally:
            self.out = self.capsys.readouterr().out
        return rc, self.out, self.ran[n:]

    def doc(self):
        return json.loads(self.path.read_text())

    def spent(self):
        return runner.b18a_spent_usd(self.ledger)


@pytest.fixture
def rig(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S, "B18A_READY", True)  # stubbed runs only
    monkeypatch.setattr(runner, "MEASURED_DIR", tmp_path)
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    runner.ledger_add("other", PRIOR_TOTAL_USD, tmp_path / "spend_ledger.json")
    r = _Rig(tmp_path, capsys)
    real = runner.run_plan
    monkeypatch.setattr(runner, "run_plan", lambda plan, budget, **kw: real(plan, budget, run=r.fake,
                                                                              log=r.logs.append, **kw))
    return r


def _order(items):
    return [(i.gpu, i.container_index) for i in sorted(items, key=P.b18a_key)]


def _sessions_until_empty(rig, *flags, limit=12):
    """Run the session command until it reports the queue empty; return each session's launched items."""
    per = []
    for _ in range(limit):
        rc, out, ran = rig.session(*flags)
        assert rc == 0
        per.append(ran)
        if "B1.8a queue empty" in out:
            return per
    pytest.fail(f"queue not empty after {limit} sessions")


def _assert_sessions_end_in_order(rig, per, last_first=None):
    """Each session but the last ended at the item the next one starts with (`last_first` when the last session
    launched nothing), because that item's minimum budget did not fit what the session had left."""
    ends = [m for m in rig.logs if m.startswith("END of session")]
    firsts = [s[0] if s else last_first for s in per[1:]]
    assert len(ends) == len(firsts)
    for end, (g, ci) in zip(ends, firsts):
        assert end.startswith(f"END of session at validate {g} container {ci}:")
        assert "run again for the next session" in end


def _assert_increasing(ran):
    for g in P.B18A_GPU_ORDER:
        idx = [ci for gg, ci in ran if gg == g]
        assert idx == sorted(idx) and len(idx) == len(set(idx)), (g, idx)


def test_rehearsal_pass_path(rig):
    """The planned plan (k 13/6/5/4/4) across $15 sessions, with one region exclusion and one schedule timeout; the
    top-up (L40S, whose first look is inconclusive) is decided once, at the end of the planned stage, and --topup runs
    exactly its stored items; the final verdicts are those of the stored file; B1.8a spend stays within $60."""
    plan = P.b18a_plan()
    assert plan.planned_k == {"T4": 13, "L4": 6, "A10": 5, "L40S": 4, "A100-40GB": 4}
    assert plan.cost_usd() == pytest.approx(37.40, abs=0.005)
    rig.fake = _fake_modal(rig.dir, rig.ran, schedule={("A10", 0)}, regions={("T4", 2): "eu-west"},
                           ratio=lambda g, ci: 0.075 * L40S_Z[ci] if g == "L40S" and ci < 4 else 0.0)

    rc, out, ran = rig.session("--dry-run")  # the owner's first command: costs nothing, launches nothing
    assert (rc, ran) == (0, []) and "32 items left, estimate $37.40" in out and "headroom $60.00" in out
    assert not rig.path.exists() and runner.ledger_session_total("b18a", rig.ledger) == 0.0

    per = _sessions_until_empty(rig)
    ran = [x for s in per for x in s]
    repl = [P.b18a_item("T4", 13), P.b18a_item("A10", 5)]  # each GPU's replacement: after its planned containers
    assert ran == _order(plan.items + repl)
    _assert_increasing(ran)
    assert len(per) >= 3
    _assert_sessions_end_in_order(rig, per)
    booked = sum(P.b18a_item(g, ci).cost_usd() for g, ci in ran if (g, ci) != ("A10", 0))
    assert rig.spent() == pytest.approx(booked, abs=CENT)
    rows = [s["usd"] for s in json.loads(rig.ledger.read_text())["sessions"] if s["session"] == "b18a"]
    # one row per launched item, booked as it was charged (final-review C1), under the name the cap reads; no
    # remainder rows, so nothing is counted twice
    assert len(rows) == len(ran) and sum(rows) == pytest.approx(booked, abs=CENT) and max(rows) <= S.SESSION_CAP_USD

    doc = rig.doc()
    top = doc[V.TOPUP_KEY]  # decided once, at the billed B1.8a spend when the planned stage emptied
    assert top["decided"] and top["runs"] and top["spent_usd"] == pytest.approx(booked, abs=CENT)
    assert top["extra_k"] == {"L40S": 8} and top["gpus"]["L40S"]["start_index"] == 4
    assert top["spent_usd"] + top["cost_usd"] <= S.B18A_BUDGET_USD
    decided = [m for m in rig.logs if m.startswith("B1.8a top-up decided")]
    assert len(decided) == 1 and f"${top['cost_usd']:.2f}" in decided[0] and "run_plan --b18a --topup" in decided[0]

    rc, out, ran = rig.session()  # run again: nothing to buy, the decision is not made again
    assert (rc, ran) == (0, []) and "B1.8a queue empty" in out and rig.doc()[V.TOPUP_KEY] == top

    rc, out, ran = rig.session("--topup", "--dry-run")  # the owner reads the stored decision and its cost
    assert (rc, ran) == (0, []) and f"stored top-up decision: ${top['cost_usd']:.2f}" in out
    tplan = P.b18a_topup_plan(top)
    per_t = _sessions_until_empty(rig, "--topup")  # after the owner's go-ahead at that cost
    assert [x for s in per_t for x in s] == _order(tplan.items) == [("L40S", ci) for ci in range(4, 12)]
    assert len(per_t) == 2
    assert rig.doc()[V.TOPUP_KEY] == top and len([m for m in rig.logs if m.startswith("B1.8a top-up decided")]) == 1
    t_rows = [s["usd"] for s in json.loads(rig.ledger.read_text())["sessions"] if s["session"] == "b18a-topup"]
    assert sum(t_rows) == pytest.approx(top["cost_usd"], abs=CENT) and max(t_rows) <= S.SESSION_CAP_USD

    assert rig.spent() == pytest.approx(booked + top["cost_usd"], abs=CENT) and rig.spent() <= S.B18A_BUDGET_USD
    doc = rig.doc()
    assert V.STOP_KEY not in doc
    cv = V.condition_verdicts(doc)  # the final verdicts, from the stored file
    assert {c["state"] for c in cv.values()} == {"PASS"} and len(cv) == 2 * len(plan.planned_k)
    for ld in S.VALIDATION_LOADS:
        assert cv[f"L40S load={ld}"]["k"] == 12 and cv[f"L40S load={ld}"]["topup"] == "topup"
        assert cv[f"T4 load={ld}"]["k"] == 13 and cv[f"T4 load={ld}"]["excluded_reasons"] == ["region"]
        assert cv[f"A10 load={ld}"]["k"] == 5 and cv[f"A10 load={ld}"]["excluded_reasons"] == ["schedule_timeout"]
    assert V.gpu_verdicts(doc, cv) == {g: True for g in plan.planned_k}


@pytest.mark.parametrize("case", ["analysed", "analysis_errors"])
def test_rehearsal_crash_resume(rig, monkeypatch, case):
    """Ctrl-C after a child stored its container's records, before run_plan analysed them or ran post_checks: the
    session books the item's budget (worst case) and tears down; the next session analyses those records and runs the
    stop checks before it buys anything, and never buys that container again."""
    plan = P.b18a_plan()
    crash = ("L40S", 1)
    bad = {("T4", 0), crash} if case == "analysis_errors" else set()

    def apply_b18(e, other=None):  # the real analysis needs traces; this one marks the record analysed
        gpu = e["where"]["fixed"]["container_ids"][0].rsplit("-", 1)[0]
        if (gpu, e["container_index"]) in bad:
            raise ValueError("synthetic analysis error")
        e["paired"] = {"log_ratio": 0.0, "se": 0.02, "excluded": False}
        return e

    monkeypatch.setattr(V, "apply_b18", apply_b18)
    inner = _fake_modal(rig.dir, rig.ran, crash=crash, pending=True)
    calls, seen = [], []  # seen: at each purchase, the crashed container's stored records (analysed or not)

    def crash_recs():
        doc = json.loads(rig.path.read_text()) if rig.path.exists() else {}
        recs = doc.get("gpus", {}).get(crash[0], {}).get("validation", [])
        return [e for e in recs if e["container_index"] == crash[1]]

    def fake(argv, env=None, **kw):
        calls.append(argv[0])
        if argv[:2] == ["modal", "run"]:
            seen.append(crash_recs())
        return inner(argv, env=env, **kw)

    rig.fake = fake
    with pytest.raises(KeyboardInterrupt):
        rig.session()
    first = list(rig.ran)
    assert first == _order(plan.items)[:len(first)] and first[-1] == crash
    assert calls[-2:] == ["bash", "modal"]  # the teardown and the app-list check still ran
    before = sum(P.b18a_item(g, ci).cost_usd() for g, ci in first[:-1])
    worst = runner.item_budget(P.b18a_item(*crash), 15.0, 15.0 - before)
    assert runner.ledger_session_total("b18a", rig.ledger) == pytest.approx(before + worst, abs=CENT)
    assert runner.item_done(P.b18a_item(*crash), rig.dir)  # stored, unanalysed: done by its records
    assert len(crash_recs()) == 2 and not any("paired" in e or "b18_error" in e for e in crash_recs())  # unanalysed

    seen.clear()
    if case == "analysis_errors":  # with T4 0's error, the crashed container's error is the second: the plan stops
        with pytest.raises(A.AbortRule):
            rig.session()
        assert rig.ran == first and seen == []  # stopped before any purchase
        assert all("b18_error" in e for e in crash_recs())
        stop = rig.doc()[V.STOP_KEY]
        assert stop["reason"] == "analysis_errors" and len(stop["containers"]) == S.B18A_ANALYSIS_ERROR_STOP
        rc, out, ran = rig.session("--dry-run")
        assert rc == 1 and "analysis_errors" in out and ran == []
        return
    rc, out, ran = rig.session()
    assert len(seen[0]) == 2 and all("paired" in e for e in seen[0])  # analysed and stop-checked before buying
    assert crash not in ran and ran == _order(plan.items)[len(first):len(first) + len(ran)]
    rest = [] if "B1.8a queue empty" in out else _sessions_until_empty(rig)
    allran = first + ran + [x for s in rest for x in s]
    assert allran == _order(plan.items) and len(set(allran)) == len(allran)
    assert V.STOP_KEY not in rig.doc() and rig.spent() <= S.B18A_BUDGET_USD


def test_rehearsal_budget_stop(rig):
    """Every planned container lands outside us-west (excluded "region", billed in full) and is replaced once, which
    would cost about $74.81: B1.8a spend stops within $60 with a budget stop, and every condition short of its planned
    k is FAIL "stopped_short"."""
    plan = P.b18a_plan()
    assert 2 * plan.cost_usd() == pytest.approx(74.81, abs=0.005)
    rig.fake = _fake_modal(rig.dir, rig.ran, regions={(i.gpu, i.container_index): "eu-west" for i in plan.items})
    per = []
    for _ in range(12):
        n = len(rig.ran)
        try:
            rc, out, ran = rig.session()
        except P.BudgetExceeded as e:
            assert "cap" in str(e)
            per.append(rig.ran[n:])
            break
        assert rc == 0 and "queue empty" not in out
        per.append(ran)
    else:
        pytest.fail("no budget stop")
    ran = [x for s in per for x in s]
    stop = rig.doc()[V.STOP_KEY]
    nxt = (stop["gpu"], stop["container_index"])
    _assert_increasing(ran)
    _assert_sessions_end_in_order(rig, per, last_first=nxt)
    full = _order(plan.items + [P.b18a_item(g, k + j) for g, k in plan.planned_k.items() for j in range(k)])
    assert ran == full[:len(ran)] and full[len(ran)] == nxt  # run order: the stop came at the next item due
    assert stop["reason"] == "budget" and stop["cap_usd"] == S.B18A_BUDGET_USD
    assert stop["spent_usd"] == pytest.approx(rig.spent(), abs=CENT) and rig.spent() <= S.B18A_BUDGET_USD
    assert stop["spent_usd"] + stop["item_usd"] > S.B18A_BUDGET_USD  # stopped only when the next item did not fit
    assert rig.spent() == pytest.approx(sum(P.b18a_item(g, ci).cost_usd() for g, ci in ran), abs=CENT)
    cv = V.condition_verdicts(rig.doc())
    assert len(cv) == 2 * len(plan.planned_k)
    short = {c["gpu"] for c in cv.values() if c["k"] < plan.planned_k[c["gpu"]]}
    for c in cv.values():
        if c["gpu"] in short:
            assert (c["state"], c["state_reason"]) == ("FAIL", "stopped_short") and not c["replacements_exhausted"], c
        else:  # all its replacements ran before the stop: at its planned k, judged as usual (r = 0 passes)
            assert c["replacements_exhausted"] and c["k"] == plan.planned_k[c["gpu"]] and c["state"] == "PASS", c
    assert nxt == ("A10", 9) and short == {"T4", "L4", "A10"}  # L40S's and A100-40GB's replacements all ran
    gv = V.gpu_verdicts(rig.doc(), cv)
    assert gv == {g: g in ("L40S", "A100-40GB") for g in plan.planned_k} and V.TOPUP_KEY not in rig.doc()
    for flags in ((), ("--dry-run",)):  # the stop is final
        rc, out, ran = rig.session(*flags)
        assert rc == 1 and "B1.8a is stopped: reason budget" in out and ran == []


def test_rehearsal_wrong_gpu_a100(rig):
    """A100-40GB container 1 lands on an 80 GB host: the probe's marker excludes it as wrong_gpu (booking the probe
    only), it is replaced once after the GPU's planned containers, nothing stops, and the plan runs to the end."""
    plan = P.b18a_plan()
    rig.fake = _fake_modal(rig.dir, rig.ran, wrong={("A100-40GB", 1)})
    per = _sessions_until_empty(rig)
    ran = [x for s in per for x in s]
    assert ran == _order(plan.items + [P.b18a_item("A100-40GB", 4)])
    _assert_increasing(ran)
    _assert_sessions_end_in_order(rig, per)
    doc = rig.doc()
    assert V.STOP_KEY not in doc
    stub = [e for e in doc["gpus"]["A100-40GB"]["validation"] if e["container_index"] == 1]
    assert [(e["load"], e["excluded"], e["reason"]) for e in stub] == [(ld, True, "wrong_gpu")
                                                                       for ld in S.VALIDATION_LOADS]
    assert "NVIDIA A100 80GB PCIe" in stub[0]["detail"]
    assert any(m.startswith("EXCLUDED validate A100-40GB container 1: wrong_gpu") for m in rig.logs)
    probe = (P.BOOT_S + 20) * P.price_per_s("A100-40GB", S.region_mult(S.B18A_REGION))
    assert rig.spent() == pytest.approx(sum(P.b18a_item(g, ci).cost_usd() for g, ci in ran
                                            if (g, ci) != ("A100-40GB", 1)) + probe, abs=CENT)
    cv = V.condition_verdicts(doc)
    for ld in S.VALIDATION_LOADS:
        c = cv[f"A100-40GB load={ld}"]
        assert (c["state"], c["k"], c["excluded_reasons"]) == ("PASS", 4, ["wrong_gpu"])
    top = doc[V.TOPUP_KEY]
    assert top["decided"] and not top["runs"]  # every condition passed at the first look: no top-up

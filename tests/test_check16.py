"""Spec 16 (docs/tasks/16-l40s-a100-check.md): the L40S/A100 folded-profile hardware check. Modal is never called:
the Modal app is imported under a recording stub, and the runner's children are fakes."""
import importlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from capacitybench.generate_v2 import V2_REARM_MS
from capacitybench.schema import GapModel, derive_seed
from modal_profiling import check16 as C
from modal_profiling import specs as S
from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------------------------------------------ plan (AC-1)
def test_plan_cells_hosts_order_and_estimate():
    items = C.plan_items()
    assert len(items) == 20
    assert {(i.gpu, i.batch) for i in items} == {("A100-40GB", 4), ("A100-40GB", 16), ("L40S", 4), ("L40S", 16)}
    assert all(sum(1 for i in items if i.cell == c) == 5 for c in C.CELLS)
    assert [(i.gpu, i.batch, i.index) for i in items[:5]] == [
        ("A100-40GB", 4, 0), ("A100-40GB", 16, 0), ("L40S", 4, 0), ("L40S", 16, 0), ("A100-40GB", 4, 1)]
    assert C.WAIT_MS == 0 and C.LOADS == (0.5, 0.8) and C.PHASE_S == 660
    assert C.ITEM_S == 1540
    assert round(C.item_cost_usd("L40S"), 3) == 1.774 and round(C.item_cost_usd("A100-40GB"), 3) == 1.922
    assert round(sum(i.cost_usd() for i in items), 2) == 36.96
    assert items[0].budget_usd() == pytest.approx(1.5 * items[0].cost_usd() + 0.05)
    assert items[0].app_name == "cb16-a100-40gb-b4-c0"
    assert not items[0].app_name.startswith("capacitybench")  # other sessions' teardown cannot stop it


def test_plan_seeds_rates_first_load_and_driver_spec():
    prof = C.profile_inputs()
    assert prof["nb"] == 4.2 and prof["sha256"] == C.PROFILES_SHA256
    assert C.seed("L40S", 16, 0.8, 3) == derive_seed("check16:r1:L40S:B16:0.8", "run", 3)
    assert round(C.rate(prof, "A100-40GB", 4, 0.8), 3) == 5.639
    assert round(C.rate(prof, "L40S", 16, 0.5), 3) == 3.326
    assert C.first_load(0) == 0.5 and C.first_load(1) == 0.8
    spec = C.driver_spec(prof, "A100-40GB", 16, 1)
    assert spec["cls"] == "DeepB16W0" and spec["max_batch"] == 16 and spec["wait_ms"] == 0
    assert spec["loads"] == [0.8, 0.5] and spec["o1"] is False and spec["legacy_sims"] is False
    assert spec["duration_s"] == 660
    assert spec["seeds"] == [C.seed("A100-40GB", 16, 0.8, 1), C.seed("A100-40GB", 16, 0.5, 1)]
    assert spec["rates_rps"] == [C.rate(prof, "A100-40GB", 16, 0.8), C.rate(prof, "A100-40GB", 16, 0.5)]
    assert spec["table"]["16"] == 1868.829  # the folded graded table (blocking overhead included)


def test_plan_profile_hash_is_checked(tmp_path):
    p = tmp_path / "p.json"
    p.write_text((ROOT / C.PROFILES).read_text() + " ")
    with pytest.raises(ValueError, match="sha256"):
        C.profile_inputs(p)


def test_plan_queue_replaces_each_excluded_planned_container_once():
    st = {("L40S", 4): {0: "usable", 1: "excluded", 2: "usable", 3: "usable", 4: "usable"}}
    q = C.queue(st, k=5)
    assert [(i.gpu, i.batch, i.index) for i in q if i.cell == ("L40S", 4)] == [("L40S", 4, 5)]
    st[("L40S", 4)][5] = "excluded"  # a replacement is not replaced
    assert [i for i in C.queue(st, k=5) if i.cell == ("L40S", 4)] == []
    # a cell with nothing run yet queues its 5 planned items
    assert [i.index for i in C.queue({}, k=5) if i.cell == ("A100-40GB", 16)] == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------------------- synthetic records (helpers)
def _record(gpu, batch, index, load, rate, seed, table, nb, scale=1.0, uuid=None, host="ta-1", wait_ms=0):
    """A tier (c)-shaped exact record whose container serves batches of the folded table x scale at W = 0, with the
    client latency = sim latency x scale (+ nb): the simulator's p95 over the measured one is then about 1/scale."""
    dur = 660.0
    arr = V.poisson_arrivals(rate, dur, seed)
    tab = {b: v * scale for b, v in table.items()}
    reqs, batches, i, free, bid = [], [], 0, 0.0, 0
    n = len(arr)
    while i < n:
        start = max(free, arr[i])
        j = i
        while j < n and j - i < batch and arr[j] <= start:
            j += 1
        j = max(j, i + 1)
        end = start + V.interp(tab, j - i) / 1000
        batches.append([start + 5.0, end + 5.0, j - i, bid])  # container clock 5 s ahead of the client's
        for r in range(i, j):
            lat = (end - arr[r]) * 1000 + nb * scale + 0.5
            reqs.append([round(arr[r], 6), round(lat, 3), bid, round(arr[r], 6), (1 + (load == 0.8)) * 1_000_000 + r])
        free, i, bid = end, j, bid + 1
    return {"protocol": C.PROTOCOL, "container_index": index, "max_batch": batch, "wait_ms": wait_ms, "load": load,
            "rate_rps": rate, "n": n, "seed": seed, "duration_s": dur, "batches": batches, "requests": reqs,
            "attribution": "exact", "container_ids": [host], "reply_mismatch": 0,
            "where": {"fixed": {"container_ids": [host], "regions": ["us-west"]}, "o1noop": None,
                      "region_mismatch": False},
            "regions": {"gpu_region": "us-west"},
            "host": {"fp_before": {"name": {"A100-40GB": "NVIDIA A100-SXM4-40GB", "L40S": "NVIDIA L40S"}[gpu],
                                   "uuid": uuid or f"GPU-{host}"},
                     "cal_ms": {"1": 1.0}},
            "overheads": {"o1_driver_ms": None}, "profiles_sha256": C.PROFILES_SHA256, "load_order": [0.5, 0.8]}


def _container(prof, gpu, batch, index, scale=1.0, uuid=None):
    host = f"ta-{gpu}-{batch}-{index}"
    return [_record(gpu, batch, index, ld, C.rate(prof, gpu, batch, ld), C.seed(gpu, batch, ld, index),
                    prof["tables"][gpu], prof["nb"], scale=scale, uuid=uuid, host=host) for ld in C.LOADS]


def _doc(recs_by_gpu):
    return {"model": S.PRIMARY_MODEL, "gpus": {g: {"validation": rs} for g, rs in recs_by_gpu.items()}}


# ------------------------------------------------------------------------------------------------ the replay (AC-2)
def test_replay_equals_end_to_end_check_with_the_table_split_into_handler_plus_gap():
    from analysis import check16_analysis as A

    prof = C.profile_inputs()
    e = _record("A100-40GB", 4, 0, 0.8, 2.0, 11, prof["tables"]["A100-40GB"], prof["nb"])
    e = {**e, "protocol": S.B18A_PROTOCOL}
    line = V.clock_line(e)
    table = prof["tables"]["A100-40GB"]
    got = A.folded_replay(e, table, prof["nb"], 4, 0, line, n_boot=50)
    g = 100.0
    gm = GapModel(median_ms=g, lo_ms=50.0, cap_ms=200.0, scale=0.1)
    want = V.end_to_end_check(e, {b: v - g for b, v in table.items()}, g, gm, accounting="v2b", max_batch=4, wait_ms=0,
                              rearm_ms=V2_REARM_MS, nonblocking_ms=prof["nb"], fifo=line, n_boot=50)
    assert got["log_ratio"] == pytest.approx(want["log_ratio"], abs=1e-9)
    assert got["sim_p95_ms"] == pytest.approx(want["sim_p95_ms"], abs=1e-6)
    assert got["interval_90"] == pytest.approx(want["interval_90"], abs=1e-9)


def test_replay_at_w0_ignores_rearm_and_tracks_the_slowdown():
    from analysis import check16_analysis as A

    prof = C.profile_inputs()
    t = prof["tables"]["L40S"]
    exact = _record("L40S", 16, 0, 0.5, C.rate(prof, "L40S", 16, 0.5), 5, t, prof["nb"])
    slow = _record("L40S", 16, 0, 0.5, C.rate(prof, "L40S", 16, 0.5), 5, t, prof["nb"], scale=1.08)
    for e, lo, hi in ((exact, -0.01, 0.01), (slow, -0.2, -0.077)):
        v = {**e, "protocol": S.B18A_PROTOCOL}
        r = A.folded_replay(v, t, prof["nb"], 16, 0, V.clock_line(v), n_boot=20)
        assert lo < r["log_ratio"] < hi
    v = {**exact, "protocol": S.B18A_PROTOCOL}
    a = A.folded_replay(v, t, prof["nb"], 16, 0, V.clock_line(v), n_boot=20, rearm_ms=0.0)
    b = A.folded_replay(v, t, prof["nb"], 16, 0, V.clock_line(v), n_boot=20, rearm_ms=500.0)
    assert a["sim_p95_ms"] == b["sim_p95_ms"]


# ------------------------------------------------------------------------------------- statistics and rule (AC-3)
def _full_doc(prof, scales=None, k=3, uuid_of=None):
    """k containers per cell; scales[(gpu, batch)] = service slowdown of that cell's hosts (default 1)."""
    scales = scales or {}
    recs = {}
    for gpu, batch in C.CELLS:
        for i in range(k):
            s = scales.get((gpu, batch), 1.0)
            s = s[i] if isinstance(s, (list, tuple)) else s
            u = uuid_of(gpu, batch, i) if uuid_of else None
            recs.setdefault(gpu, []).extend(_container(prof, gpu, batch, i, scale=s, uuid=u))
    return _doc(recs)


@pytest.fixture(scope="module")
def prof():
    return C.profile_inputs()


def _analyse(doc, prof, k=3):
    from analysis import check16_analysis as A

    return A.results(A.prepare(doc), prof, planned_k=k, n_boot=20)


def test_rule_exact_simulator_proceeds(prof):
    out = _analyse(_full_doc(prof), prof)
    assert out["verdict"]["decision"] == "proceed"
    for g in C.GPUS:
        assert out["gpus"][g]["verdict"] == "reliable"
        assert abs(out["gpus"][g]["pooled"]["slowdown"] - 1) < 0.02
    assert len(out["cells"]) == 8


def test_rule_1_one_cell_slower_than_5_percent_stops(prof):
    out = _analyse(_full_doc(prof, {("A100-40GB", 4): 1.08}), prof)
    a = out["gpus"]["A100-40GB"]
    assert a["verdict"] == "unreliable" and "cell_point" in a["reasons"]
    assert out["gpus"]["L40S"]["verdict"] == "reliable"
    assert out["verdict"]["decision"] == "stop"


def test_rule_2_pooled_point_above_5_percent_stops(prof):
    # both cells at 1.045 (no cell above 1.05) cannot trip rule 2 alone; check the pooled mechanics directly
    from analysis import check16_analysis as A

    units = [{"unit": f"u{i}", "log_ratio": -math.log(1.06), "excluded": False} for i in range(6)]
    v = A.gpu_verdict({"c": {"point_slowdown": 1.0, "k_containers": 3}}, A.pooled_stats(units))
    assert v["verdict"] == "unreliable" and v["reasons"] == ["pooled_point"]


def test_rule_3_pooled_upper_end_above_10_percent_stops(prof):
    from analysis import check16_analysis as A

    lr = [0.05, -0.15, 0.04, -0.12, 0.05, 0.0]  # mean about -0.02 (s 1.02), wide interval
    units = [{"unit": f"u{i}", "log_ratio": x, "excluded": False} for i, x in enumerate(lr)]
    pooled = A.pooled_stats(units)
    assert pooled["slowdown"] < 1.05 and pooled["slowdown_hi"] > 1.10
    v = A.gpu_verdict({"c": {"point_slowdown": 1.0, "k_containers": 3}}, pooled)
    assert v["reasons"] == ["pooled_upper"]


def test_rule_4_missing_data_stops(prof):
    from analysis import check16_analysis as A

    units = [{"unit": f"u{i}", "log_ratio": 0.0, "excluded": False} for i in range(6)]
    v = A.gpu_verdict({"c": {"point_slowdown": 1.0, "k_containers": 1}}, A.pooled_stats(units))
    assert v["reasons"] == ["not_enough_data"]
    v = A.gpu_verdict({"c": {"point_slowdown": 1.0, "k_containers": 3}}, A.pooled_stats(units[:2]))
    assert v["reasons"] == ["not_enough_data"]


def test_rule_conservative_simulator_never_stops(prof):
    out = _analyse(_full_doc(prof, {c: 0.85 for c in C.CELLS}), prof)
    assert out["verdict"]["decision"] == "proceed"
    assert all(out["gpus"][g]["pooled"]["slowdown"] < 0.9 for g in C.GPUS)


def test_rule_units_are_gpu_uuids(prof):
    # two containers of a cell on one UUID make one unit
    doc = _full_doc(prof, uuid_of=lambda g, b, i: f"GPU-{g}-{b}-{min(i, 1)}")
    out = _analyse(doc, prof)
    cell = out["cells"]["A100-40GB B4 load=0.5"]
    assert cell["k_containers"] == 3 and cell["k_units"] == 2


def test_rule_runtime_exclusion_region_and_wrong_gpu(prof):
    from analysis import check16_analysis as A

    doc = _full_doc(prof)
    for e in doc["gpus"]["L40S"]["validation"][:2]:  # L40S B4 container 0, both loads
        e["where"]["fixed"]["regions"] = ["us-east"]
        e["regions"]["gpu_region"] = "us-east"
    st = A.cell_status(A.prepare(doc))
    assert st[("L40S", 4)][0] == "excluded" and st[("L40S", 4)][1] == "usable"


def test_rule_refuses_an_incomplete_run(prof):
    from analysis import check16_analysis as A

    doc = _full_doc(prof, k=2)
    with pytest.raises(A.IncompleteRun):
        A.results(A.prepare(doc), prof, planned_k=3, n_boot=5)


def test_rule_leave_one_out_flags_a_single_host_stop(prof):
    out = _analyse(_full_doc(prof, {("L40S", 16): [1.0, 1.0, 1.35]}), prof)
    g = out["gpus"]["L40S"]
    assert g["verdict"] == "unreliable"
    assert g["leave_one_out"]["single_unit_decides"] is True


# ---------------------------------------------------------------------------------------------- the runner (AC-4)
def test_runner_cap_counts_in_flight_worst_cases():
    from modal_profiling import run_check16 as R

    it = C.plan_items()[0]
    assert R.fits(booked=0.0, in_flight=[], item=it)
    assert not R.fits(booked=C.CAP_USD - it.budget_usd() + 0.01, in_flight=[], item=it)
    assert R.fits(booked=50.0, in_flight=[C.plan_items()[1]] * 2, item=it)  # 50 + 3 x 2.93 = 58.8
    assert not R.fits(booked=52.0, in_flight=[C.plan_items()[1]] * 2, item=it)


class _FakeProc:
    def __init__(self, lines, rc=0):
        self.stdout = iter(line + "\n" for line in lines)
        self.returncode = None
        self._rc = rc
        self.pid = 12345
        self.killed = False

    def wait(self, timeout=None):
        self.returncode = self._rc
        return self._rc

    def poll(self):
        return self.returncode


def _runner_env(tmp_path, monkeypatch):
    from modal_profiling import run_check16 as R

    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"total_usd": 0.0, "sessions": []}))
    monkeypatch.setattr(R, "LEDGER", ledger)
    monkeypatch.setattr(R, "OUT_DIR", tmp_path / "check16")
    monkeypatch.setattr(R, "LOG_DIR", tmp_path / "logs")
    stopped = []
    monkeypatch.setattr(R, "stop_app", lambda name: stopped.append(name) or True)
    monkeypatch.setattr(R, "_kill", lambda proc: setattr(proc, "killed", True))
    return R, ledger, stopped


def test_runner_books_the_child_cost_line(tmp_path, monkeypatch):
    R, ledger, _ = _runner_env(tmp_path, monkeypatch)
    it = C.plan_items()[0]
    monkeypatch.setattr(R, "_spawn", lambda it, log: _FakeProc(["hello", "CB_COST_USD=1.2345"]))
    res = R.run_item(it, wall_s=100)
    assert res["booked_usd"] == 1.2345 and res["outcome"] == "ran"
    assert json.loads(ledger.read_text())["sessions"][-1] == {"session": "check16", "usd": 1.2345,
                                                               "date": res["date"]}


def test_runner_books_the_worst_case_without_a_cost_line_and_stubs_the_exclusion(tmp_path, monkeypatch):
    R, ledger, _ = _runner_env(tmp_path, monkeypatch)
    it = C.plan_items()[1]
    monkeypatch.setattr(R, "_spawn", lambda it, log: _FakeProc([S.SCHEDULE_MSG + ": no response"], rc=1))
    res = R.run_item(it, wall_s=100)
    assert res["booked_usd"] == round(it.budget_usd(), 4)
    doc = json.loads((R.OUT_DIR / "bge-reranker-v2-m3.json").read_text())
    stub = doc["gpus"][it.gpu]["validation"][-1]
    assert stub["excluded"] and stub["reason"] == "schedule_timeout" and stub["container_index"] == it.index
    assert stub["max_batch"] == it.batch and stub["protocol"] == C.PROTOCOL


def test_runner_kills_a_preempted_child_books_elapsed_and_stops_its_app(tmp_path, monkeypatch):
    R, ledger, stopped = _runner_env(tmp_path, monkeypatch)
    it = C.plan_items()[2]
    procs = []

    def spawn(it, log):
        p = _FakeProc(["Container terminated due to preemption. Your Function will be restarted", "never read"], rc=-9)
        procs.append(p)
        return p

    monkeypatch.setattr(R, "_spawn", spawn)
    res = R.run_item(it, wall_s=100)
    assert procs[0].killed and stopped == [it.app_name]
    assert res["outcome"] == "preempted" and 0 <= res["booked_usd"] <= it.budget_usd()
    doc = json.loads((R.OUT_DIR / "bge-reranker-v2-m3.json").read_text())
    assert doc["gpus"][it.gpu]["validation"][-1]["reason"] == "container_change"


# --------------------------------------------------------------------------------------------- the Modal app (AC-5)
def _import_app(monkeypatch, gpu="A100-40GB"):
    rec = {"cls": {}, "function": {}, "batched": {}, "apps": []}

    def recorder(kind):
        def deco_factory(*a, **k):
            def deco(f):
                rec[kind][getattr(f, "__qualname__", repr(f))] = dict(k)
                return f
            return deco
        return deco_factory

    class Stub:
        def __getattr__(self, name):
            return lambda *a, **k: Stub()

    ident = lambda *a, **k: (lambda f: f)  # noqa: E731

    def app(name):
        rec["apps"].append(name)
        return types.SimpleNamespace(cls=recorder("cls"), function=recorder("function"), local_entrypoint=ident)

    stubmod = types.ModuleType("modal")
    stubmod.App = app
    stubmod.Image = Stub()
    stubmod.Secret = types.SimpleNamespace(from_dict=lambda d: ("secret", dict(d)))
    stubmod.method = stubmod.enter = ident
    stubmod.batched = recorder("batched")
    stubmod.concurrent = lambda **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", stubmod)
    for k in ("CB_OVERHEAD_REGION", "CB_REGION"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CB_GPU", gpu)
    monkeypatch.setenv("CB16_APP", "cb16-test")
    monkeypatch.syspath_prepend(str(ROOT / "modal_profiling"))
    for m in ("profile_modal", "check16_modal"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    mod = importlib.import_module("check16_modal")
    return mod, rec


def test_modal_classes_run_w0_at_the_deep_shape_pinned_to_us_west(monkeypatch):
    mod, rec = _import_app(monkeypatch)
    assert "cb16-test" in rec["apps"]
    assert rec["batched"]["DeepB4W0.score"] == {"max_batch_size": 4, "wait_ms": 0}
    assert rec["batched"]["DeepB16W0.score"] == {"max_batch_size": 16, "wait_ms": 0}
    for name in ("DeepB4W0", "DeepB16W0"):
        kw = rec["cls"][name]
        assert kw["region"] == "us-west" and kw["gpu"] == "A100-40GB" and kw["max_containers"] == 1
        assert kw["timeout"] > 0
    drv = rec["function"]["check16_driver"]
    assert drv["region"] == "us-west" and drv["timeout"] == S.B18A_DRIVER_TIMEOUT_S
    assert mod.BW == {"DeepB4W0": (4, 0), "DeepB16W0": (16, 0)}
    assert mod.SHAPE == S.SHAPES["rerank-deep"] == (512, 50)
    for cls in ("DeepB4W0", "DeepB16W0"):
        assert mod.BW[cls] == (C.CLASSES_BW[cls])


def test_modal_deep_enter_uses_the_deep_shape(monkeypatch):
    mod, _ = _import_app(monkeypatch)
    calls = []

    class FakeScorer:
        def texts(self, pairs, tokens):
            calls.append(("texts", pairs, tokens))
            return ["q"] * pairs, ["p"] * pairs

        def handler(self, qs, ps, tokens):
            calls.append(("handler", len(qs), tokens))

    monkeypatch.setattr(mod.PM, "Scorer", FakeScorer)
    monkeypatch.setattr(mod.PM, "fingerprint", lambda: {"name": "x"})
    monkeypatch.setattr(mod.PM, "calibrate", lambda sc, tokens, k: {"tokens": tokens, "k": k})
    obj = types.SimpleNamespace()
    mod._deep_enter(obj)
    assert (obj.tokens, obj.k) == (512, 50) and obj.cal == {"tokens": 512, "k": 50}
    assert calls[0] == ("texts", 16 * 50, 512)


def test_modal_driver_registers_the_classes_before_the_tier_c_body(monkeypatch):
    mod, _ = _import_app(monkeypatch)
    seen = {}
    monkeypatch.setattr(mod.PM, "_validation_body",
                        lambda spec: seen.update(cls=mod.PM.FIXED_CLASSES[spec["cls"]], bw=mod.PM.FIXED_BW[spec["cls"]]))
    mod.check16_driver({"cls": "DeepB4W0"})
    assert seen == {"cls": mod.DeepB4W0, "bw": (4, 0)}


def test_modal_every_function_sets_a_timeout():
    import ast

    tree = ast.parse((ROOT / "modal_profiling" / "check16_modal.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) in ("cls", "function"):
            kws = {k.arg for k in node.keywords}
            assert "timeout" in kws or None in kws, ast.dump(node)[:120]


def test_runner_launches_at_most_one_l40s_at_a_time():
    from modal_profiling import run_check16 as R

    q = C.plan_items()
    l40s = [i for i in q if i.gpu == "L40S"]
    a100 = [i for i in q if i.gpu == "A100-40GB"]
    got = R.pick(q, in_flight=[], parallel=4)
    assert [i.gpu for i in got].count("L40S") == 1 and len(got) == 4
    assert got == [q[0], q[1], q[2], q[4]]  # queue order, the second L40S skipped
    got = R.pick(q, in_flight=[l40s[0]], parallel=4)
    assert all(i.gpu == "A100-40GB" for i in got) and len(got) == 3
    assert R.pick(l40s, in_flight=[l40s[0]], parallel=4) == []
    assert R.pick(a100, in_flight=a100[:4], parallel=4) == []

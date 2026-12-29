"""Tier (c), Task 3: the Modal side (the W = 20 and B = 4 classes, the parameterised validation body, the B = 4 driver
and the `tierc` entrypoint). Everything runs against a stub `modal`; nothing is sent anywhere and nothing spends."""
import ast
import importlib
import json
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

from modal_profiling import plan as P
from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import tierc

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "modal_profiling" / "profile_modal.py").read_text()
LEGACY_KEYS = ("ok", "rel_error", "sim_p95_ms", "median_table", "host_vs_median_ratio")


def _import_pm(monkeypatch, gpu="L40S", env=None):
    """Import profile_modal under a recording stub `modal`: cls / function / batched record their kwargs per name."""
    rec = {"cls": {}, "function": {}, "batched": {}}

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
    stubmod = types.ModuleType("modal")
    stubmod.App = lambda name: types.SimpleNamespace(cls=recorder("cls"), function=recorder("function"),
                                                     local_entrypoint=ident)
    stubmod.Image = Stub()
    stubmod.Secret = types.SimpleNamespace(from_dict=lambda d: ("secret", dict(d)))
    stubmod.method = stubmod.enter = ident
    stubmod.batched = recorder("batched")
    stubmod.concurrent = lambda **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", stubmod)
    for k in ("CB_OVERHEAD_REGION", "CB_REGION", "CB_LEDGER", "CB_DRIVER", "CB_SESSION_ID", "CB_DECLARED_BLOCKING_MS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CB_GPU", gpu)
    monkeypatch.setenv("CB_OVERHEAD_REGION", "us-west")
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    monkeypatch.syspath_prepend(str(ROOT / "modal_profiling"))
    monkeypatch.delitem(sys.modules, "profile_modal", raising=False)
    pm = importlib.import_module("profile_modal")
    return pm, rec


@pytest.fixture
def pm_rec(monkeypatch):
    pm, rec = _import_pm(monkeypatch)
    yield pm, rec
    sys.modules.pop("profile_modal", None)


# ------------------------------------------------------------------ classes
def test_tierc_classes_batching_and_options(pm_rec):
    pm, rec = pm_rec
    assert rec["batched"]["FixedB16W20.score"] == {"max_batch_size": 16, "wait_ms": 20}
    assert rec["batched"]["FixedB4W20.score"] == {"max_batch_size": 4, "wait_ms": 20}
    assert rec["batched"]["Fixed.score"] == {"max_batch_size": 16, "wait_ms": 10}
    c = rec["cls"]
    assert c["Fixed"] == c["FixedB16W20"] == c["FixedB4W20"]
    assert (c["Fixed"]["timeout"], c["Fixed"]["scaledown_window"], c["Fixed"]["max_containers"],
            c["Fixed"]["region"]) == (900, 300, 1, "us-west")
    assert pm.FIXED_CLASSES == {"B16W10": pm.Fixed, "B16W20": pm.FixedB16W20, "B4W20": pm.FixedB4W20}


OLD_LOAD = '''\
self.t_enter = time.time()  # container start: GPU billing starts here, queue time before it is not billed
self.sc = Scorer()
self.tokens, self.k = specs.SHAPES["rerank-std"]
qs, ps = self.sc.texts(specs.VALIDATION_BATCH * self.k, self.tokens)
for _ in range(5):
    self.sc.handler(qs, ps, self.tokens)
# per-host validation: this container's own table keys, timed on the same GPU that serves the load
self.fp_before = fingerprint()
self.cal = calibrate(self.sc, self.tokens, self.k)
self.fp_after = fingerprint()
self.seq, self.prev = 0, None  # B1.8a addendum 3: batch ids in sequence; each reply carries the previous batch
'''

OLD_SCORE = '''\
qs, ps = self.sc.texts(len(xs) * self.k, self.tokens)
t0 = time.perf_counter()
self.sc.handler(qs, ps, self.tokens)
t1 = time.perf_counter()
# Addendum 3: a per-container sequence id (no concurrent inputs: one batch at a time), and the previous batch's
# [start, end, n], so a batch no reply cites (all its members duplicates) is still recorded
bid, prev = self.seq, self.prev
self.seq, self.prev = self.seq + 1, [t0, t1, len(xs)]
return [{"x": x, "n": len(xs), "batch_id": bid, "prev": prev, "start": t0, "end": t1, "cal_ms": self.cal,
         "t_enter": self.t_enter,
         "fp_before": self.fp_before, "fp_after": self.fp_after, **self.sc.meta(), **container_meta()} for x in xs]
'''


def _fn_body(src, name):
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = src.splitlines(keepends=True)[node.lineno:node.end_lineno]  # minus the (one-line) def
    return textwrap.dedent("".join(lines))


def test_fixed_helpers_are_verbatim():
    assert _fn_body(SRC, "_fixed_enter") == OLD_LOAD
    assert _fn_body(SRC, "_fixed_score") == OLD_SCORE
    tree = ast.parse(SRC)
    for cls in ("Fixed", "FixedB16W20", "FixedB4W20"):
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        src = ast.get_source_segment(SRC, node)
        assert "_fixed_enter(self)" in src and "return _fixed_score(self, xs)" in src
    assert SRC.index("class Fixed:") < SRC.index("def _fixed_enter") < SRC.index("class FixedB4W20") < SRC.index(
        "def o2_o3_driver")


def test_b4_driver_timeout_covers_its_body():
    assert S.TIERC_B4_DRIVER_TIMEOUT_S >= (S.CAL_BILLED_S + S.B18A_BOOT_S + S.SCHEDULE_TIMEOUT_S + S.B18A_PHASE_S
                                           + S.B18A_DRAIN_S) == 1430
    node = next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == "tierc_b4_driver")
    (d,) = [d for d in node.decorator_list if isinstance(d, ast.Call) and d.func.attr == "function"]
    kw = {k.arg: ast.unparse(k.value) for k in d.keywords}
    assert kw["timeout"] == "specs.TIERC_B4_DRIVER_TIMEOUT_S" and kw["region"] == "'us-west'"
    assert "_validation_body(spec)" in ast.get_source_segment(SRC, node)


# ------------------------------------------------------------------ the parameterised body under fakes
CAL = {"1": 20.0, "2": 22.0, "4": 26.0, "8": 34.0, "16": 50.0}


def _fake_fixed(made, key):
    lock, state = threading.Lock(), {"seq": 0, "prev": None}
    t_enter = time.time()
    model = {"model_key": S.PRIMARY_MODEL, **{k: S.MODELS[S.PRIMARY_MODEL][k] for k in ("hf_id", "revision")}}

    def remote(x):
        with lock:  # each call is its own batch of one
            t0 = time.perf_counter()
            t1 = t0 + 1e-4
            bid, prev = state["seq"], state["prev"]
            state["seq"], state["prev"] = bid + 1, [t0, t1, 1]
        return {"x": x, "n": 1, "batch_id": bid, "prev": prev, "start": t0, "end": t1, "cal_ms": CAL,
                "t_enter": t_enter, "fp_before": {"name": "NVIDIA L40S", "uuid": "GPU-1"},
                "fp_after": {"name": "NVIDIA L40S", "uuid": "GPU-1"}, **model, "container_id": "ta-fx",
                "region": "us-west"}

    def make():
        made.append(key)
        return types.SimpleNamespace(score=types.SimpleNamespace(remote=remote))
    return make


def _patch_body(pm, monkeypatch):
    import validate as Vtop  # the module _validation_body imports

    calls = {"made": [], "o1": 0, "simulate": 0, "compare": 0, "rates": []}
    monkeypatch.setattr(pm, "FIXED_CLASSES", {k: _fake_fixed(calls["made"], k) for k in ("B16W10", "B16W20", "B4W20")})

    def o1_remote(body):
        calls["o1"] += 1
        return {"handler_ms": 0.0, "container_id": "ta-o1", "region": "us-west"}
    monkeypatch.setattr(pm, "O1Noop", lambda: types.SimpleNamespace(noop=types.SimpleNamespace(remote=o1_remote)))
    monkeypatch.setattr(pm, "first_call", lambda fn, *a, limit=None: fn(*a))

    def arrivals(rate, dur, seed):
        calls["rates"].append(rate)
        return [i * 0.01 for i in range(20)]
    monkeypatch.setattr(Vtop, "poisson_arrivals", arrivals)
    sim0, cmp0 = Vtop.simulate, Vtop.compare

    def sim(*a, **k):
        calls["simulate"] += 1
        return sim0(*a, **k)

    def cmp(*a, **k):
        calls["compare"] += 1
        return cmp0(*a, **k)
    monkeypatch.setattr(Vtop, "simulate", sim)
    monkeypatch.setattr(Vtop, "compare", cmp)
    return Vtop, calls


def test_validation_body_under_fakes(pm_rec, monkeypatch):
    pm, _ = pm_rec
    V, calls = _patch_body(pm, monkeypatch)
    # (a) the default (B1.8a) spec
    blk = 5.0
    d = pm._validation_body({"table": {str(b): v + blk for b, v in CAL.items()}, "blocking_ms": blk, "o1_home_ms": 6.0,
                             "duration_s": S.B18A_PHASE_S, "seeds": [11, 12]})
    cap = V.capacity_rps(V.host_table(CAL, blk), S.VALIDATION_BATCH)
    assert [r["load"] for r in d["results"]] == list(S.VALIDATION_LOADS)
    assert [r["rate_rps"] for r in d["results"]] == [ld * cap for ld in S.VALIDATION_LOADS] == calls["rates"]
    assert calls["o1"] > 0 and calls["simulate"] == 4 and calls["compare"] == 4
    for i, r in enumerate(d["results"]):
        assert (r["max_batch"], r["wait_ms"], r["phase_index"]) == (16, 10, i) and "rel_error" in r and "median_table" in r
        assert r["n"] == 20 and r["attribution"] == "exact" and isinstance(r["t_start_unix"], float)
    assert d["overheads"]["o1_driver_ms"] is not None and d["where"]["o1noop"] is not None
    assert calls["made"] == ["B16W10"]

    prof = tierc.profile_inputs()
    # (b) the pair spec at an odd index: 0.8 first, the spec's own rates, no live sims
    calls["made"].clear()
    calls["rates"].clear()
    calls.update(o1=0, simulate=0, compare=0)
    spec = tierc.driver_spec("L40S", 1, "pair", tierc.first_load(1), prof)
    d = pm._validation_body(spec)
    assert [r["load"] for r in d["results"]] == [0.8, 0.5]
    assert [r["rate_rps"] for r in d["results"]] == spec["rates_rps"] == calls["rates"]
    assert [r["phase_index"] for r in d["results"]] == [0, 1] and [r["seed"] for r in d["results"]] == spec["seeds"]
    assert all((r["wait_ms"], r["max_batch"], r["duration_s"]) == (20, 16, 660) for r in d["results"])
    assert calls["simulate"] == 0 and calls["compare"] == 0 and calls["o1"] > 0
    assert not [k for r in d["results"] for k in LEGACY_KEYS if k in r]
    assert calls["made"] == ["B16W20"]
    # (c) the B = 4 spec: one phase, no O1
    calls["made"].clear()
    calls["rates"].clear()
    calls.update(o1=0, simulate=0, compare=0)
    spec = tierc.driver_spec("L40S", 0, "b4", S.TIERC_B4_LOAD, prof)
    d = pm._validation_body(spec)
    (r,) = d["results"]
    assert (r["wait_ms"], r["max_batch"], r["duration_s"], r["load"]) == (20, 4, 660, 0.8)
    assert r["rate_rps"] == spec["rates_rps"][0]
    assert calls["o1"] == 0 and d["where"]["o1noop"] is None and d["where"]["region_mismatch"] is False
    assert d["overheads"]["o1_driver_ms"] is None and d["overheads"]["nonblocking_used_ms"] == 0.0
    assert calls["simulate"] == 0 and calls["compare"] == 0 and not [k for k in LEGACY_KEYS if k in r]
    # (d) each case instantiated the class its spec names
    assert calls["made"] == ["B4W20"]


# ------------------------------------------------------------------ the entrypoint
def _stub_task_4a(monkeypatch):
    """Task 4a's runner functions, stubbed to the plan's signatures until they land (AGENTS.md section 4, step 4)."""
    if hasattr(runner, "tierc_spent_usd"):
        return
    monkeypatch.setattr(runner, "tierc_spent_usd", lambda ledger, session_spent=0.0, measured=None:
                        runner.ledger_session_total(S.TIERC_SESSION, ledger) + session_spent, raising=False)
    monkeypatch.setattr(runner, "tierc_budget_ok", lambda it, spent: spent + it.cost_usd() <= S.TIERC_BUDGET_USD,
                        raising=False)
    orig = runner.item_done

    def item_done(it, out_dir=runner.MEASURED_DIR):
        if it.kind != "tierc":
            return orig(it, out_dir)
        path = runner.measurement_path(it.model, out_dir)
        g = json.loads(path.read_text()).get("gpus", {}).get(it.gpu, {}) if path.exists() else {}
        loads = {v.get("load") for v in g.get("validation", []) if v.get("protocol") == it.protocol
                 and v.get("container_index") == it.container_index and v.get("duration_s") == S.B18A_PHASE_S}
        need = (S.TIERC_B4_LOAD,) if it.protocol == S.TIERC_B4_PROTOCOL else S.VALIDATION_LOADS
        return set(need) <= loads
    monkeypatch.setattr(runner, "item_done", item_done)


def _tierc_pm(monkeypatch, gpu, ready=True, env=None):
    pm, _ = _import_pm(monkeypatch, gpu=gpu, env=env)
    monkeypatch.setattr(pm.specs, "TIERC_READY", ready)
    monkeypatch.setattr(S, "TIERC_READY", ready)
    calls = []

    def boom(*a, **k):
        calls.append("modal")
        raise AssertionError("a Modal object was touched")
    monkeypatch.setattr(pm, "FIXED_CLASSES", {k: boom for k in ("B16W10", "B16W20", "B4W20")})
    for d in ("validation_driver", "validation_driver_east", "validation_driver_west", "tierc_b4_driver"):
        monkeypatch.setattr(pm, d, types.SimpleNamespace(remote=boom))
    _stub_task_4a(monkeypatch)
    return pm, calls


def test_tierc_entrypoint_refuses_before_any_spend(tmp_path, monkeypatch):
    out, led = tmp_path / "tierc", tmp_path / "ledger.json"
    mfile = runner.measurement_path(S.PRIMARY_MODEL, out)

    def refused(gpu, ready=True, env=None, **kw):
        pm, calls = _tierc_pm(monkeypatch, gpu, ready, env)
        monkeypatch.setenv("CB_LEDGER", str(led))
        before = led.read_bytes() if led.exists() else None
        mbefore = mfile.read_bytes() if mfile.exists() else None
        args = {"out_dir": str(out), "container_index": 0, "variant": "pair", "first_load": 0.5, **kw}
        with pytest.raises(RuntimeError):
            pm.tierc(1.0, **args)
        assert calls == []
        assert (led.read_bytes() if led.exists() else None) == before
        assert (mfile.read_bytes() if mfile.exists() else None) == mbefore
        assert not (out / "spend_ledger.json").exists()
        sys.modules.pop("profile_modal", None)

    refused("L40S", ready=False)
    assert not led.exists() and not mfile.exists()
    refused("L40S", container_index=-1)
    refused("L40S", env={"CB_OVERHEAD_REGION": ""})  # unpinned classes: refused (the B = 4 driver is us-west)
    refused("T4", variant="b4", first_load=0.8)
    refused("L40S", variant="b4", container_index=S.TIERC_B4_K, first_load=0.8)
    refused("H100")
    refused("L40S", profiles=str(ROOT / "data" / "v2" / "profiles_measured.json"))
    refused("L40S", variant="pair", first_load=0.7)
    assert not led.exists() and not mfile.exists()
    # a stored stop in the tier (c) measured file
    from modal_profiling import validate as V
    out.mkdir(parents=True)
    mfile.write_text(json.dumps({V.STOP_KEY: {"reason": "owner"}}))
    refused("L40S")
    mfile.unlink()
    # the item is already done: a stored record with its protocol, index and loads
    runner.merge_measurement(mfile, S.PRIMARY_MODEL, "L40S", "validation",
                             [{"protocol": S.TIERC_PROTOCOL, "container_index": 0, "load": ld,
                               "duration_s": S.B18A_PHASE_S} for ld in S.VALIDATION_LOADS])
    refused("L40S")
    mfile.unlink()
    # the tier (c) cap would pass: $76.50 already booked under tierc in the shared ledger
    runner.ledger_add(S.TIERC_SESSION, 76.50, led)
    refused("L40S")
    assert not mfile.exists()


def test_tierc_entrypoint_safety_steps():
    ent = SRC[SRC.index("def tierc("):]
    for k in ("TIERC_READY", "_refuse_after_b18a_stop", "item_done", "TOTAL_CAP_USD", "tierc_budget_ok", "profile_inputs",
              "driver_spec", "model_ok", "B18A_WRONG_GPU_MARKER", "B18A_PROBE_MARKER", "B18A_PHASE_MARKER",
              '_finish("tierc"', "TIERC_PROTOCOL", "TIERC_B4_PROTOCOL", "CB_SESSION_ID", "CB_LEDGER"):
        assert k in ent, k
    for k in ("apply_b18", "build_validation_profiles", "profiles_measured.json", "rel_error", "V.compare", "median_table"):
        assert k not in ent, k
    assert SRC.count('os.environ.get("CB_LEDGER")') == SRC.count("BudgetGuard(budget_usd")
    assert ent.count('os.environ.get("CB_LEDGER")') == 1 and ent.count("BudgetGuard(budget_usd") == 1
    assert 'os.path.join(out_dir, "spend_ledger.json")' not in ent


# ------------------------------------------------------------------ the entrypoint's run, with fakes
def _run_pm(monkeypatch, tmp_path, gpu, variant, ci, first_load, name=None, driver_fails=None):
    pm, _ = _import_pm(monkeypatch, gpu=gpu, env={"CB_SESSION_ID": "sess-1", "CB_LEDGER": str(tmp_path / "led.json")})
    monkeypatch.setattr(pm.specs, "TIERC_READY", True)
    monkeypatch.setattr(S, "TIERC_READY", True)
    _stub_task_4a(monkeypatch)
    monkeypatch.setattr(pm, "first_call", lambda fn, *a, limit=None: fn(*a))
    made, ran = [], []
    fakes = {k: _fake_fixed(made, k) for k in ("B16W10", "B16W20", "B4W20")}
    if name:
        def wrong(key):
            inner = fakes[key]

            def make():
                fx = inner()
                r0 = fx.score.remote

                def remote(x):
                    return {**r0(x), "fp_before": {"name": name, "uuid": "GPU-9"}}
                return types.SimpleNamespace(score=types.SimpleNamespace(remote=remote))
            return make
        fakes = {k: wrong(k) for k in fakes}
    monkeypatch.setattr(pm, "FIXED_CLASSES", fakes)
    t_now = time.time()

    def driver(label):
        def remote(spec):
            ran.append((label, spec))
            if driver_fails:
                raise driver_fails
            res = [{"load": ld, "rate_rps": rt, "n": 3, "seed": sd, "duration_s": spec["duration_s"],
                    "max_batch": spec["max_batch"], "wait_ms": spec["wait_ms"], "phase_index": i, "t_start_unix": t_now,
                    "batches": [], "requests": [], "attribution": "exact", "container_ids": ["ta-fx"],
                    "reply_mismatch": 0}
                   for i, (ld, rt, sd) in enumerate(zip(spec["loads"], spec["rates_rps"], spec["seeds"]))]
            return {"results": res, "where": {"fixed": {"regions": ["us-west"]}, "o1noop": None, "region_mismatch": False},
                    "client": {"region": "us-west"}, "fixed_up_s": 100.0, "host": {"fp_before": {"uuid": "GPU-1"}},
                    "overheads": {"o1_driver_ms": None, "nonblocking_used_ms": 0.0},
                    "model": {"model_key": S.PRIMARY_MODEL,
                              **{k: S.MODELS[S.PRIMARY_MODEL][k] for k in ("hf_id", "revision")}},
                    "driver_s": 50.0}
        return types.SimpleNamespace(remote=remote)
    for d in ("validation_driver", "validation_driver_east", "validation_driver_west", "tierc_b4_driver"):
        monkeypatch.setattr(pm, d, driver(d))
    out = tmp_path / "tierc"
    return pm, out, made, ran


@pytest.mark.parametrize("variant,ci,fl", [("pair", 3, 0.8), ("b4", 1, 0.8)])
def test_tierc_entrypoint_runs_and_stamps(tmp_path, monkeypatch, capsys, variant, ci, fl):
    pm, out, made, ran = _run_pm(monkeypatch, tmp_path, "L40S", variant, ci, fl)
    pm.tierc(5.0, out_dir=str(out), container_index=ci, variant=variant, first_load=fl)
    text = capsys.readouterr().out
    b4 = variant == "b4"
    assert made == ["B4W20" if b4 else "B16W20"]
    ((label, spec),) = ran
    assert label == ("tierc_b4_driver" if b4 else "validation_driver_west")
    assert spec == tierc.driver_spec("L40S", ci, variant, fl, tierc.profile_inputs())
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, out).read_text())
    recs = doc["gpus"]["L40S"]["validation"]
    assert [r["load"] for r in recs] == ([0.8] if b4 else [0.8, 0.5])
    for r in recs:
        assert r["protocol"] == (S.TIERC_B4_PROTOCOL if b4 else S.TIERC_PROTOCOL)
        assert (r["container_index"], r["run_index"], r["variant"], r["session_id"]) == (ci, ci, variant, "sess-1")
        assert r["load_order"] == spec["loads"] and r["profiles_sha256"] == S.TIERC_PROFILES_SHA256
        assert "seed" in r and "rate_rps" in r and "tierc_check" not in r and "paired" not in r
    assert S.B18A_PROBE_MARKER in text and text.count(S.B18A_PHASE_MARKER) == len(recs)
    assert "rel_error" not in text and "ratio" not in text
    # booking: Fixed from t_enter + boots (pair: + O1Noop boot + its calls), the driver at its price; logged under tierc
    rate = P.price_per_s("L40S", S.region_mult("us-west"))
    gpu_s = 100.0 + P.BOOT_S + (0 if b4 else P.BOOT_S + 20)
    exp = gpu_s * rate + 50.0 * P.driver_price_per_s() * S.region_mult("us-west")
    assert runner.ledger_session_total(S.TIERC_SESSION, tmp_path / "led.json") == pytest.approx(exp, abs=1e-4)
    assert not (out / "spend_ledger.json").exists()
    sys.modules.pop("profile_modal", None)


def test_tierc_entrypoint_wrong_gpu_and_driver_failure(tmp_path, monkeypatch, capsys):
    pm, out, made, ran = _run_pm(monkeypatch, tmp_path, "A100-40GB", "pair", 0, 0.5, name="NVIDIA A100 80GB PCIe")
    with pytest.raises(RuntimeError, match="wrong_gpu"):
        pm.tierc(5.0, out_dir=str(out), container_index=0, variant="pair", first_load=0.5)
    text = capsys.readouterr().out
    assert S.B18A_WRONG_GPU_MARKER in text and S.B18A_PROBE_MARKER not in text and ran == []
    assert runner.ledger_session_total(S.TIERC_SESSION, tmp_path / "led.json") > 0
    sys.modules.pop("profile_modal", None)
    # a driver failure books the item's worst case: b4 at tierc_b4_billed_s
    led = tmp_path / "led.json"
    led.unlink()
    pm, out, made, ran = _run_pm(monkeypatch, tmp_path, "L40S", "b4", 2, 0.8, driver_fails=ValueError("lost"))
    with pytest.raises(ValueError):
        pm.tierc(5.0, out_dir=str(out), container_index=2, variant="b4", first_load=0.8)
    m = S.region_mult("us-west")
    exp = P.tierc_b4_billed_s() * (P.price_per_s("L40S", m) + P.driver_price_per_s() * m)
    assert runner.ledger_session_total(S.TIERC_SESSION, led) == pytest.approx(exp, abs=1e-4)
    assert not runner.measurement_path(S.PRIMARY_MODEL, out).exists()
    sys.modules.pop("profile_modal", None)

"""Tier (c) blocks of analysis/v2_report.py (docs/tasks/02-tierc-reporting.md, Addendum 6).

Every fixture here is synthetic: round values, made-up hashes and tables, never tier (c) data. Each results dict
carries "_fixture": "SYNTHETIC: not tier (c) data", and the code refuses any file that holds that key (R9).
"""
import csv
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("v2_report", ROOT / "analysis" / "v2_report.py")
v2 = importlib.util.module_from_spec(_spec)
sys.modules["v2_report"] = v2
_spec.loader.exec_module(v2)

from capacitybench import grade as G  # noqa: E402
from capacitybench import oracle as O  # noqa: E402
from capacitybench.generate_v2 import V2_REARM_MS  # noqa: E402
from capacitybench.schema import GapModel  # noqa: E402
from capacitybench.sim import model_tables_sha256  # noqa: E402
from capacitybench.traffic import arrivals  # noqa: E402

FIXTURE_MARK = "SYNTHETIC: not tier (c) data"
LOW_RPS, HIGH_RPS = 2.0, 10.0  # low-rate oracles pick T4, high-rate ones L4 (asserted in _base_tasks)
HORIZON_S = 120
P95_MS = 200.0
IDLE_USD = 1.0
SYN_GAP = GapModel(median_ms=5.0, lo_ms=2.0, cap_ms=10.0, scale=0.1, df=8.0)
SYN_NB = 1.0
N_CELLS = 48
H5 = v2.report.DEFAULT_H5
BASELINES = ("plan_probe", "template_probe", "queueing_v2")

# sha256 of every output of the fixture's unflagged run, recorded at BASE (analysis/v2_report.py unedited, sha256
# 4e5576517402c8dc1a4ca913bb6e7a118dbd2f7f7d84d83796cd60982fe6b0f5) under the fixture's patches. Never re-recorded.
GOLDEN = {  # GOLDEN
    "admission.csv": "a011c579e0e8ca649649dbcd5fec7ae2afbcf6d6d0d1d6282e8da1469a92ba9c",  # GOLDEN
    "baseline_family.csv": "8f0fbc350dbea5ca68845a1b4c7f0a60c048e9a65211a931620d8e1014c903f6",  # GOLDEN
    "baselines.csv": "c274d7678f89c676f549494fac9cb33ae9c230c0bc100f6d94d046646f0ffc9d",  # GOLDEN
    "dev_percentile.csv": "608a24160adda1f98f99bd7151d1bf3b23bc8ac911919652f26d984bef280806",  # GOLDEN
    "headroom.csv": "a02ddca9440df349e6c9fc7286f27626c58a50df04e2e908398512d3b10537f2",  # GOLDEN
    "maxt.csv": "cd74c9d6850f5f0505e379751afd419a8547cea1f674a0116d70321855231abe",  # GOLDEN
    "metrics.csv": "335db528ae24e634694d6e4f58260944c7daa8889d321f56482f93a7acb11c1a",  # GOLDEN
    "net_wins.csv": "db55b01bb5e790d1e588ebafa36f9718e8844f0a9ebb1e78980517fff09b30dd",  # GOLDEN
    "normalised.csv": "c267669aa299d694243d0f79511701e527b24e3ba50b69485fede8d722066d47",  # GOLDEN
    "paired_diffs.csv": "da600339a76c2b4371f1f8a8b0514714a7d542cb72bd95098cf85deac9a8fd39",  # GOLDEN
    "pairwise_maxt.csv": "1080e37661945634af5d85f65b6f26d153849a2fef2e8232003c057bf2a5c9d1",  # GOLDEN
    "ranking.csv": "fb95e9f7107061b4c337cc0e2a4390d43ec33c92c21eb3af6c0b02e6b93b4ad4",  # GOLDEN
    "report_output.txt": "d2a9fda0ac8a3f708144d5a69d9e07431c40d47e9241add9e74e964de8b58b23",  # GOLDEN
    "secondary_models.csv": "6f1a7a4cb3196b7f3932c6f092e89babd2eeb1fdf854af5723225065319dd39c",  # GOLDEN
    "slack.csv": "c2a446312809e1dde181abbfda991cf8d70da69776150d4a2fe1d94f069a9415",  # GOLDEN
    "stability.csv": "9c9513b6b1f0083c1208680f6a7e529faf1699409f81628e5fb752907769baf5",  # GOLDEN
    "summary.csv": "63cb3a6e9d6d0b7bb31486cbcf1d2ababea74c62514544a0247b6c9c31625430",  # GOLDEN
    "tokens.csv": "1b253003ea9fddbdc23e9e7afe1c9f255f3b9a82f4ed21e1704eed66d1ec69da",  # GOLDEN
    "v1_strata.csv": "19e6cbed6d2135af6bf9c60b713a828bbbd75377a0d391f2a2d147b3f0a947d2",  # GOLDEN
}  # GOLDEN

_BASE: dict = {}  # (profile, rate) -> base task with its oracle, solved once per module


def _hashes(task):
    seeds = [task.dev_seed, *task.oracle_seeds, *task.heldout_seeds, *task.validation_seeds]
    upd = {"trace_sha256": {s: hashlib.sha256(arrivals(task.traffic, s).tobytes()).hexdigest() for s in seeds}}
    if task.gap_model is not None:
        upd["gap_sha256"] = {s: model_tables_sha256(task, s) for s in seeds}
    return task.model_copy(update=upd)


def _base_tasks(hand_gpu, tiny_task) -> dict:
    """Four synthetic base tasks: profiles rerank-std (v2b form) and hand (v1 form) x low and high rate; GPUs T4
    (hand_gpu) and L4 (hand_gpu latency x 0.5, twice the price). Solved once with oracle.solve."""
    if _BASE:
        return _BASE
    t4 = hand_gpu.model_copy(update={"name": "T4"})
    l4 = hand_gpu.model_copy(update={"name": "L4", "price_per_s": hand_gpu.price_per_s * 2,
                                     "latency_ms": {b: v * 0.5 for b, v in hand_gpu.latency_ms.items()}})
    for profile in ("rerank-std", "hand"):
        for rate in (LOW_RPS, HIGH_RPS):
            upd = dict(task_id=f"syn-base-{profile}-{rate:g}", profile=profile, gpus={"T4": t4, "L4": l4},
                       space=tiny_task.space.model_copy(update={"gpus": ["T4", "L4"]}),
                       traffic=tiny_task.traffic.model_copy(update={"base_rps": rate, "horizon_s": HORIZON_S}),
                       targets=tiny_task.targets.model_copy(update={"p95_ms": P95_MS, "idle_budget_usd": IDLE_USD}))
            if profile == "rerank-std":
                upd.update(gap_model=SYN_GAP, rearm_ms=V2_REARM_MS, nonblocking_overhead_ms=SYN_NB)
            t = _hashes(tiny_task.model_copy(update=upd))
            orc = O.solve(t)
            assert orc is not None and orc.heldout_passes >= 4
            _BASE[(profile, rate)] = t.model_copy(update={"oracle": orc})
    for profile in ("rerank-std", "hand"):  # both GPUs occur as an oracle GPU within each profile
        assert {_BASE[(profile, r)].oracle.config.gpu for r in (LOW_RPS, HIGH_RPS)} == {"T4", "L4"}
    assert _BASE[("rerank-std", LOW_RPS)].oracle.config.gpu == "T4"
    return _BASE


def _cell_profile(cell: int) -> str:
    return "rerank-std" if cell < N_CELLS // 2 else "hand"


def _copies(base: dict) -> tuple[dict, list[str]]:
    """96 copies with new ids (stored seeds and hashes kept): cell c holds one task of each rate; ids[i] sits at
    slot index 400 + i (cell i % 48)."""
    tasks, ids = {}, []
    for r, rate in enumerate((LOW_RPS, HIGH_RPS)):
        for cell in range(N_CELLS):
            tid = f"syn-c{cell:02d}-{'lo' if r == 0 else 'hi'}"
            tasks[tid] = base[(_cell_profile(cell), rate)].model_copy(update={"task_id": tid})
            ids.append(tid)
    return tasks, ids


def _answer(cfg) -> str:
    return json.dumps({"config": cfg.model_dump()})


def _configs(task) -> dict:
    """Named answers from the tiny space on both GPUs: the oracle, the oracle on the other GPU, one buffer
    container more, and a small-batch scale-to-zero variant."""
    o = task.oracle.config
    return {"oracle": o, "swap": o.model_copy(update={"gpu": "L4" if o.gpu == "T4" else "T4"}),
            "buffer": o.model_copy(update={"buffer_containers": 1}),
            "small": o.model_copy(update={"max_batch_size": 1, "min_containers": 0})}


_GRADES: dict = {}


def _grade(task, answer: str):
    key = (task.profile, task.traffic.base_rps, answer)  # copies of a base task grade identically
    if key not in _GRADES:
        _GRADES[key] = G.grade(task, answer)
    return _GRADES[key]


def _record(task, model, mode, epoch, answer) -> dict:
    g = _grade(task, answer)
    return dict(model=model, mode=mode, task_id=task.task_id, epoch=epoch, scenario=task.scenario,
                profile=task.profile, tightness=1.0, score=g.score, passed=g.passed, valid=g.valid,
                efficiency=g.efficiency, mean_cost_usd=g.mean_cost_usd, oracle_cost_usd=task.oracle.heldout_cost_usd,
                error=None, overclaim=g.overclaim, predicted_pass=None, errored=False,
                **{f"viol_{k}": int(g.violations.get(k, 0)) for k in v2.report.VIOLS},
                answer=answer, tool_configs=[], retried_errors=[])


HAIKU_PICKS = ("swap", "buffer", "small", "oracle")  # epoch e on cell c answers HAIKU_PICKS[(c + e) % 4]
INVALID_ANSWER = "no JSON config in this synthetic answer"


def _records(tasks: dict, ids: list[str]) -> list[dict]:
    """The two DEFAULT_H5 models in both modes, 3 epochs: Opus answers the oracle config; Haiku cycles through
    HAIKU_PICKS (both GPUs occur), and its cell-0 loadtest epoch-3 answers are invalid."""
    recs = []
    for i, tid in enumerate(ids):
        t, cell = tasks[tid], i % N_CELLS
        cf = _configs(t)
        for mode in ("oneshot", "loadtest"):
            for epoch in (1, 2, 3):
                recs.append(_record(t, H5[0], mode, epoch, _answer(cf["oracle"])))
                bad = cell == 0 and mode == "loadtest" and epoch == 3
                ans = INVALID_ANSWER if bad else _answer(cf[HAIKU_PICKS[(cell + epoch) % 4]])
                recs.append(_record(t, H5[1], mode, epoch, ans))
    return recs


BASELINE_PICKS = {"plan_probe": ("small", "swap", "buffer"), "template_probe": ("buffer", "oracle", "swap"),
                  "queueing_v2": ("small", "buffer", "swap", "oracle")}  # cell c answers picks[c % len(picks)]


def _baseline_rows(tasks: dict, ids: list[str]) -> list[dict]:
    rows = []
    for i, tid in enumerate(ids):
        t = tasks[tid]
        cf = _configs(t)
        for name in BASELINES:
            picks = BASELINE_PICKS[name]
            c = cf[picks[(i % N_CELLS) % len(picks)]]
            g = _grade(t, _answer(c))
            rows.append(dict(task_id=tid, baseline=name, rep=0, config=json.dumps(c.model_dump()),
                             valid=g.valid, passed=g.passed, efficiency=repr(g.efficiency), score=repr(g.score)))
    return rows


def _write_tasks(path: Path, tasks: dict):
    path.write_text("".join(tasks[t].model_dump_json() + "\n" for t in sorted(tasks)))


def _profiles_doc(base: dict) -> dict:
    """A synthetic profiles file whose rerank-std entry carries the tasks' T4 and L4 tables, gap model and nb."""
    t = base[("rerank-std", LOW_RPS)]
    return {"_meta": {"note": "SYNTHETIC test profiles, not a measured table"},
            "rerank-std": {"gpus": {g: {"name": g, "latency_ms": {str(b): v for b, v in o.latency_ms.items()}}
                                    for g, o in t.gpus.items()},
                           "gap_model": SYN_GAP.model_dump(), "nonblocking_overhead_ms": SYN_NB}}


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def tierc_main_fixture(tmp_path, monkeypatch, hand_gpu, tiny_task):
    """Self-contained main fixture (I7): 96 synthetic tasks in 48 cells, synthetic records and baselines, stubbed
    log readers, relative paths from tmp_path. It does not patch tierc_registered_inputs (I8)."""
    base = _base_tasks(hand_gpu, tiny_task)
    tasks, ids = _copies(base)
    monkeypatch.chdir(tmp_path)
    _write_tasks(tmp_path / "tasks.jsonl", tasks)
    (tmp_path / "slots.jsonl").write_text("".join(json.dumps(dict(task_id=t, slot_index=400 + i, attempt=0,
                                                                  accepted=True)) + "\n" for i, t in enumerate(ids)))
    brows = _baseline_rows(tasks, ids)
    with open(tmp_path / "baselines.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(brows[0]))
        w.writeheader()
        w.writerows(brows)
    (tmp_path / "profiles_synthetic.json").write_text(json.dumps(_profiles_doc(base), indent=1))
    (tmp_path / "measured_synthetic.json").write_text(json.dumps({"_meta": "SYNTHETIC measured file"}) + "\n")
    recs = _records(tasks, ids)
    monkeypatch.setattr(v2, "check_logs", lambda *a, **k: [])
    monkeypatch.setattr(v2, "load_token_rows", lambda *a, **k: [])
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(
        load_samples=lambda d, skipped_logs=None, **k: [dict(r) for r in recs]))
    monkeypatch.setattr(v2, "SIGN_FLIP_EXACT_MAX", 8)
    monkeypatch.setattr(v2, "SIGN_FLIP_MC_REPS", 200)

    def argv(out="out", extra=()):
        return ["logs-v2", "--slots", "slots.jsonl", "--tasks", "tasks.jsonl", "--baselines", "baselines.csv",
                "--out", out, "--reps", "10", "--workers", "4", *extra]

    def run(out="out", extra=()):
        assert v2.main(argv(out, extra)) == 0
        return tmp_path / out

    return types.SimpleNamespace(tmp=tmp_path, base=base, tasks=tasks, ids=ids, records=recs, baseline_rows=brows,
                                 profiles_path=tmp_path / "profiles_synthetic.json",
                                 measured_path=tmp_path / "measured_synthetic.json", argv=argv, run=run,
                                 write_tasks=lambda ts: _write_tasks(tmp_path / "tasks.jsonl", ts))


def _outputs(out: Path) -> dict:
    return {p.name: _sha(p) for p in sorted(out.iterdir())}


def test_main_without_flag_is_byte_identical(tierc_main_fixture):
    fx = tierc_main_fixture
    out = fx.run()
    got = _outputs(out)
    assert not [n for n in got if n.startswith("tierc_")]
    assert str(fx.tmp) not in (out / "report_output.txt").read_text()
    assert got == GOLDEN


# ------------------------------------------------------------------ synthetic tier (c) results and registered inputs

CAL_SHA = hashlib.sha256(b"SYNTHETIC calibration, not a tier (c) input").hexdigest()
LOADS = (0.5, 0.8)
NE_REASON = "2 usable run(s); the across-run interval needs at least 3"


def _cond(kind: str, ld: float) -> dict:
    """One synthetic condition (round values) of a GPU of the given kind at load ld."""
    if kind == "established" or (kind == "fail" and ld == 0.8):
        return dict(outcome3="pass", mlr=0.0, interval=[-0.05, 0.05], stopped=False, k=12)
    if kind == "inconclusive" or (kind == "fail_inconclusive" and ld == 0.8):
        return dict(outcome3="inconclusive", mlr=0.0, interval=[-0.2, 0.2], stopped=False, k=12)
    if kind in ("fail", "fail_inconclusive"):
        return dict(outcome3="fail", mlr=0.2, interval=[0.15, 0.25], stopped=False, k=12)
    if kind == "stopped_short":
        return dict(outcome3="pass", mlr=0.0, interval=[-0.05, 0.05], stopped=True, k=4)
    assert kind == "not_testable"
    return dict(outcome3="not_testable", mlr=0.2, interval=None, stopped=False, k=2)


def fake_tierc(status: dict, factors: dict | None = None, sha: str = "", measured_sha: str = "",
               calibration_sha: str = CAL_SHA, nb: float = SYN_NB) -> dict:
    """A synthetic results dict shaped as analysis/tierc_analysis.py writes it. status: {gpu: established |
    inconclusive | fail | stopped_short | not_testable}; factors: {gpu: GPU-level factor or None} for the
    not-established GPUs (default 1.25; None leaves the GPU without a load estimate)."""
    factors = factors or {}
    conditions, cclaims, rescale = {}, {}, {}
    gpus = {}
    for g, kind in status.items():
        ok = True
        loads = {}
        for ld in LOADS:
            c = _cond(kind, ld)
            name = f"{g} load={ld}"
            primary = {"outcome3": c["outcome3"], "mean_log_ratio": c["mlr"], "interval": c["interval"]}
            if c["interval"] is None:
                primary["reason"] = NE_REASON
            conditions[name] = {"gpu": g, "load": ld, "primary": primary, "stopped_short": c["stopped"],
                                "k_uuid": c["k"]}
            est = c["outcome3"] == "pass" and not c["stopped"]
            ok = ok and est
            cclaims[name] = ({"claim": "established", "outcome3": c["outcome3"]} if est else
                             {"claim": "not_established", "outcome3": c["outcome3"],
                              "reason": "stopped_short" if c["stopped"] else c["outcome3"]})
            loads[str(ld)] = {"mean_log_ratio": c["mlr"], "elasticity": 1.0,
                              "testable": c["outcome3"] != "not_testable", "factor": factors.get(g, 1.25)}
        gpus[g] = "established" if ok else "not_established"
        if not ok:
            f = factors.get(g, 1.25)
            rescale[g] = {"loads": loads if f is not None else {}, "factor": f}
    return {"_fixture": FIXTURE_MARK, "rule": "tierc-r3", "stopped": False, "stop": None,
            "conditions": conditions,
            "claims": {"conditions": cclaims, "gpus": gpus,
                       "headline": {"primary": "all_tasks",
                                    "secondary_excludes_oracle_gpus": sorted(g for g, s in gpus.items()
                                                                             if s != "established")}},
            "sensitivity_rescale": {"decides": False, "note": "SYNTHETIC", "step": [0.98, 1.02], "gpus": rescale},
            "inputs": {"rule": "tierc-r3", "profiles": {"name": "profiles_synthetic.json", "sha256": sha},
                       "measured": {"name": "measured_synthetic.json", "sha256": measured_sha},
                       "calibration": {"name": "calibration_synthetic.json", "sha256": calibration_sha},
                       "replay": {"accounting": "v2b", "max_batch": 16, "wait_ms": 20, "rearm_ms": V2_REARM_MS,
                                  "nonblocking_ms": nb}}}


def use_fake_registered(monkeypatch, profiles_path, measured_path, calibration_sha: str = CAL_SHA,
                        nb: float = SYN_NB) -> dict:
    """Patch v2_report.tierc_registered_inputs with synthetic registered values (the fixture never does: I8)."""
    reg = {"profiles_path": Path(profiles_path), "profiles_sha256": _sha(profiles_path),
           "calibration_sha256": calibration_sha, "measured_path": Path(measured_path),
           "replay": {"accounting": "v2b", "max_batch": 16, "wait_ms": 20, "rearm_ms": V2_REARM_MS,
                      "nonblocking_ms": nb}}
    monkeypatch.setattr(v2, "tierc_registered_inputs", lambda: reg)
    return reg


def _write_results(fx, doc: dict, keep_marker: bool = False, name: str = "synthetic_tierc.json") -> str:
    d = json.loads(json.dumps(doc))
    if not keep_marker:
        d.pop("_fixture")
    (fx.tmp / name).write_text(json.dumps(d, indent=1))
    return name


def _doc(fx, monkeypatch, status, factors=None):
    reg = use_fake_registered(monkeypatch, fx.profiles_path, fx.measured_path)
    return fake_tierc(status, factors, sha=reg["profiles_sha256"], measured_sha=_sha(fx.measured_path))


def _flagged(fx, doc, out="out") -> Path:
    return fx.run(out=out, extra=["--tierc-results", _write_results(fx, doc)])


def _refused(fx, doc=None, raw: str | None = None, keep_marker: bool = False) -> str:
    if raw is not None:
        (fx.tmp / "synthetic_tierc.json").write_text(raw)
        name = "synthetic_tierc.json"
    else:
        name = _write_results(fx, doc, keep_marker=keep_marker)
    with pytest.raises(SystemExit) as e:
        v2.main(fx.argv(extra=["--tierc-results", name]))
    msg = str(e.value)
    assert msg.startswith("refusing --tierc-results:"), msg
    out = fx.tmp / "out"
    assert not out.exists() or not any(out.iterdir())
    return msg


def _report(out: Path, tmp: Path) -> str:
    text = (out / "report_output.txt").read_text()
    assert str(tmp) not in text
    return text


def _csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _block(text: str, header_start: str) -> str:
    """The report lines from the `## ` header starting with header_start up to the next `## ` header."""
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(header_start))
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    return "\n".join(lines[i:j])


# ------------------------------------------------------------------ main: identity of the existing outputs

def test_flag_keeps_existing_outputs_identical(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    plain = fx.run(out="plain")
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "established"})
    out = _flagged(fx, doc)
    base_text = (plain / "report_output.txt").read_text()
    text = _report(out, fx.tmp)
    assert text.startswith(base_text) and len(text) > len(base_text)
    for p in sorted(plain.iterdir()):
        if p.suffix == ".csv":
            assert (out / p.name).read_bytes() == p.read_bytes(), p.name
    assert "the secondary equals the primary" in text
    assert "the rescale variants equal the primary" in text
    rows = _csv(out / "tierc_robustness.csv")
    assert rows and {r["label"] for r in rows} == {"robust"}
    for r in rows:
        assert r["secondary_verdict"] == r["s1_verdict"] == r["s2_verdict"] == "= primary"


# ------------------------------------------------------------------ loading and refusals

def test_tierc_loads_optional_fields(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "not_testable", "A10": "fail"})
    assert "T4" not in doc["sensitivity_rescale"]["gpus"]
    c8 = doc["conditions"]["L4 load=0.8"]
    c8["primary"]["mean_log_ratio"], c8["k_uuid"] = None, 0  # k = 0: no estimate, so no loads entry
    l4 = doc["sensitivity_rescale"]["gpus"]["L4"]
    l4["loads"] = {"0.5": {"mean_log_ratio": 0.2, "elasticity": 1.0, "testable": False, "factor": 0.8}}
    l4["factor"] = None
    a10 = doc["sensitivity_rescale"]["gpus"]["A10"]
    a10["loads"]["0.5"].update(elasticity=-0.1, factor=None)
    out = _flagged(fx, doc)
    text = _report(out, fx.tmp)
    status = _block(text, "## Tier (c) validation status")
    (l4_line,) = [ln for ln in status.splitlines() if ln.startswith("  L4:")]
    assert f"interval n/a (not testable: {NE_REASON})" in l4_line
    assert "load 0.8: no estimate" in l4_line
    assert "no factor (no testable load)" in l4_line
    (a10_line,) = [ln for ln in status.splitlines() if ln.startswith("  A10:")]
    assert "factor n/a (elasticity -0.1 ≤ 0)" in a10_line
    s1 = _block(text, "## Headlines: tierc_rescale_s1")
    assert "No affected task (every GPU established, or no factor): the rescale variants equal the primary." in s1
    assert "L4: no factor (no testable load)" in s1


def test_tierc_refuses_profile_sha_mismatch(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "established"})
    want = doc["inputs"]["profiles"]["sha256"]
    doc["inputs"]["profiles"]["sha256"] = "0" * 64
    msg = _refused(fx, doc)
    assert "0" * 64 in msg and want in msg


def test_tierc_refuses_profile_file_mismatch(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "established"})
    want = doc["inputs"]["profiles"]["sha256"]
    fx.profiles_path.write_text(fx.profiles_path.read_text().replace("SYNTHETIC test", "SYNTHETIc test"))
    msg = _refused(fx, doc)
    assert want in msg and _sha(fx.profiles_path) in msg


def test_tierc_refuses_task_mismatch(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "established"})
    tid = fx.ids[0]
    assert fx.tasks[tid].profile == "rerank-std"
    t4 = fx.tasks[tid].gpus["T4"]
    bad_t4 = t4.model_copy(update={"latency_ms": {**t4.latency_ms, 16: t4.latency_ms[16] + 0.001}})
    variants = [("latency_ms", {"gpus": {**fx.tasks[tid].gpus, "T4": bad_t4}}),
                ("gap_model", {"gap_model": SYN_GAP.model_copy(update={"median_ms": 5.5})}),
                ("nonblocking_overhead_ms", {"nonblocking_overhead_ms": 2.0}),
                ("rearm_ms", {"rearm_ms": 60.0})]
    for field, upd in variants:
        fx.write_tasks({**fx.tasks, tid: fx.tasks[tid].model_copy(update=upd)})
        msg = _refused(fx, doc)
        assert tid in msg and field in msg, msg
        if field == "latency_ms":
            assert "T4" in msg


def test_tierc_refuses_without_a_validated_profile_task(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "established"})
    fx.write_tasks({t: s.model_copy(update={"profile": "hand"}) for t, s in fx.tasks.items()})
    assert "no scored task carries the rerank-std table" in _refused(fx, doc)


def test_tierc_refuses_inconsistent_headline(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "fail"})
    doc["claims"]["headline"]["secondary_excludes_oracle_gpus"] = []
    msg = _refused(fx, doc)
    assert "['L4']" in msg and "[]" in msg
    # a GPU label that contradicts its own condition claims is refused, never labelled inconclusive (ruling)
    for g, label in (("T4", "not_established"), ("L4", "established")):
        d = _doc(fx, monkeypatch, {"T4": "established", "L4": "fail"})
        d["claims"]["gpus"][g] = label
        d["claims"]["headline"]["secondary_excludes_oracle_gpus"] = sorted(
            x for x, s in d["claims"]["gpus"].items() if s != "established")
        if label == "not_established":
            d["sensitivity_rescale"]["gpus"][g] = {"loads": {}, "factor": None}
        msg = _refused(fx, d)
        assert g in msg and "claims.conditions" in msg, msg


def test_tierc_refuses_malformed_file(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    good = _doc(fx, monkeypatch, {"T4": "established", "L4": "fail"})

    def bad(edit):
        d = json.loads(json.dumps(good))
        edit(d)
        return d

    assert "k_uuid" in _refused(fx, bad(lambda d: d["conditions"]["T4 load=0.5"].pop("k_uuid")))
    assert "not JSON" in _refused(fx, raw="{not json")
    assert "rule" in _refused(fx, bad(lambda d: d.update(rule="x")))
    assert "claims" in _refused(fx, bad(lambda d: d.pop("claims")))
    assert "sensitivity_rescale" in _refused(fx, bad(lambda d: d["sensitivity_rescale"]["gpus"].pop("L4")))
    msg = _refused(fx, bad(lambda d: d["sensitivity_rescale"]["gpus"]["L4"].update(factor=-1.0)))
    assert "L4" in msg and "factor" in msg
    # a rescale entry for a GPU absent from claims.gpus (its claim is undefined) is refused, whatever its factor
    for f in (1.25, float("nan"), -1.0):
        msg = _refused(fx, bad(lambda d: d["sensitivity_rescale"]["gpus"].update(
            T4x={"loads": {}, "factor": f})))
        assert "T4x" in msg and "claims.gpus" in msg, msg


def test_tierc_refuses_a_fixture_or_foreign_results_file(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    good = _doc(fx, monkeypatch, {"T4": "established", "L4": "established"})

    def bad(edit):
        d = json.loads(json.dumps(good))
        edit(d)
        return d

    assert "a test fixture is not a tier (c) result" in _refused(fx, good, keep_marker=True)
    msg = _refused(fx, bad(lambda d: d["inputs"]["calibration"].update(sha256="1" * 64)))
    assert "1" * 64 in msg and CAL_SHA in msg
    msg = _refused(fx, bad(lambda d: d["inputs"]["measured"].update(sha256="2" * 64)))
    assert "2" * 64 in msg and _sha(fx.measured_path) in msg
    saved = fx.measured_path.read_bytes()
    fx.measured_path.unlink()
    assert "measured" in _refused(fx, good)
    fx.measured_path.write_bytes(saved)
    msg = _refused(fx, bad(lambda d: d["inputs"]["replay"].update(wait_ms=10)))
    assert "'wait_ms': 10" in msg and "'wait_ms': 20" in msg


# ------------------------------------------------------------------ GPU status and the secondary

def _stub_task(gpus, oracle_gpu, profile="hand"):
    return types.SimpleNamespace(gpus={g: None for g in gpus}, profile=profile,
                                 oracle=types.SimpleNamespace(config=types.SimpleNamespace(gpu=oracle_gpu)))


def test_gpu_status_labels():
    doc = fake_tierc({"G1": "established", "G2": "inconclusive", "G3": "fail", "G4": "stopped_short",
                      "G6": "fail_inconclusive"})
    gs = ("G1", "G2", "G3", "G4", "G5", "G6")
    tasks = {f"t{g}": _stub_task(gs, g) for g in gs}
    rows = v2.gpu_status(doc, tasks)
    labels = {r["gpu"]: r["label"] for r in rows}
    assert labels == {"G1": "established", "G2": "inconclusive (counted as not established)",
                      "G3": "not established: fail", "G4": "not established: stopped short",
                      "G5": "not established: not in tier (c)", "G6": "not established: fail, inconclusive"}
    lines = {r["gpu"]: r["line"] for r in rows}
    assert "unresolved" not in lines["G6"]
    assert "unresolved, not a failure of the mechanism" in lines["G2"]
    assert "load 0.5: fail" in lines["G3"] and "load 0.8: pass" in lines["G3"]
    assert v2.secondary_ids(tasks, labels) == {"tG1"}


def test_secondary_excludes_by_oracle_gpu_only(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "fail"}, factors={"L4": None})
    labels = {r["gpu"]: r["label"] for r in v2.gpu_status(doc, fx.tasks)}
    keep = v2.secondary_ids(fx.tasks, labels)
    assert keep == {t for t in fx.ids if t.endswith("-lo")}  # the T4-oracle tasks of both profiles
    chose_l4 = {r["task_id"] for r in fx.records if r["task_id"] in keep and '"gpu": "L4"' in (r["answer"] or "")}
    assert chose_l4  # answers that chose L4 do not remove a task
    out = _flagged(fx, doc)
    text = _report(out, fx.tmp)
    status = _block(text, "## Tier (c) validation status")
    excluded = sorted(set(fx.ids) - keep)
    assert ("Secondary excludes oracle GPUs: L4; 48 tasks excluded (hand: 24, rerank-std: 24): "
            + ", ".join(excluded)) in status
    assert "## Headlines: tierc_secondary (48 tasks in 48 cells)" in text
    metrics = [r for r in _csv(out / "tierc_metrics.csv") if r["subset"] == "tierc_secondary"]
    assert {(r["model"], r["mode"]) for r in metrics} == {(m, md) for m in H5 for md in ("oneshot", "loadtest")}
    assert {r["n_tasks"] for r in metrics if r["metric"] == "valid_rate"} == {"48"}
    maxt = [r for r in _csv(out / "tierc_maxt.csv") if r["subset"] == "tierc_secondary"]
    assert maxt and {r["n_clusters"] for r in maxt} == {"48"}  # every arm against each baseline on the same tasks


def test_secondary_floor():
    slots = {f"t{c}-{r}": c for c in range(48) for r in range(2)}
    tasks = {t: _stub_task(("T4", "L4"), "T4" if c < 23 else "L4") for t, c in slots.items()}
    keep = v2.secondary_ids(tasks, {"T4": "established", "L4": "not established: fail"})
    assert v2.secondary_floor_ok(keep, slots) == (False, 23)
    assert v2._below_floor(len(keep), 23) == "not computed (46 tasks in 23 cells, below the floor of 24 cells)"
    tasks = {t: _stub_task(("T4", "L4"), "T4" if c < 24 else "L4") for t, c in slots.items()}
    keep = v2.secondary_ids(tasks, {"T4": "established", "L4": "not established: fail"})
    assert v2.secondary_floor_ok(keep, slots) == (True, 24)
    claim = dict(kind="confirmatory", claim="V3", mode="loadtest", primary=(0.2, "confirmed"),
                 tierc_secondary=None, tierc_rescale_s1=v2.SAME, tierc_rescale_s2=v2.SAME)
    (row,) = v2.robustness_rows([claim], {"tierc_secondary": (46, 23), "tierc_rescale_s1": (96, 48),
                                          "tierc_rescale_s2": (96, 48)})
    assert row["secondary_label"] == "not evaluated" and row["secondary_verdict"] == "not computed"
    assert row["label"] == "robust"


# ------------------------------------------------------------------ robustness

COUNTS = {"tierc_secondary": (48, 48), "tierc_rescale_s1": (96, 48), "tierc_rescale_s2": (90, 46)}


def _claim(primary, sec, s1=None, s2=None, name="V3"):
    return dict(kind="confirmatory", claim=name, mode="loadtest", primary=primary, tierc_secondary=sec,
                tierc_rescale_s1=v2.SAME if s1 is None else s1, tierc_rescale_s2=v2.SAME if s2 is None else s2)


def test_robustness_labels():
    def one(primary, sec):
        (r,) = v2.robustness_rows([_claim(primary, sec)], COUNTS)
        return r["secondary_label"], r["label"]

    conf = (0.2, "confirmed")
    assert one(conf, (0.1, "not confirmed")) == ("attenuated", "attenuated")
    assert one(conf, (-0.05, "not confirmed")) == ("not robust", "not robust")
    assert one(conf, (-0.1, "significant against prediction")) == ("not robust", "not robust")
    assert one(conf, (None, "missing input")) == ("not evaluated", "robust")
    assert one((0.01, "not confirmed"), (0.3, "confirmed")) == ("variant-only", "variant-only")
    assert one((0.01, "not confirmed"), (-0.01, "not confirmed")) == ("robust (primary not significant)",) * 2
    for pv in ("missing input", "not evaluated (family incomplete)"):
        (r,) = v2.robustness_rows([_claim((0.2, pv), (0.3, "confirmed"), (0.3, "confirmed"), None)], COUNTS)
        assert (r["secondary_label"], r["s1_label"], r["s2_label"], r["label"]) == ("not evaluated",) * 4
    (r,) = v2.robustness_rows([_claim(conf, (0.2, "confirmed"), (0.2, "confirmed"), (0.2, "confirmed"))], COUNTS)
    assert (r["secondary_label"], r["s1_label"], r["s2_label"], r["label"]) == ("robust",) * 4
    (r,) = v2.robustness_rows([_claim(conf, (0.2, "confirmed"), (0.1, "not confirmed"), (-0.1, "not confirmed"))],
                              COUNTS)
    assert (r["s1_label"], r["s2_label"], r["label"]) == ("attenuated", "not robust", "not robust")
    assert (r["s2_n_tasks"], r["s2_n_cells"]) == (90, 46)
    # the verdict rule is factored out of confirmatory_block, whose lines are unchanged
    entries = {"V3": (0.3, 0.001), "V4": (-0.3, 0.002), "V5": (0.1, 0.4)}
    assert v2.confirmatory_verdicts(entries) == {"V3": "confirmed", "V4": "significant against prediction",
                                                 "V5": "not confirmed"}
    assert v2.confirmatory_block(entries) == [
        "Confirmatory family (Holm across V3-V5; predicted sign > 0 for all three):",
        "  V3: estimate=+0.300 raw p=0.0010 (two-sided) Holm p=0.0030 predicted > 0 verdict=confirmed",
        "  V4: estimate=-0.300 raw p=0.0020 (two-sided) Holm p=0.0040 predicted > 0 "
        "verdict=significant against prediction",
        "  V5: estimate=+0.100 raw p=0.4000 (two-sided) Holm p=0.4000 predicted > 0 verdict=not confirmed"]
    assert v2.confirmatory_verdicts({"V3": (0.3, 0.001), "V4": None, "V5": (0.1, 0.4)}) == {
        "V3": "not evaluated (family incomplete)", "V4": "missing input", "V5": "not evaluated (family incomplete)"}


def _pair(mode, a, b, diff, lo, hi):
    return dict(mode=mode, model_a=a, model_b=b, n_clusters=48, diff=diff, ci_lo=lo, ci_hi=hi, crit=2.0)


def test_ordering_robustness_rule():
    primary = [_pair("oneshot", "A", "B", 0.3, 0.1, 0.5), _pair("oneshot", "A", "C", 0.05, -0.1, 0.2),
               _pair("loadtest", "A", "B", -0.3, -0.5, -0.1)]
    variants = {"tierc_secondary": [_pair("oneshot", "A", "B", 0.2, 0.05, 0.35),
                                    _pair("loadtest", "A", "B", -0.1, -0.3, 0.1)],
                "tierc_rescale_s1": [_pair("oneshot", "A", "B", 0.1, -0.1, 0.3),
                                     _pair("loadtest", "A", "B", 0.05, -0.1, 0.2)],
                "tierc_rescale_s2": v2.SAME}
    claims = v2.ordering_rows(primary, variants)
    assert [(c["mode"], c["claim"]) for c in claims] == [("oneshot", "A > B"), ("loadtest", "B > A")]  # A-C spans 0
    rows = {r["mode"]: r for r in v2.robustness_rows(claims, COUNTS)}
    assert rows["oneshot"]["secondary_label"] == "robust"
    assert rows["oneshot"]["s1_label"] == "attenuated"
    assert rows["oneshot"]["s2_label"] == "= primary"
    assert rows["oneshot"]["label"] == "attenuated"
    assert rows["loadtest"]["primary_estimate"] == pytest.approx(0.3)
    assert rows["loadtest"]["secondary_label"] == "attenuated"  # B > A, the interval spans 0, same sign
    assert rows["loadtest"]["s1_label"] == "not robust"  # the diff turns to A > B
    assert rows["loadtest"]["label"] == "not robust"
    p_rank = [dict(mode="oneshot", model=m, mean_score=s, rank=k) for m, s, k in (("A", 0.9, 1), ("B", 0.8, 2),
                                                                                    ("C", 0.7, 3))]
    v_rank = [dict(mode="oneshot", model=m, mean_score=s, rank=k) for m, s, k in (("A", 0.8, 2), ("B", 0.9, 1),
                                                                                    ("C", 0.7, 3))]
    (tau, shift), = v2.ranking_agreement(p_rank, v_rank).values()
    assert tau == pytest.approx(1 / 3) and shift == 1


def test_variant_blocks_are_labelled(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "fail"}, factors={"L4": 1.25})
    out = _flagged(fx, doc)
    text = _report(out, fx.tmp)
    prefix = "(descriptive in this variant; not in the robustness rule)"
    for v in ("tierc_secondary", "tierc_rescale_s1", "tierc_rescale_s2"):
        block = _block(text, f"## Headlines: {v} ")
        assert "(variant; not a confirmatory result)" in block
        w = [ln for ln in block.splitlines() if "W3" in ln or "W4" in ln]
        assert w and all(ln.startswith(prefix) for ln in w)
        if v != "tierc_secondary":
            assert "N1/W1" not in block
        else:
            assert "N1/W1 (descriptive)" in block  # ruling 4: the secondary keeps the N1/W1 rows
    primary = _block(text, "## Headlines: all ")
    assert prefix not in primary and "(variant; not a confirmatory result)" not in primary
    rows = _csv(out / "tierc_robustness.csv")
    assert {r["claim"] for r in rows if r["kind"] == "confirmatory"} == {"V3", "V4", "V5"}
    assert not [r for r in rows if "W3" in r["claim"] or "W4" in r["claim"]]


# ------------------------------------------------------------------ rescale variants

def test_rescale_changes_only_in_memory_tables(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    before = {t: s.model_copy(deep=True) for t, s in fx.tasks.items()}
    std = [t for t in fx.ids if fx.tasks[t].profile == "rerank-std"]
    tasks = {t: fx.tasks[t] for t in fx.ids}
    new, affected = v2.rescale_tasks(tasks, {"L4": 1.25})
    assert sorted(affected) == sorted(std)
    for tid, t in tasks.items():
        n = new[tid]
        assert t == before[tid]  # the input TaskSpecs are unchanged
        if t.profile != "rerank-std":
            assert n == t
            continue
        assert n.gpus["L4"].latency_ms == {b: v * 1.25 for b, v in t.gpus["L4"].latency_ms.items()}
        assert n.gpus["T4"] == t.gpus["T4"]
        for f in ("gap_model", "gap_sha256", "rearm_ms", "nonblocking_overhead_ms", "targets", "oracle",
                  "trace_sha256", "heldout_seeds"):
            assert getattr(n, f) == getattr(t, f), f
    assert v2.rescale_tasks(tasks, {})[1] == []
    t = new[std[0]]
    G.grade(t, _answer(t.oracle.config.model_copy(update={"gpu": "L4"})))  # the gap-hash check passes
    hashes = {p: _sha(p) for p in (fx.tmp / "tasks.jsonl", fx.profiles_path, fx.measured_path)}
    files = {p for p in fx.tmp.rglob("*") if p.is_file()}
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "fail"}, factors={"L4": 1.25})
    name = _write_results(fx, doc)
    out = fx.run(extra=["--tierc-results", name])
    assert {p: _sha(p) for p in hashes} == hashes
    new_files = {p for p in fx.tmp.rglob("*") if p.is_file()} - files - {fx.tmp / name}
    assert new_files and all(out in p.parents for p in new_files)


def _rescaled_records(fx, factors):
    tasks, affected = v2.rescale_tasks(fx.tasks, factors)
    rows = [dict(r) for r in fx.records] + v2.baseline_records(fx.baseline_rows)
    return tasks, affected, rows


def test_rescale_s1_factor_one_reproduces_logged_scores(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    tasks, affected, rows = _rescaled_records(fx, {"T4": 1.0, "L4": 1.0})
    assert len(affected) == 48
    new = v2.regrade_rows(rows, tasks, affected)
    for a, b in zip(rows, new):
        if a["model"].startswith("baseline:"):
            assert {k: a[k] for k in ("score", "passed", "valid")} == {k: b[k] for k in ("score", "passed", "valid")}
            assert a["efficiency"] == pytest.approx(b["efficiency"], abs=1e-12)
        else:
            assert a == b
    doc = _doc(fx, monkeypatch, {"T4": "fail", "L4": "fail"}, factors={"T4": 1.0, "L4": 1.0})
    (rec,) = [r for r in fx.records if r["task_id"] == fx.ids[5] and r["model"] == H5[1]
              and r["mode"] == "loadtest" and r["epoch"] == 2]
    logged = rec["score"]
    rec["score"] += 0.01
    msg = _refused(fx, doc)
    assert fx.ids[5] in msg and H5[1] in msg and "loadtest" in msg and "epoch 2" in msg
    rec["score"] = float("nan")  # a NaN never compares as reproduced
    msg = _refused(fx, doc)
    assert fx.ids[5] in msg and "nan" in msg and "(R8)" in msg
    rec["score"] = logged
    rows = [dict(r) for r in fx.records]
    monkeypatch.setattr(v2.G, "grade", lambda t, a: types.SimpleNamespace(
        score=float("nan"), passed=False, valid=True, efficiency=0.0, mean_cost_usd=1.0, overclaim=False,
        violations={}))
    with pytest.raises(SystemExit, match=r"refusing --tierc-results:.*nan.*\(R8\)"):
        v2.factor_one_check(rows, fx.tasks, affected)


def test_rescale_s1_regrade_fields(tierc_main_fixture):
    fx = tierc_main_fixture
    tasks, affected, rows = _rescaled_records(fx, {"L4": 1.25})
    new = v2.regrade_rows(rows, tasks, affected)
    n_checked = 0
    for a, b in zip(rows, new):
        t = fx.tasks[a["task_id"]]
        if t.profile == "hand":
            assert a == b
            continue
        ans = json.dumps({"config": json.loads(a["config"])}) if a["model"].startswith("baseline:") else a["answer"]
        g = G.grade(tasks[a["task_id"]], ans)
        assert tasks[a["task_id"]].oracle == t.oracle  # S1: the frozen oracle
        if g.valid and g.mean_cost_usd:
            assert b["efficiency"] == min(1.0, t.oracle.heldout_cost_usd / g.mean_cost_usd)
        assert (b["score"], b["passed"], b["valid"], b["mean_cost_usd"], b["overclaim"]) == (
            g.score, g.passed, g.valid, g.mean_cost_usd, g.overclaim)
        assert {k: b[f"viol_{k}"] for k in v2.report.VIOLS} == g.violations
        n_checked += '"gpu": "L4"' in ans and g.efficiency < 1
    assert n_checked  # some answers on L4 really got costlier


def test_rescale_s2_factor_one_reproduces_the_frozen_oracle(tierc_main_fixture):
    fx = tierc_main_fixture
    tasks, affected, rows = _rescaled_records(fx, {"T4": 1.0, "L4": 1.0})
    pick = [fx.ids[0], fx.ids[N_CELLS]]  # one low-rate (T4) and one high-rate (L4) rerank-std task
    assert set(pick) <= set(affected)
    oracles, dropped = v2.resolve_rescaled(tasks, pick, workers=2)
    assert dropped == []
    for t in pick:
        assert oracles[t].config == fx.tasks[t].oracle.config
        assert oracles[t].heldout_cost_usd == fx.tasks[t].oracle.heldout_cost_usd
    s2 = {t: tasks[t].model_copy(update={"oracle": oracles[t]}) for t in pick}
    sub = [r for r in rows if r["task_id"] in pick]
    new = v2.regrade_rows(sub, s2, pick, oracle_cost=True)
    assert [r["score"] for r in new] == [r["score"] for r in sub]
    assert {r["oracle_cost_usd"] for r in new if r["task_id"] == pick[0]} == {fx.tasks[pick[0]].oracle.heldout_cost_usd}


def test_rescale_s2_drops_infeasible_tasks_for_every_arm(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "fail", "L4": "fail"}, factors={"T4": 50.0, "L4": 50.0})
    out = _flagged(fx, doc)
    text = _report(out, fx.tmp)
    s2 = _block(text, "## Headlines: tierc_rescale_s2 ")
    std = sorted(t for t in fx.ids if fx.tasks[t].profile == "rerank-std")
    assert s2.startswith("## Headlines: tierc_rescale_s2 (48 tasks in 24 cells)")
    assert ("S2 dropped 48 tasks (no passing config or < 4 of 5 validation passes): " + ", ".join(std)) in s2
    metrics = [r for r in _csv(out / "tierc_metrics.csv") if r["subset"] == "tierc_rescale_s2"]
    assert {r["n_tasks"] for r in metrics if r["metric"] == "valid_rate"} == {"48"}
    maxt = [r for r in _csv(out / "tierc_maxt.csv") if r["subset"] == "tierc_rescale_s2"]
    assert maxt and {r["n_clusters"] for r in maxt} == {"24"}  # the hand tasks remain, for every arm
    assert "not computed (0 tasks in 0 cells, below the floor of 24 cells)" in _block(text, "## Headlines: tierc_secondary")


# ------------------------------------------------------------------ exposure and determinism

def test_exposure_table_is_descriptive(tierc_main_fixture, monkeypatch):
    tasks = {"t1": _stub_task(("T4", "L4"), "T4"), "t2": _stub_task(("T4", "L4"), "L4")}
    cfg = lambda g: json.dumps({"config": {"gpu": g}})  # noqa: E731

    def rec(tid, g, score, **kw):
        return dict(model="M", mode="oneshot", task_id=tid, epoch=1, score=score, errored=False, answer=g, **kw)

    recs = [rec("t1", cfg("T4"), 1.0), rec("t1", cfg("T4"), 0.5), rec("t2", cfg("L4"), 0.2),
            rec("t2", cfg("T4"), 0.6), rec("t2", None, 0.0), rec("t1", "garbage", 0.0),
            dict(rec("t2", None, 0.0), errored=True)]
    base = [dict(model="baseline:B", mode="n/a", task_id="t1", epoch=0, score=0.4, config=json.dumps({"gpu": "L4"})),
            dict(model="baseline:B", mode="n/a", task_id="t2", epoch=0, score=0.0, config=""),
            dict(model="baseline:B", mode="n/a", task_id="t2", epoch=1, score=0.0, config=json.dumps({"gpu": "H100"}))]

    def parse(ans, t):
        try:
            gpu = json.loads(ans)["config"]["gpu"]
        except ValueError:
            raise v2.G.AnswerError("no JSON") from None
        if gpu not in t.gpus:
            raise v2.G.AnswerError("off-grid GPU")
        return types.SimpleNamespace(config=types.SimpleNamespace(gpu=gpu))

    status = {"T4": "established", "L4": "not established: fail"}
    monkeypatch.setattr(v2.G, "parse_answer", parse)
    rows = v2.exposure_rows(recs, base, tasks, status)
    m, b = rows
    assert (m["model"], m["mode"], m["n_answers"], m["n_valid"], m["n_not_established"]) == ("M", "oneshot", 7, 4, 1)
    assert m["share_not_established"] == 0.25
    assert m["mean_score_not_established"] == pytest.approx(0.2)
    assert m["mean_score_established"] == pytest.approx((1.0 + 0.5 + 0.6) / 3)
    assert (b["model"], b["n_answers"], b["n_valid"], b["n_not_established"]) == ("baseline:B", 3, 1, 1)  # same rule
    monkeypatch.setattr(v2.G, "parse_answer", lambda ans, t: 1 / 0)
    with pytest.raises(ZeroDivisionError):  # only AnswerError means an invalid answer; a coding error surfaces
        v2.exposure_rows(recs, base, tasks, status)
    monkeypatch.undo()
    # the real parse_answer on the fixture's records and baselines, against a count by hand
    fx = tierc_main_fixture
    real = {(r["model"], r["mode"]): r for r in v2.exposure_rows(
        fx.records, v2.baseline_records(fx.baseline_rows), fx.tasks, status)}
    rows_by_arm = {}
    for r in fx.records:
        rows_by_arm.setdefault((r["model"], r["mode"]), []).append((r["answer"], r["score"]))
    for r in fx.baseline_rows:
        rows_by_arm.setdefault((f"baseline:{r['baseline']}", "n/a"), []).append(
            (json.dumps({"config": json.loads(r["config"])}), float(r["score"])))
    assert set(real) == set(rows_by_arm)
    for arm, rs in rows_by_arm.items():
        ok = [(json.loads(a)["config"]["gpu"], s) for a, s in rs if a != INVALID_ANSWER]
        ne = [s for g, s in ok if g == "L4"]
        e = real[arm]
        assert (e["n_answers"], e["n_valid"], e["n_not_established"]) == (len(rs), len(ok), len(ne)), arm
        assert e["mean_score_not_established"] == pytest.approx(sum(ne) / len(ne))
    assert real[(H5[1], "loadtest")]["n_valid"] < 288  # the invalid answers really are excluded
    assert v2.EXPOSURE_HEADER.startswith("## Tier (c) GPU exposure") and "no between-agent inference" in v2.EXPOSURE_HEADER


def test_tierc_outputs_are_deterministic(tierc_main_fixture, monkeypatch):
    fx = tierc_main_fixture
    doc = _doc(fx, monkeypatch, {"T4": "established", "L4": "fail"}, factors={"L4": 1.25})
    a, b = _flagged(fx, doc, out="run1"), _flagged(fx, doc, out="run2")
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir()) and "tierc_robustness.csv" in names
    for n in names:
        assert (a / n).read_bytes() == (b / n).read_bytes(), n
    _report(a, fx.tmp)

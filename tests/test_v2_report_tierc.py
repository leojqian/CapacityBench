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

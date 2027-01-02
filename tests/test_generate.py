"""Task 5: generator and acceptance filters.

Until Tasks 2-4 land, the simulator, grader and oracle are replaced by in-process fakes through
the `generate._evaluate`, `generate._meets`, `generate._grade` and `generate._solve` hooks, and the
generation loop runs inline (workers=1) so the monkeypatches apply.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from capacitybench import generate as gen
from capacitybench.schema import (
    Config,
    ConfigSpace,
    GradeResult,
    OracleResult,
    SimResult,
    Targets,
    TaskSpec,
    TrafficSpec,
    derive_seed,
)
from capacitybench.traffic import arrivals, load_profiles


# ---------------------------------------------------------------- fakes (module-only fixtures)

def _sim(p95: float, idle: float = 0.0, cost: float = 1.0) -> SimResult:
    return SimResult(
        p95_ms=p95, mean_latency_ms=p95 / 2, served_frac=1.0, idle_usd=idle, cost_usd=cost,
        n_requests=100, n_dropped=0, billed_s=10.0, busy_s=5.0, cold_start_s=0.0,
    )


def _fake_meets(task, r):
    return {
        "p95": r.p95_ms <= task.targets.p95_ms,
        "served": r.served_frac >= task.targets.served_frac,
        "idle": r.idle_usd <= task.targets.idle_budget_usd,
    }


def _fake_evaluate(task, config, seeds, *, fail_fast=False):
    """Passes iff batch 16 and wait 0 (1/6 of the tiny grid, 1/16 of the A5 grid)."""
    ok = config.max_batch_size == 16 and config.wait_ms == 0
    return [_sim(1.0 if ok else 1e9) for _ in seeds]


def _grade_result(passed: bool, eff: float) -> GradeResult:
    return GradeResult(
        valid=True, error=None, passes=5 if passed else 0, passed=passed, mean_cost_usd=1.0,
        efficiency=eff, score=eff if passed else 0.0,
        violations={"p95": 0, "served": 0, "idle": 0}, overclaim=None,
        p95_rel_error=None, cost_rel_error=None,
    )


def _fake_grade_hard(task, raw):
    """Naive and over-provision both fail: the task is hard enough."""
    return _grade_result(False, 0.0)


def _fake_solve(task, workers=None, exhaustive=False):
    cfg = Config(gpu=task.space.gpus[0], max_batch_size=16, wait_ms=0, min_containers=1,
                 buffer_containers=0, max_containers=task.space.max_containers[0],
                 scaledown_window_s=task.space.scaledown_window_s[0])
    return OracleResult(config=cfg, oracle_cost_usd=0.02, heldout_cost_usd=0.021,
                        heldout_passes=5, evaluated=10)


def _fake_sample_task(rng, scenario, profile, tightness, *, task_id=None, gpus=None):
    """No simulator needed: fixed targets, same seeds and hashes as the real sample_task."""
    tid = task_id or gen.make_task_id(scenario, profile, tightness, 0)
    traffic = TrafficSpec(kind="steady", base_rps=round(float(rng.uniform(5, 25)), 2))
    seeds = gen.task_seeds(tid)
    return TaskSpec(
        task_id=tid, scenario=scenario, profile=profile, gpus=_profiles()[profile],
        traffic=traffic, targets=Targets(p95_ms=100.0 * tightness, idle_budget_usd=0.05),
        space=ConfigSpace(), **seeds, trace_sha256=gen.trace_hashes(traffic, seeds),
    )


_PROFILES = None


def _profiles():
    global _PROFILES
    if _PROFILES is None:
        _PROFILES = load_profiles(gen.PROFILES_PATH)
    return _PROFILES


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(gen, "_evaluate", _fake_evaluate)
    monkeypatch.setattr(gen, "_meets", _fake_meets)
    monkeypatch.setattr(gen, "_grade", _fake_grade_hard)
    monkeypatch.setattr(gen, "_solve", _fake_solve)
    return monkeypatch


def _real_task(kind: str = "steady", base: float = 20.0, peak: float = 0.0, bursts=(),
               profile: str = "rerank-large") -> TaskSpec:
    tid = f"hand-{kind}-{profile}"
    traffic = TrafficSpec(kind=kind, base_rps=base, peak_rps=peak, bursts=list(bursts))
    return TaskSpec(
        task_id=tid, scenario=kind, profile=profile, gpus=_profiles()[profile], traffic=traffic,
        targets=Targets(p95_ms=10_000.0, idle_budget_usd=10.0), space=ConfigSpace(),
        **gen.task_seeds(tid),
    )


# ---------------------------------------------------------------- seeds, hashes, round trip

def test_seeds_disjoint_and_stable():
    a = gen.task_seeds("burst-embed-small-t0.6-a3")
    b = gen.task_seeds("burst-embed-small-t0.6-a3")
    assert a == b  # stable for the same task_id (sha256, never hash())
    flat = [a["dev_seed"], *a["oracle_seeds"], *a["heldout_seeds"], *a["validation_seeds"]]
    assert len(flat) == 16 and len(set(flat)) == 16  # all roles disjoint
    assert len(a["oracle_seeds"]) == len(a["heldout_seeds"]) == len(a["validation_seeds"]) == 5
    assert a["oracle_seeds"] == [derive_seed("burst-embed-small-t0.6-a3", "oracle", i) for i in range(5)]
    assert a["validation_seeds"][2] == derive_seed("burst-embed-small-t0.6-a3", "validation", 2)
    c = gen.task_seeds("burst-embed-small-t0.6-a4")
    assert set(flat).isdisjoint({c["dev_seed"], *c["oracle_seeds"], *c["heldout_seeds"]})


def test_task_id_format():
    assert gen.make_task_id("steady", "embed-small", 0.6, 3) == "steady-embed-small-t0.6-a3"
    assert gen.make_task_id("burst", "rerank-large", 1.0, 17) == "burst-rerank-large-t1.0-a17"
    assert gen.make_task_id("burst", "rerank-large", 1.5, 2, reserve_k=4) == "burst-rerank-large-t1.5-r4-a2"


def test_jsonl_roundtrip(tiny_task, tmp_path):
    t = tiny_task.model_copy(update={
        "trace_sha256": gen.trace_hashes(tiny_task.traffic, gen.task_seeds(tiny_task.task_id)),
        "oracle": _fake_solve(tiny_task),
        "baselines": {
            "naive": _grade_result(False, 0.0).model_dump(),
            "over": {**_grade_result(False, 0.0).model_dump(), "p95_rel_error": math.inf},
            "heuristic": _grade_result(True, 0.7).model_dump(),
            "random": {"mean_score": 0.1, "pass_rate": 0.2, "n": 20},
        },
        "substituted_from": "steady-hand-t0.6",
    })
    p = tmp_path / "t.jsonl"
    gen.write_jsonl(p, [t, t.model_copy(update={"task_id": "other"})])
    back = gen.read_jsonl(p)
    assert back[0] == t
    assert back[1].task_id == "other"
    assert TaskSpec.model_validate_json(t.model_dump_json()) == t


def test_trace_hashes_stored(fakes):
    rng = np.random.default_rng([0, 1, 2])
    t = gen.sample_task(rng, "burst", "embed-small", 0.8, task_id="burst-embed-small-t0.8-a2")
    seeds = [*t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds]
    assert set(seeds) <= set(t.trace_sha256)
    for s in seeds:
        assert t.trace_sha256[s] == hashlib.sha256(arrivals(t.traffic, s).tobytes()).hexdigest()
    # and the generation loop keeps them on accepted tasks
    fakes.setattr(gen, "sample_task", _fake_sample_task)
    out = gen.run_slots([gen.Slot(index=0, scenario="steady", profile="embed-small", tightness=1.0)],
                        seed=0, workers=1)
    acc = out[0].task
    assert acc is not None
    for s in [*acc.oracle_seeds, *acc.heldout_seeds, *acc.validation_seeds]:
        assert acc.trace_sha256[s] == hashlib.sha256(arrivals(acc.traffic, s).tobytes()).hexdigest()


# ---------------------------------------------------------------- sample_task

def test_sample_task_draws_in_range(fakes):
    """Ruling R21 ranges: steady log-U[4, 120]; diurnal base log-U[2, 40], peak x U[3, 5];
    burst base U[0, 0.2], peak log-U[20, 150]; burst windows as in the brief."""
    steady, peaks = [], []
    for i in range(60):
        rng = np.random.default_rng([7, 0, i])
        t = gen.sample_task(rng, "burst", "rerank-large", 0.6, task_id=f"b-{i}")
        tr = t.traffic
        assert tr.kind == "burst" and 0 <= tr.base_rps <= 0.2 and 20 <= tr.peak_rps <= 150
        peaks.append(tr.peak_rps)
        (s1, d1), (s2, d2) = tr.bursts
        assert 30 <= s1 <= 90 and 170 <= s2 <= 230 and 30 <= d1 <= 45 and 30 <= d2 <= 45
        assert s2 - (s1 + d1) >= 35
        rng = np.random.default_rng([7, 1, i])
        d = gen.sample_task(rng, "diurnal", "embed-small", 1.0, task_id=f"d-{i}").traffic
        assert 2 <= d.base_rps <= 40 and 3 * d.base_rps - 0.02 <= d.peak_rps <= 5 * d.base_rps + 0.02
        rng = np.random.default_rng([7, 2, i])
        s = gen.sample_task(rng, "steady", "embed-small", 1.5, task_id=f"s-{i}").traffic
        assert 4 <= s.base_rps <= 120
        steady.append(s.base_rps)
    # log-uniform: the median sits near the geometric mean (sqrt(4*120) = 21.9; sqrt(20*150) = 54.8)
    assert 12 < np.median(steady) < 40 and 35 < np.median(peaks) < 85
    assert max(steady) > 60 and max(peaks) > 100  # the widened ranges are actually used


def test_sample_task_targets_scale_with_reference(fakes):
    calls = []

    def ref_eval(task, config, seeds, *, fail_fast=False):
        calls.append((config, list(seeds), fail_fast))
        return [_sim(200.0, idle=0.04)]

    fakes.setattr(gen, "_evaluate", ref_eval)
    t = gen.sample_task(np.random.default_rng([1, 2, 3]), "steady", "embed-small", 0.6, task_id="x")
    (cfg, seeds, ff), = calls
    assert seeds == [t.dev_seed] and ff is False
    assert cfg == gen.reference_config(t)
    assert cfg.gpu == "L4" and cfg.max_batch_size == 16 and cfg.wait_ms == 20
    assert t.targets.p95_ms == pytest.approx(120.0)
    assert 0.02 - 1e-5 <= t.targets.idle_budget_usd <= 0.06 + 1e-5


def test_gpu_roles():
    t = _real_task()
    assert gen.cheapest_gpu(t) == "T4" and gen.mid_gpu(t) == "L4" and gen.fastest_gpu(t) == "A100-40GB"
    n, o = gen.naive_config(t), gen.over_config(t)
    assert n == Config(gpu="T4", max_batch_size=1, wait_ms=0, min_containers=0, buffer_containers=0,
                       max_containers=16, scaledown_window_s=60)
    assert o == Config(gpu="A100-40GB", max_batch_size=32, wait_ms=20, min_containers=4,
                       buffer_containers=2, max_containers=16, scaledown_window_s=180)


# ---------------------------------------------------------------- heuristic and random baselines

def test_heuristic_valid_and_deterministic(tiny_task):
    h1, h2 = gen.heuristic_config(tiny_task), gen.heuristic_config(tiny_task)
    assert tiny_task.space.validate_config(h1, tiny_task.gpus) is None
    assert h1 == h2


def test_heuristic_hand_computed():
    # rerank-large L4: latency(16) = 167.599 ms -> 95.47 rps per container; cheapest per throughput.
    h = gen.heuristic_config(_real_task("steady", base=20.0))
    # max: 20 / (0.7 * 95.47) = 0.30 -> 4. min: Erlang C(1, 0.2095) = 0.2095 > 0.2; C(2, .) = 0.0199 -> 2.
    assert h == Config(gpu="L4", max_batch_size=16, wait_ms=20, min_containers=2,
                       buffer_containers=1, max_containers=4, scaledown_window_s=60)
    # Overload: no grid value is enough for max (-> 16) or for min (-> 4).
    h = gen.heuristic_config(_real_task("steady", base=2000.0))
    assert (h.min_containers, h.max_containers) == (4, 16)
    # Burst: the peak sets max: 40 / (0.7 * 95.47) = 0.6 -> 4; mean is low -> min 1.
    h = gen.heuristic_config(_real_task("burst", base=0.1, peak=40.0, bursts=[(30, 40), (200, 40)]))
    assert h.max_containers == 4 and h.min_containers == 1


def test_erlang_c():
    assert gen.erlang_c(1, 0.3) == pytest.approx(0.3)
    assert gen.erlang_c(4, 3.2) == pytest.approx(0.596, abs=0.001)  # the Task 2 Erlang C case
    assert gen.erlang_c(0, 0.1) == 1.0 and gen.erlang_c(2, 2.5) == 1.0


def test_random_configs_valid_and_deterministic(tiny_task):
    a = gen.random_configs(tiny_task, np.random.default_rng(5), k=20)
    b = gen.random_configs(tiny_task, np.random.default_rng(5), k=20)
    assert a == b and len(a) == 20
    assert all(tiny_task.space.validate_config(c, tiny_task.gpus) is None for c in a)
    assert len(gen.random_configs(tiny_task, np.random.default_rng(5), k=300)) == 300


# ---------------------------------------------------------------- accept

def test_accept_rejects_trivial(fakes):
    """Very loose targets: naive passes at efficiency > 0.5, so criterion 2 rejects the task."""
    t = _real_task()
    naive_raw = json.dumps({"config": gen.naive_config(t).model_dump()})

    def easy_grade(task, raw):
        assert task.oracle is not None
        return _grade_result(True, 0.9) if raw == naive_raw else _grade_result(False, 0.0)

    fakes.setattr(gen, "_grade", easy_grade)
    ok, info = gen.accept(t)
    assert ok is False and info["step"] == "baselines"
    assert info["baselines"]["naive"]["efficiency"] == 0.9


def test_accept_over_provision_rule(fakes):
    t = _real_task()
    over_raw = json.dumps({"config": gen.over_config(t).model_dump()})
    fakes.setattr(gen, "_grade", lambda task, raw: _grade_result(True, 0.41) if raw == over_raw
                  else _grade_result(False, 0.0))
    assert gen.accept(t)[0] is False
    fakes.setattr(gen, "_grade", lambda task, raw: _grade_result(True, 0.4) if raw == over_raw
                  else _grade_result(False, 0.0))
    ok, info = gen.accept(t)
    assert ok is True and info["step"] is None


def test_accept_screen_bounds(fakes):
    t = _real_task()
    fakes.setattr(gen, "_evaluate", lambda task, c, seeds, fail_fast=False: [_sim(1e9) for _ in seeds])
    ok, info = gen.accept(t)
    assert not ok and info["step"] == "screen" and info["grid_pass_frac"] == 0.0
    fakes.setattr(gen, "_evaluate", lambda task, c, seeds, fail_fast=False: [_sim(1.0) for _ in seeds])
    ok, info = gen.accept(t)
    assert not ok and info["step"] == "screen" and info["grid_pass_frac"] == 1.0


def test_accept_screen_uses_one_oracle_seed_fail_fast(fakes):
    seen = []

    def spy(task, config, seeds, *, fail_fast=False):
        seen.append((tuple(seeds), fail_fast))
        return _fake_evaluate(task, config, seeds, fail_fast=fail_fast)

    fakes.setattr(gen, "_evaluate", spy)
    t = _real_task()
    gen.accept(t)
    screen = seen[:300]
    assert all(s == ((t.oracle_seeds[0],), True) for s in screen)
    # Ruling R3: oracle robustness is checked on the validation seeds, without fail-fast.
    assert (tuple(t.validation_seeds), False) in seen
    assert not any(set(s) & set(t.heldout_seeds) for s, _ in seen)


def test_accept_rejects_when_oracle_none(fakes):
    fakes.setattr(gen, "_solve", lambda task, workers=None, exhaustive=False: None)
    ok, info = gen.accept(_real_task())
    assert not ok and info["step"] == "oracle"


def test_accept_validation_not_heldout(fakes):
    """R3: reject on validation-seed failures; never on heldout_passes, which is only recorded."""
    t = _real_task()
    fakes.setattr(gen, "_solve", lambda task, workers=None, exhaustive=False:
                  _fake_solve(task).model_copy(update={"heldout_passes": 2}))
    ok, info = gen.accept(t)
    assert ok and info["oracle"].heldout_passes == 2

    def val_fail(task, config, seeds, *, fail_fast=False):
        if list(seeds) == task.validation_seeds:
            return [_sim(1.0)] * 3 + [_sim(1e9)] * 2
        return _fake_evaluate(task, config, seeds, fail_fast=fail_fast)

    fakes.setattr(gen, "_evaluate", val_fail)
    ok, info = gen.accept(t)
    assert not ok and info["step"] == "validation" and info["validation_passes"] == 3


def test_baselines_stored(fakes):
    fakes.setattr(gen, "sample_task", _fake_sample_task)
    out = gen.run_slots([gen.Slot(index=0, scenario="steady", profile="rerank-large", tightness=0.8)],
                        seed=0, workers=1)
    t = out[0].task
    assert t is not None and t.oracle is not None
    assert set(t.baselines) == {"naive", "over", "heuristic", "random"}
    for k in ("naive", "over", "heuristic"):
        assert set(GradeResult.model_fields) <= set(t.baselines[k])
    assert t.baselines["random"]["n"] == 20
    assert {"mean_score", "pass_rate"} <= set(t.baselines["random"])


# ---------------------------------------------------------------- loop

def test_generation_terminates_on_infeasible_slot(fakes):
    fakes.setattr(gen, "sample_task", _fake_sample_task)
    calls = []

    def never(task, workers=None, exhaustive=False):
        calls.append(task.task_id)
        return None

    fakes.setattr(gen, "_solve", never)
    out = gen.run_slots([gen.Slot(index=3, scenario="steady", profile="embed-small", tightness=1.0)],
                        seed=0, workers=1)
    assert out[0].task is None  # slot left empty
    # 15 attempts at 1.0, then 15 at the next looser tightness (1.5), then stop.
    assert len(calls) == 30
    assert calls[:15] == [f"steady-embed-small-t1.0-a{a}" for a in range(15)]
    assert calls[15:] == [f"steady-embed-small-t1.5-a{a}" for a in range(15, 30)]


def test_generation_substitutes_looser_tightness(fakes):
    fakes.setattr(gen, "sample_task", _fake_sample_task)
    fakes.setattr(gen, "_solve", lambda task, workers=None, exhaustive=False:
                  None if task.targets.p95_ms < 70 else _fake_solve(task))
    out = gen.run_slots([gen.Slot(index=0, scenario="steady", profile="embed-small", tightness=0.6)],
                        seed=0, workers=1)
    t = out[0].task
    assert t.task_id == "steady-embed-small-t0.8-a15"
    assert t.substituted_from == "steady-embed-small-t0.6"
    assert out[0].attempts == 16


def test_lowest_accepted_attempt_wins():
    # results by attempt number; True = accepted
    assert gen._resolve({0: False, 1: True, 2: True}, 30) == ("accepted", 1)
    assert gen._resolve({0: False, 2: True}, 30) == ("pending", None)  # attempt 1 still running
    assert gen._resolve({a: False for a in range(15)}, 15) == ("empty", None)
    assert gen._resolve({}, 15) == ("pending", None)


def test_reserve_slots_plan():
    r = gen.reserve_slots()
    assert [s.scenario for s in r].count("burst") == 3
    assert [s.scenario for s in r].count("diurnal") == 3
    assert [s.scenario for s in r].count("steady") == 2
    assert all(s.reserve_k is not None and s.tightness == 0.6 for s in r)
    profs = [s.profile for s in r]
    assert all(a != b for a, b in zip(profs, profs[1:]))  # alternating profiles


def test_main_slots_cut_rule():
    s24 = gen.main_slots(24)
    assert len(s24) == 24 and len({(s.scenario, s.profile, s.tightness) for s in s24}) == 24
    s12 = gen.main_slots(12)
    assert {s.tightness for s in s12} == {0.8, 1.0} and s12 == s24[:12]


def test_run_writes_appends_then_sorted(fakes, tmp_path):
    fakes.setattr(gen, "sample_task", _fake_sample_task)
    out, res = tmp_path / "tasks.jsonl", tmp_path / "reserve.jsonl"
    slots = gen.main_slots(24)[:3]
    gen.generate(slots, [], seed=0, out=out, reserve_out=res, workers=1)
    tasks = gen.read_jsonl(out)
    assert [t.task_id for t in tasks] == [gen.make_task_id(s.scenario, s.profile, s.tightness, 0)
                                          for s in slots]


def test_committed_task_file_checks_clean():
    """data/tasks.jsonl: hashes match, seeds distinct, oracle and all four baselines present."""
    path = gen.REPO / "data" / "tasks.jsonl"
    if not path.exists():
        pytest.skip("data/tasks.jsonl not generated yet")
    lines: list[str] = []
    assert gen.check(path, echo=lines.append) == 0, "\n".join(lines)
    assert all(t.oracle is not None and not t.reserve for t in gen.read_jsonl(path))


# ---------------------------------------------------------------- real simulator (skipped until Task 2 lands)

def test_real_sample_task_targets_from_reference():
    pytest.importorskip("capacitybench.sim")
    t = gen.sample_task(np.random.default_rng([0, 0, 0]), "steady", "embed-small", 0.8, task_id="real-s")
    (ref,) = gen._evaluate(t, gen.reference_config(t), [t.dev_seed])
    assert math.isfinite(t.targets.p95_ms) and t.targets.p95_ms == round(0.8 * ref.p95_ms, 1)
    assert 0.5 * ref.idle_usd - 1e-5 <= t.targets.idle_budget_usd <= 1.5 * ref.idle_usd + 1e-5
    assert t.space == ConfigSpace()  # the A5 grid over the profile's three GPUs


def test_real_accept_rejects_trivial():
    """Very loose targets with the real simulator and grader: the task is rejected."""
    pytest.importorskip("capacitybench.sim")
    t = _real_task("steady", base=5.0, profile="embed-small")
    t = t.model_copy(update={"trace_sha256": gen.trace_hashes(t.traffic, gen.task_seeds(t.task_id))})
    ok, info = gen.accept(t)
    assert ok is False and info["step"] in ("screen", "baselines")


def test_main_refuses_to_overwrite_existing_output(tmp_path, capsys):
    out = tmp_path / "tasks.jsonl"
    out.write_text('{"frozen": true}\n')
    res = tmp_path / "reserve.jsonl"
    rc = gen.main(["--out", str(out), "--reserve-out", str(res)])
    assert rc != 0
    assert out.read_text() == '{"frozen": true}\n'  # untouched
    err = capsys.readouterr().err
    assert str(out) in err and "sha256" in err and "--force" in err
    # a non-empty reserve file is protected too
    res.write_text("x\n")
    out.write_text("")
    assert gen.main(["--out", str(out), "--reserve-out", str(res)]) != 0
    assert res.read_text() == "x\n"


def test_v1_task_id_unchanged():
    assert gen.make_task_id("steady", "embed-small", 0.8, 3) == "steady-embed-small-t0.8-a3"


def test_v2_task_id_format():
    assert gen.make_task_id("burst", "rerank-large", 0.6, 2, replicate=1) == "burst-rerank-large-t0.6-k1-a2"


def test_v2_ids_and_slot_indices_disjoint_from_v1():
    v2 = gen.main_slots_v2(4)
    assert len(v2) == 96 and len({s.index for s in v2}) == 96
    v1_idx = {s.index for s in gen.main_slots(24)} | {s.index for s in gen.reserve_slots()}
    assert not v1_idx & {s.index for s in v2}
    v1_ids = {s.task_id(a) for s in gen.main_slots(24) for a in range(s.n_attempts)}
    assert not v1_ids & {s.task_id(a) for s in v2 for a in range(s.n_attempts)}
    combos = [(s.scenario, s.profile, s.tightness) for s in gen.main_slots(24)]
    assert [(s.scenario, s.profile, s.tightness) for s in v2] == combos * 4


def test_v1_sample_task_reproduces_committed_tasks():
    pytest.importorskip("capacitybench.sim")
    log = {r["task_id"]: r for r in map(json.loads, open(gen.REPO / "data/generation_log.jsonl")) if r.get("accepted")}
    for t in gen.read_jsonl(gen.REPO / "data/tasks.jsonl"):
        r = log[t.task_id]
        s = gen.sample_task(np.random.default_rng([0, r["slot_index"], r["attempt"]]), t.scenario, t.profile,
                            r["tightness"], task_id=t.task_id)
        assert (s.traffic, s.targets, s.trace_sha256, s.gpus) == (t.traffic, t.targets, t.trace_sha256, t.gpus)


def test_default_sampler_is_v1(fakes, tmp_path):
    called = []
    fakes.setattr(gen, "sample_task", lambda *a, **k: called.append(k["task_id"]) or _fake_sample_task(*a, **k))
    gen.generate(gen.main_slots(24)[:1], [], seed=0, out=tmp_path / "o.jsonl", workers=1)
    assert called == ["steady-embed-small-t0.8-a0"]

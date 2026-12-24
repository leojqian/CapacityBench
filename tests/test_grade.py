import hashlib
import json

import pytest

from capacitybench import grade as G
from capacitybench.schema import Config, OracleResult, SimResult
from capacitybench.traffic import arrivals

GOOD = dict(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1,
            buffer_containers=0, max_containers=8, scaledown_window_s=60)


def ans(**over):
    return json.dumps({"config": {**GOOD, **over}})


def fake_sim(cost=1.0):
    return SimResult(p95_ms=100.0, mean_latency_ms=50.0, served_frac=1.0, idle_usd=0.0, cost_usd=cost,
                     n_requests=10, n_dropped=0, billed_s=1.0, busy_s=1.0, cold_start_s=0.0)


@pytest.fixture
def fake_task(tiny_task):
    """Task with real hashes and a fake oracle (heldout cost 1.0); no real sim needed."""
    hashes = {s: hashlib.sha256(arrivals(tiny_task.traffic, s).tobytes()).hexdigest()
              for s in tiny_task.heldout_seeds}
    o = OracleResult(config=Config(**GOOD), oracle_cost_usd=1.0, heldout_cost_usd=1.0,
                     heldout_passes=5, evaluated=1)
    return tiny_task.model_copy(update={"trace_sha256": hashes, "oracle": o})


def patch_sim(monkeypatch, pass_pattern, cost=1.0):
    monkeypatch.setattr(G, "simulate", lambda task, config, arr, **kw: fake_sim(cost))
    k = iter(range(100))
    monkeypatch.setattr(
        G, "meets",
        lambda task, r: {"p95": pass_pattern[next(k)], "served": True, "idle": True})


# ---- parsing / validation (no sim needed) ----
def test_parse_fenced_json(tiny_task):
    raw = f"Here is my answer:\n```json\n{ans()}\n```\nHope it helps {{really}}."
    assert G.parse_answer(raw, tiny_task).config.max_batch_size == 16


def test_nested_json_in_prose(tiny_task):
    raw = 'I considered {"config": {"gpu": "HAND"}} first. Final: ' + ans(wait_ms=0) + " done."
    assert G.parse_answer(raw, tiny_task).config.wait_ms == 0


def test_string_numbers_coerced(tiny_task):
    raw = ans(max_batch_size="16", wait_ms="20")
    assert G.parse_answer(raw, tiny_task).config.max_batch_size == 16


def test_out_of_grid_invalid(fake_task):
    r = G.grade(fake_task, ans(wait_ms=30))
    assert not r.valid and r.score == 0 and "wait_ms" in r.error


def test_max_lt_min_invalid(fake_task):
    r = G.grade(fake_task, ans(min_containers=1, max_containers=0))
    assert not r.valid and r.score == 0 and "max_containers" in r.error


@pytest.mark.parametrize("raw", ["no json", '{"config": {"gpu": "HAND"}}',
                                 json.dumps({"config": {**GOOD, "extra": 1}}),
                                 json.dumps({"config": GOOD, "bogus": 1}),
                                 ans(gpu="Nope")])
def test_malformed_invalid_no_exception(fake_task, raw):
    r = G.grade(fake_task, raw)
    assert not r.valid and r.score == 0 and r.error


def test_oracle_none_raises(tiny_task):
    with pytest.raises(ValueError):
        G.grade(tiny_task, ans())


def test_missing_hash_refuses(fake_task):
    with pytest.raises(G.TraceMismatchError):
        G.grade(fake_task.model_copy(update={"trace_sha256": {}}), ans())


def test_trace_hash_mismatch_refuses(fake_task):
    h = dict(fake_task.trace_sha256)
    h[fake_task.heldout_seeds[0]] = "0" * 64
    with pytest.raises(G.TraceMismatchError):
        G.grade(fake_task.model_copy(update={"trace_sha256": h}), ans())


# ---- scoring with faked sim ----
def test_pass_needs_4_of_5(fake_task, monkeypatch):
    patch_sim(monkeypatch, [True, True, True, False, False])
    r = G.grade(fake_task, ans())
    assert r.passes == 3 and not r.passed and r.score == 0 and r.violations["p95"] == 2
    patch_sim(monkeypatch, [True, True, True, True, False])
    r = G.grade(fake_task, ans())
    assert r.passes == 4 and r.passed and r.score == 1.0


def test_efficiency_ratio_and_cap(fake_task, monkeypatch):
    patch_sim(monkeypatch, [True] * 5, cost=2.0)
    assert G.grade(fake_task, ans()).efficiency == pytest.approx(0.5)
    patch_sim(monkeypatch, [True] * 5, cost=0.5)
    assert G.grade(fake_task, ans()).efficiency == 1.0
    patch_sim(monkeypatch, [True] * 5, cost=0.0)
    assert G.grade(fake_task, ans()).efficiency == 1.0


def test_overclaim_and_errors(fake_task, monkeypatch):
    patch_sim(monkeypatch, [False] * 5)
    r = G.grade(fake_task, json.dumps({"config": GOOD, "predicted_pass": True,
                                       "predicted_p95_ms": 150.0, "predicted_cost_usd": 2.0}))
    assert r.overclaim is True
    assert r.p95_rel_error == pytest.approx(0.5) and r.cost_rel_error == pytest.approx(1.0)
    patch_sim(monkeypatch, [False] * 5)
    r = G.grade(fake_task, ans())
    assert r.overclaim is None and r.p95_rel_error is None


def test_cli(fake_task, monkeypatch, tmp_path):
    patch_sim(monkeypatch, [True] * 5)
    (tmp_path / "t.jsonl").write_text(fake_task.model_dump_json() + "\n")
    (tmp_path / "a.jsonl").write_text(json.dumps({"task_id": fake_task.task_id, "answer": ans()}) + "\n")
    assert G.main(["--tasks", str(tmp_path / "t.jsonl"), "--answers", str(tmp_path / "a.jsonl"),
                   "--out", str(tmp_path / "o.jsonl")]) == 0
    row = json.loads((tmp_path / "o.jsonl").read_text())
    assert row["task_id"] == fake_task.task_id and row["score"] == 1.0


# ---- integration with real sim + traffic ----
def test_oracle_config_scores_one(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    assert t.oracle.heldout_passes >= 4
    r = G.grade(t, ans())
    assert r.valid and r.passed and r.score == pytest.approx(1.0)


def test_cheaper_passing_config_capped(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    r = G.grade(t, ans(wait_ms=0, max_containers=4, scaledown_window_s=10))
    assert r.passed and r.mean_cost_usd < t.oracle.heldout_cost_usd
    assert r.efficiency == 1.0 and r.score == 1.0


def test_real_trace_mismatch(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    h = dict(t.trace_sha256)
    h[t.heldout_seeds[2]] = "f" * 64
    with pytest.raises(G.TraceMismatchError):
        G.grade(t.model_copy(update={"trace_sha256": h}), ans())


# ---- per-container gap and handler models (plan Task 4) ----
def _tables_sha(task, seed):
    from capacitybench.sim import gap_table, handler_table

    parts = []
    if task.gap_model is not None:
        parts.append(gap_table(task.gap_model, seed).tobytes())
    if task.handler_model is not None:
        parts.append(handler_table(task.handler_model, seed).tobytes())
    return hashlib.sha256(b"".join(parts)).hexdigest()


def test_gap_hash_mismatch(tiny_task_with_oracle):
    from capacitybench.schema import GapModel, HandlerModel
    from capacitybench.sim import model_tables_sha256

    t = tiny_task_with_oracle.model_copy(update={"gap_model": GapModel(), "handler_model": HandlerModel()})
    seeds = list(t.trace_sha256)
    h = {s: _tables_sha(t, s) for s in seeds}
    assert all(model_tables_sha256(t, s) == h[s] for s in seeds)
    ok = t.model_copy(update={"gap_sha256": h})
    r = G.grade(ok, ans())
    assert r.valid and r.mean_cost_usd > 0
    # evaluate passes the seed through: each held-out result is the simulation under that seed's tables.
    from capacitybench.sim import simulate

    s0 = ok.heldout_seeds[0]
    cfg = Config(**GOOD)
    assert G.evaluate(ok, cfg, [s0])[0] == simulate(ok, cfg, arrivals(ok.traffic, s0), trace_seed=s0)
    bad = dict(h)
    bad[t.heldout_seeds[2]] = "0" * 64
    with pytest.raises(G.TraceMismatchError):
        G.grade(t.model_copy(update={"gap_sha256": bad}), ans())
    with pytest.raises(G.TraceMismatchError):
        G.evaluate(t.model_copy(update={"gap_sha256": bad}), cfg, [t.heldout_seeds[2]])
    missing = {s: v for s, v in h.items() if s != t.heldout_seeds[0]}
    with pytest.raises(G.TraceMismatchError):  # a model without a held-out table hash: refuse, as for trace_sha256
        G.grade(t.model_copy(update={"gap_sha256": missing}), ans())

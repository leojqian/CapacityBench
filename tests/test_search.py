import json
import numpy as np
import pytest
from capacitybench import search, sim, traffic
from capacitybench.generate import heuristic_config
from capacitybench.schema import KNOBS, Config

def _rng(): return np.random.default_rng(0)

def test_probe_only_uses_dev_trace(tiny_task_with_oracle, monkeypatch):
    seen = []
    real = traffic.arrivals
    monkeypatch.setattr(search, "arrivals", lambda spec, seed, **kw: seen.append(seed) or real(spec, seed, **kw))
    probe = search.dev_probe(tiny_task_with_oracle)
    for name, fn in search.SEARCHERS.items():
        fn(tiny_task_with_oracle, probe, 8, _rng())
    assert set(seen) == {tiny_task_with_oracle.dev_seed}

def test_probe_matches_load_test_semantics(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    c = t.oracle.config
    want = sim.simulate(t, c, traffic.arrivals(t.traffic, t.dev_seed), fail_fast=False)
    assert search.dev_probe(t)(c) == want

@pytest.mark.parametrize("name", ["random", "local", "tpe"])
def test_budget_parity_with_tool(tiny_task_with_oracle, name):
    t = tiny_task_with_oracle
    h = search.SEARCHERS[name](t, search.dev_probe(t), 8, _rng())
    assert len(h) <= 8
    assert all(t.space.validate_config(c, t.gpus) is None for c, _ in h)
    if name == "random":
        assert len(h) == 8 and len({c for c, _ in h}) == 8

def test_choose_prefers_cheapest_passing(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    h = search.dev_exhaustive(t, search.dev_probe(t))
    passing = [(r.cost_usd, search.config_rank(t, c), c) for c, r in h if search.n_unmet(t, r) == 0]
    assert search.choose(t, h) == min(passing)[2]

def test_choose_when_nothing_passes(tiny_task_with_oracle):
    t = tiny_task_with_oracle.model_copy(update={"targets": tiny_task_with_oracle.targets.model_copy(update={"p95_ms": 0.001})})
    h = search.random_search(t, search.dev_probe(t), 8, _rng())
    c = search.choose(t, h)
    assert c in {x for x, _ in h}
    assert search.n_unmet(t, dict(h)[c]) == min(search.n_unmet(t, r) for _, r in h)

def test_local_search_starts_at_heuristic_and_moves_one_knob(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    h = search.local_search(t, search.dev_probe(t), 8)
    assert h[0][0] == heuristic_config(t)
    for (a, _), (b, _) in zip(h, h[1:]):
        assert sum(getattr(a, k) != getattr(b, k) for k in KNOBS) >= 1  # probes are neighbours of the current point
    # every accepted move (new current) differs from the previous current in exactly one knob:
    cur = h[0][0]
    for c, r in h[1:]:
        if search._f(t, r) < search._f(t, dict(h)[cur]):
            assert sum(getattr(c, k) != getattr(cur, k) for k in KNOBS) == 1
            cur = c

@pytest.mark.parametrize("name", ["random", "tpe"])
def test_deterministic_given_seed(tiny_task_with_oracle, name):
    t = tiny_task_with_oracle
    a = search.SEARCHERS[name](t, search.dev_probe(t), 8, np.random.default_rng(7))
    b = search.SEARCHERS[name](t, search.dev_probe(t), 8, np.random.default_rng(7))
    assert [c for c, _ in a] == [c for c, _ in b]

def test_run_task_rows(tiny_task_with_oracle):
    rows = search.run_task(tiny_task_with_oracle, budget=8, reps=2, others=[tiny_task_with_oracle])
    names = {r["baseline"] for r in rows}
    assert names == {"random", "local", "tpe", "dev_exhaustive", "queueing", "constant"}
    assert sum(r["baseline"] == "random" for r in rows) == 2
    assert sum(r["baseline"] == "local" for r in rows) == 1
    for r in rows:
        Config(**json.loads(r["config"]))
        assert 0.0 <= r["score"] <= 1.0

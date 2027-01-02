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
    assert names >= {"random", "local", "tpe", "dev_exhaustive", "queueing", "constant"}
    assert sum(r["baseline"] == "random" and r["delta"] == 0.0 for r in rows) == 2
    assert sum(r["baseline"] == "local" and r["delta"] == 0.0 for r in rows) == 1
    for r in rows:
        Config(**json.loads(r["config"]))
        assert 0.0 <= r["score"] <= 1.0


# ---- Amendment A (Task 10) ----
from capacitybench.schema import SimResult  # noqa: E402


def _sr(p95, idle=0.0, served=1.0, cost=1.0):
    return SimResult(p95_ms=p95, mean_latency_ms=p95, served_frac=served, idle_usd=idle, cost_usd=cost,
                     n_requests=100, n_dropped=0, billed_s=1.0, busy_s=1.0, cold_start_s=0.0)


def _hist(t, items):
    base = heuristic_config(t)
    cfgs = [base.model_copy(update={"wait_ms": w}) for w in (0, 20)] + [base.model_copy(update={"max_batch_size": 4})]
    return [(c, r) for c, r in zip(cfgs, items)]


def test_choose_delta_zero_equals_old_rule(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    h = search.dev_exhaustive(t, search.dev_probe(t))
    old = min(h, key=lambda x: (*search._f(t, x[1]), search.config_rank(t, x[0])))[0]
    assert search.choose(t, h) == search.choose(t, h, 0.0) == old
    hn = search.random_search(t.model_copy(update={"targets": t.targets.model_copy(update={"p95_ms": 0.001})}),
                              search.dev_probe(t), 8, _rng())
    t0 = t.model_copy(update={"targets": t.targets.model_copy(update={"p95_ms": 0.001})})
    assert search.choose(t0, hn, 0.0) == min(hn, key=lambda x: (*search._f(t0, x[1]), search.config_rank(t0, x[0])))[0]


def test_choose_margin_rejects_095_accepts_085(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    tgt = t.targets.p95_ms
    h = _hist(t, [_sr(0.95 * tgt, cost=1.0), _sr(0.85 * tgt, cost=2.0), _sr(0.99 * tgt, cost=0.5)])
    assert search.choose(t, h, 0.0) == h[2][0]       # cheapest passing, no margin
    assert search.choose(t, h, 0.10) == h[1][0]      # 0.95x fails the 10% margin, 0.85x passes
    h2 = _hist(t, [_sr(0.95 * tgt), _sr(0.99 * tgt), _sr(2 * tgt)])
    assert search.choose(t, h2, 0.10) == search.choose(t, h2, 0.0)  # none with margin: fallback


def test_choose_margin_applies_to_idle(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    b = t.targets.idle_budget_usd
    h = _hist(t, [_sr(1.0, idle=0.95 * b, cost=1.0), _sr(1.0, idle=0.5 * b, cost=3.0), _sr(1.0, served=0.0, cost=0.1)])
    assert search.choose(t, h, 0.10) == h[1][0]


def test_tpe_repeat_consumes_probe(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    for name in ("tpe", "tpe_warm"):
        h = search.SEARCHERS[name](t, search.dev_probe(t), 40, np.random.default_rng(1))
        assert len(h) == 40


def test_tpe_repeats_counted_with_forced_repeat(tiny_task_with_oracle):
    # a one-config space forces TPE to re-suggest the same config: each repeat must be charged
    t = tiny_task_with_oracle
    sp = t.space.model_copy(update=dict(max_batch_size=[16], wait_ms=[20], min_containers=[1], buffer_containers=[0],
                                        max_containers=[8], scaledown_window_s=[60]))
    t1 = t.model_copy(update={"space": sp})
    calls = []
    real = search.dev_probe(t1)
    h = search.tpe_search(t1, lambda c: calls.append(c) or real(c), 5, _rng())
    assert len(h) == 5 and len(calls) == 1


def test_warm_and_gpbo_start_with_heuristic(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    for name in ("tpe_warm", "gpbo"):
        h = search.SEARCHERS[name](t, search.dev_probe(t), 8, _rng())
        assert h[0][0] == heuristic_config(t)


@pytest.mark.parametrize("name", ["random", "tpe", "tpe_warm", "local_rs", "gpbo"])
def test_stochastic_exactly_budget_and_deterministic(tiny_task_with_oracle, name):
    t = tiny_task_with_oracle
    a = search.SEARCHERS[name](t, search.dev_probe(t), 8, np.random.default_rng(3))
    b = search.SEARCHERS[name](t, search.dev_probe(t), 8, np.random.default_rng(3))
    assert len(a) == 8 and [c for c, _ in a] == [c for c, _ in b]
    assert all(t.space.validate_config(c, t.gpus) is None for c, _ in a)


@pytest.mark.parametrize("name", ["local_rs", "gpbo"])
def test_no_repeats(tiny_task_with_oracle, name):
    t = tiny_task_with_oracle
    h = search.SEARCHERS[name](t, search.dev_probe(t), 12, np.random.default_rng(5))
    assert len({c for c, _ in h}) == 12


def test_local_rs_starts_random_and_descends(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    h = search.local_rs_search(t, search.dev_probe(t), 20, np.random.default_rng(11))
    # after the random start, the next probe is a one-knob neighbour of it
    assert sum(getattr(h[0][0], k) != getattr(h[1][0], k) for k in KNOBS) == 1


def test_gpbo_ei_is_exact_argmax_over_unprobed(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    n = len(list(t.space.enumerate(t.gpus)))
    h = search.gpbo_search(t, search.dev_probe(t), n, np.random.default_rng(2))
    assert len({c for c, _ in h}) == n   # visits every valid config exactly once when budget = grid size


def test_run_task_deltas_and_unprobed_rows(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    sl = {t.task_id: 0, "sib": 0}
    sib = t.model_copy(update={"task_id": "sib"})
    rows = search.run_task(t, budget=8, reps=2, others=[t, sib], slots=sl)
    names = {r["baseline"] for r in rows}
    assert names == {"random", "local", "tpe", "tpe_warm", "local_rs", "gpbo", "dev_exhaustive",
                     "queueing", "queueing_v2", "plan_probe", "constant", "sibling", "template_probe", "fixed_template",
                     "reference_rule", "template_probe_long"}
    pp = [r for r in rows if r["baseline"] == "plan_probe"]
    assert len(pp) == 4 and {r["delta"] for r in pp} == set(search.DELTAS) and all(r["n_probes"] == 8 for r in pp)
    tp = [r for r in rows if r["baseline"] == "template_probe"]
    assert len(tp) == 4 and {r["delta"] for r in tp} == set(search.DELTAS)
    ft = [r for r in rows if r["baseline"] == "fixed_template"]
    assert len(ft) == 1 and ft[0]["n_probes"] == 0 and ft[0]["delta"] == 0.0 and ft[0]["valid"] is False  # no A100 on HAND
    for name in ("random", "tpe", "tpe_warm", "local_rs", "gpbo"):
        rs = [r for r in rows if r["baseline"] == name]
        assert len(rs) == 2 * 4 and {r["delta"] for r in rs} == set(search.DELTAS)
        assert all(r["n_probes"] == 8 for r in rs)
    assert sum(r["baseline"] == "local" for r in rows) == 4
    for r in rows:
        if r["baseline"] in ("queueing", "queueing_v2", "constant", "sibling"):
            assert r["n_probes"] == 0 and r["delta"] == 0.0
        Config(**json.loads(r["config"]))
    assert list(rows[0]).index("delta") == list(rows[0]).index("rep") + 1


def test_run_task_without_slots_has_no_sibling(tiny_task_with_oracle):
    rows = search.run_task(tiny_task_with_oracle, budget=4, reps=1, others=[tiny_task_with_oracle])
    assert "sibling" not in {r["baseline"] for r in rows}


# ---- final-review fix M3a/M3b

def test_searchers_ignore_oracle_and_non_dev_seeds(tiny_task_with_oracle):
    """Removing the oracle and poisoning every non-dev seed leaves every searcher's history unchanged."""
    from capacitybench import analytic
    t = tiny_task_with_oracle
    poisoned = t.model_copy(update={"oracle": None, "heldout_seeds": [1, 2, 3, 4, 5], "oracle_seeds": [6, 7, 8, 9, 10],
                                    "validation_seeds": [11, 12, 13, 14, 15], "trace_sha256": {}})

    def hist(task, name):
        p = search.dev_probe(task)
        if name == "plan_probe":
            return search.plan_probe_search(task, p, 8, analytic.PLANNER_MARGIN)
        if name == "dev_exhaustive":
            return search.dev_exhaustive(task, p)
        if name == "template_probe":
            return search.template_probe_search(task, p, 8)
        return search.SEARCHERS[name](task, p, 8, np.random.default_rng(3))

    for name in [*search.SEARCHERS, "plan_probe", "dev_exhaustive", "template_probe"]:
        assert hist(poisoned, name) == hist(t, name), name
    assert analytic.queueing_planner_v2(poisoned, analytic.PLANNER_MARGIN) == analytic.queueing_planner_v2(
        t, analytic.PLANNER_MARGIN)


V2_TASKS_SHA256 = "24717be88c70c57c813c52175313d6ed12b26dd95c660fce641b1d23d83b1ac7"  # the v2b scored set (spec 10 step 6)


def test_v2_task_file_pinned_and_baselines_cover_exactly_its_tasks():
    import csv
    import hashlib
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    tasks = root / "data" / "v2" / "tasks.jsonl"
    assert hashlib.sha256(tasks.read_bytes()).hexdigest() == V2_TASKS_SHA256
    ids = {json.loads(ln)["task_id"] for ln in tasks.read_text().splitlines() if ln.strip()}
    with open(root / "results" / "v2" / "search_baselines.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["task_id"] for r in rows} == ids
    assert len(ids) == 129
    assert {r["baseline"] for r in rows} >= {"gpbo", "local", "local_rs", "plan_probe", "random", "template_probe",
                                              "template_probe_long", "tpe", "tpe_warm"}


# ---- v2b Task 4: template_probe (red-team B1) and the fixed-template oneshot reference

def _three_gpu_task(profile, price_scale=None):
    from capacitybench import generate as gen
    from capacitybench.schema import ConfigSpace, Targets, TaskSpec, TrafficSpec
    scale = price_scale or {}
    gpus = {n: g.model_copy(update={"price_per_s": g.price_per_s * scale.get(n, 1.0)})
            for n, g in gen.load_profiles(gen.PROFILES_PATH)[profile].items()}
    tid = f"hand-steady-{profile}"
    return TaskSpec(task_id=tid, scenario="steady", profile=profile, gpus=gpus,
                    traffic=TrafficSpec(kind="steady", base_rps=20.0), targets=Targets(p95_ms=10_000.0, idle_budget_usd=10.0),
                    space=ConfigSpace(), **gen.task_seeds(tid))


def test_template_gpus_fastest_plus_cheapest_throughput():
    assert search.template_gpus(_three_gpu_task("embed-small")) == ("A100-40GB", "L4")


def test_template_gpus_follow_price_changes():
    assert search.template_gpus(_three_gpu_task("embed-small", price_scale={"T4": 0.5})) == ("A100-40GB", "T4")


def test_template_probe_is_eight_fixed_configs():
    t = _three_gpu_task("embed-small"); h = search.template_probe_search(t, search.dev_probe(t), 8)
    assert [c.model_dump() for c, _ in h] == [dict(gpu=g, max_batch_size=32, wait_ms=0, min_containers=m, buffer_containers=0,
              max_containers=4, scaledown_window_s=10) for g in ("A100-40GB", "L4") for m in (0, 1, 2, 4)]


def test_fixed_template_config():
    assert search.fixed_template_config(_three_gpu_task("embed-small")) == Config(
        gpu="A100-40GB", max_batch_size=32, wait_ms=0, min_containers=1, buffer_containers=0, max_containers=4, scaledown_window_s=10)


def test_template_probe_on_single_gpu_tiny_task(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    assert [c.min_containers for c, _ in search.template_probe_search(t, search.dev_probe(t), 8)] == [0, 1]


def test_main_loads_the_v2b_cell_map(tmp_path, monkeypatch):
    """--slots is a v2 path (leave-slot-out constant, sibling): cells are (slot_index - 400) % 48, never 200/24."""
    from capacitybench import generate_v2 as g2

    seen = {}

    def fake_load(path, **kw):
        seen.update(kw)
        raise SystemExit(0)

    monkeypatch.setattr(search, "load_slots", fake_load)
    monkeypatch.setattr(search, "read_jsonl", lambda p: iter(()))
    with pytest.raises(SystemExit):
        search.main(["--tasks", "x.jsonl", "--slots", "log.jsonl", "--out", str(tmp_path / "o.csv")])
    assert seen == dict(base=g2.V2B_SLOT_BASE, n_slots=g2.N_CELLS, replicates=g2.REPLICATES)
    assert (g2.V2B_SLOT_BASE, g2.N_CELLS) == (400, 48) and g2.REPLICATES in (2, 3)  # R from data/v2/replicates.json


# ---- shortcut-family members (prereg 3.1 F1): reference_rule and template_probe_long

def test_template_probe_long_is_the_same_eight_probes_at_180s():
    t = _three_gpu_task("embed-small")
    short = search.template_probe_search(t, search.dev_probe(t), 8)
    long = search.template_probe_long_search(t, search.dev_probe(t), 8)
    assert [c.model_dump() for c, _ in long] == [dict(c.model_dump(), scaledown_window_s=180) for c, _ in short]
    assert [c.model_dump() for c, _ in long] == [dict(gpu=g, max_batch_size=32, wait_ms=0, min_containers=m,
            buffer_containers=0, max_containers=4, scaledown_window_s=180) for g in ("A100-40GB", "L4") for m in (0, 1, 2, 4)]
    assert len(long) == len(short) == 8  # the same 8-probe dev-trace budget


def test_template_probe_default_scaledown_unchanged():
    t = _three_gpu_task("embed-small")
    assert {c.scaledown_window_s for c, _ in search.template_probe_search(t, search.dev_probe(t), 8)} == {10}


def test_reference_rule_config_is_generate_reference_config():
    from capacitybench import generate as gen
    t = _three_gpu_task("embed-small")
    c = search.reference_rule_config(t)
    assert c == gen.reference_config(t)
    assert c.model_dump() == dict(gpu=gen.mid_gpu(t), max_batch_size=16, wait_ms=20, min_containers=1,
                                  buffer_containers=1, max_containers=8, scaledown_window_s=60)


def test_run_task_emits_both_new_family_members(tiny_task_with_oracle):
    rows = search.run_task(tiny_task_with_oracle, budget=8, reps=1)
    by = {}
    for r in rows:
        by.setdefault(r["baseline"], []).append(r)
    assert {"reference_rule", "template_probe_long"} <= set(by)
    assert {r["n_probes"] for r in by["reference_rule"]} == {0}
    assert {r["n_probes"] for r in by["template_probe_long"]} == {2}  # tiny task: one GPU x min_containers {0,1}
    from capacitybench import generate as gen
    assert json.loads(by["reference_rule"][0]["config"]) == gen.reference_config(tiny_task_with_oracle).model_dump()


def test_template_probe_long_on_a_grid_without_180_uses_the_grid_maximum(tiny_task_with_oracle):
    t = tiny_task_with_oracle  # synthetic grid [10, 60]
    assert {c.scaledown_window_s for c, _ in search.template_probe_long_search(t, search.dev_probe(t), 8)} == {60}


def test_probe_passes_dev_seed_to_models(tiny_task_with_oracle):
    from capacitybench.schema import GapModel, HandlerModel

    t = tiny_task_with_oracle.model_copy(update={"gap_model": GapModel(), "handler_model": HandlerModel()})
    c = t.oracle.config
    arr = traffic.arrivals(t.traffic, t.dev_seed)
    want = sim.simulate(t, c, arr, fail_fast=False, trace_seed=t.dev_seed)
    assert search.dev_probe(t)(c) == want
    assert want != sim.simulate(t, c, arr, fail_fast=False, trace_seed=t.dev_seed + 1)

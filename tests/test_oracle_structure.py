import importlib.util, sys
from pathlib import Path
from capacitybench import oracle
spec = importlib.util.spec_from_file_location("oracle_structure", Path("analysis/oracle_structure.py"))
os_ = importlib.util.module_from_spec(spec); spec.loader.exec_module(os_)

def test_config_costs_matches_evaluate_config(tiny_task):
    cs = list(tiny_task.space.enumerate(tiny_task.gpus))[:10]
    assert oracle.config_costs(tiny_task, cs) == [oracle._evaluate_config(tiny_task, c) for c in cs]

def test_near_optimal_contains_oracle_and_only_near_costs(tiny_task):
    orc = oracle.solve(tiny_task, exhaustive=True)
    t = tiny_task.model_copy(update={"oracle": orc})
    near = os_.near_optimal(t, rtol=0.01)
    assert orc.config in near
    costs = oracle.config_costs(t, near)
    assert all(c is not None and c <= orc.oracle_cost_usd * 1.01 * (1 + 1e-9) for c in costs)

def test_near_optimal_equals_brute_force(tiny_task):
    orc = oracle.solve(tiny_task, exhaustive=True)
    t = tiny_task.model_copy(update={"oracle": orc})
    allc = list(t.space.enumerate(t.gpus))
    brute = [c for c, x in zip(allc, oracle.config_costs(t, allc)) if x is not None and x <= orc.oracle_cost_usd * 1.01 * (1 + 1e-9)]
    assert set(os_.near_optimal(t, rtol=0.01)) == set(brute)

def test_knob_freedom_pinned_when_single_value(tiny_task):
    orc = oracle.solve(tiny_task, exhaustive=True)
    near = [orc.config]
    f = os_.knob_freedom(tiny_task, near)
    assert all(len(v) == 1 for v in f.values())

def test_structure_rows_keys(tiny_task):
    orc = oracle.solve(tiny_task, exhaustive=True)
    t = tiny_task.model_copy(update={"oracle": orc})
    (row,) = os_.structure_rows([t])
    assert row["task_id"] == t.task_id and row["n_near"] >= 1
    assert all(isinstance(row[f"pinned_{k}"], bool) for k in os_.KNOBS)
    assert row["oracle_gpu_rank"] == 0 and row["t4_ever_near"] is False

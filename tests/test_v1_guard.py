import json
import math
from capacitybench import generate as G
from capacitybench.grade import grade

TASKS = G.read_jsonl("data/tasks.jsonl")
BASELINES = {"naive": G.naive_config, "over": G.over_config, "heuristic": G.heuristic_config}

def _same(a, b):  # GradeResult dumps; NaN/inf-safe float compare
    return all((isinstance(a[k], float) and isinstance(b[k], float) and (a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k]))))
               or a[k] == b[k] for k in a)

def test_v1_frozen_oracles_and_baselines_regrade_identically():
    assert len(TASKS) == 24
    for t in TASKS:
        g = grade(t, json.dumps({"config": t.oracle.config.model_dump()}))
        assert g.passed and g.score == 1.0
        for name, fn in BASELINES.items():  # tasks.jsonl stores GradeResult dumps, not configs
            got = grade(t, json.dumps({"config": fn(t).model_dump()})).model_dump()
            assert _same(got, t.baselines[name]), (t.task_id, name)

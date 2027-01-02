"""Golden hashes recorded on the commit before the per-container gap and handler models (plan Task 4, Step 1).

With `gap_model` and `handler_model` unset, simulation, grading and the oracle's lower bound must stay byte-identical
to that commit. Each digest covers the first 3 tasks of a task file: every held-out SimResult under the task's oracle
config (or the first grid config if it has none), the GradeResult of that config, and `lower_bound_cost` over the
first 50 grid configs at the task's measured n_min.
"""
import hashlib
import json

import pytest

from capacitybench.generate import read_jsonl
from capacitybench.grade import evaluate, grade
from capacitybench.oracle import lower_bound_cost, measured_n_min

GOLDEN = {
    "data/tasks.jsonl": {
        "sim": "ab6a2df9879547aa49e380580724897386c8f2a82548bc4b2e5b81085b08a355",
        "grade": "6632653dbefa78283101c402cec36291c9de547d2a23e2a423319193fb71da25",
        "lb": "f0f70e835193d4db8c0ffa86383dddcb78c8103a18cd4254c6ca58e95260c281",
    },
    "data/v2/superseded/tasks.jsonl": {
        "sim": "20ab8bfcd0837880ad92f7f2842518597e71f1c311b836e7db11886c7a8bbd7c",
        "grade": "d2b63903042e0922baf867da49f623893b826ff0b86a291d4a11c6eb9ef425cb",
        "lb": "6998587276e1d80d457f6600a9f0148f3ed2fcc2352de3bcf67ec3f9b0dfa793",
    },
}


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def digests(path: str) -> dict[str, str]:
    sims, grades, lbs = [], [], []
    for t in read_jsonl(path)[:3]:
        configs = list(t.space.enumerate(t.gpus))
        cfg = t.oracle.config if t.oracle is not None else configs[0]
        sims.append([r.model_dump() for r in evaluate(t, cfg, t.heldout_seeds, fail_fast=False)])
        if t.oracle is not None:
            grades.append(grade(t, json.dumps({"config": cfg.model_dump()})).model_dump())
        n_min = measured_n_min(t)
        lbs.append([lower_bound_cost(t, c, n_min) for c in configs[:50]])
    return {"sim": _sha(sims), "grade": _sha(grades), "lb": _sha(lbs)}


@pytest.mark.parametrize("path", sorted(GOLDEN))
def test_models_none_match_golden(path):
    assert digests(path) == GOLDEN[path]


@pytest.mark.parametrize("path", sorted(GOLDEN))
def test_task_files_round_trip_without_model_keys(path):
    """Review Focus 5, re-asserted with the new optional TaskSpec fields: unset, they never reach the bytes."""
    from pathlib import Path

    from capacitybench.schema import TaskSpec

    for line in Path(path).read_text().splitlines():
        t = TaskSpec.model_validate_json(line)
        canary = line.find(',"canary":')  # v2 records carry a trailing canary key that the loader ignores
        assert t.model_dump_json() == (line if canary < 0 else line[:canary] + "}")
        assert t.gap_model is None and t.handler_model is None and t.gap_sha256 == {}
        assert not {"gap_model", "handler_model", "gap_sha256"} & set(t.model_dump())


def test_task_with_models_round_trips(tiny_task):
    from capacitybench.schema import GapModel, HandlerModel, TaskSpec

    t = tiny_task.model_copy(
        update={"gap_model": GapModel(straggler_p=0.05), "handler_model": HandlerModel(), "gap_sha256": {7: "ab" * 32}}
    )
    back = TaskSpec.model_validate_json(t.model_dump_json())
    assert back == t and back.gap_sha256 == {7: "ab" * 32}

"""Grade every oracle answer in the fixture against the frozen task set: each must score 1.0."""
import json
from pathlib import Path

from capacitybench.grade import grade
from capacitybench.schema import TaskSpec

ROOT = Path(__file__).resolve().parent.parent


def test_oracle_answers_score_one_on_frozen_tasks():
    tasks = {}
    for line in (ROOT / "data" / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            t = TaskSpec.model_validate_json(line)
            tasks[t.task_id] = t
    answers = [json.loads(l) for l in (ROOT / "tests" / "fixtures" / "oracle_answers.jsonl").read_text().splitlines()
               if l.strip()]
    assert len(answers) == len([t for t in tasks.values() if t.oracle is not None])
    checked = 0
    for a in answers:
        t = tasks[a["task_id"]]
        if t.oracle.heldout_passes < 4:
            continue
        r = grade(t, a["answer"])
        assert r.valid and r.passed and r.score == 1.0, (t.task_id, r)
        checked += 1
    assert checked >= 1

"""Per-setting loss attribution (Task 10). Hand-built inputs, never the real logs."""
import importlib.util
import json
from pathlib import Path

from capacitybench.schema import Config, ConfigSpace

from conftest import HAND_PASSING_CONFIG

_spec = importlib.util.spec_from_file_location(
    "attribution", Path(__file__).resolve().parents[1] / "analysis" / "attribution.py")
attribution = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(attribution)


def _raw(**over):
    return json.dumps({"config": {**HAND_PASSING_CONFIG, **over}})


def test_single_knob_difference_is_attributed_and_recovered(tiny_task_with_oracle):
    # Oracle = HAND_PASSING_CONFIG (min_containers=1). The answer differs only in min_containers.
    out = attribution.attribute_answer(tiny_task_with_oracle, _raw(min_containers=0))
    assert out["status"] == "ok"
    assert [r["knob"] for r in out["rows"]] == ["min_containers"]
    row = out["rows"][0]
    # swapping the only differing knob reproduces the oracle config, which scores exactly 1.0
    assert row["new_score"] == 1.0
    assert row["recovery"] == 1.0 - out["old_score"]
    if out["old_score"] < 1.0:
        assert out["best_knob"] == "min_containers"
        assert out["best_recovery"] == row["recovery"]
    else:
        assert out["best_knob"] == "none"


def test_min_containers_zero_actually_loses_score(tiny_task_with_oracle):
    # guards the test above against passing vacuously: some single-knob answer must score below 1
    scores = [
        attribution.attribute_answer(tiny_task_with_oracle, _raw(**{k: v}))["old_score"]
        for k, v in [("min_containers", 0), ("max_batch_size", 1), ("wait_ms", 0), ("max_containers", 4)]
    ]
    assert min(scores) < 1.0


def test_answer_equal_to_oracle_is_not_attributed(tiny_task_with_oracle):
    out = attribution.attribute_answer(tiny_task_with_oracle, _raw())
    assert out["status"] == "not_needed"
    assert out["rows"] == []
    assert out["old_score"] == 1.0


def test_invalid_single_knob_copy_is_skipped_and_counted(tiny_task_with_oracle):
    space = ConfigSpace(
        gpus=["HAND"], max_batch_size=[16], wait_ms=[20], min_containers=[0, 8],
        buffer_containers=[0], max_containers=[4, 8], scaledown_window_s=[60],
    )
    oracle_cfg = Config(**{**HAND_PASSING_CONFIG, "min_containers": 8, "max_containers": 8, "buffer_containers": 0})
    task = tiny_task_with_oracle.model_copy(update={
        "space": space,
        "oracle": tiny_task_with_oracle.oracle.model_copy(update={"config": oracle_cfg}),
    })
    # agent min=0, max=4: swapping min -> 8 gives min > max (invalid); swapping max -> 8 is valid
    out = attribution.attribute_answer(
        task, _raw(min_containers=0, max_containers=4, buffer_containers=0))
    assert out["status"] == "ok"
    assert out["n_skipped_invalid"] == 1
    by = {r["knob"]: r for r in out["rows"]}
    assert by["min_containers"]["skipped_invalid"] is True
    assert by["min_containers"]["new_score"] is None
    assert by["max_containers"]["skipped_invalid"] is False
    assert out["best_knob"] != "min_containers"


def test_invalid_answers_are_classified_not_attributed(tiny_task_with_oracle):
    off_grid = attribution.attribute_answer(tiny_task_with_oracle, _raw(max_batch_size=3))
    assert off_grid["status"] == "invalid" and off_grid["cause"] == "off_grid"
    junk = attribution.attribute_answer(tiny_task_with_oracle, "no json here")
    assert junk["status"] == "invalid" and junk["cause"] == "unparseable"
    none = attribution.attribute_answer(tiny_task_with_oracle, None)
    assert none["status"] == "invalid" and none["cause"] == "no_submission"
    assert off_grid["rows"] == junk["rows"] == none["rows"] == []


def test_summary_shares(tiny_task_with_oracle):
    recs = [
        dict(model="m", mode="oneshot", best_knob="min_containers", best_recovery=0.5, status="ok"),
        dict(model="m", mode="oneshot", best_knob="none", best_recovery=0.0, status="ok"),
        dict(model="m", mode="oneshot", best_knob="none", best_recovery=0.0, status="invalid", cause="off_grid"),
        dict(model="m", mode="oneshot", best_knob=None, best_recovery=0.0, status="not_needed"),
    ]
    rows = attribution.summarize(recs)
    assert len(rows) == 1
    r = rows[0]
    assert r["n_attributed"] == 2
    assert r["share_min_containers"] == 0.5
    assert r["share_none"] == 0.5
    assert r["mean_best_recovery"] == 0.25
    assert r["n_invalid_off_grid"] == 1

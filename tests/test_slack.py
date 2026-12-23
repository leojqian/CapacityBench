"""Per-answer latency slack (analysis/slack.py)."""
import importlib.util
import json
import sys
from pathlib import Path

from capacitybench.grade import grade

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("slack", ROOT / "analysis" / "slack.py")
slack = importlib.util.module_from_spec(_spec)
sys.modules["slack"] = slack
_spec.loader.exec_module(slack)


def _ans(c):
    return json.dumps({"config": c.model_dump()})


def test_slack_zero_agrees_with_grader(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    for c in list(t.space.enumerate(t.gpus))[:20]:
        assert slack.passes_at(t, c, 0.0) == grade(t, _ans(c)).passed


def _failing_config(t):
    for c in t.space.enumerate(t.gpus):
        if not grade(t, _ans(c)).passed:
            return c
    raise AssertionError("no failing config on the tiny task")


def test_slack_none_when_failing_at_zero(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    bad = _failing_config(t)
    assert not slack.passes_at(t, bad, 0.0)
    assert slack.slack_ms(t, bad) is None


def test_slack_is_a_prefix_maximum(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    c = t.oracle.config
    s = slack.slack_ms(t, c)
    assert s in slack.SLACK_DELTAS
    assert all(slack.passes_at(t, c, d) for d in slack.SLACK_DELTAS if d <= s)


def test_slack_rows(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    good, bad = t.oracle.config, _failing_config(t)
    base = dict(model="m", mode="oneshot", task_id=t.task_id, epoch=0)
    recs = [dict(base, answer=_ans(good), efficiency=1.0, passed=True),
            dict(base, epoch=1, answer=_ans(bad), efficiency=0.2, passed=False),
            dict(base, epoch=2, answer="garbage", efficiency=0.0, passed=False),
            dict(base, epoch=3, answer=None, efficiency=0.0, passed=False, errored=True)]
    rows = slack.slack_rows(recs, {t.task_id: t})
    assert [r["epoch"] for r in rows] == [0, 1, 2, 3]
    assert set(rows[0]) == {"model", "mode", "task_id", "epoch", "efficiency", "passed", "slack_ms"}
    assert rows[0]["slack_ms"] == slack.slack_ms(t, good)
    assert [r["slack_ms"] for r in rows[1:]] == [None, None, None]


def test_nan_correlation_renders_na_and_no_local_path(tmp_path):
    rows = [dict(model="a/m", mode="oneshot", task_id="t", epoch=i, efficiency=0.5, passed=True, slack_ms=30.0)
            for i in range(2)]  # n < 3: Spearman is NaN
    slack.write_outputs(rows, tmp_path, 1.0, "/some/abs/path/logs")
    md = (tmp_path / "slack.md").read_text()
    assert "| 2 | n/a |" in md and "nan" not in md.lower()
    assert "/some/abs" not in md and "`logs`" in md
    assert (tmp_path / "spearman.csv").read_text().splitlines()[1].endswith(",")

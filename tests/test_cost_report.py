"""Spec 13 item 2: analysis/cost_report.py on fake Inspect-like logs."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("cost_report", ROOT / "analysis/cost_report.py")
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)

PRICES = {"x/opus": {"input_per_mtok": 4.0, "output_per_mtok": 20.0, "cache_read_per_mtok": 0.2,
                     "cache_write_per_mtok": 5.0}}


def _sample(tid, epoch, model, score, passed, usage):
    sc = NS(value={"score": score, "passed": float(passed)}, answer="{}",
            metadata={"score": score, "passed": passed, "valid": True, "efficiency": score, "violations": {}})
    return NS(id=tid, epoch=epoch, scores={"capacity_scorer": sc}, metadata={}, messages=[], error=None,
              error_retries=[], model_usage={model: NS(**usage)})


def _log(name, model, mode, samples, cfg=None, budget=8, limit=30, created="2027-01-02T00:00:00",
         task_file="capacitybench/inspect_task_v2.py"):
    ev = NS(model=model, task_args={"mode": mode, "budget": budget}, created=created, task_file=task_file,
            model_generate_config=cfg or {"max_tokens": 16000, "reasoning_effort": "medium"},
            config=NS(message_limit=limit))
    return NS(eval=ev, samples=samples, status="success", _cb_name=name)


U1 = dict(input_tokens=1000, output_tokens=2000, reasoning_tokens=1500, input_tokens_cache_read=10_000,
          input_tokens_cache_write=3000)


def test_tokens_and_dollars_per_sample_and_per_pass():
    logs = [_log("a.eval", "x/opus", "loadtest", [_sample("t1", 1, "x/opus", 1.0, True, U1),
                                                    _sample("t2", 1, "x/opus", 0.0, False, U1)])]
    (r,) = cr.arm_rows("main", logs, PRICES)
    per = (1000 * 4 + 2000 * 20 + 10_000 * 0.2 + 3000 * 5) / 1e6
    assert r["n_samples"] == 2 and r["n_passed"] == 1 and r["mean_score"] == 0.5 and r["pass_rate"] == 0.5
    assert r["usd_total"] == pytest.approx(2 * per) and r["usd_per_sample"] == pytest.approx(per)
    assert r["usd_per_pass"] == pytest.approx(2 * per) and r["usd_source"] == "prices"
    assert r["output_per_sample"] == 2000 and r["reasoning_per_sample"] == 1500 and r["cache_read_per_sample"] == 10_000


def test_no_pass_and_unpriced_give_empty_dollars():
    logs = [_log("a.eval", "x/opus", "oneshot", [_sample("t1", 1, "x/opus", 0.0, False, U1)]),
            _log("b.eval", "y/open", "oneshot", [_sample("t1", 1, "y/open", 1.0, True, U1)])]
    rows = {r["model"]: r for r in cr.arm_rows("main", logs, PRICES)}
    assert rows["x/opus"]["usd_per_pass"] is None and rows["x/opus"]["usd_per_sample"] is not None
    assert rows["y/open"]["usd_total"] is None and rows["y/open"]["usd_source"] == ""


def test_gpu_cost_prices_open_weight_models_and_refuses_double_pricing():
    logs = [_log("b.eval", "y/open", "loadtest", [_sample("t1", 1, "y/open", 1.0, True, U1),
                                                    _sample("t2", 1, "y/open", 1.0, True, U1)])]
    gpu = {"main": {"y/open": {"loadtest": {"gpu_hours": 2.0, "usd": 5.0}}}}
    (r,) = cr.arm_rows("main", logs, PRICES, gpu)
    assert r["usd_per_sample"] == 2.5 and r["usd_per_pass"] == 2.5 and r["gpu_hours"] == 2.0 and r["usd_source"] == "gpu"
    with pytest.raises(SystemExit, match="both"):
        cr.arm_rows("main", [_log("a.eval", "x/opus", "loadtest", [_sample("t1", 1, "x/opus", 1.0, True, U1)])],
                    PRICES, {"main": {"x/opus": {"loadtest": {"usd": 1.0}}}})


def test_pareto_frontier():
    rows = [dict(arm="a", model=m, mode="loadtest", usd_per_sample=c, mean_score=s)
            for m, c, s in (("cheap", 0.01, 0.4), ("mid", 0.05, 0.8), ("dear_worse", 0.10, 0.7),
                            ("tie_cost_worse", 0.05, 0.6), ("top", 0.20, 0.9))]
    rows.append(dict(arm="a", model="unpriced", mode="loadtest", usd_per_sample=None, mean_score=1.0))
    front = {p["model"]: p["on_frontier"] for p in cr.pareto_rows(rows)}
    assert front == {"cheap": True, "mid": True, "dear_worse": False, "tie_cost_worse": False, "top": True}
    assert [p["model"] for p in cr.pareto_rows(rows)][0] == "cheap"


def test_limits_table_and_config_refusals(tmp_path):
    mf = tmp_path / "m.txt"
    mf.write_text("x/opus --max-tokens 16000 --reasoning-effort medium\nx/opus --max-tokens 16000 --reasoning-effort low\n")
    lines = cr.bc.read_model_lines([mf])
    logs = [_log("b16.eval", "x/opus", "loadtest", [], budget=16, limit=46,
                 task_file="capacitybench/inspect_task_v2_budget.py"),
            _log("low.eval", "x/opus", "oneshot", [], cfg={"max_tokens": 16000, "reasoning_effort": "low"}, limit=6)]
    rows = {r["log"]: r for r in cr.limit_rows("arm", logs, lines)}
    assert (rows["b16.eval"]["budget"], rows["b16.eval"]["message_limit"], rows["b16.eval"]["reasoning_effort"]) == (16, 46, "medium")
    assert rows["low.eval"]["budget"] == 0 and rows["low.eval"]["models_file_line"].endswith("--reasoning-effort low")
    assert cr.refusals(logs, lines) == []
    bad = _log("hi.eval", "x/opus", "oneshot", [], cfg={"max_tokens": 16000, "reasoning_effort": "high"})
    (why,) = cr.refusals([bad], lines)
    assert why.startswith("hi.eval")


def test_conflicting_price_files_are_refused(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"_meta": {}, "x/opus": PRICES["x/opus"]}))
    b.write_text(json.dumps({"_meta": {}, "x/opus": PRICES["x/opus"], "z/new": PRICES["x/opus"]}))
    assert set(cr.load_prices([a])) == {"x/opus"}
    with pytest.raises(SystemExit, match="more than one"):
        cr.load_prices([a, b])
    assert set(cr.load_prices([ROOT / "data/v2/prices.json"])) == {
        "anthropic/claude-opus-5-5", "anthropic/claude-sonnet-5-5", "anthropic/claude-haiku-5-5"}


def test_duplicate_successful_logs_in_an_arm_are_refused_unless_named(tmp_path):
    """Review finding 3 (PR #22), the same pattern: token_rows and samples_from_logs let a later log replace an
    earlier one per sample, so the earlier spend would vanish. v2_report's rule refuses it by name."""
    mf = tmp_path / "m.txt"
    mf.write_text("x/opus --max-tokens 16000 --reasoning-effort medium\n")
    lines = cr.bc.read_model_lines([mf])
    a = _log("a.eval", "x/opus", "loadtest", [_sample("t1", 1, "x/opus", 0.5, True, U1)])
    b = _log("b.eval", "x/opus", "loadtest", [_sample("t1", 1, "x/opus", 0.9, True, U1)],
             created="2027-01-02T01:00:00")
    c = _log("c.eval", "x/opus", "oneshot", [_sample("t1", 1, "x/opus", 0.1, False, U1)])
    assert cr.refusals([a, c], lines) == []  # one log per (model, mode)
    (why,) = cr.refusals([a, b, c], lines, label="main")
    assert why.startswith("main: x/opus loadtest: 2 successful logs") and "a.eval" in why and "b.eval" in why
    assert cr.refusals([a, b, c], lines, allow_extra=["b.eval"]) == []

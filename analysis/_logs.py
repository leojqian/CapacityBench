"""Shared log loading for the post-run analyses. Wraps analysis/report.py (imported, not copied)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load_report():
    spec = importlib.util.spec_from_file_location("cb_report", _HERE / "report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


report = _load_report()


def tool_configs(sample) -> list[dict]:
    """Ordered load_test calls whose result was not an error (invalid calls did not consume budget).

    Returns raw config dicts (as the agent sent them, with the {"config": ...} wrapper removed).
    """
    results = {}
    for m in sample.messages or []:
        if getattr(m, "role", None) == "tool" and getattr(m, "tool_call_id", None):
            results[m.tool_call_id] = m.content if isinstance(m.content, str) else str(m.content)
    out = []
    for m in sample.messages or []:
        if getattr(m, "role", None) != "assistant":
            continue
        for tc in m.tool_calls or []:
            if tc.function != "load_test":
                continue
            res = results.get(tc.id)
            if res is None:
                continue
            try:
                if "error" in json.loads(res):
                    continue
                obj = json.loads(tc.arguments.get("config_json"))
            except (ValueError, TypeError):
                continue
            if isinstance(obj, dict) and "config" in obj:
                obj = obj["config"]
            if isinstance(obj, dict):
                out.append(obj)
    return out


def load_samples(log_dir, *, complete_only: bool = True, skipped_logs: list | None = None) -> list[dict]:
    """One dict per scored sample: model, mode, task_id, epoch, score, answer, load_test configs.

    Later logs overwrite earlier ones for the same (model, mode, task, epoch), as in report.read_logs.
    Logs whose status is not "success" are skipped (and listed in `skipped_logs`) when complete_only.
    """
    from inspect_ai.log import list_eval_logs, read_eval_log

    logs = []
    for info in list_eval_logs(str(log_dir), formats=["eval", "json"]):
        lg = read_eval_log(info)
        if lg.eval.task != "capacitybench":
            continue
        if complete_only and lg.status != "success":
            if skipped_logs is not None:
                skipped_logs.append((lg.eval.model, (lg.eval.task_args or {}).get("mode"), lg.status))
            continue
        if lg.samples:
            logs.append(lg)
    return samples_from_logs(logs)


MODEL_ERRORS = ("error:context_length",)  # the model's own failure (R25); every other sample error is infrastructure


def samples_from_logs(logs) -> list[dict]:
    """Flatten Inspect-like log objects (eval.model/task_args/created, samples) into sorted records.

    `retried_errors` lists the causes of the sample's earlier attempts (Inspect's `error_retries`, filled by
    `--retry-on-error`). Retries are meant for infrastructure errors only: if an earlier attempt failed with a
    MODEL_ERRORS cause, the sample stays errored with that cause and scores 0, whatever the retry returned."""
    logs = sorted(logs, key=lambda lg: lg.eval.created)
    out: dict[tuple, dict] = {}
    for lg in logs:
        mode = str((lg.eval.task_args or {}).get("mode", "unknown"))
        for s in lg.samples:
            rec = report.sample_to_record(lg.eval.model, mode, s)
            retried = [report._error_cause(e) for e in (getattr(s, "error_retries", None) or [])]
            model_err = next((c for c in retried if c in MODEL_ERRORS), None)
            if model_err:  # a model error stands, whatever the retry returned (a score or another error)
                rec.update(score=0.0, passed=False, valid=False, efficiency=0.0, mean_cost_usd=None, errored=True,
                           error=model_err, overclaim=None, predicted_pass=None,
                           **{f"viol_{k}": 0 for k in report.VIOLS})
            if rec.get("errored") and rec["error"] == "error:TraceMismatchError":
                raise report.TraceMismatch(f"trace-hash mismatch: {rec['model']} {rec['task_id']}")
            rec["answer"] = None if rec.get("errored") else s.scores[report.SCORER].answer
            rec["tool_configs"] = tool_configs(s)
            rec["retried_errors"] = retried
            out[(rec["model"], rec["mode"], rec["task_id"], rec["epoch"])] = rec
    return [out[k] for k in sorted(out)]

"""Mechanical abort rules from the design report. Each raises AbortRule; none is silent. No Modal import."""
from __future__ import annotations

import json
import statistics

from modal_profiling import specs as S


class AbortRule(RuntimeError):
    pass


def check_overhead(o1_median_ms: float, o1_iqr_ms: float, pinned: bool = False) -> None:
    lo, hi = S.O1_RANGE_PINNED_MS if pinned else S.O1_RANGE_MS
    if not lo <= o1_median_ms <= hi:
        raise AbortRule(f"O1 median overhead {o1_median_ms:.0f} ms outside {lo:.0f}-{hi:.0f} ms")
    if o1_iqr_ms > S.O1_MAX_IQR_MS:
        raise AbortRule(f"O1 IQR {o1_iqr_ms:.0f} ms exceeds {S.O1_MAX_IQR_MS:.0f} ms")


def container_spread(containers: list[dict], tokens: int = 256, ref_pairs: int = 320) -> float | None:
    """(max - min) / median of per-container handler medians at one reference point (B=16, k=20)."""
    vals = []
    for c in containers:
        pt = c.get("shapes", {}).get(str(tokens), {}).get("points", {}).get(str(ref_pairs))
        if pt:
            vals.append(pt["handler"]["median"])
    if len(vals) < 2:
        return None
    return (max(vals) - min(vals)) / statistics.median(vals)


def check_spread(containers: list[dict], gpu: str) -> None:
    sp = container_spread(containers)
    if sp is not None and sp > S.SPREAD_MAX:
        raise AbortRule(f"{gpu}: spread across containers {sp:.0%} exceeds {S.SPREAD_MAX:.0%}; raise the container count")


def check_validation(noneq_gpus: list[str]) -> None:
    """B1.8a session abort (non-binding): conditions on 2 or more GPUs are NONEQUIV (90% interval wholly outside the
    margin). PENDING, PASS and FAIL never abort here. The abort stops spending, and runner.post_checks then records a
    session stop (validate.STOP_KEY): conditions short of their planned k become FAIL ("stopped_short") and one awaiting
    a top-up FAIL ("stopped_awaiting_topup"), not PENDING (preregistration B1.8a addendum 2, items 1 and 8)."""
    if len(noneq_gpus) >= S.VALIDATION_FAIL_GPUS:
        raise AbortRule(f"B1.8a: conditions on {sorted(noneq_gpus)} are NONEQUIV (90% interval wholly outside "
                        f"[0.90, 1.10]); the simulator is not equivalent there, stop spending")


def check_validation_analysis(gpu: str, entries: list[dict]) -> None:
    """Legacy (non-B1.8a) runs only: the latest validate run must have been analysed: a B1.8 error or a run excluded
    from the paired test leaves the family verdict without that run, so the plan stops. B1.8a runs are skipped: an
    excluded B1.8a container is replaced once, and analysis errors stop the plan only at the second container
    (check_analysis_errors)."""
    for e in entries:
        if e.get("protocol") == S.B18A_PROTOCOL:
            continue
        if e.get("b18_error"):
            raise AbortRule(f"{gpu}: B1.8 analysis failed on the latest validation run (load {e.get('load')}): "
                            f"{e['b18_error'][:300]}; fix the analysis before more runs")
        if (e.get("paired") or {}).get("excluded"):
            raise AbortRule(f"{gpu}: the latest validation run (load {e.get('load')}) is excluded from the paired test: "
                            f"{e['paired'].get('reason')}")


def analysis_error_containers(session_entries: list[dict]) -> list[list]:
    """[gpu, container] per distinct container with an analysis error (`b18_error`) among a session's entries, in
    entry order. The container is `container_index`, else `run_index`; each entry carries its `gpu`."""
    out = []
    for e in session_entries:
        c = [e.get("gpu"), e.get("container_index", e.get("run_index"))]
        if e.get("b18_error") and c not in out:
            out.append(c)
    return out


def check_analysis_errors(session_entries: list[dict]) -> None:
    """B1.8a addendum item 4 safeguard: 2 or more containers with an analysis error among `session_entries` (the
    runner passes every B1.8a entry of the measured file, so across sessions; replacements included, owner decision
    2) stop the plan, since a repeated analysis error is a code defect, not a host property."""
    bad = analysis_error_containers(session_entries)
    if len(bad) >= S.B18A_ANALYSIS_ERROR_STOP:
        raise AbortRule(f"B1.8a: {len(bad)} containers ended with an analysis error ({bad}); fix the analysis "
                        "before more runs. Conditions short of their planned k are not passed (owner decision 2)")


def check_scheduled(gpu: str, ok: bool) -> None:
    if not ok and gpu.startswith("A100"):
        raise AbortRule(f"{gpu} could not be scheduled within {S.A100_SCHEDULE_TIMEOUT_S // 60} min; "
                        "record the A100-80GB substitution and re-price before continuing")


def check_teardown(returncode: int, output: str) -> None:
    if returncode != 0:
        raise AbortRule(f"scripts/modal_teardown.sh failed (rc={returncode}); stop apps by hand: {output[-200:]}")


def check_apps_stopped(app_list_json: str) -> None:
    """Fail if any capacitybench* app is still not stopped in `modal app list --json` (our own check, not the script's rc)."""
    try:
        apps = json.loads(app_list_json)
    except ValueError as e:
        raise AbortRule(f"could not read `modal app list --json`: {e}") from e
    live = []
    for a in apps:
        name = a.get("description") or a.get("Description") or a.get("name") or ""
        state = str(a.get("State") or a.get("state") or "")
        if name.startswith("capacitybench") and not any(w in state.lower() for w in ("stopped", "stopping")):  # stopping = going down
            live.append(f"{name} ({state})")
    if live:
        raise AbortRule(f"apps still running after teardown: {live}; stop them with `modal app stop`")

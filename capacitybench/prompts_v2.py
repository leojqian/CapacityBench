"""v2 prompt rendering (Amendment A, Task 13). v1 `prompts.py` is frozen and untouched.

v2 reuses v1's task facts verbatim (same text, same order) and changes only the instruction wording:
- it states the tools truthfully in both modes (v1's oneshot prompt said "There are no tools" while the agent
  still had a `submit` tool; thesis A9);
- it offers three hand-written paraphrases of the instructions (`variant` 0, 1, 2) carrying the same numbers;
- it names the knob `scaledown_window_s`, as the grid and the answer do (red-team N1);
- its rules say the oracle is chosen on the oracle traces and that the score is capped at 1 (`RULES_V2`, red-team D2).
Never shows seeds, traces or the oracle.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from capacitybench import prompts as v1
from capacitybench import traffic
from capacitybench.schema import TaskSpec, derive_seed

VARIANTS = (0, 1, 2)

_INTRO = (
    "You are configuring a Modal deployment of a batched inference endpoint "
    "(`@modal.batched(max_batch_size, wait_ms)` with autoscaler settings `min_containers`, `buffer_containers`, "
    "`max_containers`, `scaledown_window_s`). Each request arrives individually. Choose the config that "
    "meets the targets at the lowest cost.",
    "Your job is to pick the settings of a Modal deployment of a batched inference endpoint "
    "(`@modal.batched(max_batch_size, wait_ms)`, plus the autoscaler settings `min_containers`, "
    "`buffer_containers`, `max_containers` and `scaledown_window_s`). Requests arrive one at a time. "
    "Find the cheapest config that still meets the targets.",
    "A batched inference endpoint is deployed on Modal with `@modal.batched(max_batch_size, wait_ms)` and the "
    "autoscaler settings `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window_s`. "
    "Requests arrive individually. Your task is to choose the config with the lowest cost that meets the targets.",
)

_TOOLS_ONESHOT = (
    "Tools: you have exactly one tool, submit(answer), and you use it to give your final answer. There is no "
    "load_test tool and nothing to run, so work from the description alone and call submit once, when you are done.",
    "You can call one tool: submit(answer), which records your final answer. No load_test or other tool is "
    "available. Decide from the description above, then call submit once.",
    "The only tool available is submit(answer). Use it, once, to give your final answer. You cannot run any "
    "simulation or experiment, so reason from the description alone.",
)

_TOOLS_LOADTEST = (
    "Tools: you have two tools. load_test(config_json) simulates your config on one development trace (one fixed "
    "seed, different from the held-out traces) and returns p95_ms, served_frac, idle_usd, cost_usd, targets_met "
    "and calls_remaining. You have a budget of {budget} valid load_test calls; invalid configs return the reason and "
    "do not use up the budget. The development trace is only one sample, so leave a safety margin against the "
    "held-out traces. submit(answer) gives your final answer; call it once, when you are done.",
    "Two tools are available. load_test(config_json) runs your config on a single development trace (one fixed "
    "seed, not one of the held-out traces) and reports p95_ms, served_frac, idle_usd, cost_usd, targets_met and "
    "calls_remaining. The budget is {budget} valid calls; an invalid config returns the reason and costs nothing. "
    "Because the development trace is just one sample, keep a safety margin against the held-out traces. "
    "submit(answer) records your final answer; call it once.",
    "You can use load_test(config_json) and submit(answer). load_test simulates a config on one development trace "
    "(a single fixed seed, different from the held-out traces) and returns p95_ms, served_frac, idle_usd, cost_usd, "
    "targets_met and calls_remaining. You may make {budget} valid calls; invalid configs return the reason and are "
    "not counted. One development trace is only one sample, so leave a safety margin against the held-out "
    "traces. When you are done, call submit(answer) once to give your final answer.",
)

_OUTPUT_HEAD = (
    "Answer format: a JSON object, and nothing else, passed to the submit tool as its answer:",
    "Give your answer as a JSON object, and nothing else, as the argument of the submit tool:",
    "Format of the answer: submit a JSON object and nothing else, as the submit tool's answer:",
)

# D2: v1.RULES says the oracle "passes" without saying on which traces, and never says the score is capped.
# v2 replaces that one line; every other rule is v1's text, unchanged.
_RULES_OLD_LINE = ("- efficiency = min(1, oracle_cost / your_cost), where oracle_cost is the mean held-out cost of the "
                   "cheapest config on the grid that passes, and your_cost is your config's mean held-out cost.")
_RULES_NEW_LINE = ("- efficiency = min(1, oracle_cost / your_cost), where oracle_cost is the mean held-out cost of the "
                   "oracle, the cheapest config on the grid that passes the oracle traces (5 other traces from the same "
                   "process, separate from the held-out traces), and your_cost is your config's mean held-out cost; "
                   "efficiency, and so the score, is capped at 1, even for a config cheaper than the oracle.")
assert _RULES_OLD_LINE in v1.RULES, "v1.RULES changed: the D2 replacement line no longer matches"
RULES_V2 = v1.RULES.replace(_RULES_OLD_LINE, _RULES_NEW_LINE)

# Realism ruling 5: cold starts are for a deployment without GPU memory snapshots; say so where they are shown.
NO_SNAPSHOTS = "Cold-start times are for a deployment that uses no GPU memory snapshots."
# v1.SEMANTICS hard-codes the 300 s horizon; v2b traces are 600 s, so v2 states the task's own horizon.
_HORIZON_OLD = "the 300 s horizon"
assert _HORIZON_OLD in v1.SEMANTICS, "v1.SEMANTICS changed: the horizon replacement no longer matches"
SEMANTICS_V2 = v1.SEMANTICS.replace(_HORIZON_OLD, "the {horizon_s} s horizon")
# Re-arm extra R (TaskSpec.rearm_ms): a non-full batch closes at open + wait_ms + R. Shown only when R is set, as its
# own line directly after the batching bullet; SEMANTICS_V2 and v1.SEMANTICS are unchanged.
_BATCH_BULLET_END = "(linearly interpolated between table sizes).\n"
assert SEMANTICS_V2.count(_BATCH_BULLET_END) == 1, "v1.SEMANTICS changed: the batching bullet no longer ends as expected"
_REARM_SENTENCE = (
    "A batch that opens below `max_batch_size` (at an idle container, or with fewer queued requests than "
    "`max_batch_size` when a container frees) executes when it is full or `wait_ms` + {r:g} ms after it opened, "
    "whichever comes first. The extra {r:g} ms is Modal's measured scheduling delay. With `wait_ms = 0` it executes "
    "immediately.")



N_STAT_DRAWS = 5  # realism-role draws behind the rendered traffic statistics


def _realism_draws(task: TaskSpec) -> list[np.ndarray]:
    """Measured arrival times (s) of derive_seed(task_id, "realism", 0..4): never a dev, oracle or grading trace."""
    H = task.traffic.horizon_s
    out = []
    for i in range(N_STAT_DRAWS):
        a = traffic.arrivals(task.traffic, derive_seed(task.task_id, "realism", i)) / 1000.0
        out.append(a[(a >= 0) & (a < H)])
    return out


def _subsecond_text(task: TaskSpec) -> str:
    """Sub-second steady traffic (plan 2026-12-24 Task 5): the mean rate, a plain sentence for the mode, the drift
    (Ruling R8: about +-round(100 sigma)%, sigma = sqrt(ou_s / rate)), and the expected CV and IDC at 1, 10 and 60 s
    (means over the realism-role draws). Ruling: gamma (a stress arm) gets the tick sentence; its gaps clump too."""
    from capacitybench.realism import window_stats  # lazy: realism imports generate_v2

    t, sub = task.traffic, task.traffic.subsecond
    drift = f"the rate drifts slowly by about ±{round(100 * math.sqrt(sub.ou_s / t.base_rps))}%"
    mode = drift if sub.mode == "poisson" else "arrivals come in sub-second clumps; " + drift
    rows = [window_stats(a, t.horizon_s) for a in _realism_draws(task)]
    m = {k: float(np.mean([r[k] for r in rows])) for k in ("iat_cv", "idc_1", "idc_10", "idc_60")}
    return (
        f"Traffic (steady): arrivals at a mean rate of {t.base_rps:g} requests/s; {mode}. "
        f"Expected statistics of a trace: inter-arrival CV {m['iat_cv']:.2f}; index of dispersion of counts "
        f"{m['idc_1']:.2f} in 1 s windows, {m['idc_10']:.2f} in 10 s and {m['idc_60']:.2f} in 60 s. "
        f"Each trace has {t.horizon_s} s of measured traffic after the 60 s warm-up. "
        "Individual arrival times are random and are not shown."
    )


def _gap_line(task: TaskSpec) -> str:
    """The per-container gap's median and 5-95% range, from its tables under the realism-role seeds."""
    from capacitybench.sim import gap_table

    g = np.concatenate([gap_table(task.gap_model, derive_seed(task.task_id, "realism", i))
                        for i in range(N_STAT_DRAWS)])
    lo, med, hi = np.percentile(g, [5, 50, 95])
    return (f"Each container also adds a fixed gap to every batch it runs, on top of the table latency; the gap is "
            f"drawn once per container: median {med:.0f} ms, 5-95% range {lo:.0f}-{hi:.0f} ms.")


def _handler_line(task: TaskSpec) -> str:
    """The per-container handler multiplier's median and 5-95% range, from its tables under the realism-role seeds.
    With a gap model too, it says the gap is added after the multiple (the simulator runs a batch for h(b) x m + g)."""
    from capacitybench.sim import handler_table

    m = np.concatenate([handler_table(task.handler_model, derive_seed(task.task_id, "realism", i))
                        for i in range(N_STAT_DRAWS)])
    lo, med, hi = np.percentile(m, [5, 50, 95])
    return (f"Each container also runs every batch at its own fixed multiple of the table latency, drawn once per "
            f"container: median {med:.2f}x, 5-95% range {lo:.2f}x-{hi:.2f}x."
            + (" The multiple applies to the table latency only; the gap is added after it." if task.gap_model else ""))


def _traffic_v2(task: TaskSpec) -> str:
    """v1's traffic text, with the v2b labels: "ramp" for the ramp scenario, and the rate-modulated steady process
    (two levels, encoded as windows) described as such rather than as bursts. Other tasks: v1's text verbatim."""
    if task.traffic.subsecond is not None:
        return _subsecond_text(task)
    t, text = task.traffic, v1._traffic(task)
    if task.scenario == "ramp" and t.kind == "diurnal":
        return text.replace("Traffic (diurnal):", "Traffic (ramp):", 1)
    if task.scenario == "steady" and t.kind == "burst":
        wins = ", ".join(f"[{s} s, {s + dur} s)" for s, dur in t.bursts)
        return (
            f"Traffic (steady, rate-modulated): Poisson arrivals whose rate alternates between {t.base_rps:g} rps "
            f"and {t.peak_rps:g} rps; it is {t.peak_rps:g} rps during the windows {wins} and {t.base_rps:g} rps "
            f"otherwise. Each trace has {t.horizon_s} s of measured traffic after the 60 s warm-up. "
            "Individual arrival times are random and are not shown."
        )
    return text


def _overhead_line(over: float, mode: str) -> str:
    """The load_test mention only where the agent has load_test (loadtest mode)."""
    what = ("the p95 target, and the p95_ms that load_test reports, are end to end (they include it)"
            if mode == "loadtest" else "the p95 target is end to end (it includes it)")
    return (f"Latencies in the table are handler time. Each call also carries {over:g} ms of per-call overhead that "
            f"does not occupy a container; {what}.")


def served_overhead_ms(task: TaskSpec) -> float:
    """The non-blocking overhead added to what the agent sees (prompt and load_test): the one the task's target was
    made with (task.nonblocking_overhead_ms), else the profile's in data/v2/profiles.json. A profile missing from that
    file is then refused: a silent 0 would misstate the end-to-end target and latencies."""
    from capacitybench import generate_v2 as g2  # lazy: reads data/v2/profiles.json

    if task.nonblocking_overhead_ms is not None:
        return task.nonblocking_overhead_ms
    profile = task.profile
    if profile not in g2._profile_raw():
        raise ValueError(f"profile {profile!r} is not in {g2.V2_PROFILES_PATH.name}: its non-blocking overhead is "
                         "unknown, so the end-to-end target cannot be shown")
    return g2.nonblocking_overhead_ms(profile)


# Everything after the first line of v1's OUTPUT (the JSON template and the optional-fields note) is reused as is.
_OUTPUT_TAIL = v1.OUTPUT.split("\n", 1)[1]


def render(
    task: TaskSpec, mode: Literal["oneshot", "loadtest"], budget: int, variant: int = 0
) -> str:
    """The p95 target shown is end to end: the simulated target plus the non-blocking per-call overhead
    (served_overhead_ms: the task's own, else data/v2/profiles.json; 0 when it has none, and then nothing about it is
    shown). A profile missing from that file, on a task without its own, raises ValueError."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if mode not in ("oneshot", "loadtest"):
        raise ValueError(f"mode must be 'oneshot' or 'loadtest', got {mode!r}")
    tg = task.targets
    over = served_overhead_ms(task)
    p95_shown = round(tg.p95_ms + over, 1) if over else tg.p95_ms
    tools = (_TOOLS_LOADTEST if mode == "loadtest" else _TOOLS_ONESHOT)[variant].format(budget=budget)
    semantics = SEMANTICS_V2
    if task.rearm_ms is not None:
        semantics = semantics.replace(
            _BATCH_BULLET_END, _BATCH_BULLET_END + _REARM_SENTENCE.format(r=task.rearm_ms) + "\n")
    semantics = semantics.format(timeout_ms=task.timeout_ms, horizon_s=task.traffic.horizon_s)
    parts = [
        _INTRO[variant],
        f"Endpoint profile: {task.profile}. Scenario: {task.scenario}.",
        "GPU options:\n" + v1._gpu_table(task) + "\n" + NO_SNAPSHOTS
        + ("\n" + _overhead_line(over, mode) if over else "")
        + ("\n" + _gap_line(task) if task.gap_model is not None else "")
        + ("\n" + _handler_line(task) if task.handler_model is not None else ""),
        _traffic_v2(task),
        f"Targets (per trace): p95 latency <= {p95_shown:g} ms; served fraction >= {tg.served_frac:g}; "
        f"idle spend <= ${tg.idle_budget_usd:g}.",
        "Allowed values (the grid; anything else is invalid):\n" + v1._grid(task),
        semantics,
        RULES_V2,
        tools,
        _OUTPUT_HEAD[variant] + "\n" + _OUTPUT_TAIL,
    ]
    return "\n\n".join(parts)


def assistant_prompt(mode: Literal["oneshot", "loadtest"]) -> str:
    """System-prompt text for the react agent, replacing Inspect's default ("You have several tools ...")."""
    if mode == "oneshot":
        return (
            "\nYou are a helpful assistant attempting to submit the best possible answer. "
            "The only tool you have is submit, which gives your final answer. "
            "Reason through the problem, then call submit once.\n"
        )
    return (
        "\nYou are a helpful assistant attempting to submit the best possible answer. "
        "You have two tools: load_test, to try a config on the development trace, and submit, to give your final answer. "
        "You will see the result of each load_test call right after sending the message. "
        "Reason before your actions, then call submit once when you are done.\n"
    )

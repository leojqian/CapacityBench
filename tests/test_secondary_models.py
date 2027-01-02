"""Spec 14: secondary models, the effort-sweep models files, and the registered family's independence from both."""
import csv
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import v2_report as v2  # noqa: E402

REGISTERED = ["anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5", "openai-api/cbgptoss/gpt-oss-20b",
              "openai-api/cbqwen/qwen3-30b-a3b", "anthropic/claude-sonnet-5-5", "openai-api/cbgptoss120/gpt-oss-120b",
              "openai-api/cbdeepseek/deepseek-v4.1-flash"]  # the 7 of frozen-v2, unchanged by spec 14
SECONDARY = {  # model -> expected generate config (spec 14 "The lines")
    "openai/gpt-6.3-astra": dict(max_tokens=16000, temperature=None, reasoning_effort="medium"),
    "google/gemini-4-neon": dict(max_tokens=32000, temperature=1.0, reasoning_effort="high"),
    "anthropic/claude-opus-5-6": dict(max_tokens=16000, temperature=1.0, reasoning_effort="medium"),
    "openai-api/moonshot/kimi-k3.1-pro": dict(max_tokens=32000, temperature=None, reasoning_effort="max"),
}
EFFORT_FILES = {"low": ROOT / "models_v2_effort_low.txt", "high": ROOT / "models_v2_effort_high.txt"}


def _cfg(flags):
    c = v2.expected_generate_config(flags)
    return {k: c[k] for k in ("max_tokens", "temperature", "reasoning_effort")}, c


def test_registered_family_and_h5_unchanged():
    mf = v2.load_models_file(ROOT / "models_v2.txt")
    assert mf["registered"] == REGISTERED
    assert mf["h5"] == ("anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5")


def test_secondary_lines_are_explicit_and_not_registered():
    mf = v2.load_models_file(ROOT / "models_v2.txt")
    assert set(mf["models"]) == set(REGISTERED) | set(SECONDARY)
    for model, want in SECONDARY.items():
        assert model not in mf["registered"], model
        got, full = _cfg(mf["models"][model])
        assert got == want, model
        assert full["top_p"] is None and full["top_k"] is None and full["reasoning_tokens"] is None, model


def test_effort_files_differ_from_the_main_lines_only_in_effort():
    main = v2.load_models_file(ROOT / "models_v2.txt")
    for level, path in EFFORT_FILES.items():
        mf = v2.load_models_file(path)
        assert mf["registered"] == [] and set(mf["models"]) == {"anthropic/claude-opus-5-5", "openai/gpt-6.3-astra"}
        for model, flags in mf["models"].items():
            swept, base = v2.expected_generate_config(flags), v2.expected_generate_config(main["models"][model])
            assert swept["reasoning_effort"] == level and base["reasoning_effort"] == "medium", model
            assert dict(swept, reasoning_effort=None) == dict(base, reasoning_effort=None), model


def test_a_sweep_log_is_refused_by_the_main_file_and_accepted_by_its_own():
    main = v2.load_models_file(ROOT / "models_v2.txt")
    for level, path in EFFORT_FILES.items():
        own = v2.load_models_file(path)
        opus = {"max_connections": 16, "max_tokens": 16000, "temperature": 1.0, "reasoning_effort": level}
        astra = {"max_tokens": 16000, "reasoning_effort": level}
        for model, cfg in (("anthropic/claude-opus-5-5", opus), ("openai/gpt-6.3-astra", astra)):
            assert v2.generate_config_refusal("s.eval", model, cfg, own) is None, (level, model)
            why = v2.generate_config_refusal("s.eval", model, cfg, main)
            assert why and "reasoning_effort" in why and f"'{level}'" in why, (level, model)
        # a main-run (medium) log cannot be passed off as a sweep log either
        assert "reasoning_effort" in v2.generate_config_refusal(
            "m.eval", "anthropic/claude-opus-5-5", dict(opus, reasoning_effort="medium"), own)


def _records(models, ids, seed):
    rng = np.random.default_rng(seed)
    out = []
    for j, m in enumerate(models):
        for mode in ("oneshot", "loadtest"):
            for t in ids:
                for e in (1, 2, 3):
                    s = float(np.clip(rng.normal(0.35 + 0.05 * j, 0.25), 0, 1))
                    out.append(dict(model=m, mode=mode, task_id=t, epoch=e, score=s, passed=s > 0, valid=True,
                                    errored=False, tightness=1.0, efficiency=1.0 if s > 0 else None))
    return out


def test_registered_outputs_identical_with_and_without_secondary_logs(tmp_path, monkeypatch):
    """v2_report run end to end on the committed task set and models_v2.txt: adding a log directory of the four
    secondary models changes only the secondary table, the admission table and the report's secondary-model line."""
    import json
    from capacitybench import generate_v2
    monkeypatch.setattr(generate_v2, "REPLICATES", 3)  # the committed scored set was drawn at R = 3
    monkeypatch.setattr(v2, "check_logs", lambda *a, **k: [])
    monkeypatch.setattr(v2, "load_token_rows", lambda *a, **k: [])
    monkeypatch.setattr(v2.slack, "slack_rows", lambda recs, tasks, workers=1: [
        dict(model=r["model"], mode=r["mode"], task_id=r["task_id"], epoch=r["epoch"], efficiency=r["efficiency"],
             passed=r["passed"], slack_ms=None) for r in recs])
    ids = [json.loads(ln)["task_id"] for ln in (ROOT / "data/v2/tasks.jsonl").read_text().splitlines() if ln.strip()]
    by_dir = {"logs-v2": _records(REGISTERED, ids, 0), "logs-v2-secondary": _records(sorted(SECONDARY), ids, 1)}
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(
        load_samples=lambda d, skipped_logs=None, **k: [dict(r) for r in by_dir[d]]))
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps(dict(task_id=t, slot_index=400 + i, attempt=0, accepted=True)) + "\n"
                           for i, t in enumerate(ids)))
    outs = {}
    for name, dirs in (("reg", ["logs-v2"]), ("both", ["logs-v2", "logs-v2-secondary"])):
        outs[name] = tmp_path / name
        assert v2.main(dirs + ["--slots", str(log), "--tasks", str(ROOT / "data/v2/tasks.jsonl"),
                               "--out", str(outs[name]), "--reps", "20", "--workers", "1"]) == 0
    differ = {"secondary_models.csv", "admission.csv", "report_output.txt"}
    files = sorted(p.name for p in outs["reg"].iterdir())
    assert files == sorted(p.name for p in outs["both"].iterdir()) and "maxt.csv" in files
    for f in files:
        if f not in differ:
            assert (outs["reg"] / f).read_bytes() == (outs["both"] / f).read_bytes(), f
    a, b = ((outs[n] / "report_output.txt").read_text().splitlines() for n in ("reg", "both"))
    changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(a) == len(b) and len(changed) == 1 and "secondary models" in a[changed[0]]
    assert b[changed[0]].endswith(", ".join(sorted(SECONDARY)))
    sec = list(csv.DictReader(open(outs["both"] / "secondary_models.csv")))
    assert {(r["model"], r["mode"]) for r in sec} == {(m, md) for m in SECONDARY for md in ("oneshot", "loadtest")}
    assert list(csv.DictReader(open(outs["reg"] / "secondary_models.csv"))) == []
    fam = {r["model"] for r in csv.DictReader(open(outs["both"] / "summary.csv"))}
    assert not fam & set(SECONDARY)


@pytest.mark.parametrize("path", [ROOT / "models_v2.txt", *EFFORT_FILES.values()])
def test_models_files_split_like_run_all(path):
    """run_all.sh splits each line on whitespace with no quote handling: no flag value may contain a space."""
    for line in path.read_text().splitlines():
        t = line.split()
        if t and not t[0].startswith("#"):
            assert all(f.startswith("--") for f in t[1::2]) and len(t) % 2 == 1, line


# The scored run's three run_all.sh invocations (spec 14, "Scored-run invocation"), as MODELS_FILTER regexes:
# the registered lines and the lock-environment secondary lines from the lock environment, Gemini from its own.
REG_FILTER = r"^(anthropic/claude-(opus|haiku|sonnet)-5-5|openai-api/(cbgptoss|cbgptoss120|cbqwen|cbdeepseek)/.+)$"
SEC_FILTER = r"^(openai/gpt-6\.3-astra|anthropic/claude-opus-5-6|openai-api/moonshot/kimi-k3\.1-pro)$"
GEM_FILTER = r"^google/gemini-4-neon$"
SPEC14_NEW = {"google/gemini-4-neon", "anthropic/claude-opus-5-6", "openai-api/moonshot/kimi-k3.1-pro"}


def test_scored_run_filters_split_the_models_file_into_registered_and_secondary():
    """run_all.sh launches a line when `grep -E "$MODELS_FILTER"` matches its model string. The registered filter
    must select exactly the REGISTERED lines, the lock-environment filter the secondary lines other than Gemini, and
    the Gemini filter Gemini alone, with no line in two of them, and the spec must quote all three verbatim."""
    import re
    models = list(v2.load_models_file(ROOT / "models_v2.txt")["models"])
    reg = [m for m in models if re.search(REG_FILTER, m)]
    sec = [m for m in models if re.search(SEC_FILTER, m)]
    gem = [m for m in models if re.search(GEM_FILTER, m)]
    assert reg == REGISTERED and gem == ["google/gemini-4-neon"]
    assert set(sec) == set(SECONDARY) - {"google/gemini-4-neon"}
    assert len(reg) + len(sec) + len(gem) == len(set(reg) | set(sec) | set(gem)) == len(models)
    spec = (ROOT / "docs/tasks/14-secondary-models.md").read_text()
    for f in (REG_FILTER, SEC_FILTER, GEM_FILTER):
        assert f"MODELS_FILTER='{f}'" in spec, f


ATTEMPT_TIMEOUT = {"google/gemini-4-neon": "900", "anthropic/claude-opus-5-6": "600",
                   "openai-api/moonshot/kimi-k3.1-pro": "2700", "anthropic/claude-opus-5-5": "600",
                   "openai/gpt-6.3-astra": "900"}  # spec 14 "The lines": >= 2x a full-budget call at pilot speed


def test_attempt_timeout_only_on_spec14_and_sweep_lines():
    """Spec 14's lines end with `--attempt-timeout N --max-retries 10`: the first cuts one stalled API attempt and
    retries it (Inspect's `--timeout` is a total retry budget checked between attempts, so it cannot); the second
    bounds those retries, which Inspect otherwise never stops. No frozen-v2.1 line carries any of these flags, and
    none is a generate-config field v2_report checks."""
    mf = v2.load_models_file(ROOT / "models_v2.txt")["models"]
    for model, flags in mf.items():
        assert "--timeout" not in flags, model
        if model in SPEC14_NEW:
            assert flags[-4:] == ["--attempt-timeout", ATTEMPT_TIMEOUT[model], "--max-retries", "10"], model
        else:
            assert "--attempt-timeout" not in flags and "--max-retries" not in flags, model
    for path in EFFORT_FILES.values():
        for model, flags in v2.load_models_file(path)["models"].items():
            assert "--timeout" not in flags, model
            assert flags[-4:] == ["--attempt-timeout", ATTEMPT_TIMEOUT[model], "--max-retries", "10"], model
    cfg = v2.expected_generate_config(["--attempt-timeout", "600", "--timeout", "600", "--max-retries", "10"])
    assert not {"attempt_timeout", "timeout", "max_retries"} & set(cfg) and set(cfg.values()) == {None}


def test_secondary_logs_have_their_own_dir_so_sensitivity_sees_only_registered_models():
    """Spec 14 "What the registered analyses see": sensitivity.py (V2's registered command) re-grades every model
    in its logs directory and checks an order over the models that have scores, so the secondary invocations write
    to logs-v2-secondary and the registered one to logs-v2. Its printed order *label* still lists every
    models-file line (astra's since frozen-v2): disclosed, not fixable without editing the frozen script."""
    import sensitivity
    spec = (ROOT / "docs/tasks/14-secondary-models.md").read_text()
    assert f"MODELS_FILTER='{REG_FILTER}' \\\n  LOG_DIR=logs-v2 EPOCHS=3" in spec
    assert f"MODELS_FILTER='{SEC_FILTER}' \\\n  LOG_DIR=logs-v2-secondary EPOCHS=3" in spec
    assert f"MODELS_FILTER='{GEM_FILTER}' \\\n  LOG_DIR=logs-v2-secondary EPOCHS=3" in spec
    order, h5 = sensitivity.load_models_file(ROOT / "models_v2.txt")
    assert len(order) == 11 and set(order) == set(REGISTERED) | set(SECONDARY)  # the label: every line
    assert h5 == ("anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5")

    def rows(models):
        return [dict(block="pre-registered", mode="oneshot", delta_ms=45.0, model=m, mean_score=1.0 - i / 20)
                for i, m in enumerate(models)]
    ok, got = sensitivity.order_holds(rows(REGISTERED), "oneshot", 45.0, order)  # logs-v2 after the split
    assert ok and got == REGISTERED
    _, got = sensitivity.order_holds(rows(REGISTERED + ["google/gemini-4-neon"]), "oneshot", 45.0, order)
    assert "google/gemini-4-neon" in got  # why secondary logs must not be in logs-v2

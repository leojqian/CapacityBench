"""Offline sizing of the B1.8a FIFO-consistency rule (prerequisites Task 4): the committed sizing, read by specs."""
import json
import os
from pathlib import Path

import pytest

from analysis import fifo_rule_sizing as F
from modal_profiling import specs as S
from modal_profiling import validate as V
from tests.jsoncmp import assert_json_close

ROOT = Path(__file__).resolve().parent.parent
SIZING = ROOT / "data" / "v2" / "fifo_rule_sizing.json"


def _doc():
    return json.loads(SIZING.read_text())


def test_specs_read_the_sized_constants():
    chosen = _doc()["chosen"]
    assert S.B18A_FIFO_TAU_MS == chosen["tau_ms"] and S.B18A_FIFO_PMAX == chosen["p_max"]
    assert isinstance(S.B18A_FIFO_TAU_MS, float) and isinstance(S.B18A_FIFO_PMAX, float)
    src = (ROOT / "modal_profiling" / "specs.py").read_text()
    assert "import json" in src and "from analysis" not in src and "import analysis" not in src  # a plain json.load


def test_specs_fall_back_to_none_without_the_sizing_file(tmp_path):
    """Inside the Modal image only specs.py and validate.py are mounted: importing specs must not need the JSON."""
    import shutil
    import subprocess
    import sys

    shutil.copy(ROOT / "modal_profiling" / "specs.py", tmp_path / "specs.py")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", "import specs; print(specs.B18A_FIFO_TAU_MS, specs.B18A_FIFO_PMAX)"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["None", "None"]


def test_stored_runs_are_the_four_120s_runs():
    runs = F.stored_runs()
    assert [(r["gpu"], r["load"]) for r in runs] == [("T4", 0.5), ("T4", 0.8), ("L4", 0.5), ("L4", 0.8)]
    assert [r["run"] for r in runs] == [1, 2, 3, 4] and all(r["duration_s"] == 120.0 for r in runs)


def test_existing_runs_pass():
    """Check (f): none of the four stored 120 s runs is excluded at the sized tau and p_max."""
    for r in F.stored_runs():
        res = V.fifo_consistency(r["arrivals"], r["batches"], tau_ms=S.B18A_FIFO_TAU_MS, p_max=S.B18A_FIFO_PMAX)
        assert not res["excluded"], (r["run"], res)
    f = _doc()["f_confirm"]
    assert f["all_pass"] and [x["excluded"] for x in f["runs"]] == [False] * 4


def test_sizing_records_its_seed_key_and_the_registered_constraints():
    doc = _doc()
    assert doc["inputs"]["seed_source"] == 'derive_seed("fifo_rule_sizing", "stability", i)'
    c, chosen = doc["c_thresholds"], doc["chosen"]
    row = c["by_tau"][str(chosen["tau_ms"])]
    assert chosen["p_max"] >= 3 * row["upper_95"] - 1e-12  # check (c): p_max at least 3x the pooled 95% upper bound
    assert chosen["delta_max_ppm"] == 100.0
    a = {x["run"]: x for x in doc["a_reconcile"]["runs"]}
    assert a[3]["halves_disjoint_unfitted"] and a[4]["halves_disjoint_unfitted"]
    assert a[3]["reconciled"] and a[4]["reconciled"]


@pytest.mark.skipif(not os.environ.get("CB_SLOW"), reason="the full build takes about 85 s (ruling 4): CB_SLOW=1")
def test_build_regenerates_committed_json():
    assert F.dumps(F.build()) == SIZING.read_text()


def test_build_regenerates_the_sections_that_do_not_resample():
    """(a), (b), (c) and (f) do not depend on the bootstrap or injection counts: a tiny build reproduces them (floats to
    1e-9), and two tiny builds are identical (seeded)."""
    small = json.loads(F.dumps(F.build(n_boot=2, n_power=2)))
    doc = _doc()
    for key in ("a_reconcile", "b_windows", "c_thresholds"):
        assert_json_close(small[key], doc[key], key)
    assert_json_close(small["f_confirm"]["runs"], doc["f_confirm"]["runs"], "f_confirm.runs")
    assert_json_close(small["chosen"], doc["chosen"], "chosen")
    assert F.dumps(F.build(n_boot=2, n_power=2)) == F.dumps(small)


@pytest.mark.parametrize("kind", ["swap", "move"])
def test_inject_changes_only_sizes_and_keeps_the_request_count(kind):
    import numpy as np

    r = F.stored_runs()[3]
    out, ks = F.inject(r["batches"], kind, 0.01, np.random.default_rng(0))
    assert len(ks) == int(np.ceil(0.01 * len(r["batches"]) - 1e-9)) and len(set(ks) | {k + 1 for k in ks}) == 2 * len(ks)
    assert [x[:2] for x in out] == [x[:2] for x in r["batches"]] and sum(x[2] for x in out) == len(r["arrivals"])
    assert all(1 <= x[2] <= S.VALIDATION_BATCH for x in out)


def test_bootstrap_run_preserves_the_bounds_and_reaches_the_length():
    import numpy as np

    r = F.stored_runs()[2]
    fit = V.fifo_consistency(r["arrivals"], r["batches"], tau_ms=2.0, p_max=0.01)
    arr, b = F.bootstrap_run(r["arrivals"], r["batches"], fit, 600.0, 0.0, np.random.default_rng(0))
    assert arr == sorted(arr) and sum(x[2] for x in b) == len(arr) and b[-1][0] - b[0][0] >= 590.0
    res = V.fifo_consistency(arr, b, tau_ms=2.0, p_max=0.01)
    assert res["delta_ppm"] == pytest.approx(0.0, abs=2.0) and not res["excluded"]
    arr30, b30 = F.bootstrap_run(r["arrivals"], r["batches"], fit, 600.0, 30.0, np.random.default_rng(0))
    assert arr30 == arr and V.fifo_consistency(arr30, b30, tau_ms=2.0, p_max=0.01)["delta_ppm"] == pytest.approx(
        30.0, abs=2.0)
    assert V.fifo_slack_ms(arr30, b30) < V.fifo_slack_ms(arr, b)  # the unfitted slack drifts; the fitted rule does not

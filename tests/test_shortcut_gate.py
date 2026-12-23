"""The shared shortcut family and Gamma (prereg 3.1 F1-F2)."""
import math
import sys
from pathlib import Path

from capacitybench import shortcut_gate as sg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import v2_report as v2  # noqa: E402


def test_v2_report_uses_the_shared_definitions():
    assert v2.SHORTCUT_FAMILY is sg.SHORTCUT_FAMILY and v2.GATE_LIMIT == sg.GATE_LIMIT == 0.60
    assert sg.MEMBERS == ("naive", "over_provision", "heuristic", "random_uniform", "fixed_template", "reference_rule",
                          "template_probe", "template_probe_long", "constant_loco")


def test_gamma_is_max_set_mean_and_argmax():
    s = {"a": {"t0": 0.2, "t1": 0.4}, "b": {"t0": 0.9, "t1": 0.1}, "c": {"t0": 0.5, "t1": 0.6}}
    g, f = sg.gamma_of(s, ["t0", "t1"])
    assert math.isclose(g, 0.55) and f == "c"
    assert sg.family_means(s, ["t0", "t1"]) == {"a": 0.30000000000000004, "b": 0.5, "c": 0.55}
    assert math.isnan(sg.gamma_of({}, ["t0"])[0])


def test_missing_member_blocks_a_pass_and_limit_is_inclusive():
    assert sg.gate_passes(0.60, {}) and not sg.gate_passes(0.6001, {})
    assert not sg.gate_passes(0.1, {"constant_loco": "no slots"}) and not sg.gate_passes(float("nan"), {})


def test_cell_map_provenance():
    assert sg.cell_map_problem(["a", "b"], {"a": 0, "b": 47}, 48) is None
    assert "no cell map" in sg.cell_map_problem(["a"], None, 48)
    assert "does not cover 1 of 2" in sg.cell_map_problem(["a", "b"], {"a": 0}, 48)
    assert "does not cover 1 of 2" in sg.cell_map_problem(["a", "b"], {"a": 0, "b": 48}, 48)  # stale 200/24-style index

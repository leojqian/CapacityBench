"""Normalised score (N1-N2), net wins (W1-W2) and the shortcut-family gate (F1-F5) in analysis/v2_report.py."""
import csv
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("v2_report", ROOT / "analysis" / "v2_report.py")
v2 = importlib.util.module_from_spec(_spec)
sys.modules["v2_report"] = v2
_spec.loader.exec_module(v2)

OWN = {f"t{i}": f"s{i}" for i in range(4)}
REF = {"t0": 0.0, "t1": 0.5, "t2": 1.0, "t3": 0.5}
AGENT = {"t0": [1.0, 1.0, 1.0], "t1": [0.5, 0.5, 0.5], "t2": [1.0, 0.0, 1.0], "t3": [1.0, 1.0, 1.0]}


def _recs(model, mode, ep: dict):
    return [dict(model=model, mode=mode, task_id=t, epoch=e + 1, score=s, passed=s > 0, valid=True, errored=False,
                 tightness=1.0, efficiency=1.0) for t, xs in ep.items() for e, s in enumerate(xs)]


def _base(name, scores: dict):
    return [dict(model=f"baseline:{name}", mode="n/a", task_id=t, epoch=0, score=s) for t, s in scores.items()]


# ------------------------------------------------------------------ N1 / N2

def test_epoch_scores_in_epoch_order():
    recs = _recs("m", "oneshot", {"t0": [0.1, 0.2, 0.3]})[::-1] + _recs("m", "loadtest", {"t0": [0.9]})
    assert v2.epoch_scores(recs, "m", "oneshot") == {"t0": [0.1, 0.2, 0.3]}


def test_g_is_a_ratio_of_sums_with_bound_headroom_and_linearised_se():
    g = v2.g_ratio(AGENT, REF, OWN)
    # d = (1, 0, -1/3, 1/2), D = sum(1 - s_R) = 2
    assert g["n_tasks"] == 4 and g["D"] == pytest.approx(2.0) and g["S_R"] == pytest.approx(0.5)
    assert g["G"] == pytest.approx((7 / 6) / 2)
    assert g["lower_bound"] == pytest.approx(-1.0) and g["unstable"] is False
    m, lo, hi, _p, _g = v2._cluster_t({t: np.mean(AGENT[t]) - REF[t] for t in REF}, OWN)
    assert (g["ci_lo"], g["ci_hi"]) == pytest.approx((lo * 4 / 2, hi * 4 / 2)) and m * 2 == pytest.approx(g["G"])
    # linearised SE: e_c = n_c - G d_c, V = (C/(C-1)) sum e_c^2 / D^2; sum e^2 = 238/576
    se = math.sqrt((4 / 3) * (238 / 576) / 4)
    crit = v2.t_crit(3)
    assert (g["lin_lo"], g["lin_hi"]) == pytest.approx((7 / 12 - crit * se, 7 / 12 + crit * se))
    # headroom-only G: t2 (s_R = 1) excluded; the agent loses 1 of its 3 epochs there
    assert g["G_headroom"] == pytest.approx(1.5 / 2) and g["n_excluded"] == 1
    assert g["loss_rate_excluded"] == pytest.approx(1 / 3)


def test_g_keeps_values_below_the_reference_and_flags_a_small_denominator():
    ref = {f"t{i}": 0.95 for i in range(4)}
    g = v2.g_ratio({t: [0.0] * 3 for t in ref}, ref, OWN)
    assert g["G"] == pytest.approx(-0.95 / 0.05) == g["lower_bound"]  # not floored at 0
    assert g["unstable"] is True
    assert math.isnan(v2.g_ratio({t: [1.0] for t in ref}, {t: 1.0 for t in ref}, OWN)["G"])  # D = 0


# ------------------------------------------------------------------ W1

def test_net_wins_counts_epochs_ties_and_strata():
    w = v2.net_wins(AGENT, REF, OWN)
    assert w["omega"] == pytest.approx({"t0": 1.0, "t1": 0.0, "t2": -1 / 3, "t3": 1.0})
    assert w["NW"] == pytest.approx(5 / 12) and w["PoI"] == pytest.approx((1 + 5 / 12) / 2)
    assert (w["W"], w["T"], w["L"]) == pytest.approx((6 / 12, 5 / 12, 1 / 12))
    s = w["strata"]
    assert s["fail"] == pytest.approx((1, 1.0, 0.0, 0.0))
    assert s["partial"] == pytest.approx((2, 0.5, 0.5, 0.0))
    assert s["optimal"] == pytest.approx((1, 0.0, 2 / 3, 1 / 3))
    assert w["n_nonzero_cells"] == 3
    m, lo, hi, _p, _g = v2._cluster_t(w["omega"], OWN)
    assert (w["ci_lo"], w["ci_hi"]) == pytest.approx((lo, hi))
    assert (w["poi_lo"], w["poi_hi"]) == pytest.approx(((1 + lo) / 2, (1 + hi) / 2))


def test_net_wins_tie_tolerance_is_1e9():
    w = v2.net_wins({"t0": [0.5 + 5e-10, 0.5 + 2e-9, 0.5 - 2e-9]}, {"t0": 0.5}, {})
    assert (w["W"], w["T"], w["L"]) == pytest.approx((1 / 3, 1 / 3, 1 / 3)) and w["NW"] == pytest.approx(0.0)


def test_lattice_sign_flip_equals_registered_sign_flip():
    rng = np.random.default_rng(4)
    for g, sizes in ((48, 2), (10, 1), (9, 2)):
        om = {f"c{c}_{k}": float(rng.integers(-3, 4)) / 3 for c in range(g) for k in range(sizes)}
        om.update({f"c{c}_0": 0.0 for c in range(0, g, 5)})
        cl = {t: t.split("_")[0] for t in om}
        assert v2.lattice_sign_flip_p(om, cl) == pytest.approx(v2.sign_flip_p(om, cl), rel=1e-12, abs=1e-15), g
    odd = {"a": 0.123, "b": -0.4, "c": 0.9}  # off the lattice: falls back to sign_flip_p
    assert v2.lattice_sign_flip_p(odd, {}) == v2.sign_flip_p(odd, {})


# ------------------------------------------------------------------ W2 (Family 2, serial gate)

def _w(nw, p, nz=10):
    return dict(NW=nw, p=p, n_nonzero_cells=nz, ci_lo=nw - 0.1, ci_hi=nw + 0.1, poi_lo=0.5, poi_hi=0.6, n_tasks=96)


def test_family2_is_not_tested_when_the_gate_is_closed():
    L = v2.family2_block({"W3": _w(0.2, 0.01), "W4": _w(0.1, 0.04)}, gate_open=False, gate_note="V5 not rejected")
    text = "\n".join(L)
    assert L[0].startswith("Family 2 (net wins; serial gate: tested only if V3, V4 and V5 are all rejected")
    assert "W3: not tested (gate closed: V5 not rejected)" in text and "Holm p=" not in text


def test_family2_holm_and_minimum_support():
    text = "\n".join(v2.family2_block({"W3": _w(0.2, 0.01), "W4": _w(0.1, 0.04)}, gate_open=True))
    assert "W3: NW=+0.200" in text and "raw p=0.0100" in text and "Holm p=0.0200" in text
    assert "W4: NW=+0.100" in text and "Holm p=0.0400" in text and text.count("verdict=confirmed") == 2
    assert "not the basis of the verdict" in text
    text = "\n".join(v2.family2_block({"W3": _w(0.2, 0.01), "W4": _w(0.3, 0.001, nz=5)}, gate_open=True))
    assert "W4: NW=+0.300" in text and "raw p=1.0000 (minimum support: 5 non-zero cells < 7)" in text
    assert "W3: NW=+0.200 " in text and "Holm p=0.0200" in text
    text = "\n".join(v2.family2_block({"W3": _w(0.2, 0.01), "W4": None}, gate_open=True))
    assert "WARNING: family 2 incomplete (missing input: W4)" in text and "verdict=confirmed" not in text


def _gate_fixture(opus_lt, opus_os, haiku_os):
    opus, haiku = v2.report.DEFAULT_H5
    clusters, recs, base = {}, [], []
    for c in range(8):
        t = f"c{c}"
        clusters[t] = f"s{c}"
        recs += _recs(opus, "loadtest", {t: [opus_lt] * 3}) + _recs(opus, "oneshot", {t: [opus_os] * 3})
        recs += _recs(haiku, "oneshot", {t: [haiku_os] * 3})
        for arm in ("plan_probe", "queueing_v2", "template_probe", "fixed_template"):
            base += _base(arm, {t: 0.0})
    return recs, base, clusters


def test_build_headlines_opens_family2_only_when_v3_v4_v5_all_reject():
    recs, base, clusters = _gate_fixture(1.0, 1.0, 0.0)
    out = v2.build_headlines(recs, base, [], clusters, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
    text = "\n".join(out["lines"])
    assert text.count("verdict=confirmed") >= 3 + 2  # V3-V5, then W3 and W4
    (w3,) = [x for x in out["lines"] if x.strip().startswith("W3:")]
    assert "NW=+1.000" in w3 and f"raw p={2.0 ** -7:.4f}" in w3  # 8 clusters, all wins: exact sign flip
    recs, base, clusters = _gate_fixture(1.0, 1.0, 1.0)  # V5: Opus = Haiku, not rejected
    out = v2.build_headlines(recs, base, [], clusters, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
    (w3,) = [x for x in out["lines"] if x.strip().startswith("W3:")]
    assert "not tested (gate closed" in w3 and "V5" in w3


def test_v3_and_v4_lines_carry_g_as_their_effect_size():
    recs, base, clusters = _gate_fixture(0.75, 0.5, 0.0)
    base = [dict(b, score=0.5) if b["model"] == "baseline:queueing_v2" else b for b in base]
    out = v2.build_headlines(recs, base, [], clusters, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
    opus = v2.report.DEFAULT_H5[0]
    (v3,) = [x for x in out["lines"] if x.startswith(f"V3 {opus} loadtest - ")]
    assert "effect size G_plan_probe=+0.750" in v3 and "D=8.00" in v3  # diff 0.75 x 8/8
    (v4,) = [x for x in out["lines"] if x.startswith(f"V4 {opus} oneshot - queueing_v2")]
    assert "effect size G_queueing_v2=+0.000" in v4 and "D=4.00" in v4  # diff 0 x 8/4
    rows = out["normalised"]
    assert {(r["model"], r["mode"], r["reference"]) for r in rows} >= {(opus, "loadtest", "template_probe"),
                                                                     (opus, "oneshot", "fixed_template")}
    tns = [r for r in rows if r["model"] == opus and r["mode"] == "oneshot" and r["reference"] == "fixed_template"][0]
    assert "T_oneshot" in tns["role"] and tns["G"] == pytest.approx(0.5)
    assert any(r["reference"] == "queueing_v2" for r in out["net_wins"])


# ------------------------------------------------------------------ F1-F4

def _task(**scores):
    b = {k: {"score": v} for k, v in scores.items() if k != "random"}
    if "random" in scores:
        b["random"] = {"mean_score": scores["random"], "pass_rate": 0.0, "n": 20}
    return SimpleNamespace(baselines=b)


def test_taskfile_scores_read_the_zero_call_baselines():
    tasks = {"t0": _task(naive=0.0, over=0.2, heuristic=0.5, random=0.1), "t1": _task(naive=1.0, over=0.0, heuristic=0.0)}
    s = v2.taskfile_scores(tasks)
    assert s["naive"] == {"t0": 0.0, "t1": 1.0} and s["random"] == {"t0": 0.1}
    assert s["over"] == {"t0": 0.2, "t1": 0.0}


def test_resolve_family_sources_and_skips():
    ids = ["t0", "t1"]
    task_refs = {"naive": {"t0": 0.0, "t1": 0.0}, "over": {"t0": 0.1, "t1": 0.1}, "heuristic": {"t0": 0.2, "t1": 0.2},
                 "random": {"t0": 0.3}}
    base = (_base("fixed_template", {"t0": 0.4, "t1": 0.4}) + _base("template_probe", {"t0": 0.7, "t1": 0.9}))
    scores, sources, missing = v2.resolve_family(base, task_refs, ids)
    assert set(scores) == {"naive", "over_provision", "heuristic", "fixed_template", "template_probe"}
    assert "random_uniform" in missing and "covers 1 of 2 tasks" in missing["random_uniform"]
    assert "not in the baselines CSV" in missing["reference_rule"] and "template_probe_long" in missing
    assert "task file" in sources["naive"] and "constant_loco" in missing
    s3, src3, _m = v2.resolve_family(base + _base("constant_loco", {"t0": 0.6, "t1": 0.6}), task_refs, ids)
    assert s3["constant_loco"] == {"t0": 0.6, "t1": 0.6} and "constant_loco" in src3["constant_loco"]


def _cell_tasks(tiny_task_with_oracle):
    """8 tasks in 4 v2b cells (oracle min_containers per task below). Leave-cell-out under this map, under a stale
    map that merges cells j and j + 2 (as 200/24 merges j and j + 24), and leave-one-task-out all differ."""
    t0 = tiny_task_with_oracle
    tasks, cells = {}, {}
    for i, mc in enumerate((0, 0, 0, 1, 0, 1, 1, 1)):
        c, k = divmod(i, 2)
        tid = f"v2b-x{c}-k{k}"
        o = t0.oracle.model_copy(update={"config": t0.oracle.config.model_copy(update={"min_containers": mc})})
        tasks[tid] = t0.model_copy(update={"task_id": tid, "oracle": o})
        cells[tid] = c
    return tasks, cells


def _constant_rows(tasks, slots):
    import json
    from capacitybench import analytic
    others = list(tasks.values())
    return [dict(model="baseline:constant", mode="n/a", task_id=t, epoch=0, score=0.5,
                 config=json.dumps(analytic.constant_guess(tasks[t], others, slots).model_dump())) for t in tasks]


def test_constant_counts_as_constant_loco_only_under_the_v2b_cell_map(tiny_task_with_oracle):
    tasks, cells = _cell_tasks(tiny_task_with_oracle)
    stale = {t: c % 2 for t, c in cells.items()}
    rows = _constant_rows(tasks, cells)
    assert rows != _constant_rows(tasks, stale) and rows != _constant_rows(tasks, None)  # the fixture separates them
    ids = sorted(tasks)
    s, src, miss = v2.resolve_family(_constant_rows(tasks, cells), {}, ids, tasks=tasks, cells=cells)
    assert "constant_loco" in s and "leave-cell-out" in src["constant_loco"]
    for bad in (stale, None):  # a 200/24-style map, and no --slots at all (leave-one-task-out)
        _s, _src, miss = v2.resolve_family(_constant_rows(tasks, bad), {}, ids, tasks=tasks, cells=cells)
        assert "constant_loco" not in _s and "base 400 / 48 cells" in miss["constant_loco"]
    _s, _src, miss = v2.resolve_family(_constant_rows(tasks, cells), {}, ids)  # no task specs: cannot verify
    assert "constant_loco" not in _s and "cannot verify" in miss["constant_loco"]


def test_gate_takes_the_max_and_redoes_it_inside_each_bootstrap_replicate():
    ids = [f"c{c}_{k}" for c in range(8) for k in range(2)]
    cl = {t: t.split("_")[0] for t in ids}
    a = {t: (0.9 if int(t[1]) < 4 else 0.1) for t in ids}  # strong on cells 0-3
    b = {t: (0.1 if int(t[1]) < 4 else 0.9) for t in ids}  # strong on cells 4-7: same mean
    g = v2.gate_report({"A": a, "B": b}, {}, cl, ids, reps=2000, seed=0)
    assert g["gamma"] == pytest.approx(0.5) and g["fstar"] in ("A", "B") and g["vbs"] == pytest.approx(0.9)
    ga = v2.gate_report({"A": a}, {}, cl, ids, reps=2000, seed=0)
    gb = v2.gate_report({"B": b}, {}, cl, ids, reps=2000, seed=0)
    assert g["ci"][0] > max(ga["ci"][0], gb["ci"][0])  # the max is taken per replicate, not after
    assert v2.gate_report({"A": a, "B": b}, {}, cl, ids, reps=2000, seed=0)["ci"] == g["ci"]  # seeded
    text = "\n".join(g["lines"])
    assert "no member of this pre-registered family exceeds 0.60" in text and "GATE FAILED" not in text


def test_gate_failure_and_incomplete_family_are_disclosed():
    ids = [f"t{i}" for i in range(4)]
    cl = {t: t for t in ids}
    g = v2.gate_report({"template_probe": {t: 0.75 for t in ids}, "naive": {t: 0.0 for t in ids}},
                       {"template_probe_long": "not in the baselines CSV"}, cl, ids, reps=200)
    text = "\n".join(g["lines"])
    assert "GATE FAILED" in text and "a no-LLM shortcut (template_probe) reaches 0.750 of the oracle score on this set" in text
    assert "family incomplete" in text and "template_probe_long: skipped (not in the baselines CSV)" in text
    g2 = v2.gate_report({"naive": {t: 0.1 for t in ids}}, {"template_probe": "x"}, cl, ids, reps=200)
    t2 = "\n".join(g2["lines"])
    assert "no member of this pre-registered family exceeds 0.60" not in t2 and "family incomplete" in t2
    rows = {r["member"]: r for r in g["rows"]}
    assert rows["template_probe"]["mean_score"] == pytest.approx(0.75) and rows["template_probe"]["in_gate"] is True


def test_family_table_lists_the_ladder_and_diagnostics_outside_the_gate():
    base = _base("plan_probe", {"t0": 0.5}) + _base("sibling", {"t0": 1.0}) + _base("dev_exhaustive", {"t0": 1.0})
    base += _base("random", {"t0": 0.2})
    rows = {r["member"]: r for r in v2.outside_gate_rows(base, ["t0"])}
    assert rows["plan_probe"]["role"] == "comparator ladder" and rows["plan_probe"]["in_gate"] is False
    assert "random" not in rows and rows["random_search"]["mean_score"] == pytest.approx(0.2)
    assert rows["random_search"]["source"] == "baselines CSV: random"
    assert rows["sibling"]["role"].startswith("diagnostic") and rows["dev_exhaustive"]["role"].startswith("reference")


def test_main_writes_family_normalised_and_net_win_tables(tmp_path, monkeypatch):
    import json
    import types
    from capacitybench import generate_v2
    # the fake log below numbers the committed scored set from slot 400; it was drawn at R = 3 (AC-22 runs R = 2 too)
    monkeypatch.setattr(generate_v2, "REPLICATES", 3)
    monkeypatch.setattr(v2, "check_logs", lambda *a, **k: [])
    monkeypatch.setattr(v2, "load_token_rows", lambda *a, **k: [])
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(load_samples=lambda d, skipped_logs=None, **k: []))
    ids = [json.loads(ln)["task_id"] for ln in (ROOT / "data/v2/tasks.jsonl").read_text().splitlines() if ln.strip()]
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps(dict(task_id=t, slot_index=400 + i, attempt=0, accepted=True)) + "\n"
                           for i, t in enumerate(ids)))
    out = tmp_path / "out"
    assert v2.main(["logs-v2", "--slots", str(log), "--tasks", str(ROOT / "data/v2/tasks.jsonl"), "--out", str(out),
                    "--reps", "10"]) == 0
    fam = list(csv.DictReader(open(out / "baseline_family.csv")))
    assert {"naive", "over_provision", "heuristic", "random_uniform"} <= {r["member"] for r in fam}
    assert len({r["member"] for r in fam}) == len(fam)  # member names are unique
    assert any(r["member"] == "template_probe_long" and r["status"].startswith("skipped") for r in fam)
    text = (out / "report_output.txt").read_text()
    assert "Shortcut family (F1-F3" in text and "Gamma =" in text
    for f in ("normalised.csv", "net_wins.csv"):
        assert (out / f).exists()


def test_g_point_and_interval_agree_on_unbalanced_cells():
    """With a task missing, cells are unbalanced: G is the ratio of sums everywhere and its interval is centred on
    it, on the V3/V4 line and in normalised.csv alike."""
    opus = v2.report.DEFAULT_H5[0]
    clusters, recs, base = {}, [], []
    vals = {"c0": (1.0, 0.0), "c1": (0.6, 0.2), "c2": (0.9, 0.5), "c3": (0.3, 0.1)}
    for c, (a, b) in vals.items():
        for k in range(2):
            t = f"{c}k{k}"
            clusters[t] = c
            if t != "c0k1":  # missing: cell c0 has one task
                recs += _recs(opus, "loadtest", {t: [a - 0.1 * k] * 3})
            base += _base("plan_probe", {t: b}) + _base("template_probe", {t: 0.0})
    out = v2.build_headlines(recs, base, [], clusters, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
    row = [r for r in out["normalised"] if r["model"] == opus and r["mode"] == "loadtest"
           and r["reference"] == "plan_probe"][0]
    am = {t: float(np.mean(x)) for t, x in v2.epoch_scores(recs, opus, "loadtest").items()}
    bm = v2.report.task_means(base, "baseline:plan_probe", "n/a", "score")
    g = sum(am[t] - bm[t] for t in am) / sum(1 - bm[t] for t in am)
    assert row["G"] == pytest.approx(g) and (row["ci_lo"] + row["ci_hi"]) / 2 == pytest.approx(g)
    (v3,) = [x for x in out["lines"] if x.startswith(f"V3 {opus} loadtest - plan_probe")]
    assert f"effect size G_plan_probe={g:+.3f} [{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}]" in v3


def test_n1w1_line_prints_the_stratum_split_against_f_star():
    opus = v2.report.DEFAULT_H5[0]
    recs = _recs(opus, "oneshot", {"t0": [1.0] * 3, "t1": [0.5] * 3, "t2": [0.0, 1.0, 1.0]})
    fam = {"naive": {"t0": 0.0, "t1": 0.5, "t2": 1.0}}
    out = v2.build_headlines(recs, [], [], {}, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10,
                             family=fam, fstar="naive")
    (line,) = [x for x in out["lines"] if x.startswith(f"N1/W1 (descriptive) {opus} oneshot")]
    assert "NW vs F* (naive)=" in line
    assert "by reference status: fail (n=1) 1.000/0.000/0.000; partial (n=1) 0.000/1.000/0.000; " \
           "optimal (n=1) 0.000/0.667/0.333" in line

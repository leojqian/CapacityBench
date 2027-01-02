"""analysis/v2_amended.py and analysis/v2_robust_label.py: spec 15's amended V3 and V4 and the robustness label
(docs/tasks/15-prerun-amendments.md)."""
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


am = _load("v2_amended")
rl = _load("v2_robust_label")
V = am.V

from capacitybench import generate as gen  # noqa: E402
from capacitybench import generate_v2 as g2  # noqa: E402
from capacitybench.grade import grade  # noqa: E402
from capacitybench.schema import GapModel  # noqa: E402

OPUS, HAIKU = am.OPUS, am.HAIKU
TASKS = ROOT / "data" / "v2" / "tasks.jsonl"
SLOTS = ROOT / "data" / "v2" / "generation_log.jsonl"
BASE = ROOT / "results" / "v2" / "search_baselines.csv"
TRIV = ROOT / "results" / "v2" / "trivial_rule_baselines.csv"


def _rec(model, mode, tid, score, epoch=1):
    return dict(model=model, mode=mode, task_id=tid, epoch=epoch, score=score)


def _base(name, scores):
    return V.baseline_records([dict(task_id=t, baseline=name, rep=0, score=s) for t, s in scores.items()])


def _fixture(n_cells=12, per=2, trivial=0.30):
    """n_cells x per tasks. Opus loadtest 0.90-ish, oneshot 0.85-ish, Haiku 0.10-ish; template_probe and plan_probe
    alternate which is higher per task; queueing_v2 0.20-ish; the trivial rule at `trivial` (+ small jitter), or
    (trivial=None) Opus oneshot's score +0.05 / -0.04 in alternate cells (a mean gap of about 0)."""
    ids = [f"t{c:02d}{k}" for c in range(n_cells) for k in range(per)]
    clusters = {t: f"c{t[1:3]}" for t in ids}
    j = {t: 0.01 * (i % 7) for i, t in enumerate(ids)}
    recs = ([_rec(OPUS, "loadtest", t, 0.90 + j[t]) for t in ids] + [_rec(OPUS, "oneshot", t, 0.85 + j[t]) for t in ids]
            + [_rec(HAIKU, "oneshot", t, 0.10 + j[t] / 2) for t in ids])
    tp = {t: (0.70 if i % 2 else 0.40) + j[t] / 3 for i, t in enumerate(ids)}
    pp = {t: (0.40 if i % 2 else 0.75) + j[t] / 4 for i, t in enumerate(ids)}
    base = (_base("template_probe", tp) + _base("plan_probe", pp) + _base("queueing_v2", {t: 0.20 + j[t] / 5 for t in ids})
            + _base("trivial_rule", {t: (trivial + j[t] / 6) if trivial is not None else
                                     0.85 + j[t] + (0.05 if int(t[1:3]) % 2 else -0.04) for t in ids}))
    return ids, clusters, recs, base, tp, pp


def test_s15_per_task_max():
    assert am.per_task_max({"a": 0.2, "b": 0.9, "c": 0.5}, {"a": 0.4, "b": 0.1}) == {"a": 0.4, "b": 0.9}


def test_s15_v3_max_of_two_comparator():
    """V3's estimate is Opus loadtest minus the per-task max of the two probes: a higher bar than either probe."""
    ids, clusters, recs, base, tp, pp = _fixture()
    h = am.amended_headlines(recs, base, clusters)
    lt = {r["task_id"]: r["score"] for r in recs if r["mode"] == "loadtest"}
    want = V._cluster_t({t: lt[t] - max(tp[t], pp[t]) for t in ids}, clusters)[0]
    est, p = h["confirm"]["V3"]
    assert est == pytest.approx(want, abs=1e-12)
    for single in (tp, pp):
        assert est < V._cluster_t({t: lt[t] - single[t] for t in ids}, clusters)[0]
    assert am.point_estimates(recs, base, clusters)["V3"] == pytest.approx(est, abs=1e-12)
    assert any(x.startswith("V3 (amended)") and "max(template_probe, plan_probe)" in x for x in h["lines"])


@pytest.mark.parametrize("args,want", [
    ((0.3, 0.01, 0.2, 0.001), (0.2, 0.01)),      # both > 0: min estimate, max p
    ((-0.3, 0.01, -0.2, 0.02), (-0.2, 0.02)),    # both < 0: max estimate
    ((0.3, 0.001, -0.2, 0.001), (0.0, 0.001)),   # mixed signs: 0, so never confirmed
    ((0.0, 0.5, 0.2, 0.01), (0.0, 0.5)),
])
def test_s15_iut_entry(args, want):
    assert am.iut_entry(*args) == pytest.approx(want)


def test_s15_iut_entry_missing():
    assert all(math.isnan(x) for x in am.iut_entry(0.2, float("nan"), 0.1, 0.01))


def test_s15_v4_intersection_union():
    """V4 is confirmed only if Opus beats both queueing_v2 and the trivial rule; p = max of the two."""
    _ids, clusters, recs, base, _tp, _pp = _fixture(trivial=0.30)
    h = am.amended_headlines(recs, base, clusters)
    (eq, pq), (et, pt) = h["v4"]["queueing_v2"], h["v4"]["trivial_rule"]
    assert eq > 0 and et > 0 and h["confirm"]["V4"] == pytest.approx((min(eq, et), max(pq, pt)))
    assert h["verdicts"] == {"V3": "confirmed", "V4": "confirmed", "V5": "confirmed"}
    assert any(x.startswith("Amended family 2") for x in h["lines"])
    assert any(x.startswith("  W3: NW=") and "verdict=" in x for x in h["lines"])  # gate open: W3 and W4 tested

    # the trivial rule matches Opus oneshot: V4 vs queueing_v2 alone would be confirmed, the amended V4 is not
    _ids, clusters, recs, base, _tp, _pp = _fixture(trivial=None)
    h = am.amended_headlines(recs, base, clusters)
    assert h["v4"]["queueing_v2"][1] < 0.001 and h["v4"]["trivial_rule"][1] > 0.05
    assert h["verdicts"]["V4"] == "not confirmed" and h["verdicts"]["V3"] == "confirmed"
    assert h["confirm"]["V4"][1] == h["v4"]["trivial_rule"][1]
    assert any("gate closed: V4 not rejected" in x for x in h["lines"])
    assert any(x.startswith(am.HEADER) for x in h["lines"])


def test_s15_missing_trivial_rows_leave_family_incomplete():
    ids, clusters, recs, base, _tp, _pp = _fixture()
    h = am.amended_headlines(recs, [r for r in base if r["model"] != "baseline:trivial_rule"], clusters)
    assert h["confirm"]["V4"] is None and h["verdicts"]["V4"] == "missing input"
    assert h["verdicts"]["V3"] == "not evaluated (family incomplete)"


def test_s15_robust_label():
    arms = {"null": {"V3": 0.10, "V4 vs queueing_v2": 0.2, "V4 vs trivial_rule": 0.05},
            "a100-b4": {"V3": 0.02, "V4 vs queueing_v2": 0.1, "V4 vs trivial_rule": -0.01}}
    primary = {"V3": 0.12, "V4 vs queueing_v2": 0.25, "V4 vs trivial_rule": 0.08}
    assert rl.robust_label(primary, arms, "V3") == ("robust", [])
    lab, why = rl.robust_label(primary, arms, "V4")
    assert lab == "not robust" and why == ["a100-b4 (V4 vs trivial_rule -0.010)"]
    assert rl.robust_label({**primary, "V3": 0.0}, arms, "V3")[0] == "not robust"  # 0 is not the predicted sign
    lab, why = rl.robust_label(primary, {**arms, "resplit": {"V3": float("nan")}}, "V3")
    assert lab == "not evaluable" and why == ["resplit (V3)"]
    bad = {**arms, "resplit": {"V3": float("nan"), "V4 vs queueing_v2": -0.2, "V4 vs trivial_rule": 0.1}}
    assert rl.robust_label(primary, bad, "V4")[0] == "not robust"


def test_s15_label_arm_list():
    assert rl.LABEL_ARMS == ("null", "a100-b4", "latency-L40S-x0.9", "latency-L40S+A100-40GB-x1.1", "resplit",
                             "arrival-gamma")
    with pytest.raises(ValueError, match="unknown arm"):
        rl.apply_label_arm(next(iter(gen.read_jsonl(TASKS))), "shift45")


def _by_profile():
    out = {}
    for t in gen.read_jsonl(TASKS):
        out.setdefault(t.profile, t)
    return out


def test_s15_a100_b4_and_resplit_arms():
    ts = _by_profile()
    t = ts["rerank-deep"]
    a = rl.apply_label_arm(t, "a100-b4")
    for n, g in t.gpus.items():
        f = 1 / 0.860 if n == "A100-40GB" else 1.0
        assert a.gpus[n].latency_ms == pytest.approx({b: v * f for b, v in g.latency_ms.items()})
    assert a.oracle is None and a.targets == t.targets

    std = ts["rerank-std"]
    assert rl.apply_label_arm(std, "resplit") == std.model_copy(update={"oracle": None})
    r = rl.apply_label_arm(t, "resplit")
    d = rl.resplit_deltas("rerank-deep")
    assert min(d.values()) == pytest.approx(52.525, abs=0.01) and max(d.values()) == pytest.approx(68.27, abs=0.01)
    dm = rl.resplit_mean_delta()
    assert dm == pytest.approx(61.8, abs=0.05)
    for n, g in t.gpus.items():
        assert r.gpus[n].latency_ms == pytest.approx({b: v - d[n] for b, v in g.latency_ms.items()})
    assert r.targets.p95_ms == pytest.approx(t.targets.p95_ms - dm)
    assert r.nonblocking_overhead_ms == pytest.approx(t.nonblocking_overhead_ms + dm)


def test_s15_registered_arms_delegate():
    t = _by_profile()["embed-bge-m3-k8"]
    for arm in ("latency-L40S-x0.9", "latency-L40S+A100-40GB-x1.1", "arrival-gamma"):
        assert rl.apply_label_arm(t, arm) == rl.RA.apply_arm(t, arm)


def test_s15_null_task_grades_on_fresh_traces():
    """The null arm: fresh, disjoint held-out seeds; the grader accepts them; the oracle config is kept and its
    held-out cost is the mean over the new traces."""
    t = _by_profile()["rerank-std"]  # carries a gap model: gap hashes are added too
    n = rl.null_task(t)
    assert not set(n.heldout_seeds) & {t.dev_seed, *t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds}
    assert n.heldout_seeds == rl.null_seeds(t.task_id, 5) and n.oracle.config == t.oracle.config
    assert set(n.heldout_seeds) <= set(n.gap_sha256)
    held = rl.G.evaluate(n, n.oracle.config, n.heldout_seeds)
    assert n.oracle.heldout_cost_usd == pytest.approx(float(np.mean([r.cost_usd for r in held])))
    g = grade(n, json.dumps({"config": t.oracle.config.model_dump()}))
    assert g.valid and g.efficiency == pytest.approx(1.0)


def test_s15_unchanged_task_keeps_frozen_oracle():
    """resplit leaves rerank-std alone: its frozen oracle is kept and nothing is re-solved."""
    std = _by_profile()["rerank-std"]
    solved = rl.solve_label_arm({std.task_id: std}, "resplit", workers=1)
    assert solved[std.task_id] == dict(oracle=std.oracle, validation_passes=None, changed=False)


def test_s15_changed_task_is_resolved(tiny_task_with_oracle):
    """A changed task is re-solved with the validation check (tiny three-GPU task, a100-b4)."""
    from capacitybench.oracle import solve

    t = tiny_task_with_oracle
    hand = t.gpus["HAND"]
    gpus = {n: hand.model_copy(update={"name": n}) for n in ("T4", "L40S", "A100-40GB")}
    t = t.model_copy(update={"gpus": gpus, "gap_model": GapModel(), "oracle": None,
                             "space": t.space.model_copy(update={"gpus": list(gpus)})})
    t = t.model_copy(update={"oracle": solve(t)})
    solved = rl.solve_label_arm({t.task_id: t}, "a100-b4", workers=1)
    s = solved[t.task_id]
    assert s["changed"] and isinstance(s["validation_passes"], int)
    assert s["oracle"] == solve(rl.apply_label_arm(t, "a100-b4"))


def _argv(tmp_path, tasks=TASKS, *extra):
    return [str(x) for x in ("--tasks", tasks, "--baselines", BASE, "--trivial", TRIV, "--slots", SLOTS,
                             "--stand-in", "loadtest=dev_exhaustive", "--stand-in", "oneshot=plan_probe",
                             *extra, "--out", tmp_path)]


def test_s15_amended_cli_dry_run(tmp_path, monkeypatch, capsys):
    """The dry run on the committed baselines: dev_exhaustive stands in for Opus loadtest, plan_probe for oneshot."""
    monkeypatch.setattr(g2, "REPLICATES", 3)
    assert am.main(_argv(tmp_path)) == 0
    txt = (tmp_path / "amended_output.txt").read_text()
    assert "DRY RUN" in txt and "## Amended headlines: all (129 tasks)" in txt
    assert "## Amended headlines: without_weak_oracle (102 tasks)" in txt
    assert "V4 (amended) anthropic/claude-opus-5-5 oneshot - trivial_rule" in txt
    rows = list(csv.DictReader(open(tmp_path / "amended_confirmatory.csv")))
    want = {"all": 129, "without_weak_oracle": 102}
    assert {(r["subset"], r["hypothesis"], r["comparator"]) for r in rows} == {
        (s, h, c) for s in want for h, c in (("V3", am.BSTAR), ("V4", "queueing_v2"), ("V4", "trivial_rule"),
                                             ("V5", "Haiku 5.5"))}
    v3 = next(r for r in rows if r["subset"] == "all" and r["hypothesis"] == "V3")
    assert v3["verdict"] == "not evaluated (family incomplete)"  # no Haiku stand-in: V5 is missing


def test_s15_amended_refuses_trivial_rows_in_baselines(tmp_path):
    bad = tmp_path / "b.csv"
    bad.write_text(BASE.read_text() + TRIV.read_text().split("\n", 1)[1])
    with pytest.raises(SystemExit, match="trivial_rule rows"):
        am.read_baseline_rows(str(bad), str(TRIV), [t.task_id for t in gen.read_jsonl(TASKS)])


def test_s15_label_cli_null_arm(tmp_path, monkeypatch):
    """The label CLI end to end on a 2-task subset with the null arm only (the re-solved arms are slow)."""
    lines = [ln for ln in TASKS.read_text().splitlines() if ln.strip()]
    sub = tmp_path / "tasks.jsonl"
    sub.write_text("\n".join(lines[:2]) + "\n")
    monkeypatch.setattr(rl, "LABEL_ARMS", ("null",))
    monkeypatch.setattr(g2, "REPLICATES", 3)  # the committed log was drawn at R = 3 (AC-9 runs R = 2 too)
    out = tmp_path / "out"
    assert rl.main(_argv(out, sub, "--workers", "1")) == 0
    arms = list(csv.DictReader(open(out / "robust_label_arms.csv")))
    assert [r["arm"] for r in arms] == ["primary", "null"] and {r["n_tasks"] for r in arms} == {"2"}
    labels = {r["hypothesis"]: r["label"] for r in csv.DictReader(open(out / "robust_label.csv"))}
    assert set(labels) == {"V3", "V4"} and set(labels.values()) <= {"robust", "not robust", "not evaluable"}
    assert len((out / "solved_null.jsonl").read_text().splitlines()) == 2
    assert "DRY RUN" in (out / "robust_label.txt").read_text()

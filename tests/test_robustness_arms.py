"""analysis/robustness_arms.py: the spec 10 robustness arms (analysis-only, report-only)."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("robustness_arms", ROOT / "analysis" / "robustness_arms.py")
ra = importlib.util.module_from_spec(_spec)
sys.modules["robustness_arms"] = ra
_spec.loader.exec_module(ra)

from capacitybench import generate as gen  # noqa: E402
from capacitybench import generate_v2 as g2  # noqa: E402
from capacitybench.grade import grade  # noqa: E402
from capacitybench.oracle import solve  # noqa: E402
from capacitybench.schema import Config, GapModel, GpuOption, TrafficSpec, derive_seed  # noqa: E402


def _slot_name(idx: int, ns: str = "dev10", profiles=None) -> str:
    """The generation log's slot name at slot index idx of the v2b design (48 cells unless `profiles`)."""
    cs = g2.cells(profiles or g2.PROFILES_V2)
    sc, pr, t = cs[(idx - 400) % len(cs)]
    return f"{ns}-{sc}-{pr}-t{t}-k{(idx - 400) // len(cs)}"


def _answer(cfg: Config) -> str:
    return json.dumps({"config": cfg.model_dump()})


@pytest.fixture
def solved_task(tiny_task_with_oracle):
    """tiny_task with trace hashes and its real (solved) oracle, as every scored task carries."""
    t = tiny_task_with_oracle.model_copy(update={"oracle": None})
    return t.model_copy(update={"oracle": solve(t)})


def _three_gpu(task):
    hand = task.gpus["HAND"]
    gpus = {n: hand.model_copy(update={"name": n}) for n in ("T4", "L40S", "A100-40GB")}
    return task.model_copy(update={"gpus": gpus, "gap_model": GapModel(),
                                   "space": task.space.model_copy(update={"gpus": list(gpus)})})


def test_s10_arm_names():
    names = ra.arm_names()
    assert names[0] == "identity" and len(names) == len(set(names)) == 1 + 6 + 3
    assert {n for n in names if n.startswith("latency")} == {
        f"latency-{g}-x{f}" for g in ("L40S", "A100-40GB", "L40S+A100-40GB") for f in ("0.9", "1.1")}
    assert [n for n in names if n.startswith("arrival")] == ["arrival-off", "arrival-tick", "arrival-gamma"]


def test_s10_identity_arm(solved_task):
    """The identity arm re-solves every frozen oracle and reproduces every logged score (the arms' anchor)."""
    t = solved_task
    assert ra.apply_arm(t, "identity") == t.model_copy(update={"oracle": None})
    solved = ra.solve_arm({t.task_id: t}, "identity", workers=1)
    o = solved[t.task_id]["oracle"]
    assert o.config == t.oracle.config and o.heldout_cost_usd == t.oracle.heldout_cost_usd
    assert solved[t.task_id]["validation_passes"] >= 4 and ra.kept_ids(solved) == [t.task_id]
    cfgs = [t.oracle.config, t.oracle.config.model_copy(update={"min_containers": 1, "max_containers": 4}),
            t.oracle.config.model_copy(update={"max_batch_size": 1, "max_containers": 4})]
    recs = [dict(model="m/a", mode="oneshot", task_id=t.task_id, epoch=e, errored=False, answer=_answer(c),
                 score=grade(t, _answer(c)).score) for e, c in enumerate(cfgs, 1)]
    recs.append(dict(model="m/a", mode="oneshot", task_id=t.task_id, epoch=4, errored=True, answer=None, score=0.0))
    arm_tasks = ra.with_oracles({t.task_id: t}, "identity", solved)
    got = ra.regrade(recs, arm_tasks, workers=1)
    assert [r["score"] for r in got] == [r["score"] for r in recs]
    base = [dict(model="baseline:x", mode="n/a", task_id=t.task_id, epoch=0, config=json.dumps(cfgs[1].model_dump()),
                 score=grade(t, _answer(cfgs[1])).score, errored=False)]
    assert [r["score"] for r in ra.regrade(ra.baseline_answers(base), arm_tasks, workers=1)] == [base[0]["score"]]


def test_s10_latency_arms_scale_only_their_gpus(tiny_task):
    t = _three_gpu(tiny_task)
    for arm, gs, f in (("latency-L40S-x0.9", {"L40S"}, 0.9), ("latency-A100-40GB-x1.1", {"A100-40GB"}, 1.1),
                       ("latency-L40S+A100-40GB-x1.1", {"L40S", "A100-40GB"}, 1.1)):
        a = ra.apply_arm(t, arm)
        for name, g in t.gpus.items():
            want = {b: v * f for b, v in g.latency_ms.items()} if name in gs else g.latency_ms
            assert a.gpus[name].latency_ms == want
            assert a.gpus[name].model_copy(update={"latency_ms": g.latency_ms}) == g
        # targets, traffic, hashes and the gap model (rerank-std's gap is not scaled) are unchanged
        assert (a.targets, a.traffic, a.trace_sha256, a.gap_model, a.oracle) == (t.targets, t.traffic, t.trace_sha256,
                                                                                t.gap_model, None)
    no_l40s = t.model_copy(update={"gpus": {"T4": t.gpus["T4"]}})  # a GPU the task lacks is skipped
    assert ra.apply_arm(no_l40s, "latency-L40S-x0.9").gpus == no_l40s.gpus


def _subsecond_task(task, rate=30.0):
    traffic = TrafficSpec(kind="steady", horizon_s=600, base_rps=rate, subsecond=g2.subsecond_spec(rate))
    seeds = gen.task_seeds(task.task_id)
    return task.model_copy(update={"traffic": traffic, "trace_sha256": gen.trace_hashes(traffic, seeds)})


def test_s10_arrival_arms_change_only_subsecond_tasks(tiny_task):
    plain = tiny_task.model_copy(update={"trace_sha256": gen.trace_hashes(tiny_task.traffic, gen.task_seeds(tiny_task.task_id))})
    for arm in ("arrival-off", "arrival-tick", "arrival-gamma"):
        assert ra.apply_arm(plain, arm) == plain.model_copy(update={"oracle": None})  # not sub-second: unchanged
    sub = _subsecond_task(tiny_task)
    for mode in ("tick", "gamma"):
        a = ra.apply_arm(sub, f"arrival-{mode}")
        assert a.traffic == sub.traffic.model_copy(update={"subsecond": g2.subsecond_spec(30.0, mode)})
        assert a.traffic.subsecond.mode == mode and a.trace_sha256 == gen.trace_hashes(a.traffic, gen.task_seeds(sub.task_id))
    off = ra.apply_arm(sub, "arrival-off")
    # the registered MMPP steady process with top rate base_rps, from the task's stability stream
    rng = np.random.default_rng(derive_seed(sub.task_id, "stability", 0))
    c = math.sqrt(float(rng.uniform(*g2.MMPP_K)))
    a = min(g2.MMPP_MAX_CONTRAST, c / math.sqrt(g2._mean_for_peak(30.0, c)))
    mean = 30.0 / (1 + a)
    assert off.traffic == TrafficSpec(kind="burst", horizon_s=600, base_rps=round(mean * (1 - a), 2), peak_rps=30.0,
                                      bursts=g2._mmpp_windows(rng, 600))
    assert off.traffic.subsecond is None and off == ra.apply_arm(sub, "arrival-off")  # deterministic
    assert off.trace_sha256 == gen.trace_hashes(off.traffic, gen.task_seeds(sub.task_id))
    assert (off.targets, off.gpus, off.dev_seed, off.heldout_seeds) == (sub.targets, sub.gpus, sub.dev_seed, sub.heldout_seeds)


def test_s10_rank_compare():
    base = {"a": 0.9, "b": 0.5, "c": 0.1, "d": 0.3}
    assert ra.rank_compare(base, base) == (1.0, 0)
    tau, shift = ra.rank_compare(base, {"a": 0.2, "b": 0.5, "c": 0.1, "d": 0.3})  # a falls from rank 1 to 3
    assert shift == 2 and tau == pytest.approx(2 / 6)  # 4 concordant pairs, 2 discordant
    assert math.isnan(ra.rank_compare({"a": 1.0}, {"a": 0.5})[0])


def test_s10_unknown_arm(tiny_task):
    with pytest.raises(ValueError, match="arm"):
        ra.apply_arm(tiny_task, "latency-T4-x0.9")


def test_s10_cli_on_oracle_answers(solved_task, tmp_path):
    """The rehearsal path: answers file, identity first, one CSV row and one report block per arm."""
    import csv

    t = solved_task
    (tmp_path / "tasks.jsonl").write_text(t.model_dump_json() + "\n")
    (tmp_path / "log.jsonl").write_text(json.dumps(dict(slot=_slot_name(400), task_id=t.task_id, slot_index=400,
                                                        attempt=0, accepted=True)) + "\n")
    (tmp_path / "answers.jsonl").write_text(json.dumps(dict(task_id=t.task_id, answer=_answer(t.oracle.config))) + "\n")
    out = tmp_path / "out"
    assert ra.main(["--answers", str(tmp_path / "answers.jsonl"), "--tasks", str(tmp_path / "tasks.jsonl"),
                    "--slots", str(tmp_path / "log.jsonl"), "--arms", "identity", "latency-L40S-x1.1",
                    "--workers", "1", "--reps", "10", "--out", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "robustness_arms.csv")))
    assert [r["arm"] for r in rows] == ["identity", "latency-L40S-x1.1"]
    assert all(r["n_kept"] == "1" and r["n_cells"] == "1" for r in rows) and rows[1]["n_changed"] == "0"
    txt = (out / "robustness_arms.txt").read_text()
    assert "## Arm identity" in txt and "## Arm latency-L40S-x1.1" in txt and ra.DISCLOSURE in txt
    with pytest.raises(SystemExit):
        ra.main(["--answers", "a", "--slots", "s", "--arms", "latency-L40S-x1.1"])  # identity must come first


def test_s10_fix1_r4_log_and_registered_family(solved_task, tmp_path, monkeypatch):
    """Fix round 1: a dev10 log at R = 4 (slot indices up to 591) is mapped, and in LOGS mode only the
    registered family (baselines and `# REGISTERED:` models) enters the arms."""
    t = solved_task
    (tmp_path / "tasks.jsonl").write_text(t.model_dump_json() + "\n")
    (tmp_path / "log.jsonl").write_text(json.dumps(dict(slot=_slot_name(400 + 3 * 48 + 5), task_id=t.task_id,
                                                        slot_index=400 + 3 * 48 + 5, attempt=0, accepted=True)) + "\n")
    (tmp_path / "models.txt").write_text("# REGISTERED: prim/a\nprim/a\nsec/b\n")
    (tmp_path / "logs").mkdir()
    rec = dict(mode="oneshot", task_id=t.task_id, epoch=1, answer=_answer(t.oracle.config), errored=False)
    records = [dict(rec, model="prim/a"), dict(rec, model="sec/b")]
    monkeypatch.setattr(ra.V, "require_v2_logs", lambda *a, **k: False)
    monkeypatch.setattr(ra.V, "admit_v2", lambda recs, *a, **k: (list(recs), []))
    import _logs
    monkeypatch.setattr(_logs, "load_samples", lambda d: records)
    seen = {}

    def fake_run_arm(arm, tasks, recs, base, clusters, *a, **k):
        seen.update(models={r["model"] for r in recs}, clusters=clusters)
        return dict(arm=arm), [], {"oneshot": {}, "loadtest": {}}

    monkeypatch.setattr(ra, "run_arm", fake_run_arm)
    monkeypatch.setattr(ra.V, "_write", lambda *a, **k: None)
    assert ra.main([str(tmp_path / "logs"), "--tasks", str(tmp_path / "tasks.jsonl"), "--slots",
                    str(tmp_path / "log.jsonl"), "--models-file", str(tmp_path / "models.txt"), "--arms", "identity",
                    "--out", str(tmp_path / "out")]) == 0
    assert seen["models"] == {"prim/a"} and seen["clusters"] == {t.task_id: "s5"}


def test_s10_fix2_another_design_refused(solved_task, tmp_path):
    """Fix round 2: a log row of a 3-profile (36-cell) draw is refused before any arm runs."""
    t = solved_task
    idx = 400 + 2 * 36 + 7  # replicate 2 of a 36-cell draw: inside [400, 400 + 48 * 3)
    (tmp_path / "tasks.jsonl").write_text(t.model_dump_json() + "\n")
    (tmp_path / "log.jsonl").write_text(json.dumps(dict(slot=_slot_name(idx, "dev11", g2.PROFILES_V2[:3]),
                                                        task_id=t.task_id, slot_index=idx, accepted=True)) + "\n")
    (tmp_path / "answers.jsonl").write_text(json.dumps(dict(task_id=t.task_id, answer=_answer(t.oracle.config))) + "\n")
    with pytest.raises(SystemExit, match="48-cell"):
        ra.main(["--answers", str(tmp_path / "answers.jsonl"), "--tasks", str(tmp_path / "tasks.jsonl"),
                 "--slots", str(tmp_path / "log.jsonl"), "--arms", "identity", "--out", str(tmp_path / "out")])

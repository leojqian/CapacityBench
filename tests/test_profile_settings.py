"""Spec 10's decision rule (docs/tasks/10-frozen-v2.md, RULE-BEGIN ... RULE-END) against analysis/profile_settings.py.

No conftest fixture: the repo is found from the capacitybench package, so a copy of this file run from elsewhere still
works (spec 10 AC-24). No network call: the activity listing is always passed in, never fetched.
"""
import functools
import json
import re
import sys
from pathlib import Path

import pytest

import capacitybench

REPO = Path(capacitybench.__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))

import profile_settings as PS  # noqa: E402
from modal_profiling import build_profiles as BP  # noqa: E402
from modal_profiling import specs as S  # noqa: E402

SPEC = REPO / "docs" / "tasks" / "10-frozen-v2.md"
REBUILT = REPO / "data" / "v2" / "profiles_rebuilt.json"
MEASURED = REPO / "data" / "measured"


def _block() -> list[str]:
    text = SPEC.read_text()
    return text.split("\n<!-- RULE-BEGIN -->\n", 1)[1].split("\n<!-- RULE-END -->\n", 1)[0].splitlines()


def _fields(line: str) -> dict[str, str]:
    return dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)


CONSTANTS_LINES = [ln for ln in _block() if ln.startswith("RULE-CONSTANTS ")]
EXPECT_LINES = [ln for ln in _block() if ln.startswith("RULE-EXPECT ")]


def _expect_id(line: str) -> str:
    _, label, stage = line.split()[:3]
    return f"{label}-{stage}"


@functools.lru_cache(maxsize=None)
def _refs():
    return PS.reference_anchors(REBUILT)


@functools.lru_cache(maxsize=None)
def _rebuilt_record(label: str) -> dict:
    """A RULE-EXPECT profile label (`<name>` or `<name>@profiles_rebuilt`) evaluated from profiles_rebuilt.json."""
    p = PS.Profile(label.split("@")[0], REBUILT)
    return PS.evaluate(p, _refs(), PS._load(MEASURED / f"{p.model}.json"), drop_aborted=False)


# ------------------------------------------------------------------ constants and the expectation lines
def _num(s: str):
    return tuple(_num(x) for x in s.split(",")) if "," in s else (int(s) if re.fullmatch(r"-?\d+", s) else
                                                                  float(s) if re.fullmatch(r"-?\d*\.\d+", s) else s)


def test_s10_rule_constants():
    assert len(CONSTANTS_LINES) == 1
    line = _fields(CONSTANTS_LINES[0])
    assert set(line) == set(PS.RULE_CONSTANTS)
    for k, v in PS.RULE_CONSTANTS.items():
        assert _num(line[k]) == (tuple(v) if isinstance(v, tuple) else v), k


@pytest.mark.parametrize("line", EXPECT_LINES, ids=[_expect_id(x) for x in EXPECT_LINES])
def test_s10_rule_expect(line):
    _, label, stage = line.split()[:3]
    want = _fields(line)
    got = PS.expect_fields(label, _rebuilt_record(label), stage)
    for k in ("e", "c"):  # compared as round(e, 2) and round(c, 3)
        if k in want:
            assert float(got.pop(k)) == float(want.pop(k)), k
    assert got == want


# rv10c/rule5.py --keys (reviewer's script, 2026-12-31), copied as literals; the script is not imported.
_F5 = ["T4", "L4", "A10", "L40S", "A100-40GB"]
_F4 = ["L4", "A10", "L40S", "A100-40GB"]
RULE5 = {
    ("rerank-std", "full"): dict(M=_F5, e=182.85, c=15.277, ref="rerank-std", menu=[200, 350, 500], rate=[5.0, 40.0],
                                 need={"T4": 12, "L4": 8, "A10": 5, "L40S": 3, "A100-40GB": 2},
                                 minp={"T4": 20, "L4": 20, "A10": 20, "L40S": 10, "A100-40GB": 10}, failing={}),
    ("rerank-std", "result"): dict(exclude=[], fails=[], verdict="non-degenerate"),
    ("rerank-deep", "full"): dict(M=_F5, e=459.58, c=3.036, ref="rerank-deep", menu=[500, 750, 1000], rate=[2.0, 10.0],
                                  need={"L4": 9, "A10": 7, "L40S": 3, "A100-40GB": 3},
                                  minp={"T4": 10, "L4": 10, "A10": 10, "L40S": 10, "A100-40GB": 10}, failing={}),
    ("rerank-deep", "result"): dict(exclude=[], fails=[], verdict="non-degenerate"),
    ("rerank-qwen3-std", "full"): dict(M=_F5, e=320.71, c=5.65, ref="rerank-deep", menu=[350, 500, 700],
                                       rate=[3.7, 18.6], need={"L4": 10, "A10": 7, "L40S": 4, "A100-40GB": 3},
                                       minp={"T4": 50, "L4": 10, "A10": 10, "L40S": 10, "A100-40GB": 10},
                                       failing={"N2": ["T4"], "N5": ["T4"]}),
    ("rerank-qwen3-std", "removed"): dict(M=_F4, e=262.65, c=7.74, ref="rerank-std", menu=[300, 500, 700],
                                          rate=[2.5, 20.3], need={"L4": 11, "A10": 8, "L40S": 4, "A100-40GB": 3},
                                          minp={"L4": 10, "A10": 10, "L40S": 10, "A100-40GB": 10}, failing={}),
    ("rerank-qwen3-std", "result"): dict(exclude=["T4"], fails=[], verdict="non-degenerate"),
    ("rerank-qwen3-deep", "full"): dict(M=_F5, e=1005.72, c=1.145, ref="rerank-deep", menu=[1100, 1650, 2200],
                                        rate=[0.8, 3.8], need={"L4": 9, "A10": 6, "L40S": 4, "A100-40GB": 2},
                                        minp={"T4": 160, "L4": 10, "A10": 10, "L40S": 10, "A100-40GB": 10},
                                        failing={"N2": ["T4"], "N5": ["T4"]}),
    ("rerank-qwen3-deep", "removed"): dict(M=_F4, e=803.67, c=1.589, ref="rerank-deep", menu=[850, 1300, 1750],
                                           rate=[1.0, 5.2], need={"A10": 8, "L40S": 5, "A100-40GB": 3},
                                           minp={"L4": 10, "A10": 10, "L40S": 10, "A100-40GB": 10}, failing={}),
    ("rerank-qwen3-deep", "result"): dict(exclude=["T4"], fails=[], verdict="non-degenerate"),
    ("embed-bge-m3@profiles_rebuilt", "full"): dict(M=_F5, e=198.22, c=96.477, ref="rerank-std", menu=[200, 400, 550],
                                                    rate=[31.6, 252.6],
                                                    need={"T4": 15, "L4": 7, "A10": 4, "L40S": 3, "A100-40GB": 3},
                                                    minp={"T4": 10, "L4": 10, "A10": 10, "L40S": 10, "A100-40GB": 10},
                                                    failing={"N3": [], "N5": _F5}),
    ("embed-bge-m3@profiles_rebuilt", "result"): dict(exclude=[], fails=["N3", "N5"], verdict="degenerate"),
}


def _parsed(line: str) -> dict:
    f = _fields(line)
    lst = lambda s: s.split(",") if s else []  # noqa: E731
    kv = lambda s: {a: int(b) for a, b in (x.split(":") for x in lst(s))}  # noqa: E731
    if line.split()[2] == "result":
        return dict(exclude=lst(f["exclude"]), fails=lst(f["fails"]), verdict=f["verdict"])
    failing = {}
    for x in lst(f["failing"]):
        k, _, gpus = x.partition(":")
        failing[k] = gpus.split("+") if gpus else []
    return dict(M=lst(f["M"]), e=float(f["e"]), c=float(f["c"]), ref=f["ref"], menu=[int(x) for x in lst(f["menu"])],
                rate=[float(x) for x in lst(f["rate"])], need=kv(f["need"]), minp=kv(f["minp"]), failing=failing)


def _code(label: str, stage: str) -> dict:
    rec = _rebuilt_record(label)
    if stage == "result":
        return dict(exclude=rec["exclude"], fails=rec["fails"], verdict=rec["verdict"])
    st = next(x for x in rec["stages"] if x["stage"] == stage)
    return {k: st[k] for k in ("M", "e", "c", "ref", "menu", "rate", "need", "minp", "failing")}


def test_s10_rule5_literals():
    assert len(EXPECT_LINES) == len(RULE5)
    for line in EXPECT_LINES:
        key = tuple(line.split()[1:3])
        assert RULE5[key] == _parsed(line), key
        assert RULE5[key] == _code(*key), key
    for label in {k[0] for k in RULE5}:  # no stage beyond the literals
        assert {s["stage"] for s in _rebuilt_record(label)["stages"]} | {"result"} == {k[1] for k in RULE5 if k[0] == label}


def test_s10_rounding():
    assert PS.round_menu(874.999) == 850 and PS.round_menu(875) == 900
    assert PS.round_rate(2.25) == 2.3 and PS.round_rate(2.35) == 2.4


# ------------------------------------------------------------------ synthetic spec 12 files
POW2 = [2**i for i in range(9)]  # 1..256
PUSH_ISO, PUSH = "2027-01-01T00:00:00Z", 1798761600.0
S10 = "a" * 40


def _ulid(t_s: float, i: int) -> str:
    x, head = int(round(t_s * 1000)), ""
    for _ in range(10):
        head = PS.CROCKFORD[x % 32] + head
        x //= 32
    return "ta-" + head + PS.CROCKFORD[i % 32] * 16


def _cont(cid: str, ps, aborted: bool = False) -> dict:
    stats = lambda m: {"median": m, "p90": m * 1.1, "p99": m * 1.3, "iqr": m, "n": 300}  # noqa: E731
    return {"container_id": cid, "gpu_name": "NVIDIA X", "region": "us-east-1",
            "shapes": {"512": {"points": {str(p): {"handler": stats(20 + 2.0 * p)} for p in ps}, "p_max": max(ps)}},
            **({"aborted": True} if aborted else {})}


def _spec12(tmp_path: Path, t_s: float = PUSH + 3600, gpus=tuple(S.DEFAULT_GPUS), n: int = 3, ps=POW2,
            aborted_on: str | None = None, stamps=("2027-01-01T01:00:00Z",)) -> dict:
    """A synthetic measured dir, sweep file (spec 12's format), its session.json and profiles_embed_ext.json."""
    meas, ext_dir = tmp_path / "meas", tmp_path / "bge_m3_ext"
    meas.mkdir()
    ext_dir.mkdir()
    base = {"model": "bge-m3", "hf_id": "BAAI/bge-m3", "revision": "r", "date": "2027-01-01", "dtype": "float16",
            "software": S.SOFTWARE, "resources": {"cpu": 2, "memory_mib": 8192}}
    sweep = {}
    for j, g in enumerate(gpus):
        conts = [_cont(_ulid(t_s + 60 * j + i, i), ps) for i in range(n)]
        if g == aborted_on:
            conts.insert(1, _cont(_ulid(t_s + 60 * j + 30, 31), [p for p in ps if p <= 64], aborted=True))
        sweep[g] = {"gpu": g, "containers": conts, "cold_starts": [{"container_id": _ulid(t_s + 60 * j + 50, 7),
                                                                    "cold_ms": 15000}]}
    src = ext_dir / "bge-m3.json"
    src.write_text(json.dumps({**base, "gpus": sweep}))
    (meas / "bge-m3.json").write_text(json.dumps({**base, "gpus": {g: {"gpu": g, "cold_starts": [{"cold_ms": 15000}]}
                                                                   for g in S.DEFAULT_GPUS}}))
    (meas / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps({"gpus": {g: {"overhead": {
        "o1_median_ms": 100.0, "o3": {"verdict": "blocks", "blocking_ms": 60.0}}} for g in S.DEFAULT_GPUS}}))
    if stamps is not None:
        (ext_dir / "session.json").write_text(json.dumps(
            [{"started_utc": s, "mode": "embed-ext", "resume": i > 0} if s else {"mode": "embed-ext", "resume": i > 0}
             for i, s in enumerate(stamps)]))
    ext = tmp_path / "profiles_embed_ext.json"
    ext.write_text(json.dumps(BP.build_embed_ext(meas, src), indent=1) + "\n")
    return {"meas": meas, "src": src, "ext": ext, "dir": ext_dir}


def _events(after: str = S10) -> list[dict]:
    return [{"ref": "refs/heads/v2-integrate", "after": "b" * 40, "timestamp": "2026-12-31T00:00:00Z"},
            {"ref": "refs/heads/v2-integrate", "after": after, "timestamp": "2027-01-01T00:30:00Z"},
            {"ref": "refs/heads/v2-integrate", "after": after, "timestamp": PUSH_ISO}]


def _profile_file(tmp_path: Path, tables: dict, k: int = 1, nb: float = 0.0) -> PS.Profile:
    doc = {"x": {"gpus": {g: {"latency_ms": {str(b): v for b, v in t.items()}} for g, t in tables.items()},
                 "provenance": {"model": "m", "k_per_request": k, "tokens_per_pair": 512},
                 "nonblocking_overhead_ms": nb}}
    path = tmp_path / "x.json"
    path.write_text(json.dumps(doc))
    return PS.Profile("x", path)


def _measured(min_p: int, gpus) -> dict:
    return {"gpus": {g: {"containers": [_cont(f"c{i}", [p for p in POW2 if p >= min_p]) for i in range(2)]}
                     for g in gpus}}


# ------------------------------------------------------------------ N5's containers, missing GPUs, N1, clamps
def test_s10_n5_builder_containers(tmp_path):
    raw = json.loads(REBUILT.read_text())
    n = 0
    for name, prof in raw.items():
        if name == "_meta":
            continue
        meas = json.loads((MEASURED / f"{prof['provenance']['model']}.json").read_text())
        for g, gd in prof["gpus"].items():
            assert len(PS.builder_containers(meas["gpus"][g], drop_aborted=False)) == gd["provenance"]["n_containers"]
            n += 1
    assert n == 25
    f = _spec12(tmp_path, aborted_on="T4")
    gdoc = json.loads(f["src"].read_text())["gpus"]["T4"]
    entry = json.loads(f["ext"].read_text())["embed-bge-m3-k1"]["gpus"]["T4"]
    assert len(PS.builder_containers(gdoc, drop_aborted=True)) == entry["provenance"]["n_containers"] == 3
    assert len(PS.builder_containers(gdoc, drop_aborted=False)) == 4  # build_profile's filter keeps it


def test_s10_missing_gpu(tmp_path):
    f = _spec12(tmp_path, gpus=("T4", "A10", "L40S", "A100-40GB"))  # L4 never reached by the sweep
    rec = PS.evaluate(PS.Profile("embed-bge-m3-k1", f["ext"]), _refs(), json.loads(f["src"].read_text()), True)
    full = rec["stages"][0]
    assert "L4" in full["failing"]["N5"] and full["minp"]["L4"] is None
    assert full["failing"]["N5"] == ["L4"] and rec["exclude"] == ["L4"]  # the only GPU removed
    assert rec["stages"][1]["M"] == ["T4", "A10", "L40S", "A100-40GB"]
    doc = json.loads(f["ext"].read_text())  # a candidate with no GPU at all
    doc["embed-bge-m3-k1"]["gpus"] = {}
    f["ext"].write_text(json.dumps(doc))
    rec = PS.evaluate(PS.Profile("embed-bge-m3-k1", f["ext"]), _refs(), json.loads(f["src"].read_text()), True)
    assert rec["verdict"] == "degenerate" and rec["exclude"] == [] and rec["fails"] == ["N2", "N5"]


def test_s10_infeasible_n1(tmp_path):
    tables = {"T4": {1: 50.0, 2: 60.0, 32: 90.0},  # b_max = max_batch at every target: does not bind
              "L4": {1: 900.0, 2: 950.0, 32: 990.0}}  # infeasible everywhere: b_max None
    p = _profile_file(tmp_path, tables)
    s = {"menu": [100, 200, 300], "rate": [1.0, 5.0]}
    assert "N1" in PS.checks(p, ["T4", "L4"], s, None, False)["failing"]
    tables["L4"] = {1: 50.0, 2: 60.0, 32: 400.0}  # feasible, b_max 2 < 32 at every target: binds
    p = _profile_file(tmp_path, tables)
    assert "N1" not in PS.checks(p, ["T4", "L4"], s, None, False)["failing"]


def test_s10_clamped_batch1(tmp_path):
    p = _profile_file(tmp_path, {"T4": {1: 50.0, 2: 60.0, 32: 400.0}}, k=1)
    s = {"menu": [100, 200, 300], "rate": [1.0, 5.0]}
    clamped = PS.checks(p, ["T4"], s, _measured(10, ["T4"]), False)  # smallest common P 10 > k = 1
    assert clamped["minp"] == {"T4": 16} and clamped["failing"]["N5"] == ["T4"]
    measured = PS.checks(p, ["T4"], s, _measured(1, ["T4"]), False)
    assert measured["minp"] == {"T4": 1} and "N5" not in measured["failing"]


def test_s10_fails_definition(tmp_path):
    rec = _rebuilt_record("rerank-qwen3-std")  # one removal that succeeds: fails is read on the reduced menu
    assert sorted(rec["stages"][0]["failing"]) == ["N2", "N5"] and rec["exclude"] == ["T4"] and rec["fails"] == []
    raw = json.loads(REBUILT.read_text())
    prof = raw["rerank-qwen3-deep"]
    prof["gpus"]["L4"]["latency_ms"] = {b: v for b, v in prof["gpus"]["L4"]["latency_ms"].items() if int(b) <= 8}
    path = tmp_path / "two.json"
    path.write_text(json.dumps({"rerank-qwen3-deep": prof}))
    rec = PS.evaluate(PS.Profile("rerank-qwen3-deep", path), _refs(),
                      PS._load(MEASURED / "qwen3-reranker-0.6b.json"), False)
    assert rec["stages"][0]["failing"]["N5"] == ["T4", "L4"]  # two to remove: no removal
    assert len(rec["stages"]) == 1 and rec["exclude"] == [] and rec["verdict"] == "degenerate"
    assert rec["fails"] == sorted(rec["stages"][0]["failing"]) and "N5" in rec["fails"]


# ------------------------------------------------------------------ the time anchor, the rebuild check, R
def test_s10_anchor_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(PS, "fetch_activity", lambda: pytest.fail("network"))
    f = _spec12(tmp_path, stamps=("2027-01-01T01:00:00Z", "2027-01-01T02:00:00Z"))
    clean = PS.time_anchor(S10, f["ext"], f["src"], _events())
    assert clean["fallback"] is None and clean["s10_push_time"] == PUSH and clean["push_record"]["timestamp"] == PUSH_ISO
    assert clean["session_stamp"] == [PUSH + 3600, PUSH + 7200]
    assert clean["earliest_container_time"] == PUSH + 3600

    def anchor(**kw):
        sub = tmp_path / str(len(list(tmp_path.iterdir())))
        sub.mkdir()
        return _spec12(sub, **kw)

    # (a) either spec 12 file missing
    assert PS.time_anchor(S10, tmp_path / "none.json", f["src"], _events())["fallback"] == "sweep data missing"
    assert PS.time_anchor(S10, f["ext"], tmp_path / "none.json", _events())["fallback"] == "sweep data missing"
    # (b) a container or cold start not later than t_S10, a malformed id, or no container
    g = anchor(t_s=PUSH - 600)
    assert PS.time_anchor(S10, g["ext"], g["src"], _events())["fallback"] == "container time"
    doc = json.loads(f["src"].read_text())
    doc["gpus"]["A10"]["cold_starts"][0]["container_id"] = "ta-not-a-ulid"
    bad = tmp_path / "bad" / "bge-m3.json"
    bad.parent.mkdir()
    bad.write_text(json.dumps(doc))
    (bad.parent / "session.json").write_text((f["dir"] / "session.json").read_text())
    assert PS.time_anchor(S10, f["ext"], bad, _events())["fallback"] == "container time"
    bad.write_text(json.dumps({**doc, "gpus": {g: {"gpu": g, "containers": [], "cold_starts": []} for g in doc["gpus"]}}))
    assert PS.time_anchor(S10, f["ext"], bad, _events())["fallback"] == "container time"
    # (c) session.json missing, an empty list, an element without started_utc, a resume element before t_S10
    for stamps in (None, (), ("2027-01-01T01:00:00Z", None), ("2027-01-01T01:00:00Z", "2026-12-31T23:00:00Z")):
        g = anchor(stamps=stamps)
        assert PS.time_anchor(S10, g["ext"], g["src"], _events())["fallback"] == "session stamp", stamps
    # (d) a complete listing with no S10 event
    none = PS.time_anchor(S10, f["ext"], f["src"], _events(after="c" * 40))
    assert none["fallback"] == "no S10 event" and none["s10_push_time"] is None
    # end to end: under a fallback the fourth profile is rerank-qwen3-deep without T4, whatever the tables show
    choice, profiles = PS.choose(REBUILT, tmp_path / "none.json", tmp_path / "none.json", MEASURED, S10, _events())
    assert choice["s10_anchor"]["fallback"] == "sweep data missing" and choice["chosen"] == "rerank-qwen3-deep"
    assert choice["P"] == ["rerank-std", "rerank-deep", "rerank-qwen3-std", "rerank-qwen3-deep"]
    assert choice["settings"]["rerank-qwen3-deep"] == {"menu": [850, 1300, 1750], "rate": [1.0, 5.2], "exclude": ["T4"],
                                                      "workload": "k=50 x 512 tokens"}
    raw = json.loads(REBUILT.read_text())
    assert [k for k in profiles if k != "_meta"] == choice["P"] and all(profiles[p] == raw[p] for p in choice["P"])
    pr = choice["properties"]
    assert {p: round(v, 2) for p, v in pr["low_rate_clip"].items()} == {
        "rerank-std": 0.48, "rerank-deep": 0.43, "rerank-qwen3-std": 0.33, "rerank-qwen3-deep": 0.50}
    assert round(pr["subsecond_share"]["rerank-std"], 2) == 0.67 and round(pr["subsecond_share"]["rerank-qwen3-std"], 2) == 0.34
    assert pr["subsecond_share"]["rerank-qwen3-deep"] == 0.0
    assert pr["tight_gpus"] == {"rerank-std": ["A10", "L40S", "A100-40GB"], "rerank-deep": ["A10", "L40S", "A100-40GB"],
                                "rerank-qwen3-std": ["L40S", "A100-40GB"], "rerank-qwen3-deep": ["L40S", "A100-40GB"]}


def test_s10_rebuild_check(tmp_path, monkeypatch):
    monkeypatch.setattr(PS, "fetch_activity", lambda: pytest.fail("network"))
    f = _spec12(tmp_path)
    shipped = json.loads(f["ext"].read_text())
    calls = []

    def stub(entries):
        def build(meas_dir, ext_path):
            calls.append((Path(meas_dir), Path(ext_path)))
            return entries
        monkeypatch.setattr(PS.build_profiles, "build_embed_ext", build)

    stub({**shipped, "_meta": {"anything": "else"}})  # _meta is not compared
    assert PS.rebuild_check(f["meas"], f["ext"], f["src"]) is True
    assert calls[-1] == (f["meas"], f["src"])
    choice, _ = PS.choose(REBUILT, f["ext"], f["src"], MEASURED, S10, _events())
    assert choice["provenance_rebuild_equal"] is True and choice["s10_anchor"]["fallback"] is None
    differ = json.loads(json.dumps(shipped))
    differ["embed-bge-m3-k2"]["gpus"]["T4"]["latency_ms"]["1"] += 1.0
    stub(differ)
    assert PS.rebuild_check(f["meas"], f["ext"], f["src"]) is False
    with pytest.raises(PS.RebuildMismatch):  # a differing entry stops the chain
        PS.choose(REBUILT, f["ext"], f["src"], MEASURED, S10, _events())
    choice, _ = PS.choose(REBUILT, f["ext"], f["src"], MEASURED, S10, _events(after="c" * 40))  # under a fallback: recorded
    assert choice["provenance_rebuild_equal"] is False and choice["chosen"] == "rerank-qwen3-deep"
    stub(shipped)
    meta = {**shipped["_meta"], "source_sha256": "0" * 64}  # source_sha256 must be the sweep file's
    f["ext"].write_text(json.dumps({**shipped, "_meta": meta}))
    assert PS.rebuild_check(f["meas"], f["ext"], f["src"]) is False


def test_s10_choose_replicates():
    at_bound = [0.5] * 8 + [1.0] * 40  # 8 x 0.25 = 2 exactly
    assert sum((1 - max(x, 1 / 8)) ** 2 for x in at_bound) == 2.0
    assert PS.choose_replicates(at_bound) == 2
    assert PS.choose_replicates([0.5] * 8 + [0.75] + [1.0] * 39) == 3  # 2.0625
    assert PS.choose_replicates([0.0] + [1.0] * 47) == PS.choose_replicates([0.125] + [1.0] * 47) == 2  # floor 1/8
    assert PS.choose_replicates([0.0] * 48) == 3  # never 4

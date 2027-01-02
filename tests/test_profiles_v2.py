"""v2b profiles file (data/v2/profiles.json): measured profiles copied, two synthetic profiles, price multipliers."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from capacitybench import generate_v2 as g2
from capacitybench.traffic import load_profiles

ROOT = Path(__file__).resolve().parent.parent
V1_PROFILES_SHA256 = "44c8f0ff5b341beba824c937ead92e0d5a3df6df6ec970eb06c6754ed6efde05"
SYNTH = ("embed-small", "rerank-large", "embed-large", "rerank-xl")  # data/v2/profiles.json; P is in profiles_v2b.json


def test_v1_profiles_file_unchanged():
    assert hashlib.sha256((ROOT / "data/profiles.json").read_bytes()).hexdigest() == V1_PROFILES_SHA256


def test_v2_profile_names_and_gpus():
    p = g2.load_v2_profiles()
    assert tuple(p) == SYNTH
    assert all(list(gp) == ["T4", "L4", "A100-40GB"] for gp in p.values())


def test_existing_profiles_copied_exactly():  # latency tables synthetic in both; embed-small cold starts measured
    v1 = load_profiles(ROOT / "data/profiles.json")
    p = g2.load_v2_profiles()
    assert p["embed-small"] == v1["embed-small"] and p["rerank-large"] == v1["rerank-large"]
    raw1 = json.loads((ROOT / "data/profiles.json").read_text())
    raw2 = json.loads(g2.V2_PROFILES_PATH.read_text())
    for name in ("embed-small", "rerank-large"):  # v2 adds only the per-profile non-blocking overhead (0 until measured)
        assert {k: v for k, v in raw2[name].items() if k != "nonblocking_overhead_ms"} == raw1[name]
        assert raw2[name]["nonblocking_overhead_ms"] == 0.0


def test_synthetic_profiles_marked_and_follow_recorded_scale():
    raw = json.loads(g2.V2_PROFILES_PATH.read_text())
    assert set(raw["_meta"]["synthetic_profiles"]) == {"embed-large", "rerank-xl"}
    for name, src in (("embed-large", "embed-small"), ("rerank-xl", "rerank-large")):
        assert raw[name]["synthetic"] is True and raw[name]["derived_from"] == src
        for g, o in raw[name]["gpus"].items():
            s = raw[src]["gpus"][g]
            assert o["provenance"].startswith(f"synthetic: scaled from {src}")
            assert o["latency_ms"] == {b: round(v * raw[name]["scale"]["latency"][g], 3)
                                       for b, v in s["latency_ms"].items()}
            assert o["cold_start_ms"] == round(s["cold_start_ms"] * raw[name]["scale"]["cold_start"])
            assert o["price_per_s"] == s["price_per_s"] and o["max_batch"] == s["max_batch"]
    assert not raw["embed-small"].get("synthetic") and not raw["rerank-large"].get("synthetic")


def test_profile_names_safe_for_task_ids():
    """inspect_task._tightness and generate.check parse IDs: no profile name holds "-t", and the measured names'
    digits (qwen3, m3, k8) never read as a tightness."""
    from capacitybench import generate as gen
    from capacitybench.inspect_task import _tightness

    for n in (*SYNTH, *g2.PROFILES_V2):
        assert "-t" not in n
        if n in SYNTH:
            assert not re.search(r"\d", n)
        for t in (0.6, 0.8, 1.0, 1.5):
            tid = gen.make_task_id("steady", n, t, 11, replicate=2, namespace="v2b")
            assert _tightness(tid) == t and tid.split("-t")[-1].split("-")[0] == str(t)


def test_v2_profiles_satisfy_lower_bound_precondition():
    for prof in g2.load_v2_profiles().values():
        for g in prof.values():
            sizes = sorted(g.latency_ms)
            assert sizes == [1, 2, 4, 8, 16, 32] and g.max_batch == 32
            lat = [g.latency_ms[b] for b in sizes]
            per = [g.latency_ms[b] / b for b in sizes]
            assert all(a < b for a, b in zip(lat, lat[1:])) and all(a >= b for a, b in zip(per, per[1:]))
            assert float(f"{g.price_per_s:.6f}") == g.price_per_s


def test_no_price_multipliers_in_profiles():
    import json
    meta = json.loads(g2.V2_PROFILES_PATH.read_text())["_meta"]
    assert "price_multipliers" not in meta and "spot" not in meta.get("price_note", "")

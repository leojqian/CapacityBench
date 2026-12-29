"""Tier (c): pure helpers for the confirmatory validation of the rebuilt profile (seeds, rates, the driver spec,
the B1.8a view, the run-time check). No Modal import; this file is not mounted in the image."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from capacitybench.schema import derive_seed
from modal_profiling import inrun_rebuild as IR
from modal_profiling import specs as S
from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parents[1]


def seed(gpu: str, load: float, container_index: int, b4: bool = False) -> int:
    tag = S.TIERC_B4_SEED_TAG if b4 else S.TIERC_SEED_TAG
    return derive_seed(f"{tag}:{gpu}:{load}", "run", container_index)


def first_load(container_index: int) -> float:
    """Ruling R9: the load phase run first alternates with the container index."""
    return 0.5 if container_index % 2 == 0 else 0.8


def profile_inputs(path=None, expected_sha256=S.TIERC_PROFILES_SHA256) -> dict:
    p = Path(path) if path is not None else ROOT / S.TIERC_PROFILES
    raw = p.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != expected_sha256:
        raise ValueError(f"{p.name}: sha256 {got} differs from the registered {expected_sha256}")
    profiles = json.loads(raw)
    std = profiles["rerank-std"]
    inrun = std["provenance"]["inrun"]
    g_common = float(inrun["g_common"])
    tables = {g: {int(b): float(v) for b, v in o["latency_ms"].items()} for g, o in std["gpus"].items()}
    rates = {}
    for g, t in tables.items():
        rates[g] = {"pair": {ld: 1000 * ld * S.TIERC_BATCH / (t[S.TIERC_BATCH] + g_common) for ld in S.VALIDATION_LOADS}}
        if g in S.TIERC_B4_GPUS:
            rates[g]["b4"] = {S.TIERC_B4_LOAD: 1000 * S.TIERC_B4_LOAD * S.TIERC_B4_BATCH / (t[S.TIERC_B4_BATCH] + g_common)}
    return {"sha256": got, "g_common": g_common, "nb": float(std["nonblocking_overhead_ms"]),
            "gap_model": std["gap_model"], "tables": tables,
            "blocking_ms": {g: float(o["overhead_blocking_ms"]) for g, o in std["gpus"].items()},
            "gamma": {g: float(o["gamma"]) for g, o in inrun["gpus"].items()},
            "sweep": IR.sweep_handler(profiles), "rates": rates}


def driver_spec(gpu: str, container_index: int, variant: str, first_load: float, prof: dict) -> dict:
    if variant not in ("pair", "b4"):
        raise ValueError(f"variant {variant!r} is not 'pair' or 'b4'")
    common = {"wait_ms": S.TIERC_WAIT_MS, "duration_s": S.B18A_PHASE_S, "legacy_sims": False,
              "table": {str(b): h + prof["g_common"] for b, h in prof["tables"][gpu].items()},
              "blocking_ms": prof["g_common"], "o1_home_ms": prof["g_common"] + prof["nb"]}
    if variant == "b4":
        if gpu not in S.TIERC_B4_GPUS:
            raise ValueError(f"{gpu} has no B = 4 phase (only {S.TIERC_B4_GPUS})")
        return {**common, "cls": "B4W20", "max_batch": S.TIERC_B4_BATCH, "loads": [S.TIERC_B4_LOAD],
                "rates_rps": [prof["rates"][gpu]["b4"][S.TIERC_B4_LOAD]],
                "seeds": [seed(gpu, S.TIERC_B4_LOAD, container_index, b4=True)], "o1": False}
    if first_load not in S.VALIDATION_LOADS:
        raise ValueError(f"first_load {first_load} is not one of {S.VALIDATION_LOADS}")
    loads = [first_load] + [ld for ld in S.VALIDATION_LOADS if ld != first_load]
    return {**common, "cls": "B16W20", "max_batch": S.TIERC_BATCH, "loads": loads,
            "rates_rps": [prof["rates"][gpu]["pair"][ld] for ld in loads],
            "seeds": [seed(gpu, ld, container_index) for ld in loads], "o1": True}


def b18a_view(doc: dict, protocol: str = S.TIERC_PROTOCOL) -> dict:
    """A deep copy in which the records of `protocol` read as B1.8a records, each tierc_check also as `paired`."""
    out = copy.deepcopy(doc)
    for gpu, g in out.get("gpus", {}).items():
        kept = []
        for e in g.get("validation", []):
            if e.get("protocol") != protocol:
                continue
            if not e.get("excluded") and not V.is_exact(e):  # a non-exact record would take the legacy clock path
                raise ValueError(f"{gpu} container {e.get('container_index')}: tier (c) record without exact "
                                 f"attribution cannot be viewed as B1.8a")
            e["protocol"] = S.B18A_PROTOCOL
            if e.get("tierc_check"):
                e["paired"] = copy.deepcopy(e["tierc_check"])
            kept.append(e)
        g["validation"] = kept
    return out


def check_record(entry: dict) -> dict:
    """The run-time step: exact attribution and the clock check, never the r of the analysis."""
    if not V.is_exact(entry):
        raise ValueError("tier (c) records need exact attribution")
    line = V.exact_line({**entry, "protocol": S.B18A_PROTOCOL})
    if line["excluded"]:
        entry.update(excluded=True, reason=line["reason"], detail=line["detail"])
    else:
        entry["tierc_check"] = V.line_summary(line)
    return entry


def containers(doc: dict, gpu: str) -> dict:
    return V.b18a_containers(b18a_view(doc), gpu)


def uuid_of(entry: dict) -> str | None:
    return ((entry.get("host") or {}).get("fp_before") or {}).get("uuid")

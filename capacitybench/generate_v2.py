"""v2b task generation (docs/v2/redesign-spec.md; plan 2026-12-23 Tasks 1-3).

The v2b sampler and its tunable parameters live here. They reach generate.py's acceptance loop through
its additive `sampler` hook, so v1 generation, v1 task IDs and the frozen `data/profiles.json` stay
byte-identical. This module never imports `search`, `analytic` or `set_diagnostics`: the R5 thresholds
are set-level checks, and no baseline score may reach per-task generation.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

from capacitybench.schema import GpuOption
from capacitybench.traffic import load_profiles

REPO = Path(__file__).resolve().parent.parent
V2_PROFILES_PATH = REPO / "data" / "v2" / "profiles.json"
PROFILES_V2 = ("embed-small", "rerank-large", "embed-large", "rerank-xl")


@functools.lru_cache(maxsize=1)
def load_v2_profiles() -> dict[str, dict[str, GpuOption]]:
    """profile -> gpu -> GpuOption from data/v2/profiles.json (base prices, before any task multiplier)."""
    return load_profiles(V2_PROFILES_PATH)


@functools.lru_cache(maxsize=1)
def price_multipliers() -> tuple[float, ...]:
    return tuple(float(m) for m in json.loads(V2_PROFILES_PATH.read_text())["_meta"]["price_multipliers"])

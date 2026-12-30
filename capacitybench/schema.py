"""Shared types for CapacityBench. Every module codes against this file (AGENTS.md section 5).

Do not rename, remove or retype a field or signature here without telling the whole team.
Adding an optional field is fine if announced.
"""
from __future__ import annotations

import bisect
import hashlib
import itertools
from typing import Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

# Infinite p95 (dropped requests) must survive a JSON round trip, so inf/nan serialize as
# the JSON constants Infinity/NaN instead of null.
_FROZEN = ConfigDict(frozen=True, ser_json_inf_nan="constants")
_FROZEN_STRICT_KEYS = ConfigDict(frozen=True, ser_json_inf_nan="constants", extra="forbid")

# The settings grid, exactly as in thesis A5 (5,184 configs over the three default GPUs).
DEFAULT_GPUS: list[str] = ["T4", "L4", "A100-40GB"]
GRID: dict[str, list[int]] = {
    "max_batch_size": [1, 4, 16, 32],
    "wait_ms": [0, 20, 50, 100],
    "min_containers": [0, 1, 2, 4],
    "buffer_containers": [0, 1, 2],
    "max_containers": [4, 8, 16],
    "scaledown_window_s": [10, 60, 180],
}
KNOBS: list[str] = ["gpu", *GRID]  # field order of Config; also the lexicographic tie-break order


class GpuOption(BaseModel):
    model_config = _FROZEN
    name: str
    price_per_s: float
    cold_start_ms: int
    max_batch: int
    latency_ms: dict[int, float]  # batch latency in ms by batch size (<= max_batch); v1: 1,2,4,...,64; v2 rebuild: every b <= 16, and 32


class SubsecondSpec(BaseModel):
    """Sub-second structure for steady traffic (preregistration B1.1). Off by default."""

    model_config = _FROZEN
    mode: Literal["poisson", "tick", "gamma"]
    tick_mean_ms: float = Field(20.0, gt=0)
    tick_cv: float = Field(1.0, gt=0)
    spread_ms: float = Field(0.3, ge=0)
    ou_s: float = Field(0.30, ge=0)
    ou_tau_s: float = Field(20.0, gt=0)
    gamma_shape: float = Field(0.36, gt=0)


class TrafficSpec(BaseModel):
    model_config = _FROZEN
    kind: Literal["steady", "diurnal", "burst"]
    horizon_s: int = 300
    base_rps: float
    peak_rps: float = 0.0
    bursts: list[tuple[int, int]] = []  # (start_s, dur_s)
    subsecond: SubsecondSpec | None = None

    @model_validator(mode="after")
    def _subsecond_scope(self) -> "TrafficSpec":
        if self.subsecond is not None and not (self.kind == "steady" and 10 <= self.base_rps <= 100):
            raise ValueError("subsecond requires kind='steady' and 10 <= base_rps <= 100")
        return self

    @model_serializer(mode="wrap")
    def _drop_unset_optionals(self, handler):
        # Keeps old tasks byte-identical: each optional key is dropped when None or empty.
        d = handler(self)
        for key in ("subsecond",):
            if not d.get(key):
                d.pop(key, None)
        return d


class GapModel(BaseModel):
    """Persistent per-container blocking gap in ms (preregistration B1.4). Off unless set on a TaskSpec.

    g = clip(exp(ln median_ms + scale * T), lo_ms, cap_ms), T Student-t(df) ("log_t") or standard normal ("lognormal");
    with probability straggler_p the clipped g is multiplied by (1 + straggler_boost).
    """

    model_config = _FROZEN
    family: Literal["log_t", "lognormal"] = "log_t"
    median_ms: float = 134.0
    scale: float = 0.072
    df: float = 8.0
    lo_ms: float = 111.0
    cap_ms: float = 201.0
    straggler_p: float = 0.0
    straggler_boost: float = 0.30

    @model_validator(mode="after")
    def _check(self) -> "GapModel":
        if not 0.0 < self.lo_ms < self.median_ms < self.cap_ms:
            raise ValueError("GapModel needs 0 < lo_ms < median_ms < cap_ms")
        if not self.scale > 0.0:
            raise ValueError("GapModel needs scale > 0")
        if not self.df > 2.0:
            raise ValueError("GapModel needs df > 2")
        if not 0.0 <= self.straggler_p < 1.0:
            raise ValueError("GapModel needs 0 <= straggler_p < 1")
        if not self.straggler_boost >= 0.0:  # keeps lo_ms a floor of every boosted gap (the lower bound uses it)
            raise ValueError("GapModel needs straggler_boost >= 0")
        return self


class HandlerModel(BaseModel):
    """Per-container multiplier on handler time h(b) (preregistration B1.5): clip(exp(sigma_log * Z), lo, hi)."""

    model_config = _FROZEN
    sigma_log: float = 0.05
    lo: float = 0.85
    hi: float = 1.15

    @model_validator(mode="after")
    def _check(self) -> "HandlerModel":
        if not 0.0 < self.lo < 1.0 < self.hi:
            raise ValueError("HandlerModel needs 0 < lo < 1 < hi")
        return self


class Targets(BaseModel):
    model_config = _FROZEN
    p95_ms: float
    served_frac: float = 0.995
    idle_budget_usd: float


class Config(BaseModel):
    # extra="forbid": an answer with unknown keys is invalid (Review Focus 1).
    model_config = _FROZEN_STRICT_KEYS
    gpu: str
    max_batch_size: int
    wait_ms: int
    min_containers: int
    buffer_containers: int
    max_containers: int
    scaledown_window_s: int


class ConfigSpace(BaseModel):
    """The grid a task allows. Defaults are the Global Constraints grid."""

    model_config = _FROZEN
    gpus: list[str] = DEFAULT_GPUS
    max_batch_size: list[int] = GRID["max_batch_size"]
    wait_ms: list[int] = GRID["wait_ms"]
    min_containers: list[int] = GRID["min_containers"]
    buffer_containers: list[int] = GRID["buffer_containers"]
    max_containers: list[int] = GRID["max_containers"]
    scaledown_window_s: list[int] = GRID["scaledown_window_s"]

    def validate_config(self, c: Config, gpus: dict[str, GpuOption]) -> str | None:
        """None if `c` is a valid config for this space, else a human-readable reason.

        Off-grid values are invalid; they are never rounded to the nearest grid value.
        """
        if c.gpu not in self.gpus or c.gpu not in gpus:
            return f"gpu={c.gpu!r} is not one of {self.gpus}"
        for knob in GRID:
            allowed = getattr(self, knob)
            value = getattr(c, knob)
            if value not in allowed:
                return f"{knob}={value} is not one of {allowed}"
        if c.max_containers < c.min_containers:
            return f"max_containers={c.max_containers} < min_containers={c.min_containers}"
        if c.max_batch_size > gpus[c.gpu].max_batch:
            return f"max_batch_size={c.max_batch_size} exceeds {c.gpu}'s max batch {gpus[c.gpu].max_batch}"
        return None

    def enumerate(self, gpus: dict[str, GpuOption]) -> Iterator[Config]:
        """Every valid config, in deterministic lexicographic order (gpu first, then GRID order)."""
        for values in itertools.product(self.gpus, *(getattr(self, k) for k in GRID)):
            c = Config(**dict(zip(KNOBS, values)))
            if self.validate_config(c, gpus) is None:
                yield c


class SimResult(BaseModel):
    model_config = _FROZEN
    p95_ms: float  # nearest-rank p95 over measured requests, drops as inf; 0.0 when n_requests == 0
    mean_latency_ms: float  # over served (completed) measured requests only; 0.0 if none
    served_frac: float  # 1.0 when n_requests == 0
    idle_usd: float
    cost_usd: float
    n_requests: int
    n_dropped: int
    billed_s: float  # continuous container-seconds billed from t = 0 (not rounded)
    busy_s: float
    cold_start_s: float
    aborted: bool = False  # True only when fail_fast stopped the run (failure certain)
    abort_reason: Literal["drops", "p95", "idle"] | None = None  # set iff aborted


class OracleResult(BaseModel):
    model_config = _FROZEN
    config: Config
    oracle_cost_usd: float  # mean full-simulation cost over the oracle seeds
    heldout_cost_usd: float  # mean cost over the held-out seeds: the numerator of every score
    heldout_passes: int
    evaluated: int


class TaskSpec(BaseModel):
    model_config = _FROZEN
    task_id: str
    scenario: str
    profile: str
    gpus: dict[str, GpuOption]
    traffic: TrafficSpec
    targets: Targets
    space: ConfigSpace
    timeout_ms: int = 30000
    dev_seed: int
    oracle_seeds: list[int]
    heldout_seeds: list[int]
    # Acceptance-only seeds (Ruling R3 revised, independent review finding 3): acceptance criterion 1
    # (the oracle passes >= 4 of 5) is checked here, so held-out passes never decide whether the
    # oracle is good enough. Criteria 2-3 (baselines) use held-out traces; disclosed in A9.
    validation_seeds: list[int] = []
    trace_sha256: dict[int, str] = {}  # seed -> sha256 of arrivals(spec, seed).tobytes()
    oracle: OracleResult | None = None
    baselines: dict[str, dict] = {}
    reserve: bool = False
    substituted_from: str | None = None  # G2 reserve pool; slot substitution note
    # Preregistration B1.4-B1.5. Off by default; unset, the keys are dropped so old task files stay byte-identical.
    gap_model: GapModel | None = None
    handler_model: HandlerModel | None = None
    gap_sha256: dict[int, str] = {}  # seed -> sha256 of the gap table bytes then the handler table bytes (sim)
    # v2: the non-blocking overhead (ms) the p95 target was made with; the prompt and load_test add it. Unset (None),
    # they read data/v2/profiles.json. Dropped when unset, so old task files stay byte-identical.
    nonblocking_overhead_ms: float | None = None
    # v2 D1: the measured re-arm delay R (ms). A batch that opens below max_batch_size with wait_ms > 0 closes at
    # open + wait_ms + R. Unset (None): it closes at open + wait_ms, and the key is dropped (old files byte-identical).
    # Negative, NaN and infinite values are refused (review finding 8).
    rearm_ms: float | None = Field(None, ge=0, allow_inf_nan=False)

    @model_serializer(mode="wrap")
    def _drop_unset_optionals(self, handler):
        d = handler(self)
        for key in ("gap_model", "handler_model", "gap_sha256"):
            if not d.get(key):
                d.pop(key, None)
        if d.get("nonblocking_overhead_ms") is None:  # 0.0 is a value: kept
            d.pop("nonblocking_overhead_ms", None)
        if d.get("rearm_ms") is None:
            d.pop("rearm_ms", None)
        return d


class Answer(BaseModel):
    model_config = _FROZEN_STRICT_KEYS
    config: Config
    predicted_p95_ms: float | None = None
    predicted_cost_usd: float | None = None
    predicted_pass: bool | None = None


class GradeResult(BaseModel):
    model_config = _FROZEN
    valid: bool
    error: str | None
    passes: int
    passed: bool
    mean_cost_usd: float | None
    efficiency: float
    score: float
    violations: dict[str, int]  # keys "p95", "served", "idle"
    overclaim: bool | None
    p95_rel_error: float | None
    cost_rel_error: float | None


def interp_latency(gpu: GpuOption, b: int) -> float:
    """Batch latency in ms for batch size b: linear interpolation over gpu.latency_ms.

    Exact at table sizes. Raises ValueError for b < 1 or b above the largest table size.
    """
    sizes = sorted(gpu.latency_ms)
    if b < 1 or b > sizes[-1]:
        raise ValueError(f"batch size {b} outside {gpu.name}'s latency table {sizes}")
    i = bisect.bisect_left(sizes, b)
    if sizes[i] == b:
        return float(gpu.latency_ms[b])
    lo, hi = sizes[i - 1], sizes[i]
    l_lo, l_hi = gpu.latency_ms[lo], gpu.latency_ms[hi]
    return float(l_lo + (l_hi - l_lo) * (b - lo) / (hi - lo))


def derive_seed(task_id: str, role: str, i: int) -> int:
    """Stable 10-digit seed for (task_id, role, i). Never use Python's hash(): it is salted per process.

    Roles: "dev", "oracle", "heldout", "validation"; "realism" (synthetic draws for the sub-second fit and the
    prompt's expected traffic statistics) and "stability" (report-only diagnostics, never grading). Seeds have 10
    digits so a prompt test can assert that no seed appears in the rendered prompt.
    """
    h = hashlib.sha256(f"{task_id}:{role}:{i}".encode()).hexdigest()
    return 10**9 + int(h[:12], 16) % (9 * 10**9)

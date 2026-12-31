import math

from capacitybench.schema import (
    GRID,
    Config,
    ConfigSpace,
    SimResult,
    TaskSpec,
    derive_seed,
    interp_latency,
)


def test_grid_size(hand_gpu):
    gpus = {g: hand_gpu.model_copy(update={"name": g}) for g in ["T4", "L4", "A100-40GB"]}
    assert sum(1 for _ in ConfigSpace().enumerate(gpus)) == 5184
    assert GRID["wait_ms"] == [0, 20, 50, 100]


def test_interp_exact_and_linear(hand_gpu):
    assert interp_latency(hand_gpu, 4) == 130.0
    assert interp_latency(hand_gpu, 3) == 120.0
    assert interp_latency(hand_gpu, 24) == 280.0


def test_seed_derivation_stable_and_ten_digits():
    s = derive_seed("t1", "heldout", 0)
    assert s == derive_seed("t1", "heldout", 0)
    assert s != derive_seed("t1", "oracle", 0)
    assert len(str(s)) == 10


def test_inf_roundtrip(tiny_task):
    r = SimResult(p95_ms=math.inf, mean_latency_ms=1.0, served_frac=0.5, idle_usd=0, cost_usd=0,
                  n_requests=2, n_dropped=1, billed_s=0, busy_s=0, cold_start_s=0)
    assert SimResult.model_validate_json(r.model_dump_json()) == r
    t = tiny_task.model_copy(update={"baselines": {"naive": {"p95_ms": math.inf}}, "trace_sha256": {1: "ab"}})
    assert TaskSpec.model_validate_json(t.model_dump_json()) == t


def test_config_rejects_extra_keys_and_coerces_strings():
    import pydantic
    import pytest

    c = Config.model_validate({"gpu": "L4", "max_batch_size": "16", "wait_ms": 20, "min_containers": 1,
                               "buffer_containers": 0, "max_containers": 8, "scaledown_window_s": 60})
    assert c.max_batch_size == 16
    with pytest.raises(pydantic.ValidationError):
        Config.model_validate({**c.model_dump(), "region": "us"})


def test_rearm_ms_invalid_values_rejected(tiny_task):
    """Review finding 8 (docs/tasks/03-deferred-review-fixes.md): rearm_ms must be None or a finite value >= 0."""
    import pydantic
    import pytest

    d = tiny_task.model_dump()
    for bad in (-5.0, -1e-9, math.nan, math.inf, -math.inf):
        with pytest.raises(pydantic.ValidationError, match="rearm_ms"):
            TaskSpec.model_validate({**d, "rearm_ms": bad})
    for ok in (None, 0.0, 61.3):
        assert TaskSpec.model_validate({**d, "rearm_ms": ok}).rearm_ms == ok

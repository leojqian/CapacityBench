"""Fixtures shared across modules only (AGENTS.md section 5). Module-only fixtures live in their test file."""
import pytest

from capacitybench.schema import (
    ConfigSpace,
    GpuOption,
    Targets,
    TaskSpec,
    TrafficSpec,
    derive_seed,
)


@pytest.fixture
def hand_gpu() -> GpuOption:
    """The hand-traced GPU from plan Task 2."""
    return GpuOption(
        name="HAND",
        price_per_s=0.0002,
        cold_start_ms=8000,
        max_batch=32,
        latency_ms={1: 100, 2: 110, 4: 130, 8: 160, 16: 220, 32: 340},
    )


@pytest.fixture
def tiny_space() -> ConfigSpace:
    """A 96-config space on the HAND GPU, small enough for exhaustive oracle tests."""
    return ConfigSpace(
        gpus=["HAND"],
        max_batch_size=[1, 4, 16],
        wait_ms=[0, 20],
        min_containers=[0, 1],
        buffer_containers=[0, 1],
        max_containers=[4, 8],
        scaledown_window_s=[10, 60],
    )


@pytest.fixture
def tiny_task(hand_gpu, tiny_space) -> TaskSpec:
    """A small steady task with oracle=None and no stored trace hashes."""
    tid = "tiny-steady"
    return TaskSpec(
        task_id=tid,
        scenario="steady",
        profile="hand",
        gpus={"HAND": hand_gpu},
        traffic=TrafficSpec(kind="steady", base_rps=5.0, horizon_s=300),
        targets=Targets(p95_ms=600.0, idle_budget_usd=0.05),
        space=tiny_space,
        dev_seed=derive_seed(tid, "dev", 0),
        oracle_seeds=[derive_seed(tid, "oracle", i) for i in range(5)],
        heldout_seeds=[derive_seed(tid, "heldout", i) for i in range(5)],
        validation_seeds=[derive_seed(tid, "validation", i) for i in range(5)],
    )


HAND_PASSING_CONFIG = dict(
    gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1,
    buffer_containers=0, max_containers=8, scaledown_window_s=60,
)


@pytest.fixture
def tiny_task_with_oracle(tiny_task) -> TaskSpec:
    """tiny_task plus trace hashes for every seed and an OracleResult from a hand-picked passing config.

    The oracle config is not optimal; grader tests only need its held-out cost. Needs traffic and sim.
    """
    import hashlib

    import numpy as np

    from capacitybench.grade import evaluate
    from capacitybench.schema import Config, OracleResult
    from capacitybench.sim import meets
    from capacitybench.traffic import arrivals

    seeds = [tiny_task.dev_seed, *tiny_task.oracle_seeds, *tiny_task.heldout_seeds, *tiny_task.validation_seeds]
    hashes = {s: hashlib.sha256(arrivals(tiny_task.traffic, s).tobytes()).hexdigest() for s in seeds}
    task = tiny_task.model_copy(update={"trace_sha256": hashes})
    cfg = Config(**HAND_PASSING_CONFIG)
    held = evaluate(task, cfg, task.heldout_seeds)
    orc = evaluate(task, cfg, task.oracle_seeds)
    oracle = OracleResult(
        config=cfg,
        oracle_cost_usd=float(np.mean([r.cost_usd for r in orc])),
        heldout_cost_usd=float(np.mean([r.cost_usd for r in held])),
        heldout_passes=sum(all(meets(task, r).values()) for r in held),
        evaluated=1,
    )
    return task.model_copy(update={"oracle": oracle})

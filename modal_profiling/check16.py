"""Spec 16 (docs/tasks/16-l40s-a100-check.md): pure helpers for the L40S/A100 folded-profile hardware check (the plan,
seeds, rates, the driver spec, item costs and the replacement queue). No Modal import."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from capacitybench.schema import derive_seed
from modal_profiling import plan as P
from modal_profiling import specs as S

ROOT = Path(__file__).resolve().parents[1]

PROFILE = "rerank-deep"
PROFILES = "data/v2/profiles_v2b.json"
PROFILES_SHA256 = "903036d157d980cfd31d00f36f87cab20aaf10ba2faed752a74726628ea5af8f"
GPUS = ("A100-40GB", "L40S")
BATCHES = (4, 16)
CELLS = tuple((g, b) for g in GPUS for b in BATCHES)  # the run order within one container index
WAIT_MS = 0
LOADS = S.VALIDATION_LOADS  # (0.5, 0.8): tier (c)'s loads
K = 5  # fresh containers per (GPU, B)
PHASE_S = S.B18A_PHASE_S  # 60 s warm-up + 600 s measured
REGION = "us-west"
REGION_MULT = S.region_mult(REGION)  # 1.75
SEED_TAG = "check16:r1"
PROTOCOL = "check16"
SESSION = "check16"  # the ledger session
CAP_USD = 60.0
DIR = "check16"
CLASSES_BW = {"DeepB4W0": (4, 0), "DeepB16W0": (16, 0)}  # the Modal classes (check16_modal.BW must match)
CLASS_OF = {b: c for c, (b, _) in CLASSES_BW.items()}
# Billed seconds of one item, the tier (c) formula without O1 (plan.tierc_b4_billed_s with two phases): the host
# calibration, the CPU driver's boot, two phases with their drains, and the GPU container's boot.
ITEM_S = S.CAL_BILLED_S + P.BOOT_S / 2 + len(LOADS) * (PHASE_S + S.B18A_DRAIN_S) + P.BOOT_S


def item_cost_usd(gpu: str) -> float:
    """GPU container and CPU driver for ITEM_S each, at the us-west multiplier."""
    return ITEM_S * P.price_per_s(gpu, REGION_MULT) + ITEM_S * P.driver_price_per_s() * REGION_MULT


def rate_per_s_usd(gpu: str) -> float:
    return item_cost_usd(gpu) / ITEM_S


@dataclass(frozen=True)
class Item:
    gpu: str
    batch: int
    index: int

    @property
    def cell(self) -> tuple[str, int]:
        return (self.gpu, self.batch)

    @property
    def app_name(self) -> str:
        return f"cb16-{self.gpu.lower()}-b{self.batch}-c{self.index}"

    def cost_usd(self) -> float:
        return item_cost_usd(self.gpu)

    def budget_usd(self) -> float:
        """The worst case booked when a child's own cost is unknown (tier (c)'s 1.5 x estimate + $0.05)."""
        return 1.5 * self.cost_usd() + 0.05


def plan_items(k: int = K) -> list[Item]:
    return [Item(g, b, i) for i in range(k) for g, b in CELLS]


def seed(gpu: str, batch: int, load: float, index: int) -> int:
    return derive_seed(f"{SEED_TAG}:{gpu}:B{batch}:{load}", "run", index)


def first_load(index: int) -> float:
    """Tier (c) ruling R9: the load run first alternates with the container index."""
    return 0.5 if index % 2 == 0 else 0.8


def profile_inputs(path=None, expected_sha256: str = PROFILES_SHA256) -> dict:
    p = Path(path) if path is not None else ROOT / PROFILES
    raw = p.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != expected_sha256:
        raise ValueError(f"{p.name}: sha256 {got} differs from the registered {expected_sha256}")
    pr = json.loads(raw)[PROFILE]
    return {"sha256": got, "nb": float(pr["nonblocking_overhead_ms"]),
            "tables": {g: {int(b): float(v) for b, v in pr["gpus"][g]["latency_ms"].items()} for g in GPUS},
            "blocking_ms": {g: float(pr["gpus"][g]["overhead_blocking_ms"]) for g in GPUS}}


def rate(prof: dict, gpu: str, batch: int, load: float) -> float:
    """load x the graded table's full-batch capacity (req/s)."""
    return 1000 * load * batch / prof["tables"][gpu][batch]


def driver_spec(prof: dict, gpu: str, batch: int, index: int) -> dict:
    """The spec profile_modal._validation_body runs (its tier (c) keys): no O1, no live simulation."""
    fl = first_load(index)
    loads = [fl] + [ld for ld in LOADS if ld != fl]
    blk = prof["blocking_ms"][gpu]
    return {"cls": CLASS_OF[batch], "max_batch": batch, "wait_ms": WAIT_MS, "loads": loads,
            "rates_rps": [rate(prof, gpu, batch, ld) for ld in loads],
            "seeds": [seed(gpu, batch, ld, index) for ld in loads], "o1": False, "legacy_sims": False,
            "duration_s": PHASE_S, "table": {str(b): v for b, v in prof["tables"][gpu].items()},
            "blocking_ms": blk, "o1_home_ms": blk + prof["nb"]}


def queue(status: dict, k: int = K) -> list[Item]:
    """The items still to run, in run order: every planned item with no outcome, then one replacement (index k, k+1,
    ...) per excluded (or errored, or incomplete) planned container of its cell. status: {(gpu, B): {index: "usable" | "excluded" | ...}}; an
    index present in it has run. Replacements are not replaced."""
    out = []
    for i in range(k):
        for c in CELLS:
            if i not in status.get(c, {}):
                out.append(Item(c[0], c[1], i))
    for c in CELLS:
        st = status.get(c, {})
        n_repl = sum(1 for i in range(k) if st.get(i) in ("excluded", "error", "incomplete"))
        for j in range(n_repl):
            if k + j not in st:
                out.append(Item(c[0], c[1], k + j))
    return out

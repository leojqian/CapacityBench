"""Measurement plan, cost estimator and hard budget guard. No Modal import; fully unit-testable."""
from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass, field

from modal_profiling import specs as S

BOOT_S = 60.0  # container boot + weight load, billed
COLD_SAMPLE_BILLED_S = 25.0  # ~15-20 s start-up + ~5 s call + scaledown_window
# O1-O3 boot three GPU containers (no-op x2, scorer); no-ops use scaledown_window=2 so their idle time is 2 s each.
O3_BILLED_S = 4 * BOOT_S + 150 + 60 + 120 + (S.O3_DURATION_S + 10) + 3 * 2  # boots + O1 local (3 x 500) + O1 in Modal + O2 + saturation
VALIDATE_BILLED_S = 2 * BOOT_S + S.CAL_BILLED_S + 25 + len(S.VALIDATION_LOADS) * (S.VALIDATION_S + 20)
# Load generators for O2/O3/validation run in a small Modal CPU function (no home-uplink limit); its cost is booked.
DRIVER_CPU, DRIVER_MEM_MIB = S.DRIVER_CPU, S.DRIVER_MEM_MIB
DRIVER_S = {"o3": 3 * 60 + 150 + 60, "validate": VALIDATE_BILLED_S}  # wall seconds the CPU function stays up


O1_CALLS_S = 20  # the driver's 200 sequential O1 calls: the entrypoint books O1Noop's calls as + 20 s


def b18a_fixed_up_s(phase_s: float = S.B18A_PHASE_S) -> float:
    """Expected `fixed_up_s` of a B1.8a run: the Fixed container's life from its @modal.enter (t_enter) to the driver's
    end, as the entrypoint measures it. The host calibration, then Fixed idles through the CPU driver's boot (BOOT_S / 2,
    the CPU boot used for the probes), O1Noop's boot and the 200 O1 calls, then the two load phases with their drains."""
    return (S.CAL_BILLED_S + BOOT_S / 2 + BOOT_S + O1_CALLS_S
            + len(S.VALIDATION_LOADS) * (phase_s + S.B18A_DRAIN_S))


def b18a_billed_s(phase_s: float = S.B18A_PHASE_S) -> float:
    """Billed seconds of one B1.8a container (and, conservatively, of its CPU driver), by the entrypoint's own booking
    formula: fixed_up_s + BOOT_S (Fixed's boot before @enter) + BOOT_S (O1Noop's boot) + 20 (O1Noop's calls).
    analysis.validation_power.container_seconds(L) is this at phase_s = 60 + 60 L."""
    return b18a_fixed_up_s(phase_s) + BOOT_S + BOOT_S + O1_CALLS_S


def tierc_b4_billed_s() -> float:
    """Billed seconds of one tier (c) B = 4 container (and, conservatively, of its CPU driver): the entrypoint's booking
    of Fixed from its @modal.enter to the driver's end (calibration, the CPU driver's boot, one phase and its drain)
    plus Fixed's boot, with no O1 and no O1Noop."""
    return S.CAL_BILLED_S + BOOT_S / 2 + S.B18A_PHASE_S + S.B18A_DRAIN_S + BOOT_S


def driver_price_per_s() -> float:
    return DRIVER_CPU * S.CPU_PRICE_PER_CORE_S + (DRIVER_MEM_MIB / 1024) * S.MEM_PRICE_PER_GIB_S
TOKENISE_MS_PER_PAIR = 0.03


def gap_cost_usd() -> float:
    """CPU-only gap probe: the 4-core driver for every cell plus one small batched container per cell, region-priced."""
    mult = S.region_mult(S.GAP_DRIVER_REGION)  # driver and classes are both pinned to a narrow region (1.75x)
    cls = (S.GAP_CPU * S.CPU_PRICE_PER_CORE_S + S.GAP_MEM_MIB / 1024 * S.MEM_PRICE_PER_GIB_S) * mult
    drv = driver_price_per_s() * mult
    return S.GAP_CELLS * S.GAP_CELL_S * cls + (S.GAP_CELLS * S.GAP_CELL_S + BOOT_S / 2) * drv


# Task 6 probes (CPU only, pinned to S.PROBE_REGION at the narrow 1.75x): (containers, wall s each), driver wall s.
WAIT_BLOCKS_S = len(S.WAITPROBE_WAITS_MS) * S.WAITPROBE_BLOCKS * (S.WAITPROBE_BLOCK_S + 3)  # + ~3 s warm call per block
PROBE_CLASS_S = {"probe_inputplane": (1, BOOT_S / 2 + S.INPUTPLANE_S + 10),
                 "waitprobe": (len(S.WAITPROBE_WAITS_MS), BOOT_S / 2 + WAIT_BLOCKS_S + S.WAITPROBE_SCALEDOWN_S)}
PROBE_DRIVER_S = {"probe_inputplane": BOOT_S + S.INPUTPLANE_S + 10,
                  "waitprobe": BOOT_S / 2 + WAIT_BLOCKS_S + len(S.WAITPROBE_WAITS_MS) * BOOT_S / 2}
REARM_ROUNDS_S = len(S.WAITPROBE_WAITS_MS) * S.REARM_ROUNDS * (S.REARM_PAUSE_S + S.REARM_LEAD_S
                                                               + 2 * S.REARM_HANDLER_MS / 1000 + 1)  # + ~1 s of calls
PROBE_CLASS_S["rearmprobe"] = (len(S.WAITPROBE_WAITS_MS), BOOT_S / 2 + REARM_ROUNDS_S + S.WAITPROBE_SCALEDOWN_S)
PROBE_DRIVER_S["rearmprobe"] = BOOT_S / 2 + REARM_ROUNDS_S + len(S.WAITPROBE_WAITS_MS) * BOOT_S / 2
REARM3_N = len(S.REARM3_WAITS_MS) * S.REARM3_CONTAINERS + len(S.REARM3_SIZE_CTRL) * S.REARM3_SIZE_CONTAINERS
REARM3_STREAM_S = S.REARM3_ROUNDS * (S.REARM_PAUSE_S + S.REARM_LEAD_S + 2 * S.REARM_HANDLER_MS / 1000
                                     + max(S.REARM3_WAITS_MS) / 1000 + 0.5)  # + ~0.5 s of calls per round
PROBE_CLASS_S["rearmprobe3"] = (REARM3_N, BOOT_S / 2 + REARM3_STREAM_S + S.REARM3_SCALEDOWN_S)
PROBE_DRIVER_S["rearmprobe3"] = BOOT_S + REARM3_STREAM_S  # its boot, then the containers' boots and streams in parallel
PROBE_CLASS_S["rearmprobe4"] = PROBE_CLASS_S["rearmprobe3"]
PROBE_DRIVER_S["rearmprobe4"] = BOOT_S + -(-REARM3_N // S.REARM4_PARALLEL) * (BOOT_S / 2 + REARM3_STREAM_S)  # waves
CPU_KINDS = ("gap", "probe_inputplane", "waitprobe", "rearmprobe", "rearmprobe3", "rearmprobe4")  # no GPU, no model
# Echo probe (Task 7, GPU, pinned to S.PROBE_REGION): per container a boot, the warm-up and timed calls, the scaledown
# window; the CPU driver runs the containers of one GPU in turn.
ECHO_CONTAINER_S = BOOT_S + (S.ECHO_WARMUP + S.ECHO_CALLS) * S.ECHO_CALL_S + S.ECHO_SCALEDOWN_S
ECHO_DRIVER_S = BOOT_S / 2 + S.ECHO_CONTAINERS * ECHO_CONTAINER_S


def probe_cost_usd(kind: str) -> float:
    if kind == "echo":
        return probe_plan("echo").cost_usd()
    mult = S.region_mult(S.PROBE_REGION)
    n, cls_s = PROBE_CLASS_S[kind]
    cls = (S.GAP_CPU * S.CPU_PRICE_PER_CORE_S + S.GAP_MEM_MIB / 1024 * S.MEM_PRICE_PER_GIB_S) * mult
    return n * cls_s * cls + PROBE_DRIVER_S[kind] * driver_price_per_s() * mult


def price_per_s(gpu: str, region_mult: float = 1.0) -> float:
    """GPU list price + 2 cores + 8 GiB, per second (the cpu=2, memory=8192 request is billed in full)."""
    return round(
        (
            S.GPU_PRICE_PER_S[gpu]
            + S.CPU_CORES * S.CPU_PRICE_PER_CORE_S
            + (S.MEMORY_MIB / 1024) * S.MEM_PRICE_PER_GIB_S
        )
        * region_mult,
        9,
    )


def est_latency_s(gpu: str, model: str, pairs: int, tokens: int) -> float:
    flops = 2.0 * S.MODELS[model]["nonembed_params"] * tokens * pairs
    return flops / (S.PEAK_TFLOPS[gpu] * 1e12 * S.UTILISATION) + pairs * TOKENISE_MS_PER_PAIR / 1000


def p_grid(dense: bool = False, keys_only: bool = False) -> list[int]:
    """Pairs-per-forward grid: powers of two up to 2048 plus every B x k at the task shapes.

    keys_only (containers after the first): just the points behind the table keys, B x k.
    """
    pts = set() if keys_only else {2**i for i in range(0, 9)}  # 1..256; larger P comes from the B x k points
    pts |= {b * k for b in S.BATCH_KEYS for k in S.K_VALUES}
    if dense:
        pts |= {b * S.DENSE_K for b in range(1, 33)}
    return sorted(pts)


def point_seconds(lat_s: float) -> float:
    """Wall seconds for one point: warm-up (20 iters and 2 s) + timed loop (300 reps and 10 s) + 10% GPU-only, <= 60 s."""
    warm = max(S.WARMUP_ITERS * lat_s, S.WARMUP_S)
    timed = max(S.MAX_REPS * lat_s, S.MAX_TIME_S) * (1 + 1 / S.GPU_ONLY_EVERY)
    return min(S.POINT_CAP_S, warm + timed)


def sweep_budget_s(remaining_s: float) -> float:
    """In-container time limit: the remaining budget less boot, kept under the Modal timeout."""
    return min(remaining_s - BOOT_S, S.SWEEP_TIMEOUT_S - S.SWEEP_SAFETY_S)


# Embedder: one 512-token passage per call, so P = B <= 32 (64 for headroom). The 2026-12-25 run swept this grid.
EMBED_MAX_P = 64
# The bge-m3 extension (spec 12, `run_plan --embed-ext`) is the only user of the larger grid: k passages per request
# (k in EMBED_K_VALUES), so P = B x k <= 256. Every other plan keeps the default grid above, byte for byte.
EMBED_EXT_MAX_P = 256
EMBED_K_VALUES = (1, 2, 4, 8)
EMBED_EXT_ENV = "CB_EMBED_EXT"  # run_plan --embed-ext sets it to "1"; the sweep entrypoint (a child process) reads it


def _argv_out_dir() -> str | None:
    """The `--out-dir` of the running command line (a `modal run ... --out-dir X` entrypoint), if it has one."""
    import sys

    for i, a in enumerate(sys.argv):
        if a == "--out-dir" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--out-dir="):
            return a.split("=", 1)[1]
    return None


def embed_ext_active() -> bool:
    """CB_EMBED_EXT=1 selects the P <= 256 grid only for a command that names the extension's directory as its `--out-dir`.
    No `--out-dir` in argv (the sweep entrypoint then defaults to data/measured, the frozen 2026-12-25 file) or any other
    one: a stray exported variable is ignored. run_plan passes ext=True itself, and its children always get `--out-dir`."""
    if os.environ.get(EMBED_EXT_ENV) != "1":
        return False
    out = _argv_out_dir()
    return out is not None and os.path.basename(os.path.normpath(out)) == EMBED_EXT_DIR


def sweep_grids(model: str, dense: bool, keys_only: bool = False, ext: bool | None = None) -> dict[int, list[int]]:
    """tokens -> pairs-per-forward grid for one container. ext (embedder only; default: the CB_EMBED_EXT env var) selects
    the spec 12 grid: container 1 the full grid to P <= 256, the others the embedder's own table points B x k."""
    if S.MODELS[model]["kind"] == "embedder":
        if embed_ext_active() if ext is None else ext:
            if keys_only:
                return {512: sorted({b * k for b in S.BATCH_KEYS for k in EMBED_K_VALUES if b * k <= EMBED_EXT_MAX_P})}
            return {512: [p for p in p_grid() if p <= EMBED_EXT_MAX_P]}
        return {512: [p for p in p_grid(keys_only=keys_only) if p <= EMBED_MAX_P]}
    return {t: p_grid(dense=dense and t == S.DENSE_TOKENS, keys_only=keys_only) for t in S.TOKENS}


def sweep_seconds(gpu: str, model: str, dense: bool, keys_only: bool = False, ext: bool | None = None) -> float:
    total = BOOT_S
    for tokens, grid in sweep_grids(model, dense, keys_only, ext).items():
        for p in grid:
            lat = est_latency_s(gpu, model, p, tokens)
            if lat * 1000 > S.LATENCY_CEILING_MS:
                continue  # runtime ascent stops here
            total += point_seconds(lat)
    return total


@dataclass(frozen=True)
class Item:
    kind: str  # "sweep" | "cold" | "o3" | "validate" | "gap" | "probe_inputplane" | "waitprobe" | "echo"
    gpu: str
    model: str
    count: int = 1  # sweep: containers; cold: samples
    dense: bool = False
    region: str = ""  # "" = default region; "us-east" = pinned control (everything pinned, 1.75x)
    pin: str = ""  # --pin-overhead-region: pins only the O1/O2/O3/validation classes and the CPU drivers
    driver_mult: float = 0.0  # 0 = the driver is priced like the GPU classes; else its (worst-case) regional multiplier
    container_index: int | None = None  # B1.8a: the container this item runs (planned 0..k-1, replacements k + j)
    protocol: str = ""  # "B1.8a" stamps the item's records; "" = a legacy validate item (120 s phases)
    first_load: float | None = None  # tier (c): the load phase run first (counterbalanced by container index)
    embed_ext: bool = False  # spec 12: an embedder sweep at the P <= 256 grid (plan.embed_ext_plan only)

    @property
    def b18a(self) -> bool:
        return self.kind == "validate" and self.protocol == S.B18A_PROTOCOL

    @property
    def registered(self) -> bool:
        """A registered-design item: B1.8a or tier (c)."""
        return self.b18a or self.kind == "tierc"

    @property
    def region_mult(self) -> float:
        return S.region_mult(self.region or self.pin)

    def seconds(self) -> float:
        if self.kind == "gap":
            return S.GAP_CELLS * S.GAP_CELL_S  # CPU seconds, not GPU; cost_usd prices it separately
        if self.kind in PROBE_CLASS_S:
            n, cls_s = PROBE_CLASS_S[self.kind]
            return n * cls_s
        if self.kind == "echo":
            return self.count * ECHO_CONTAINER_S
        if self.kind == "sweep":
            return sum(sweep_seconds(self.gpu, self.model, self.dense and i == 0, keys_only=i > 0, ext=True if self.embed_ext else None) for i in range(self.count))
        if self.kind == "cold":
            return self.count * COLD_SAMPLE_BILLED_S
        if self.kind == "o3":
            return O3_BILLED_S
        if self.kind == "validate":
            return b18a_billed_s() if self.b18a else VALIDATE_BILLED_S
        if self.kind == "tierc":
            return tierc_b4_billed_s() if self.protocol == S.TIERC_B4_PROTOCOL else b18a_billed_s()
        raise ValueError(self.kind)

    def driver_seconds(self) -> float:
        if self.kind == "echo":
            return ECHO_DRIVER_S
        if self.kind == "tierc":
            return self.seconds()
        return b18a_billed_s() if self.b18a else DRIVER_S.get(self.kind, 0.0)

    def cost_usd(self) -> float:
        if self.kind == "gap":
            return gap_cost_usd()
        if self.kind in PROBE_CLASS_S:
            return probe_cost_usd(self.kind)
        return (self.seconds() * price_per_s(self.gpu, self.region_mult)
                + self.driver_seconds() * driver_price_per_s() * (self.driver_mult or self.region_mult))


@dataclass
class Plan:
    name: str
    items: list[Item] = field(default_factory=list)
    planned_k: dict[str, int] = field(default_factory=dict)  # B1.8a: planned containers per GPU (replacements: k + j)

    def cost_usd(self) -> float:
        return sum(i.cost_usd() for i in self.items)

    def breakdown(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for i in self.items:
            out[i.kind] = out.get(i.kind, 0.0) + i.cost_usd()
        return out

    def split(self, cap_usd: float) -> list["Plan"]:
        """Sequential packing into sessions that each estimate <= cap (the $15 session rule)."""
        sessions, cur, cost = [], [], 0.0
        for it in self.items:
            c = it.cost_usd()
            if c > cap_usd:
                raise BudgetExceeded(f"single item {it} estimates ${c:.2f} > session cap ${cap_usd:.2f}")
            if cur and cost + c > cap_usd:
                sessions.append(Plan(f"{self.name}-s{len(sessions) + 1}", cur, self.planned_k))
                cur, cost = [], 0.0
            cur.append(it)
            cost += c
        if cur:
            sessions.append(Plan(f"{self.name}-s{len(sessions) + 1}", cur, self.planned_k))
        return sessions

    def per_gpu(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for i in self.items:
            out[i.gpu] = out.get(i.gpu, 0.0) + i.cost_usd()
        return out


def build_plan(
    gpus=S.DEFAULT_GPUS,
    models=tuple(S.MODELS),
    containers: int | None = None,
    cold_samples: int = 10,
    o3: bool = True,
    validate: bool = True,
    pinned_control: bool = False,
    pin_overhead: str = "",
    name: str = "full",
) -> Plan:
    plan = Plan(name)
    for gpu in gpus:
        n = containers or S.CONTAINERS_BY_GPU.get(gpu, S.CONTAINERS_DEFAULT)
        if o3:  # O3 first: the overhead abort rules fire before any sweep money is spent on this GPU
            plan.items.append(Item("o3", gpu, S.PRIMARY_MODEL, pin=pin_overhead))
        for m in models:
            plan.items.append(Item("sweep", gpu, m, n, dense=(m == S.PRIMARY_MODEL)))
            plan.items.append(Item("cold", gpu, m, cold_samples))
    if validate:  # after every GPU's O3/sweep: a failing validate can never keep a later GPU from being measured
        plan.items += [Item("validate", gpu, S.PRIMARY_MODEL, pin=pin_overhead) for gpu in gpus]
    if pinned_control:  # optional: one us-east control (sweep + O1/O3) on the cheapest GPU
        plan.items.append(Item("o3", "T4", S.PRIMARY_MODEL, region="us-east"))
        plan.items.append(Item("sweep", "T4", S.PRIMARY_MODEL, 1, region="us-east"))
    return plan


EMBED_EXT_MODEL = "bge-m3"
EMBED_EXT_DIR = "bge_m3_ext"  # under data/measured/; the 2026-12-25 data/measured/bge-m3.json is never written


def embed_ext_plan() -> Plan:
    """Spec 12: only the bge-m3 sweep, on the default GPUs with the 2026-12-25 container counts (T4, L4, A10 3; L40S,
    A100-40GB 5). No O3, cold start or validation: the overhead and cold starts of the 2026-12-25 run stay valid."""
    return Plan("embed-ext", [Item("sweep", g, EMBED_EXT_MODEL, S.CONTAINERS_BY_GPU.get(g, S.CONTAINERS_DEFAULT), embed_ext=True)
                              for g in S.DEFAULT_GPUS])


def pilot_plan(pin_overhead: str = "") -> Plan:
    """T4 and A100-40GB, primary model, 2 containers each (the first with the dense pass), 3 cold starts, O1-O3."""
    items = []
    for gpu in ("T4", "A100-40GB"):  # 2 containers so the spread abort rule can fire (the second is keys-only)
        items += [Item("o3", gpu, S.PRIMARY_MODEL, pin=pin_overhead), Item("sweep", gpu, S.PRIMARY_MODEL, 2, dense=True),
                  Item("cold", gpu, S.PRIMARY_MODEL, 5)]
    items += [Item("validate", gpu, S.PRIMARY_MODEL, pin=pin_overhead) for gpu in ("T4", "A100-40GB")]  # last: cannot block the A100
    return Plan("pilot", items)


def region_exp_plan(region: str = "us-east") -> Plan:
    """Owner-approved region experiment ($1 cap): gap probe (CPU only), then T4 O3 + validation pinned to one region."""
    return Plan("region-exp", [Item("gap", "CPU", "none"),
                               Item("o3", "T4", S.PRIMARY_MODEL, pin=region),
                               Item("validate", "T4", S.PRIMARY_MODEL, pin=region)])


def validate_only_plan(gpu: str, region: str = "us") -> Plan:
    """One tier-1 validation on `gpu`: GPU classes in the broad region (1.15x); the CPU driver runs where the GPU landed
    (priced at the narrow 1.75x, its worst case)."""
    return Plan(f"validate-only-{gpu}", [Item("validate", gpu, S.PRIMARY_MODEL, pin=region, driver_mult=S.REGION_MULT_PINNED)])


# B1.8a run order (addendum item 2, owner decision 3 of 2026-12-25): round j runs container j of every GPU still below
# its planned k, in this order, A10 last. A replacement takes index planned k + j, so it runs at the end of its GPU's
# plan; container_index therefore increases in run order on every GPU.
B18A_GPU_ORDER = ("T4", "L4", "L40S", "A100-40GB", "A10")


def b18a_item(gpu: str, container_index: int) -> Item:
    return Item("validate", gpu, S.PRIMARY_MODEL, pin=S.B18A_REGION, container_index=container_index,
                protocol=S.B18A_PROTOCOL)


def b18a_key(it: Item) -> tuple[int, int]:
    """Run-order key of a B1.8a item: (round = container_index, position of its GPU in the round)."""
    return it.container_index, B18A_GPU_ORDER.index(it.gpu)


def b18a_plan(power_json: str = "data/v2/validation_power.json") -> Plan:
    """The registered B1.8a design: k containers per GPU from variant L10_potvinB of `power_json` (relative paths
    from the repo root), one us-west item per container, in round-robin order (B18A_GPU_ORDER)."""
    from pathlib import Path

    from modal_profiling import validate as V

    p = Path(power_json)
    k = V.planned_containers(p if p.is_absolute() else Path(__file__).resolve().parent.parent / p)
    return Plan("b18a", sorted((b18a_item(g, j) for g, n in k.items() for j in range(n)), key=b18a_key), dict(k))


def b18a_replacements(doc: dict, planned_k: dict[str, int]) -> list[Item]:
    """Every replacement the recorded B1.8a containers call for (B1.8a top-up step 3, addendum item 4): one per planned
    container that ended excluded or with an analysis error, index planned k + j, j counting that GPU's such containers
    in the order their records were stored. A replacement (index >= planned k) is never replaced; a container still
    pending analysis is not decided yet. Listed per GPU in planned_k order (the runner sorts them by b18a_key)."""
    from modal_profiling import validate as V

    out = []
    for gpu, pk in planned_k.items():
        bad = [ci for ci, c in V.b18a_containers(doc, gpu).items()
               if isinstance(ci, int) and ci < pk and c["status"] in ("excluded", "error")]
        out += [b18a_item(gpu, pk + j) for j in range(len(bad))]
    return out


def b18a_topup_plan(topup: dict) -> Plan:
    """The run items of a B1.8a top-up decision (validate.topup_plan's result): none unless it `runs` (all or none
    under the cap); else, per GPU with status "topup", extra_k us-west items from its start_index (one past its last
    container_index, so container_index keeps increasing in run order and the seeds stay keyed by it), in run order.
    planned_k stays the registered plan, so the runner's planned-stage replacements are already done. A top-up item
    that ends excluded is replaced once (b18a_topup_replacements, which the runner adds)."""
    items = [b18a_item(g, r["start_index"] + j) for g, r in topup["gpus"].items() if topup.get("runs")
             and r["status"] == "topup" for j in range(r["extra_k"])]
    return Plan("b18a-topup", sorted(items, key=b18a_key), dict(topup["planned_k"]))


def b18a_topup_replacements(doc: dict) -> list[Item]:
    """Every replacement the stored top-up's containers call for (doc[validate.TOPUP_KEY], when it runs): one per top-up
    container that ended excluded (a GPU region other than us-west included) or with an analysis error, index
    start_index + extra_k + j, j counting that GPU's such containers in the order their records were stored. A
    replacement is never replaced (B1.8a top-up step 3, carried to the top-up)."""
    from modal_profiling import validate as V

    top = doc.get(V.TOPUP_KEY) or {}
    out = []
    for gpu, r in (top.get("gpus") or {}).items():
        if not top.get("runs") or r["status"] != "topup":
            continue
        s, n = r["start_index"], r["extra_k"]
        bad = [ci for ci, c in V.b18a_containers(doc, gpu).items()
               if isinstance(ci, int) and s <= ci < s + n and c["status"] in ("excluded", "error")]
        out += [b18a_item(gpu, s + n + j) for j in range(len(bad))]
    return out


# Tier (c) (ruling R13): the same run order as B1.8a. B = 4 items run after every pair item, replacements included.
TIERC_GPU_ORDER = B18A_GPU_ORDER


def _tierc():
    """Lazy import: tierc -> inrun_rebuild -> build_profiles -> plan would be a cycle at module level."""
    from modal_profiling import tierc

    return tierc


def tierc_item(gpu: str, container_index: int, first_load: float | None = None) -> Item:
    return Item("tierc", gpu, S.PRIMARY_MODEL, pin=S.B18A_REGION, container_index=container_index,
                protocol=S.TIERC_PROTOCOL,
                first_load=_tierc().first_load(container_index) if first_load is None else first_load)


def tierc_b4_item(gpu: str, container_index: int) -> Item:
    if gpu not in S.TIERC_B4_GPUS or not 0 <= container_index < S.TIERC_B4_K:
        raise ValueError(f"no B = 4 item for {gpu} container {container_index} "
                         f"(GPUs {S.TIERC_B4_GPUS}, indices 0..{S.TIERC_B4_K - 1})")
    return Item("tierc", gpu, S.PRIMARY_MODEL, pin=S.B18A_REGION, container_index=container_index,
                protocol=S.TIERC_B4_PROTOCOL, first_load=S.TIERC_B4_LOAD)


def tierc_key(it: Item) -> tuple[int, int, int]:
    """Run-order key: every B = 4 item after every pair item, then (container_index, GPU position)."""
    return it.protocol == S.TIERC_B4_PROTOCOL, it.container_index, TIERC_GPU_ORDER.index(it.gpu)


def tierc_id(it: Item) -> tuple[str, str, int]:
    """Identity of a tier (c) item: pair and B = 4 items share (gpu, index) on L40S and A100-40GB."""
    return it.protocol, it.gpu, it.container_index


def tierc_plan() -> Plan:
    items = [tierc_item(g, j) for g, n in S.TIERC_K.items() for j in range(n)]
    items += [tierc_b4_item(g, j) for g in S.TIERC_B4_GPUS for j in range(S.TIERC_B4_K)]
    return Plan("tierc", sorted(items, key=tierc_key), dict(S.TIERC_K))


def tierc_replacements(doc: dict, planned_k: dict[str, int]) -> list[Item]:
    """The B1.8a replacement rule for the pair containers: one per planned container that ended excluded or with an
    analysis error, index planned k + j (j counting that GPU's such containers in stored order), carrying the
    replaced container's first_load (ruling R9). Replacements, B = 4 items and pending containers are not decided."""
    tierc = _tierc()
    out = []
    for gpu, pk in planned_k.items():
        bad = [ci for ci, c in tierc.containers(doc, gpu).items()
               if isinstance(ci, int) and ci < pk and c["status"] in ("excluded", "error")]
        out += [tierc_item(gpu, pk + j, tierc.first_load(ci)) for j, ci in enumerate(bad)]
    return out


def registered_family(plan: Plan) -> str | None:
    """"B1.8a" for a plan of B1.8a items, the tier (c) protocol for tier (c) items (B = 4 included), else None."""
    fams = {S.B18A_PROTOCOL if it.b18a else S.TIERC_PROTOCOL if it.kind == "tierc" else None for it in plan.items}
    if len(fams) > 1:
        raise ValueError(f"plan {plan.name!r} mixes item families {sorted(map(str, fams))}")
    return fams.pop() if fams else None


def probe_plan(kind: str) -> Plan:
    """One Task 6 probe (probe_inputplane or waitprobe, CPU only) or the Task 7 echo probe (one item per default GPU,
    S.ECHO_CONTAINERS fresh containers each, pinned to S.PROBE_REGION). Runs only with the owner's go-ahead."""
    if kind == "echo":
        return Plan("probe-echo", [Item("echo", g, S.PRIMARY_MODEL, count=S.ECHO_CONTAINERS, region=S.PROBE_REGION)
                                   for g in S.DEFAULT_GPUS])
    return Plan(f"probe-{kind}", [Item(kind, "CPU", "none")])


class BudgetExceeded(RuntimeError):
    pass


class BudgetGuard:
    """Running GPU-seconds x price against a hard USD cap, plus the session (SESSION_CAP_USD) and total (TOTAL_CAP_USD)
    abort rules."""

    def __init__(self, budget_usd: float, prior_total_usd: float = 0.0, session_spent_usd: float = 0.0):
        if budget_usd <= 0:
            raise ValueError("budget_usd must be positive")
        if budget_usd > S.SESSION_CAP_USD:
            raise ValueError(f"--budget-usd {budget_usd} exceeds the ${S.SESSION_CAP_USD:.0f} session cap")
        self.budget_usd = float(budget_usd)
        self.prior_total_usd = prior_total_usd
        self.spent_usd = float(session_spent_usd)  # resumed session: what it already spent counts against the cap
        self.session_spent_at_start = float(session_spent_usd)

    def check_estimate(self, plan: Plan) -> None:
        est = plan.cost_usd()
        left = self.budget_usd - self.spent_usd
        if est > left + 1e-9:
            raise BudgetExceeded(f"plan '{plan.name}' estimated ${est:.2f} exceeds the ${left:.2f} left of ${self.budget_usd:.2f}")
        if self.prior_total_usd + self.spent_usd + est > S.TOTAL_CAP_USD:
            raise BudgetExceeded(f"prior ${self.prior_total_usd + self.spent_usd:.2f} + estimate ${est:.2f} exceeds the ${S.TOTAL_CAP_USD:.0f} total cap")

    def charge(self, gpu: str, seconds: float, region_mult: float = 1.0, enforce: bool = True) -> float:
        """Book spend. enforce=False books it without raising (used on failure paths so the cost is never lost)."""
        self.spent_usd += seconds * price_per_s(gpu, region_mult)
        if not enforce:
            return self.spent_usd
        if self.spent_usd > self.budget_usd:
            raise BudgetExceeded(f"spent ${self.spent_usd:.4f} exceeds budget ${self.budget_usd:.2f}")
        if self.prior_total_usd + self.spent_usd > S.TOTAL_CAP_USD:
            raise BudgetExceeded(f"total spend passed the ${S.TOTAL_CAP_USD:.0f} total cap")
        return self.spent_usd

    def charge_usd(self, usd: float, enforce: bool = False) -> float:
        """Book a cost that is not GPU-seconds (the CPU load-generator function)."""
        self.spent_usd += usd
        if enforce and self.spent_usd > self.budget_usd:
            raise BudgetExceeded(f"spent ${self.spent_usd:.4f} exceeds budget ${self.budget_usd:.2f}")
        return self.spent_usd

    def remaining_usd(self) -> float:
        return max(0.0, min(self.budget_usd - self.spent_usd, S.TOTAL_CAP_USD - self.prior_total_usd - self.spent_usd))

    def remaining_seconds(self, gpu: str, region_mult: float = 1.0) -> float:
        """Wall seconds a container on this GPU may still run; passed to the remote side as its own deadline."""
        return self.remaining_usd() / price_per_s(gpu, region_mult)


def blocking_from_gaps(batches: list[dict], overhead_ms: float) -> dict:
    """Overhead that blocks the GPU, from container-side batch timestamps (no client throughput involved).

    The blocking part is the unclipped median gap (it is measured on the scoring container and does not depend on
    which client or region the O1 round trip came from)

    batches: [{"start": s, "end": s, "n": int}] from one container, in the saturated window. The median idle gap
    between consecutive full batches is the blocking overhead; non-blocking = max(0, O1 - gap) (see the converter).
    """
    bs = sorted(batches, key=lambda b: b["start"])
    full = [b for b in bs if b["n"] == S.O3_BATCH]
    full_frac = len(full) / len(bs) if bs else 0.0
    gaps = [(b2["start"] - b1["end"]) * 1000 for b1, b2 in zip(bs, bs[1:]) if b1["n"] == S.O3_BATCH and b2["n"] == S.O3_BATCH]
    med = statistics.median(gaps) if gaps else None
    return {"full_frac": full_frac, "median_gap_ms": med, "n_gaps": len(gaps),
            "blocking_ms": None if med is None else max(med, 0.0)}


def o3_verdict(throughput_rps: float, handler_ms: float, overhead_ms: float, batch: int = S.O3_BATCH, tol: float = 0.03,
               gaps: dict | None = None) -> dict:
    """Does the per-call overhead block the GPU? Compare measured throughput with two predictions.

    With `gaps` (blocking_from_gaps), blocking_ms comes from the in-container gaps; the run must be saturated
    (>= 90% full batches) or the verdict is "unsaturated" with no blocking estimate.
    """
    overlap = batch / (handler_ms / 1000)
    block = batch / ((handler_ms + overhead_ms) / 1000)
    d_overlap = abs(math.log(throughput_rps / overlap))
    d_block = abs(math.log(throughput_rps / block))
    if abs(math.log(overlap / block)) < 2 * tol:
        verdict = "inconclusive"
    else:
        verdict = "overlaps" if d_overlap < d_block else "blocks"
    cycle_ms = batch / throughput_rps * 1000
    blocking = min(max(cycle_ms - handler_ms, 0.0), overhead_ms)
    if gaps is not None:
        if gaps["full_frac"] < S.O3_MIN_FULL_FRAC or gaps["blocking_ms"] is None:
            verdict, blocking = "unsaturated", None
        else:
            blocking = gaps["blocking_ms"]
    return {
        "verdict": verdict,
        # overhead that serialises with the GPU (goes into the table) vs overlapped (subtract from the target)
        "blocking_ms": blocking,
        "nonblocking_ms": None if blocking is None else max(0.0, overhead_ms - blocking),
        "gaps": gaps,
        "throughput_rps": throughput_rps,
        "pred_overlap_rps": overlap,
        "pred_block_rps": block,
        "handler_ms": handler_ms,
        "overhead_ms": overhead_ms,
    }

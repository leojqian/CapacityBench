"""Static specs for the profile-measurement harness: models, GPUs, prices, request shapes.

No third-party imports: this file is also mounted into the Modal container
(`add_local_python_source("specs")`), so keep it dependency-free.
"""
import json
import os

# Modal list prices, USD per second (research_notes/CapacityBench profile measurement design, read 2026-12-23).
GPU_PRICE_PER_S = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
}
CPU_PRICE_PER_CORE_S = 0.0000131
MEM_PRICE_PER_GIB_S = 0.00000222
CPU_CORES = 2
MEMORY_MIB = 8192  # task text must state the same request

# Default GPU set; A100-80GB (--gpus) and H100 (--h100) are optional and off by default.
DEFAULT_GPUS = ("T4", "L4", "A10", "L40S", "A100-40GB")
# Likely oracle picks get more containers (hardware variance matters most there); the rest get 3.
CONTAINERS_DEFAULT = 3
CONTAINERS_BY_GPU = {"A100-40GB": 5, "L40S": 5}
REGION_MULT_PINNED = 1.75  # Modal docs (region selection > pricing): narrow region (us-west, us-east) 1.75x
REGION_MULT_BROAD = 1.15  # broad region ("us", "eu", "ap")
BROAD_REGIONS = ("us", "eu", "ap")


def region_mult(region: str) -> float:
    """Price multiplier for a container region ("" = unpinned = 1.0)."""
    if not region:
        return 1.0
    return REGION_MULT_BROAD if region in BROAD_REGIONS else REGION_MULT_PINNED

# Dense fp16 tensor peak, TFLOPS (vendor datasheets, from memory, used only for the cost estimate).
PEAK_TFLOPS = {"T4": 65.0, "L4": 121.0, "A10": 125.0, "L40S": 362.0, "A100-40GB": 312.0, "A100-80GB": 312.0, "H100": 989.0}
UTILISATION = 0.22

# Revisions fetched 2026-12-23 from https://huggingface.co/api/models/<id> (field "sha").
MODELS = {
    "bge-reranker-v2-m3": {
        "hf_id": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "kind": "reranker-seqcls",
        "nonembed_params": 303e6,  # XLM-R large encoder, embeddings excluded
        "primary": True,
    },
    "qwen3-reranker-0.6b": {
        "hf_id": "Qwen/Qwen3-Reranker-0.6B",
        "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "kind": "reranker-causal",
        "nonembed_params": 440e6,
        "primary": False,
    },
    # Embedder choice: bge-m3 over bge-large-en-v1.5. It is the most downloaded large open embedder
    # (29.4M/month vs 15.6M), is a 568M XLM-R model with 8k context so 512-token ingestion passages are
    # native, and shares its architecture family with the primary reranker (one tokeniser, one code path).
    "bge-m3": {
        "hf_id": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "kind": "embedder",
        "nonembed_params": 303e6,
        "primary": False,
    },
}
PRIMARY_MODEL = "bge-reranker-v2-m3"

TOKENS = (256, 512)  # tokens per (query, passage) pair, or per passage for the embedder
# Request shapes behind the derived profiles (name -> model, tokens, k). The embedder is one 512-token passage per call.
SHAPES = {"rerank-std": (256, 20), "rerank-deep": (512, 50), "embed-bge-m3": (512, 1)}
QUERY_TOKENS = 20
BATCH_KEYS = (1, 2, 4, 8, 16, 32)  # profile table keys (max_batch 32)
K_VALUES = (10, 20, 50)
DENSE_K = 20
DENSE_TOKENS = 256  # matches rerank-std (256 tokens, k=20) so the interpolation-error check runs

SOFTWARE = {  # pinned in the image; recorded in provenance
    "torch": "2.6.0",
    "transformers": "4.51.3",  # attn_implementation="sdpa", no torch.compile
    "huggingface_hub": "0.30.2",
    "numpy": "2.2.4",
}

# Measurement protocol constants.
WARMUP_ITERS, WARMUP_S = 20, 2.0
# Timed loop: at least 300 reps AND at least 10 s (whichever is longer); warm-up: at least 20 iterations AND 2 s.
MAX_REPS, MAX_TIME_S = 300, 10.0
POINT_CAP_S = 60.0  # hard cap on warm-up + timed loop for one point (slow points get fewer reps; n is recorded)
GPU_ONLY_EVERY = 10  # GPU-only layer is timed on every 10th repetition so it does not eat the point budget
LATENCY_CEILING_MS = 90000.0  # stop ascending P above this median latency (a 34 s point still gets n >= 1)
SWEEP_TIMEOUT_S = 3600  # Modal timeout= of the sweep class
SWEEP_SAFETY_S = 300  # in-container deadline stays this far under the Modal timeout
MICRO_BATCH_TOKENS_PER_GIB = 2048  # handler micro-batch: <= this many tokens per GiB of GPU memory per forward
OUTLIER_FRAC = 0.25
COLD_WAIT_S = 30
COLD_REUSE_RETRIES = 3  # a reused container's sample is discarded, then the wait grows by COLD_WAIT_S
COLD_SCALEDOWN_S = 2
O3_DURATION_S, O3_THREADS, O3_BATCH, O3_WAIT_MS = 60, 128, 32, 100
O3_K, O3_TOKENS = 1, 256  # Ruling: handler time must be comparable to the ~90 ms overhead, so k=1 not k=20
O3_SKIP_S = 5.0  # warm-up of the saturation run excluded from throughput
O3_MIN_FULL_FRAC = 0.9

# Modal CPU function that generates O2/O3/validation load from inside Modal (no GPU, no home-uplink limit).
DRIVER_CPU, DRIVER_MEM_MIB = 4, 4096

# O1/O2 payloads (bytes of passage text per call) and the O2 batch sizes.
PAYLOAD_BYTES = {"tiny": 0, "std": 20 * 2000, "deep": 50 * 2000}
O2_BATCHES = (1, 4, 16, 32)
O2_ROUNDS = 200
NOOP_CALLS, NOOP_WARMUP = 500, 50

# Abort rules (design report): $15 per session and a total cap, plus mechanical stops. The total cap was $50 and is
# $110 by the owner's decision of 2026-12-25 (it covers the spend so far, the B1.8a validation budget and probes),
# $150 by the owner's go-ahead of 2026-12-28 (the profile-rebuild confirmatory run; prereg Deviations table), and
# $180 for the tier (c) confirmatory run (TIERC_BUDGET_USD below sits inside it), and $210 by the owner's go-ahead
# of 2026-12-30 (headroom for Modal preemptions during tier (c); prereg Deviations table).
SESSION_CAP_USD, TOTAL_CAP_USD = 15.0, 210.0
O1_RANGE_MS, O1_MAX_IQR_MS = (50.0, 150.0), 30.0
O1_RANGE_PINNED_MS = (5.0, 300.0)  # in-Modal client with the overhead classes pinned to one region
SWEEP_OVERRUN_RESERVE_S = 2 * 300  # GPU seconds held back from each sweep budget for deadline overrun
SPREAD_MAX = 0.25
VALIDATION_TOL, VALIDATION_FAIL_GPUS = 0.10, 2
# Per-host validation: the validation container times the table keys (B x k pairs, rerank-std shape) on its own GPU
# at start-up; the simulation then uses that host's table. Short timing (host speed differs by a constant factor).
CAL_KEYS = (1, 2, 4, 8, 16)  # the table keys up to VALIDATION_BATCH
CAL_WARM, CAL_REPS, CAL_POINT_CAP_S, CAL_BILLED_S = 3, 10, 15.0, 90.0
# Region gap probe: a CPU-only @modal.batched no-op, closed loop like O3. 2 regions x 2 wait_ms x 2 payloads = 8 cells.
GAP_DRIVER_REGION = os.environ.get("CB_GAP_DRIVER_REGION", "us-east")  # override for a driver-region repeat
GAP_CLASS_REGIONS = ("us-east", "us-west")
GAP_WAITS_MS = (10, 100)
GAP_PAYLOADS = {"small": 100, "std": PAYLOAD_BYTES["std"]}
GAP_WINDOW_S, GAP_SKIP_S, GAP_THREADS, GAP_SEQ_CALLS = 60, 5.0, 192, 30
GAP_CELL_S = 90.0  # wall seconds per cell: start-up + warm + window + sequential calls
GAP_CELLS = len(GAP_CLASS_REGIONS) * len(GAP_WAITS_MS) * len(GAP_PAYLOADS)
GAP_CPU, GAP_MEM_MIB = 2, 1024  # cpu=2 like the GPU classes
GAP_HANDLER_MS = 150  # fixed sleep in the probe handler: batches then take 150 ms, so one driver can keep a co-located class saturated
GAP_CLIENT_LIMIT_RATIO = 0.9  # achieved rps below this share of container capacity: the client, not the container, is the limit
REGION_EXP_DIR = "region_exp"
# Task 6 probes (CPU only, us-west like the benchmark; owner go-ahead needed before any run).
PROBE_REGION = "us-west"
INPUTPLANE_RPS, INPUTPLANE_S, INPUTPLANE_SEED, INPUTPLANE_MAX_INPUTS = 50, 60, 7, 200  # Poisson client into one container
INPUTPLANE_FILE = "inputplane_probe.json"
# wait_ms probe: one container per wait_ms (Modal fixes wait_ms per batched method), kept warm across alternating blocks
WAITPROBE_WAITS_MS, WAITPROBE_BLOCKS, WAITPROBE_BLOCK_S, WAITPROBE_SKIP_S = (10, 100), 3, 20, 2.0
WAITPROBE_SCALEDOWN_S = 60  # longer than one block of the other level, so each level keeps its container
WAITPROBE_FILE = "wait_probe.json"
# Re-arm probe (PR #6 review, 2026-12-28), second design: per round, one call opens a batch alone (sent
# REARM_LEAD_S before the rest), whose REARM_HANDLER_MS handler keeps the container busy while REARM_QUEUED more calls
# arrive and queue; wait-10 and wait-100 classes alternate. A round counts only if it ran as exactly those two batches on
# one container (the premise). Re-arm (the grader's rule) is read when the median gap before the queued batch is longer
# at wait 100 than at wait 10 by more than REARM_THRESHOLD_MS, with at least REARM_MIN_ROUNDS counted rounds per level.
REARM_ROUNDS, REARM_QUEUED, REARM_LEAD_S, REARM_HANDLER_MS = 20, 8, 0.4, 1000
REARM_PAUSE_S, REARM_THRESHOLD_MS, REARM_MIN_ROUNDS = 1.0, 45.0, 10
REARM_FILE = "rearm_probe.json"
REARM_FIRST_FILE = "rearm_probe_design1.json"  # the first design (36 calls at once): its premise failed
# Re-arm probe, design 3 (rebuild design review 2026-12-28; owner go-ahead up to $0.45). Per container, rounds alternate
# full-queued (a lone lead call, then max_batch_size more, so the second batch is full when the container frees) and
# partial-queued (half that many). Delta = a container's median partial gap - its median full gap, which removes the
# container's own gap. A round counts only if it ran as two batches on one container, sizes 1 then the queued count,
# and every queued call was accepted (spawn returned) at least REARM3_ACCEPT_MARGIN_S before the lead batch ended.
REARM3_WAITS_MS, REARM3_BATCH, REARM3_CONTAINERS = (0, 10, 20, 50, 100), 16, 4  # containers per wait level
REARM3_SIZE_CTRL, REARM3_SIZE_CONTAINERS = ((1, 20), (4, 20)), 3  # (max_batch_size, wait_ms): small-b gap control
REARM3_ROUNDS, REARM3_MIN_ROUNDS, REARM3_MIN_CONTAINERS = 16, 5, 3  # rounds per container; counted rounds per kind
REARM3_ACCEPT_MARGIN_S, REARM3_SCALEDOWN_S = 0.1, 10
REARM3_TRANSPORT_MS = (42.0, 71.0)  # the in-run B1.8a per-container contrasts at wait 10 (both checks of 2026-12-28)
REARM3_INRUN_D10_MS = 62.2  # the review's in-run wait-10 median (both batch sizes controlled): the transport fallback
REARM3_GET_TIMEOUT_S = 120
# Design 4 (owner go-ahead 2026-12-28, up to $0.40): design 3's classes and rounds, but every call through .remote (the
# benchmark's path; design 3's .spawn path was slower and noisier), at most REARM4_PARALLEL containers at a time. The
# premise check uses each queued call's client send time (a lower bound on its arrival) in place of acceptance. Extra
# transport check: the full-queued gap at max_batch_size 16 must lie in REARM4_FULL_TRANSPORT_MS (in-run 88-104 ms).
REARM4_PARALLEL, REARM4_FULL_TRANSPORT_MS, REARM4_FILE = 7, (80.0, 130.0), "rearm_probe_design4.json"
REARM3_FILE = "rearm_probe_design3.json"
# Echo probe (validation prerequisites Task 7; GPU, owner go-ahead needed before any run): a no-op handler on each GPU
# with the production request body (PAYLOAD_BYTES["std"]), timestamped at client send, handler entry, handler exit and
# client receive, over ECHO_CONTAINERS fresh containers per GPU. Per-GPU overheads are kept only if the per-GPU
# intervals separate in 2 sessions on different days (research: validation run prerequisites, item 4).
ECHO_CONTAINERS, ECHO_CALLS, ECHO_WARMUP = 3, 200, 20
ECHO_CALL_S = 0.2  # planning allowance per sequential call (O1 medians are 124-146 ms)
ECHO_SCALEDOWN_S = 2
ECHO_FILE = "echo_probe_{gpu}.json"
VALIDATION_LOADS, VALIDATION_S, VALIDATION_BATCH, VALIDATION_WAIT_MS = (0.5, 0.8), 120, 16, 10
# Hard guard (preregistration B1.8a addendum, 2026-12-25): no validation run may start until the B1.8a execution
# prerequisites are implemented, tested and reviewed. runner.run_plan and profile_modal.py::validate refuse every
# validate item while this is False; only tests may bypass it, by monkeypatching it. Set it to True only when all of
# these have landed: the end-to-end check, the top-up re-estimate and 10-minute load phases (B1.8a's own list);
# C1 abort only at planned k (interim verdicts "pending"); I1a non-us-west host = excluded run; I1b usable-container
# counting with replace-once; I1c a k-container-per-GPU us-west plan, round-robin, with a per-container resume;
# I2 protocol and duration_s stamped and filtered, so non-B1.8a runs are never pooled; I3 a run-length-independent
# FIFO rule (registered in a further addendum); I4 the offline PIT false-fail check and distinct PIT seeds per run;
# M1 arrival seeds keyed by (GPU, load, run index). Set to True by the owner on 2026-12-26, after the final review;
# the closing commits are named in that commit's message and in preregistration item 7.
B18A_READY = True
# B1.8a decision constants (validation prerequisites, Task 2). Potvin et al. (2008) Method B: alpha 0.0294 per side
# (a 94.12% interval) at the planned look and after the top-up. A condition is (GPU, load) in B18A_REGION only.
B18A_PROTOCOL, B18A_ALPHA, B18A_REGION = "B1.8a", 0.0294, "us-west"
# The B1.8a validation budget cap (planned runs, replacements and any top-up): $60, owner decision 2026-12-25 (was $40).
B18A_BUDGET_USD = 60.0
# The only causes for excluding a run, each decided before its log ratio r is computed.
# count_mismatch: added 2026-12-26 during the run (preregistration Deviations row of that date). clock and
# container_change: B1.8a addendum 3 (exact attribution, the restart), measurement faults of exact records.
B18A_REASONS = ("did_not_start", "wrong_gpu", "loadgen_error", "incomplete_trace", "fifo", "region", "schedule_timeout",
                "count_mismatch", "clock", "container_change")
B18A_FIFO_SIZING = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "data", "v2",
                                "fifo_rule_sizing.json")


def _fifo_rule() -> tuple:
    """(tau ms, p_max) of the B1.8a FIFO rule, sized offline by analysis/fifo_rule_sizing.py. (None, None) inside the
    Modal image, where only specs.py and validate.py are mounted; the rule is applied locally, after the run."""
    try:
        with open(B18A_FIFO_SIZING) as f:
            chosen = json.load(f)["chosen"]
    except FileNotFoundError:
        return None, None
    return float(chosen["tau_ms"]), float(chosen["p_max"])


B18A_FIFO_TAU_MS, B18A_FIFO_PMAX = _fifo_rule()
B18A_ANALYSIS_ERROR_STOP = 2  # containers with an analysis error in the measured file (replacements count): plan stops
B18A_RUNTIME_FAILURE_STOP = 2  # runtime-failure exclusions (did_not_start, incomplete_trace) in one run_plan session:
# the plan stops, recorded as a stop (validate.STOP_KEY), as a systematic failure would otherwise burn every container
# B1.8a load phase: 60 s warm-up + 600 s scored (L = 10). VALIDATION_S = 120 stays: legacy records and legacy runs.
B18A_PHASE_S = 660
# Modal timeout= of the validation drivers (the CPU functions that run a B1.8a phase pair). Modal (docs, Timeouts, read
# 2026-12-25 via Context7): timeout bounds one input's execution time per attempt (it restarts on a retry), excludes
# scheduling, and bounds @modal.enter startup too unless startup_timeout is set. A driver waiting on a GPU class is
# executing, so its body is: Fixed's warm call (calibration and boot again if it had scaled down), O1Noop's first call
# (queue and boot: the schedule limit), 200 O1 calls, then two phases each with a drain of in-flight requests.
B18A_BOOT_S, B18A_O1_S, B18A_DRAIN_S = 60, 60, 20  # boot = plan.BOOT_S; drain = the power model's 20 s slack per load
B18A_DRIVER_TIMEOUT_S = 2200  # >= 90 + 60 + 600 + 60 + 2 x (660 + 20) = 2170
B18A_DRIVER_START_S = 120  # the CPU driver's own queue and boot before its timeout starts (not covered by it)
B18A_WALL_MARGIN_S = 120  # fixed slack past probe + driver start + timeout in the smallest B1.8a item budget (not billed)
# Evidence a failed B1.8a child leaves in its output, for the runner: the GPU probe answered (its region and container),
# and a load phase finished (printed by the driver, streamed by `modal run`, and again by the entrypoint on return).
B18A_PROBE_MARKER, B18A_PHASE_MARKER = "CB_B18A_PROBE=", "CB_B18A_PHASE="
# A model-record mismatch (runner.check_model_record) printed by the entrypoint: a plan stop, never an exclusion.
B18A_MODEL_MARKER = "CB_B18A_MODEL_MISMATCH="
# The probe's host is not the requested GPU (validate.gpu_name_matches on nvidia-smi's name), printed by the entrypoint
# with JSON {name, region, container_id}: an excluded container (wrong_gpu, replaced once), never a runtime failure.
B18A_WRONG_GPU_MARKER = "CB_B18A_WRONG_GPU="
A100_SCHEDULE_TIMEOUT_S = 15 * 60  # queue time before the container reports "started"
SCHEDULE_TIMEOUT_S = 600  # first call to any GPU container (O1Noop warm-up, O2/O3 server, Fixed, Cold): queue + boot limit
# Echo driver: each of its containers may wait the full schedule limit (first_call), then makes its warm-up and timed
# calls in turn, so its Modal timeout covers ECHO_CONTAINERS x (schedule limit + call time).
ECHO_DRIVER_TIMEOUT_S = int(ECHO_CONTAINERS * (SCHEDULE_TIMEOUT_S + (ECHO_WARMUP + ECHO_CALLS) * ECHO_CALL_S)) + 1
SCHEDULE_MSG = "CB_SCHEDULE_TIMEOUT"  # in the exception text and printed as CB_SCHEDULE_TIMEOUT=1 for the runner


def fit_text(count_tokens, tokens: int, word: str = "capacity", slack: int = 16, tol: int = 32) -> str:
    """Text of about tokens+slack tokens (not thousands): count_tokens(text) must land in [tokens, tokens+tol].

    Fast tokenisers tokenise the whole string before truncating, so over-long text inflates handler CPU time.
    """
    n = tokens + slack
    for _ in range(6):
        text = " ".join([word] * n)
        got = count_tokens(text)
        if tokens <= got <= tokens + tol:
            return text
        n = max(1, round(n * (tokens + slack) / max(got, 1)))  # proportional: converges for any tokens-per-word ratio
    raise AssertionError(f"could not build a ~{tokens}-token text (last count {got})")


# Tier (c): the paid confirmatory validation of the rebuilt profile (controller rulings R9, R12, R25).
# Set True only in a reviewed commit after preregistration Addendum 5; every other commit keeps it False.
TIERC_READY = True
TIERC_PROTOCOL, TIERC_B4_PROTOCOL = "tierc", "tierc-b4"
TIERC_BATCH, TIERC_WAIT_MS, TIERC_B4_BATCH, TIERC_B4_LOAD = 16, 20, 4, 0.8
TIERC_B4_GPUS = ("L40S", "A100-40GB")
TIERC_B4_K = 4  # containers per B = 4 GPU
TIERC_K = {"T4": 12, "L4": 12, "A10": 12, "L40S": 6, "A100-40GB": 6}  # B = 16 containers per GPU (option A)
TIERC_BUDGET_USD = 110.0  # ruling R12: $77, raised to $110 by the owner's go-ahead of 2026-12-30 (preemption headroom)
TIERC_ALPHA = 0.05  # per side (a 90% interval), single stage
TIERC_SEED_TAG, TIERC_B4_SEED_TAG = "validate:r3", "validate:r3b4"
TIERC_PROFILES = "data/v2/profiles_rebuilt.json"
TIERC_PROFILES_SHA256 = "ff8806a4183d02bfe5d595181d98afe64d0c4002dab64e8ada19c18aed76feaf"
TIERC_CALIBRATION_SHA256 = "42412270a6d59591cb7175537d19f7415dc2d66862e6b780eac81bdf847eda02"
TIERC_B4_DRIVER_TIMEOUT_S = 1500
TIERC_DIR = "tierc"
TIERC_SESSION = "tierc"  # the ledger session name
TIERC_WINDOW_UTC = (4.0, 12 + 40 / 60)  # hours; a warning, not a rule

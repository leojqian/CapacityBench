"""Static specs for the profile-measurement harness: models, GPUs, prices, request shapes.

No third-party imports: this file is also mounted into the Modal container
(`add_local_python_source("specs")`), so keep it dependency-free.
"""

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
REGION_MULT_PINNED = 1.75  # Modal: narrow region (us-east) costs 1.75x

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
DENSE_TOKENS = 512

SOFTWARE = {  # pinned in the image; recorded in provenance
    "torch": "2.6.0",
    "transformers": "4.51.3",  # attn_implementation="sdpa", no torch.compile
    "huggingface_hub": "0.30.2",
    "numpy": "2.2.4",
}

# Measurement protocol constants.
WARMUP_ITERS, WARMUP_S = 20, 2.0
MAX_REPS, MAX_TIME_S, MIN_REPS = 300, 10.0, 3
POINT_CAP_S = 60.0  # hard cap on warm-up + timed loop for one point (fewer reps on very slow points)
LATENCY_CEILING_MS = 30000.0  # stop ascending P above this median latency
MICRO_BATCH_TOKENS_PER_GIB = 2048  # handler micro-batch: <= this many tokens per GiB of GPU memory per forward
OUTLIER_FRAC = 0.25
COLD_WAIT_S = 30
COLD_SCALEDOWN_S = 2
O3_DURATION_S, O3_THREADS, O3_BATCH, O3_WAIT_MS = 60, 128, 32, 100

# O1/O2 payloads (bytes of passage text per call) and the O2 batch sizes.
PAYLOAD_BYTES = {"tiny": 0, "std": 20 * 2000, "deep": 50 * 2000}
O2_BATCHES = (1, 4, 16, 32)
O2_ROUNDS = 100
NOOP_CALLS = 200

# Abort rules (design report): $15 per session, $50 in total, plus mechanical stops.
SESSION_CAP_USD, TOTAL_CAP_USD = 15.0, 50.0
O1_RANGE_MS, O1_MAX_IQR_MS = (50.0, 150.0), 30.0
SPREAD_MAX = 0.25
VALIDATION_TOL, VALIDATION_FAIL_GPUS = 0.10, 2
VALIDATION_LOADS, VALIDATION_S, VALIDATION_BATCH, VALIDATION_WAIT_MS = (0.5, 0.8), 120, 16, 10
A100_SCHEDULE_TIMEOUT_S = 15 * 60

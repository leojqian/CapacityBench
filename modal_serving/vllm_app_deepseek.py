"""CapacityBench: DeepSeek-V4.1-Flash-1214 (added 2026-12-23, before frozen-v2) served with vLLM on Modal (OpenAI-compatible, tool calling on).

Deploy:  modal deploy modal_serving/vllm_app_deepseek.py
Prefetch (CPU only, once, ~511 GB): modal run modal_serving/vllm_app_deepseek.py::prefetch
Stop:    modal app stop capacitybench-vllm-deepseek

Auth: vLLM `--api-key` read from Modal Secret `capacitybench-vllm-key` (env var VLLM_API_KEY).
Create it with: modal secret create capacitybench-vllm-key VLLM_API_KEY=<random>

Serve flags follow the official vLLM recipe for DeepSeek-V4.1-Flash-1214 (fp8_1214 variant), with
tensor parallel 4 on H200 and the engram weights offloaded to CPU (about 23.6 GiB of host RAM per rank).
"""
import os
import subprocess
import threading

import modal

APP_NAME = "capacitybench-vllm-deepseek"
VLLM_VERSION = "0.35.0"  # recipe needs >= 0.31.0; the deepseek_v41 tool and reasoning parsers are in 0.34.0 and 0.35.0
VLLM_PORT = 8000
MINUTES = 60
MAX_CONTAINERS = 1  # 4 H200 per container: keep fan-out cost minimal
SCALEDOWN = 5 * MINUTES
GPU = "H200:4"
TP = 4
MEMORY_MIB = 256 * 1024  # recipe offloads ~23.6 GiB per rank (4 ranks) to host RAM; leave headroom

SHORT = "deepseek-v4.1-flash"
REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"  # main at 2026-12-23
EXTRA = [
    "--tokenizer-mode", "deepseek_v41",
    "--tensor-parallel-size", str(TP),
    "--engram-config", '{"cpu_offload":true}',
    "--tool-call-parser", "deepseek_v41",
    "--enable-auto-tool-choice",
    "--reasoning-parser", "deepseek_v41",
    "--language-model-only",  # recipe's text_only option: our prompts are text, so skip the vision encoder (text outputs unchanged)
]

# CUDA 13.0 toolkit, matching torch 2.14.0's CUDA 13.0.3 runtime. The DSV4.1 Hopper indexer calls DeepGEMM, whose JIT
# runs the system nvcc and aborts the engine below 12.9: on the 12.8.1 image the apps above use, every container died in
# kernel warmup ("NVCC version must be at least 12.9") and Modal restarted it about every 8 minutes (2026-12-23).
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_USE_RUST_FRONTEND": "1",
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",  # first load of the 511 GB checkpoint is long
        # JIT caches on the vllm-cache Volume (/root/.cache/vllm) so a restart does not recompile; DeepGEMM's
        # DG_JIT_CACHE_DIR and torch.compile already default to $VLLM_CACHE_ROOT (= /root/.cache/vllm)
        "TILELANG_CACHE_DIR": "/root/.cache/vllm/tilelang",
        "FLASHINFER_WORKSPACE_BASE": "/root/.cache/vllm/flashinfer",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": "/root/.cache/vllm/flashinfer_autotune",
    })
)

hf_cache = modal.Volume.from_name("capacitybench-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("capacitybench-vllm-cache", create_if_missing=True)
secret = modal.Secret.from_name("capacitybench-vllm-key")

app = modal.App(APP_NAME)


@app.cls(
    image=image,
    gpu=GPU,
    memory=MEMORY_MIB,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[secret],
    min_containers=0,
    max_containers=MAX_CONTAINERS,
    scaledown_window=SCALEDOWN,
    timeout=60 * MINUTES,
)
@modal.concurrent(max_inputs=32)
class Flash:
    @modal.enter()
    def start(self):
        key = os.environ["VLLM_API_KEY"]
        cmd = [
            "vllm", "serve", REPO, "--revision", REVISION,
            "--served-model-name", SHORT,
            "--host", "0.0.0.0", "--port", str(VLLM_PORT),
            "--api-key", key,
            "--max-model-len", "65536",  # v2: the same context for every open-weight model; KV has room (recipe: ~38 GiB/GPU)
            *EXTRA,
        ]
        print("starting:", " ".join("***" if c == key else c for c in cmd))
        self.proc = subprocess.Popen(cmd)
        threading.Thread(target=self._exit_if_vllm_dies, daemon=True).start()

    def _exit_if_vllm_dies(self):
        """End the container as soon as vLLM exits (bad flag, OOM), instead of holding 4 H200 until startup_timeout."""
        code = self.proc.wait()
        print(f"vllm exited with code {code}; stopping the container")
        os._exit(1)

    @modal.web_server(port=VLLM_PORT, startup_timeout=60 * MINUTES)
    def serve(self):
        pass

    @modal.exit()
    def stop(self):
        self.proc.terminate()


@app.function(image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=4 * 60 * MINUTES)
def prefetch():
    """Download pinned weights (CPU only, ~511 GB): modal run modal_serving/vllm_app_deepseek.py::prefetch"""
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, revision=REVISION)
    hf_cache.commit()

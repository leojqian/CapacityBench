"""CapacityBench: gpt-oss-120b (post-freeze addition) served with vLLM on Modal (OpenAI-compatible, tool calling on).

Deploy:  modal deploy modal_serving/vllm_app_big.py
Stop:    modal app stop capacitybench-vllm-big

Auth: vLLM `--api-key` read from Modal Secret `capacitybench-vllm-key` (env var VLLM_API_KEY).
Create it with: modal secret create capacitybench-vllm-key VLLM_API_KEY=<random>
"""
import subprocess

import modal

APP_NAME = "capacitybench-vllm-big"
VLLM_VERSION = "0.34.0"
VLLM_PORT = 8000
MINUTES = 60
MAX_CONTAINERS = 2  # hard cap on fan-out cost
SCALEDOWN = 5 * MINUTES
GPU = "H100"

SHORT = "gpt-oss-120b"
REPO = "openai/gpt-oss-120b"
REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
EXTRA = ["--tool-call-parser", "openai", "--enable-auto-tool-choice"]

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

hf_cache = modal.Volume.from_name("capacitybench-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("capacitybench-vllm-cache", create_if_missing=True)
secret = modal.Secret.from_name("capacitybench-vllm-key")

app = modal.App(APP_NAME)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[secret],
    min_containers=0,
    max_containers=MAX_CONTAINERS,
    scaledown_window=SCALEDOWN,
    timeout=60 * MINUTES,
)
@modal.concurrent(max_inputs=32)
class GptOss120:
    @modal.enter()
    def start(self):
        import os

        key = os.environ["VLLM_API_KEY"]
        cmd = [
            "vllm", "serve", REPO, "--revision", REVISION,
            "--served-model-name", SHORT,
            "--host", "0.0.0.0", "--port", str(VLLM_PORT),
            "--api-key", key,
            "--max-model-len", "65536",  # v2: the same context for every open-weight model
            "--gpu-memory-utilization", "0.95",
            "--max-num-batched-tokens", "2048",
            *EXTRA,
        ]
        print("starting:", " ".join("***" if c == key else c for c in cmd))
        self.proc = subprocess.Popen(cmd)

    @modal.web_server(port=VLLM_PORT, startup_timeout=25 * MINUTES)
    def serve(self):
        pass

    @modal.exit()
    def stop(self):
        self.proc.terminate()


@app.function(image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=40 * MINUTES)
def prefetch():
    """Download pinned weights (CPU only): modal run modal_serving/vllm_app_big.py::prefetch"""
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, revision=REVISION)
    hf_cache.commit()

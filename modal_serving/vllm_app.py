"""CapacityBench: open-weight LLMs served with vLLM on Modal (OpenAI-compatible, tool calling on).

Deploy:  modal deploy modal_serving/vllm_app.py
Stop:    modal app stop capacitybench-vllm

Auth: vLLM `--api-key` read from Modal Secret `capacitybench-vllm-key` (env var VLLM_API_KEY).
Create it with: modal secret create capacitybench-vllm-key VLLM_API_KEY=<random>
"""
import subprocess

import modal

APP_NAME = "capacitybench-vllm"
VLLM_VERSION = "0.34.0"
VLLM_PORT = 8000
MINUTES = 60
MAX_CONTAINERS = 2  # hard cap on fan-out cost
SCALEDOWN = 5 * MINUTES
GPU = "H100"

# name -> (HF repo, pinned revision, extra vllm args)
MODELS = {
    "gpt-oss-20b": (
        "openai/gpt-oss-20b",
        "6cee5e81ee83917806bbde320786a8fb61efebee",
        ["--tool-call-parser", "openai", "--enable-auto-tool-choice"],
    ),
    "qwen3-30b-a3b": (
        "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
        "5a5a776300a41aaa681dd7ff0106608ef2bc90db",
        ["--tool-call-parser", "hermes", "--enable-auto-tool-choice"],
    ),
}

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


def _cls_kwargs():
    return dict(
        image=image,
        gpu=GPU,
        volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
        secrets=[secret],
        min_containers=0,
        max_containers=MAX_CONTAINERS,
        scaledown_window=SCALEDOWN,
        timeout=60 * MINUTES,
    )


class _Base:
    SHORT = ""

    @modal.enter()
    def start(self):
        import os

        repo, revision, extra = MODELS[self.SHORT]
        key = os.environ["VLLM_API_KEY"]
        cmd = [
            "vllm", "serve", repo, "--revision", revision,
            "--served-model-name", self.SHORT,
            "--host", "0.0.0.0", "--port", str(VLLM_PORT),
            "--api-key", key,
            "--max-model-len", "65536",  # v2: the same context for every open-weight model
            "--gpu-memory-utilization", "0.90",
            *extra,
        ]
        print("starting:", " ".join("***" if c == key else c for c in cmd))
        self.proc = subprocess.Popen(cmd)

    @modal.web_server(port=VLLM_PORT, startup_timeout=15 * MINUTES)
    def serve(self):
        pass

    @modal.exit()
    def stop(self):
        self.proc.terminate()


@app.cls(**_cls_kwargs())
@modal.concurrent(max_inputs=32)
class GptOss(_Base):
    SHORT = "gpt-oss-20b"


@app.cls(**_cls_kwargs())
@modal.concurrent(max_inputs=32)
class Qwen3(_Base):
    SHORT = "qwen3-30b-a3b"


@app.function(image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=30 * MINUTES)
def prefetch():
    """Download pinned weights into the volume (CPU only): modal run modal_serving/vllm_app.py::prefetch"""
    from huggingface_hub import snapshot_download

    for repo, revision, _ in MODELS.values():
        snapshot_download(repo, revision=revision)
    hf_cache.commit()

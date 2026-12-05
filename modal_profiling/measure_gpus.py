"""Measure embed-small batch latency and cold start on a real Modal GPU.

Usage (one process per GPU, run in parallel):
    CB_GPU=T4 modal run modal_profiling/measure_gpus.py --gpu T4 --out /tmp/T4.json
App name is capacitybench-measure-<gpu> (stopped by scripts/modal_teardown.sh).
"""
import json
import os
import statistics
import time

import modal

MODEL = "BAAI/bge-small-en-v1.5"
SIZES = [1, 2, 4, 8, 16, 32, 64]
SEQ_LEN = 128
WARMUP, RUNS = 5, 20
COLD_SAMPLES = 3

GPU = os.environ.get("CB_GPU", "T4")
app = modal.App(f"capacitybench-measure-{GPU.lower()}")


def _download():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "huggingface_hub", "numpy")
    .run_function(_download)
)


@app.cls(image=image, gpu=GPU, timeout=900, scaledown_window=2,
         min_containers=0, single_use_containers=True)
class Embedder:
    @modal.enter()
    def load(self):
        import torch
        from huggingface_hub import HfApi
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
        self.revision = HfApi().model_info(MODEL).sha
        text = " ".join(["capacity"] * 200)
        self.cache = {}
        for b in SIZES:
            self.cache[b] = self.tok([text] * b, padding="max_length", truncation=True,
                                     max_length=SEQ_LEN, return_tensors="pt").to("cuda")

    def _run(self, b):
        with self.torch.inference_mode():
            out = self.model(**self.cache[b]).last_hidden_state[:, 0]
            out = self.torch.nn.functional.normalize(out, dim=-1)
        self.torch.cuda.synchronize()
        return out

    @modal.method()
    def one(self, b: int = 1):
        t = time.perf_counter()
        self._run(b)
        return (time.perf_counter() - t) * 1000

    @modal.method()
    def table(self):
        import subprocess

        res, raw = {}, {}
        for b in SIZES:
            for _ in range(WARMUP):
                self._run(b)
            ts = []
            for _ in range(RUNS):
                t = time.perf_counter()
                self._run(b)
                ts.append((time.perf_counter() - t) * 1000)
            raw[b] = ts
            res[b] = statistics.median(ts)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        return {"latency_ms": res, "raw": raw, "revision": self.revision, "gpu_name": gpu}


@app.local_entrypoint()
def main(gpu: str = "T4", out: str = ""):
    assert gpu == GPU, "set CB_GPU env var to match --gpu"
    tab = Embedder().table.remote()
    lat = {int(k): v for k, v in tab["latency_ms"].items()}
    colds = []
    for _ in range(COLD_SAMPLES):
        t = time.perf_counter()
        first = Embedder().one.remote(1)  # single_use_containers: fresh container per call
        wall = (time.perf_counter() - t) * 1000
        colds.append({"wall_ms": wall, "first_call_compute_ms": first,
                      "cold_ms": wall - lat[1]})
    per_item = [lat[b] / b for b in SIZES]
    adj = dict(lat)
    adjusted = any(per_item[i + 1] > per_item[i] + 1e-12 for i in range(len(SIZES) - 1))
    if adjusted:
        m = float("inf")
        for b in SIZES:
            m = min(m, lat[b] / b)
            adj[b] = m * b
    res = {
        "gpu": gpu, "gpu_name": tab["gpu_name"], "model": MODEL, "revision": tab["revision"],
        "date": time.strftime("%Y-%m-%d"), "seq_len": SEQ_LEN, "dtype": "float16",
        "latency_ms": {str(b): adj[b] for b in SIZES},
        "cold_start_ms": statistics.median(c["cold_ms"] for c in colds),
        "max_batch": 64, "monotone_adjusted": adjusted,
        "raw_latency_ms": {str(b): lat[b] for b in SIZES},
        "raw_samples_ms": {str(k): v for k, v in tab["raw"].items()},
        "cold_samples": colds,
    }
    with open(out or f"/tmp/{gpu}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("gpu_name", "latency_ms", "cold_start_ms",
                                          "monotone_adjusted")}, indent=1))

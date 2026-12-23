"""Modal side of the profile-measurement harness.  NOTHING here runs unless you run `modal run`.

One process per (GPU, model):
    CB_GPU=T4 CB_MODEL=bge-reranker-v2-m3 modal run modal_profiling/profile_modal.py::sweep --budget-usd 1 --containers 1 --dense
    ...::cold --budget-usd 1 --samples 5 --session 1
    ...::o3   --budget-usd 1
Prefer `python -m modal_profiling.run_plan`, which builds these commands, enforces the budget and tears down.

Container code below is self-contained (only `specs`, mounted into the image); the local entrypoints import
the planning code lazily. See modal_profiling/README.md.
"""
import os
import statistics
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import modal  # noqa: E402

import specs  # noqa: E402

T_IMPORT = time.time()  # first line of module import inside the container (cold-start phase timestamp)

GPU = os.environ.get("CB_GPU", "T4")
MODEL_KEY = os.environ.get("CB_MODEL", specs.PRIMARY_MODEL)
MODEL = specs.MODELS[MODEL_KEY]
CPU, MEMORY = specs.CPU_CORES, specs.MEMORY_MIB  # explicit so billing equals the request; same as the task text

# Optional pinned control run: CB_REGION=us-east (billed 1.75x). Default: no region pin.
REGION_KW = {"region": os.environ["CB_REGION"]} if os.environ.get("CB_REGION") else {}

app = modal.App(f"capacitybench-profile-{GPU.lower()}-{MODEL_KEY}")


def _download(hf_id, revision):
    from huggingface_hub import snapshot_download

    snapshot_download(hf_id, revision=revision)


# Weights are baked into the image (no Volume, no download at boot); no memory snapshots anywhere.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*[f"{k}=={v}" for k, v in specs.SOFTWARE.items()])
    .run_function(_download, args=(MODEL["hf_id"], MODEL["revision"]), timeout=1800)
    .add_local_python_source("specs")
)


# ---------------------------------------------------------------------------------------------- shared helpers
def fingerprint():
    import subprocess

    q = "name,uuid,driver_version,clocks.sm,clocks.max.sm,power.limit,temperature.gpu,memory.total"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return dict(zip(q.split(","), [x.strip() for x in out.split(",")]))


def container_meta():
    return {
        "container_id": os.environ.get("MODAL_TASK_ID"),
        "region": os.environ.get("MODAL_REGION"),
        "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"),
    }


def stats(xs):
    xs = sorted(xs)
    n = len(xs)

    def q(p):
        return xs[min(n - 1, max(0, int(round(p * (n - 1)))))]

    return {"median": statistics.median(xs), "p90": q(0.90), "p99": q(0.99), "iqr": q(0.75) - q(0.25), "n": n}


class Scorer:
    """Loads the model and runs the whole handler (tokenise, to GPU, forward, sync, copy back)."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.kind = MODEL["kind"]
        kw = {"revision": MODEL["revision"]}
        if self.kind == "reranker-causal":
            self.tok = AutoTokenizer.from_pretrained(MODEL["hf_id"], padding_side="left", **kw)
            cls = AutoModelForCausalLM
        else:
            self.tok = AutoTokenizer.from_pretrained(MODEL["hf_id"], **kw)
            cls = AutoModelForSequenceClassification if self.kind == "reranker-seqcls" else AutoModel
        # fp16 + SDPA attention, no torch.compile
        self.model = cls.from_pretrained(MODEL["hf_id"], torch_dtype=torch.float16, attn_implementation="sdpa",
                                         **kw).cuda().eval()
        gib = torch.cuda.get_device_properties(0).total_memory / 2**30
        self.gib = gib
        self.mb_tokens = int(gib * specs.MICRO_BATCH_TOKENS_PER_GIB)  # tokens per forward; keeps every B valid
        if self.kind == "reranker-causal":
            self.yes = self.tok.convert_tokens_to_ids("yes")
            self.no = self.tok.convert_tokens_to_ids("no")
            self.pre = self.tok("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
                                "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
                                "<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
            self.suf = self.tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                add_special_tokens=False)["input_ids"]
        self.query = " ".join(["query"] * specs.QUERY_TOKENS)
        self.passage = " ".join(["capacity"] * 4096)  # always longer than any `tokens`: truncation fixes the shape

    def texts(self, pairs):
        return [self.query] * pairs, [self.passage] * pairs

    def tokenise(self, qs, ps, tokens):
        if self.kind == "reranker-seqcls":
            return self.tok(qs, ps, padding="max_length", truncation=True, max_length=tokens,
                            return_tensors="pt").to("cuda")
        if self.kind == "reranker-causal":
            bodies = [f"<Instruct>: Given a web search query, retrieve relevant passages\n<Query>: {q}\n<Document>: {p}"
                      for q, p in zip(qs, ps)]
            room = tokens - len(self.pre) - len(self.suf)
            ids = self.tok(bodies, padding=False, truncation=True, max_length=room, add_special_tokens=False)["input_ids"]
            ids = [self.pre + x + self.suf for x in ids]
            return self.tok.pad({"input_ids": ids}, padding="max_length", max_length=tokens, return_tensors="pt").to("cuda")
        return self.tok(ps, padding="max_length", truncation=True, max_length=tokens, return_tensors="pt").to("cuda")

    def forward(self, enc):
        torch = self.torch
        with torch.inference_mode():
            if self.kind == "reranker-seqcls":
                return self.model(**enc).logits.view(-1)
            if self.kind == "reranker-causal":
                lg = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
                two = torch.stack([lg[:, self.no], lg[:, self.yes]], dim=1).float()
                return torch.log_softmax(two, dim=1)[:, 1].exp()
            h = self.model(**enc).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(h, dim=-1)

    def micro_batch(self, tokens):
        """Pairs per forward pass: largest power of two within the memory-derived token budget (>= 1)."""
        n = max(1, self.mb_tokens // tokens)
        return 1 << (n.bit_length() - 1)

    def prepare(self, qs, ps, tokens):
        mb = self.micro_batch(tokens)
        return [self.tokenise(qs[i:i + mb], ps[i:i + mb], tokens) for i in range(0, len(qs), mb)]

    def handler(self, qs, ps, tokens):
        """Whole handler: tokenise, micro-batched forward, sync, copy back."""
        mb, outs = self.micro_batch(tokens), []
        for i in range(0, len(qs), mb):
            outs.append(self.forward(self.tokenise(qs[i:i + mb], ps[i:i + mb], tokens)).float().cpu())
        self.torch.cuda.synchronize()
        return self.torch.cat(outs).tolist()

    def gpu_only(self, encs):
        t = time.perf_counter()
        for enc in encs:
            self.forward(enc)
        self.torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1000


def _sweep(spec):
    """One container: ascent probe per token length, then shuffled timed points. Returns the container record."""
    import random

    t_start = time.time()
    deadline = t_start + float(spec["budget_s"])
    sc = Scorer()
    torch = sc.torch
    rec = {**container_meta(), "gpu_name": None, "dense": bool(spec.get("dense")), "shapes": {}, "aborted": False,
           "fingerprint_before": fingerprint()}
    rec["gpu_name"] = rec["fingerprint_before"].get("name")
    rec["gpu_uuid"] = rec["fingerprint_before"].get("uuid")
    rng = random.Random(spec["seed"])
    plan_pts = []
    for tokens in spec["tokens"]:
        grid = sorted(spec["grid"][str(tokens)])
        shape = {"points": {}, "p_max": 0, "oom_at": None, "ceiling_hit_at": None}
        rec["shapes"][str(tokens)] = shape
        ok = []
        for p in grid:  # ascent probe: two handler calls, keep the second
            qs, ps = sc.texts(p)
            try:
                sc.handler(qs, ps, tokens)
                t = time.perf_counter()
                sc.handler(qs, ps, tokens)
                ms = (time.perf_counter() - t) * 1000
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                shape["oom_at"] = p
                break
            if ms > spec["ceiling_ms"]:
                shape["ceiling_hit_at"] = p
                break
            ok.append(p)
        shape["p_max"] = ok[-1] if ok else 0
        plan_pts += [(tokens, p) for p in ok]
    rng.shuffle(plan_pts)
    for tokens, p in plan_pts:
        if time.time() > deadline:
            rec["aborted"] = True
            break
        qs, ps = sc.texts(p)
        enc = sc.prepare(qs, ps, tokens)
        t_pt = time.perf_counter()
        t0 = t_pt
        n = 0
        while n < specs.WARMUP_ITERS and (time.perf_counter() - t0 < specs.WARMUP_S or n < 2) \
                and time.perf_counter() - t_pt < specs.POINT_CAP_S / 3:
            sc.handler(qs, ps, tokens)
            n += 1
        hs, gs = [], []
        t0 = time.perf_counter()
        while (len(hs) < specs.MIN_REPS or (len(hs) < specs.MAX_REPS and time.perf_counter() - t0 < specs.MAX_TIME_S)) \
                and (not hs or time.perf_counter() - t_pt < specs.POINT_CAP_S):  # 60 s cap per point
            t = time.perf_counter()
            sc.handler(qs, ps, tokens)
            hs.append((time.perf_counter() - t) * 1000)
            gs.append(sc.gpu_only(enc))
        rec["shapes"][str(tokens)]["points"][str(p)] = {
            "handler": stats(hs), "gpu_only": stats(gs), "raw_handler_ms": [round(x, 3) for x in hs]}
    rec["micro_batch_pairs"] = {str(t): sc.micro_batch(t) for t in spec["tokens"]}
    rec["fingerprint_after"] = fingerprint()
    rec["container_s"] = time.time() - t_start
    return rec


@app.cls(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, timeout=3600, scaledown_window=2,
         min_containers=0, single_use_containers=True, **REGION_KW)
class Sweeper:
    @modal.method()
    def sweep(self, spec: dict) -> dict:
        return _sweep(spec)


# ---------------------------------------------------------------------------------------------- cold starts
@app.cls(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, timeout=900, scaledown_window=specs.COLD_SCALEDOWN_S,
         min_containers=0, enable_memory_snapshot=False, **REGION_KW)
class Cold:
    @modal.enter()
    def load(self):
        self.t_enter = time.time()
        import torch  # noqa: F401
        import transformers  # noqa: F401

        self.t_imports_done = time.time()
        self.sc = Scorer()
        qs, ps = self.sc.texts(1)
        self.sc.handler(qs, ps, 256)  # warm-up forward, part of the cold start
        self.t_loaded = time.time()

    @modal.method()
    def first(self) -> dict:
        t0 = time.time()
        qs, ps = self.sc.texts(1)
        self.sc.handler(qs, ps, 256)
        return {**container_meta(), "t_import": T_IMPORT, "t_enter": self.t_enter,
                "t_imports_done": self.t_imports_done, "t_loaded": self.t_loaded,
                "t_first_start": t0, "t_first_done": time.time(), "snapshot": False}


# ---------------------------------------------------------------------------------------------- O1 / O3
@app.cls(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, timeout=900, max_containers=1, scaledown_window=60,
         min_containers=0, **REGION_KW)
class Overlap:
    @modal.enter()
    def load(self):
        self.sc = Scorer()
        self.k = int(os.environ.get("CB_O3_K", "1"))
        self.tokens = int(os.environ.get("CB_O3_TOKENS", "256"))
        qs, ps = self.sc.texts(specs.O3_BATCH * self.k)
        for _ in range(5):
            self.sc.handler(qs, ps, self.tokens)

    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=specs.O3_WAIT_MS)
    def score(self, xs: list[int]) -> list[dict]:
        qs, ps = self.sc.texts(len(xs) * self.k)
        t = time.perf_counter()
        self.sc.handler(qs, ps, self.tokens)
        ms = (time.perf_counter() - t) * 1000
        bid = time.perf_counter_ns()
        return [{"handler_ms": ms, "n": len(xs), "batch_id": bid, **container_meta()} for _ in xs]

    @modal.batched(max_batch_size=1, wait_ms=0)
    def noop(self, payloads: list[str]) -> list[dict]:
        """O1: no work; the payload is a realistic request body (query + k passages of text)."""
        t = time.perf_counter()
        return [{"handler_ms": (time.perf_counter() - t) * 1000, "echo_bytes": len(p), **container_meta()} for p in payloads]

    @modal.batched(max_batch_size=32, wait_ms=50)
    def noop_batched(self, payloads: list[str]) -> list[dict]:
        """O2: same no-op, batched, to see whether per-request overhead grows with batch size."""
        t = time.perf_counter()
        return [{"handler_ms": (time.perf_counter() - t) * 1000, "n": len(payloads), **container_meta()} for _ in payloads]


@app.cls(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, timeout=900, max_containers=1, scaledown_window=300,
         min_containers=0, **REGION_KW)
class Fixed:
    """Tier-1 validation target: one fixed container, max_batch_size 16, wait 10 ms, rerank-std shape."""

    @modal.enter()
    def load(self):
        self.sc = Scorer()
        self.k, self.tokens = specs.SHAPES["rerank-std"][1], specs.SHAPES["rerank-std"][0]
        qs, ps = self.sc.texts(specs.VALIDATION_BATCH * self.k)
        for _ in range(5):
            self.sc.handler(qs, ps, self.tokens)

    @modal.batched(max_batch_size=specs.VALIDATION_BATCH, wait_ms=specs.VALIDATION_WAIT_MS)
    def score(self, xs: list[int]) -> list[int]:
        qs, ps = self.sc.texts(len(xs) * self.k)
        self.sc.handler(qs, ps, self.tokens)
        return xs


# ---------------------------------------------------------------------------------------------- entrypoints
def _plan():
    from modal_profiling import plan, runner

    return plan, runner


@app.local_entrypoint()
def sweep(budget_usd: float, containers: int = 3, dense: bool = False, out_dir: str = "data/measured"):
    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd)
    mult = specs.REGION_MULT_PINNED if REGION_KW else 1.0
    it = plan.Item("sweep", GPU, MODEL_KEY, containers, dense=dense, region="us-east" if REGION_KW else "")
    guard.check_estimate(plan.Plan("sweep", [it]))
    path = runner.measurement_path(MODEL_KEY, out_dir)
    for ci in range(containers):
        d = dense and ci == 0
        grids = plan.sweep_grids(MODEL_KEY, d, keys_only=ci > 0)  # container 1: full + dense; others: table-key points
        spec = {
            "tokens": list(grids),
            "grid": {str(t): g for t, g in grids.items()},
            "seed": 1000 + ci, "dense": d, "ceiling_ms": specs.LATENCY_CEILING_MS,
            "budget_s": guard.remaining_seconds(GPU, mult) - plan.BOOT_S,
        }
        rec = Sweeper().sweep.remote(spec)  # single_use_containers: a fresh container per call
        guard.charge(GPU, rec["container_s"] + plan.BOOT_S, mult)
        runner.merge_measurement(path, MODEL_KEY, GPU, "containers", [rec])
        print(f"container {ci + 1}/{containers}: {rec['container_id']} {rec['gpu_name']} spent ${guard.spent_usd:.3f}")
    print(f"CB_COST_USD={guard.spent_usd:.4f}")


@app.local_entrypoint()
def cold(budget_usd: float, samples: int = 5, session: int = 1, out_dir: str = "data/measured"):
    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd)
    path = runner.measurement_path(MODEL_KEY, out_dir)
    seen, out = set(), []
    for i in range(samples):
        time.sleep(specs.COLD_WAIT_S)  # let the previous container (scaledown_window=2) die
        t0 = time.time()
        r = Cold().first.remote()
        t_ret = time.time()
        assert r["container_id"] not in seen, "cold-start sample reused a container"
        seen.add(r["container_id"])
        guard.charge(GPU, plan.COLD_SAMPLE_BILLED_S)
        t0b = time.time()
        Cold().first.remote()  # immediate second call: warm round trip for the skew-free cross-check
        warm_rt = (time.time() - t0b) * 1000
        out.append({**r, "session": session, "t0": t0, "t_return": t_ret, "cold_ms": (r["t_loaded"] - t0) * 1000,
                    "client_cold_ms": (t_ret - t0) * 1000, "warm_round_trip_ms": warm_rt,
                    "phases_ms": {"import": (r["t_imports_done"] - r["t_enter"]) * 1000,
                                  "load": (r["t_loaded"] - r["t_imports_done"]) * 1000,
                                  "first_call": (r["t_first_done"] - r["t_first_start"]) * 1000}})
    runner.merge_measurement(path, MODEL_KEY, GPU, "cold_starts", out)
    print(f"CB_COST_USD={guard.spent_usd:.4f}")


def _iqr(xs):
    q = statistics.quantiles(xs, n=4)
    return q[2] - q[0]


@app.local_entrypoint()
def o3(budget_usd: float, noop_calls: int = specs.NOOP_CALLS, out_dir: str = "data/measured"):
    """O1 (no-op round trip per payload size), O2 (overhead vs batch size), O3 (does overhead block the GPU)."""
    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd)
    mult = specs.REGION_MULT_PINNED if REGION_KW else 1.0
    path = runner.measurement_path(MODEL_KEY, out_dir)
    ov = Overlap()
    for _ in range(20):  # warm up the container and the client path
        ov.noop.remote("x")
    o1 = {}
    for name, nbytes in specs.PAYLOAD_BYTES.items():
        payload = "x" * nbytes
        oh = []
        for _ in range(noop_calls):
            t = time.perf_counter()
            r = ov.noop.remote(payload)
            oh.append((time.perf_counter() - t) * 1000 - r["handler_ms"])
        o1[name] = {"bytes": nbytes, "median_ms": statistics.median(oh), "iqr_ms": _iqr(oh),
                    "p90_ms": sorted(oh)[int(0.9 * (len(oh) - 1))], "samples_ms": [round(x, 3) for x in oh]}
    # O2: b closed-loop threads firing together into the batched no-op; per-request overhead vs b
    o2 = {}
    for b in specs.O2_BATCHES:
        per = []
        for _ in range(specs.O2_ROUNDS):
            res = [None] * b

            def one(i, res=res):
                t = time.perf_counter()
                r = ov.noop_batched.remote("x" * specs.PAYLOAD_BYTES["std"])
                res[i] = (time.perf_counter() - t) * 1000 - r["handler_ms"]
            ths = [threading.Thread(target=one, args=(i,)) for i in range(b)]
            [t.start() for t in ths]
            [t.join() for t in ths]
            per += res
        o2[str(b)] = {"median_ms": statistics.median(per), "iqr_ms": _iqr(per) if len(per) > 3 else 0.0,
                      "note": "includes the 50 ms batch wait_ms when the batch is not full"}
    results, stop = [], time.time() + specs.O3_DURATION_S
    lock = threading.Lock()

    def worker():
        while time.time() < stop:
            t = time.perf_counter()
            r = ov.score.remote(0)
            with lock:
                results.append(((time.perf_counter() - t) * 1000, r))

    t_start = time.time()
    ths = [threading.Thread(target=worker) for _ in range(specs.O3_THREADS)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    elapsed = time.time() - t_start
    full = {r["batch_id"]: r["handler_ms"] for _, r in results if r["n"] == specs.O3_BATCH}
    handler_ms = statistics.median(full.values())
    guard.charge(GPU, plan.O3_BILLED_S, mult)
    std = o1["std"]
    verdict = plan.o3_verdict(len(results) / elapsed, handler_ms, std["median_ms"])
    verdict.update({"threads": specs.O3_THREADS, "duration_s": elapsed, "requests": len(results),
                    "full_batches": len(full), "k": int(os.environ.get("CB_O3_K", "1")),
                    "client_note": "client location not pinned; overhead is for this client"})
    runner.merge_measurement(path, MODEL_KEY, GPU, "overhead", {
        "o1_median_ms": std["median_ms"], "o1_iqr_ms": std["iqr_ms"], "o1": o1, "o2": o2, "o3": verdict})
    print(verdict)
    print(f"CB_COST_USD={guard.spent_usd:.4f}")


@app.local_entrypoint()
def validate(budget_usd: float, out_dir: str = "data/measured", profiles: str = "data/v2/profiles_measured.json",
             seed: int = 7):
    """Tier 1 (script only, not yet run): one fixed container at 50% and 80% load, open-loop Poisson arrivals.
    Compares measured client p95 with the p95 simulated from the built `rerank-std` table (needs build_profiles first)."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    from modal_profiling import validate as V

    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd)
    raw = json.load(open(profiles))["rerank-std"]["gpus"][GPU]
    table = {int(b): v for b, v in raw["latency_ms"].items()}
    nonblock = float(raw.get("overhead_nonblocking_ms", 0.0))
    cap = V.capacity_rps(table, specs.VALIDATION_BATCH)
    fx = Fixed()
    fx.score.remote(0)  # make sure the one container is up
    out = []
    for load in specs.VALIDATION_LOADS:
        arr = V.poisson_arrivals(load * cap, specs.VALIDATION_S, seed)
        lat = []
        lock = threading.Lock()

        def fire(t_sched):
            wait = t_sched - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
            t = time.perf_counter()
            fx.score.remote(0)
            with lock:
                lat.append((time.perf_counter() - t) * 1000)

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=512) as ex:
            list(ex.map(fire, arr))
        sim = V.p95(V.simulate(arr, table, specs.VALIDATION_BATCH, specs.VALIDATION_WAIT_MS, nonblock))
        out.append({"load": load, "rate_rps": load * cap, "n": len(arr), "seed": seed,
                    **V.compare(sim, V.p95(lat))})
        guard.charge(GPU, specs.VALIDATION_S + 20)
    guard.charge(GPU, plan.BOOT_S)
    runner.merge_measurement(runner.measurement_path(MODEL_KEY, out_dir), MODEL_KEY, GPU, "validation", out)
    print(out)
    print(f"CB_COST_USD={guard.spent_usd:.4f}")

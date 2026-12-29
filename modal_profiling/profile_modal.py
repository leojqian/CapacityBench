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

# Env vars do not reach containers by themselves: forward them explicitly with a Secret (docs: Secret.from_dict).
CONTAINER_ENV = {"CB_GPU": GPU, "CB_MODEL": MODEL_KEY, "CB_O3_K": str(specs.O3_K), "CB_O3_TOKENS": str(specs.O3_TOKENS)}
SECRETS = [modal.Secret.from_dict(CONTAINER_ENV)]

# Optional pinned control run: CB_REGION=us-east (billed 1.75x). Default: no region pin.
REGION_KW = {"region": os.environ["CB_REGION"]} if os.environ.get("CB_REGION") else {}
# Optional (owner decision pending): pin only the O1/O2/O3 + validation classes and the CPU drivers, never the sweep or
# cold-start classes, so the overhead measurement and the in-container gap refer to one placement. Billed 1.15x for "us".
OH_REGION = os.environ.get("CB_OVERHEAD_REGION") or os.environ.get("CB_REGION") or ""
OH_REGION_KW = {"region": OH_REGION} if OH_REGION else {}

app = modal.App(f"capacitybench-profile-{GPU.lower()}-{MODEL_KEY}")


def _download(hf_id, revision):
    from huggingface_hub import snapshot_download

    snapshot_download(hf_id, revision=revision)


# Weights are baked into the image (no Volume, no download at boot); no memory snapshots anywhere.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*[f"{k}=={v}" for k, v in specs.SOFTWARE.items()])
    .add_local_python_source("specs", "validate", copy=True)  # before run_function: the build step imports this module
    .run_function(_download, args=(MODEL["hf_id"], MODEL["revision"]), timeout=1800)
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


class ScheduleTimeout(RuntimeError):
    pass


def first_call(fn, *args, limit=None):
    """First call to a GPU container. Modal does not bill queue time, so give up after the limit instead of waiting
    for hours; nothing has run on the GPU then. The call thread is a daemon: the app stop cancels it."""
    limit = limit or specs.SCHEDULE_TIMEOUT_S
    box = {}

    def run():
        try:
            box["r"] = fn(*args)
        except BaseException as e:  # noqa: BLE001  re-raised below in the caller's thread
            box["e"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(limit)
    if t.is_alive():
        raise ScheduleTimeout(f"{specs.SCHEDULE_MSG}: no response from the container within {limit:.0f} s ({GPU} not scheduled?)")
    if "e" in box:
        raise box["e"]
    return box["r"]


def where_of(responses):
    """container_id and region of every response: the region rule (O1 vs O3 placement) needs them after the run."""
    return {"container_ids": sorted({r.get("container_id") or "?" for r in responses}),
            "regions": sorted({r.get("region") or "?" for r in responses})}


def stats(xs):
    xs = sorted(xs)
    n = len(xs)

    def q(p):
        return xs[min(n - 1, max(0, int(round(p * (n - 1)))))]

    return {"median": statistics.median(xs), "p90": q(0.90), "p99": q(0.99), "iqr": q(0.75) - q(0.25), "n": n}


class Scorer:
    """Loads the model and runs the whole handler (tokenise, to GPU, forward, sync, copy back)."""

    def __init__(self, model_key=None):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.model_key = model_key or MODEL_KEY
        MODEL = specs.MODELS[self.model_key]  # shadows the module default on purpose: the requested model
        self.hf_id, self.revision = MODEL["hf_id"], MODEL["revision"]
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
        count = lambda t: len(self.tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
        self.query = specs.fit_text(count, specs.QUERY_TOKENS, word="query", slack=2, tol=8)
        self._passages = {}
        for t in specs.TOKENS:  # about tokens+16 tokens each (asserted), so tokenisation costs what real text costs
            self._passages[t] = specs.fit_text(count, t)

    def meta(self):
        return {"model_key": self.model_key, "hf_id": self.hf_id, "revision": self.revision,
                "torch": self.torch.__version__, "cuda": self.torch.version.cuda}

    def texts(self, pairs, tokens):
        return [self.query] * pairs, [self._passages[tokens]] * pairs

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


def _sweep(spec, started=None):
    """One container: ascent probe per token length, then shuffled timed points. Returns the container record."""
    import random

    t_start = time.time()
    if started is not None:
        started["started"] = t_start  # scheduling signal for the client (queue-time rule)
    # absolute epoch deadline (a preempted retry cannot extend it), kept under the Modal timeout
    deadline = min(float(spec["deadline_epoch"]), t_start + specs.SWEEP_TIMEOUT_S - specs.SWEEP_SAFETY_S)
    sc = Scorer(spec["model_key"])
    torch = sc.torch
    rec = {**container_meta(), **sc.meta(), "gpu_name": None, "dense": bool(spec.get("dense")), "shapes": {},
           "aborted": False, "fingerprint_before": fingerprint()}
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
            if time.time() > deadline:
                rec["aborted"] = True
                break
            qs, ps = sc.texts(p, tokens)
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
            rec["aborted"] = True  # points measured so far are kept
            break
        qs, ps = sc.texts(p, tokens)
        enc = sc.prepare(qs, ps, tokens)
        t_pt = time.perf_counter()
        n = 0
        # warm-up: at least 20 iterations AND 2 s, within a third of the point cap
        while (n < specs.WARMUP_ITERS or time.perf_counter() - t_pt < specs.WARMUP_S) \
                and time.perf_counter() - t_pt < specs.POINT_CAP_S / 3:
            sc.handler(qs, ps, tokens)
            n += 1
        hs, gs = [], []
        t0 = time.perf_counter()
        # timed: at least 300 reps AND 10 s, capped at 60 s per point (slow points get fewer reps; n is stored)
        while (len(hs) < specs.MAX_REPS or time.perf_counter() - t0 < specs.MAX_TIME_S) \
                and (not hs or time.perf_counter() - t_pt < specs.POINT_CAP_S):
            t = time.perf_counter()
            sc.handler(qs, ps, tokens)
            hs.append((time.perf_counter() - t) * 1000)
            if len(hs) % specs.GPU_ONLY_EVERY == 1:
                gs.append(sc.gpu_only(enc))
        rec["shapes"][str(tokens)]["points"][str(p)] = {
            "handler": stats(hs), "gpu_only": stats(gs), "raw_handler_ms": [round(x, 3) for x in hs]}
    rec["micro_batch_pairs"] = {str(t): sc.micro_batch(t) for t in spec["tokens"]}
    rec["fingerprint_after"] = fingerprint()
    rec["container_s"] = time.time() - t_start
    return rec


@app.cls(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, timeout=specs.SWEEP_TIMEOUT_S, scaledown_window=2,
         min_containers=0, single_use_containers=True, secrets=SECRETS, **REGION_KW)
class Sweeper:
    @modal.method()
    def sweep(self, spec: dict, started: "modal.Dict") -> dict:
        return _sweep(spec, started)


# ---------------------------------------------------------------------------------------------- cold starts
@app.cls(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, timeout=900, scaledown_window=specs.COLD_SCALEDOWN_S,
         min_containers=0, enable_memory_snapshot=False, secrets=SECRETS, **REGION_KW)
class Cold:
    @modal.enter()
    def load(self):
        self.t_enter = time.time()
        import torch  # noqa: F401
        import transformers  # noqa: F401

        self.t_imports_done = time.time()
        self.sc = Scorer()
        qs, ps = self.sc.texts(1, 256)
        self.sc.handler(qs, ps, 256)  # warm-up forward, part of the cold start
        self.t_loaded = time.time()

    @modal.method()
    def first(self) -> dict:
        t0 = time.time()
        qs, ps = self.sc.texts(1, 256)
        self.sc.handler(qs, ps, 256)
        return {**container_meta(), **self.sc.meta(), "t_import": T_IMPORT, "t_enter": self.t_enter,
                "t_imports_done": self.t_imports_done, "t_loaded": self.t_loaded,
                "t_first_start": t0, "t_first_done": time.time(), "snapshot": False}


# ---------------------------------------------------------------------------------------------- O1 / O2 / O3 / validation
# Modal rule (docs, dynamic batching): a class with a batched method cannot have other batched methods or other
# methods. Each class below has exactly one @modal.batched method, plus at most an @modal.enter hook.
_ONE = dict(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, max_containers=1, min_containers=0, secrets=SECRETS)


@app.cls(timeout=900, scaledown_window=2, **_ONE, **OH_REGION_KW)
class O1Noop:
    @modal.batched(max_batch_size=1, wait_ms=0)
    def noop(self, payloads: list[str]) -> list[dict]:
        """O1: no work; the payload is a realistic request body (query + k passages of text)."""
        t = time.perf_counter()
        return [{"handler_ms": (time.perf_counter() - t) * 1000, "echo_bytes": len(p), **container_meta()} for p in payloads]


@app.cls(timeout=900, scaledown_window=2, **_ONE, **OH_REGION_KW)
class O2Noop:
    @modal.batched(max_batch_size=32, wait_ms=50)
    def noop(self, payloads: list[str]) -> list[dict]:
        """O2: the same no-op, batched, to see whether per-request overhead grows with batch size."""
        t = time.perf_counter()
        return [{"handler_ms": (time.perf_counter() - t) * 1000, "n": len(payloads), **container_meta()} for _ in payloads]


@app.cls(timeout=900, scaledown_window=5, **_ONE, **OH_REGION_KW)
class O3Score:
    """O3: real model, batch 32. Ruling: k=1 (handler time comparable to the overhead), declared in the commit."""

    @modal.enter()
    def load(self):
        self.sc = Scorer()
        self.k, self.tokens = int(os.environ["CB_O3_K"]), int(os.environ["CB_O3_TOKENS"])
        qs, ps = self.sc.texts(specs.O3_BATCH * self.k, self.tokens)
        for _ in range(5):
            self.sc.handler(qs, ps, self.tokens)

    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=specs.O3_WAIT_MS)
    def score(self, payloads: list[str]) -> list[dict]:
        """Each call carries a realistic request body; the batch timestamps are taken inside the container."""
        qs, ps = self.sc.texts(len(payloads) * self.k, self.tokens)
        t0 = time.perf_counter()
        self.sc.handler(qs, ps, self.tokens)
        t1 = time.perf_counter()
        bid = time.perf_counter_ns()
        return [{"handler_ms": (t1 - t0) * 1000, "n": len(payloads), "batch_id": bid, "start": t0, "end": t1,
                 **container_meta(), **self.sc.meta()} for _ in payloads]


def calibrate(sc, tokens, k):
    """Time the table keys on THIS host (B x k pairs, rerank-std shape): median handler ms per B. About a minute on a T4."""
    out = {}
    for b in specs.CAL_KEYS:
        qs, ps = sc.texts(b * k, tokens)
        for _ in range(specs.CAL_WARM):
            sc.handler(qs, ps, tokens)
        ts, t_start = [], time.perf_counter()
        while len(ts) < specs.CAL_REPS and time.perf_counter() - t_start < specs.CAL_POINT_CAP_S:
            t0 = time.perf_counter()
            sc.handler(qs, ps, tokens)
            ts.append((time.perf_counter() - t0) * 1000)
        out[str(b)] = statistics.median(ts)
    return out


@app.cls(timeout=900, scaledown_window=300, **_ONE, **OH_REGION_KW)
class Fixed:
    """Tier-1 validation target: one fixed container, max_batch_size 16, wait 10 ms, rerank-std shape."""

    @modal.enter()
    def load(self):
        _fixed_enter(self)

    @modal.batched(max_batch_size=specs.VALIDATION_BATCH, wait_ms=specs.VALIDATION_WAIT_MS)
    def score(self, xs: list[int]) -> list[dict]:
        return _fixed_score(self, xs)


# The validation classes' shared bodies, moved verbatim from Fixed (their parameter is `self`, so the text is the same).
# A batched class fixes its B and W in the decorator (ruling R3: static classes, not with_batching), so each (B, W)
# is its own class with the same start-up (ruling R2: the host calibration too) and the same handler.
def _fixed_enter(self):
    self.t_enter = time.time()  # container start: GPU billing starts here, queue time before it is not billed
    self.sc = Scorer()
    self.tokens, self.k = specs.SHAPES["rerank-std"]
    qs, ps = self.sc.texts(specs.VALIDATION_BATCH * self.k, self.tokens)
    for _ in range(5):
        self.sc.handler(qs, ps, self.tokens)
    # per-host validation: this container's own table keys, timed on the same GPU that serves the load
    self.fp_before = fingerprint()
    self.cal = calibrate(self.sc, self.tokens, self.k)
    self.fp_after = fingerprint()
    self.seq, self.prev = 0, None  # B1.8a addendum 3: batch ids in sequence; each reply carries the previous batch


def _fixed_score(self, xs):
    qs, ps = self.sc.texts(len(xs) * self.k, self.tokens)
    t0 = time.perf_counter()
    self.sc.handler(qs, ps, self.tokens)
    t1 = time.perf_counter()
    # Addendum 3: a per-container sequence id (no concurrent inputs: one batch at a time), and the previous batch's
    # [start, end, n], so a batch no reply cites (all its members duplicates) is still recorded
    bid, prev = self.seq, self.prev
    self.seq, self.prev = self.seq + 1, [t0, t1, len(xs)]
    return [{"x": x, "n": len(xs), "batch_id": bid, "prev": prev, "start": t0, "end": t1, "cal_ms": self.cal,
             "t_enter": self.t_enter,
             "fp_before": self.fp_before, "fp_after": self.fp_after, **self.sc.meta(), **container_meta()} for x in xs]


@app.cls(timeout=900, scaledown_window=300, **_ONE, **OH_REGION_KW)
class FixedB16W20:
    """Tier (c) pair target: one fixed container, max_batch_size 16, wait 20 ms (ruling R3)."""

    @modal.enter()
    def load(self):
        _fixed_enter(self)

    @modal.batched(max_batch_size=specs.TIERC_BATCH, wait_ms=specs.TIERC_WAIT_MS)
    def score(self, xs: list[int]) -> list[dict]:
        return _fixed_score(self, xs)


@app.cls(timeout=900, scaledown_window=300, **_ONE, **OH_REGION_KW)
class FixedB4W20:
    """Tier (c) report-only B = 4 target: its own fresh container, max_batch_size 4, wait 20 ms (rulings R1, R3)."""

    @modal.enter()
    def load(self):
        _fixed_enter(self)

    @modal.batched(max_batch_size=specs.TIERC_B4_BATCH, wait_ms=specs.TIERC_WAIT_MS)
    def score(self, xs: list[int]) -> list[dict]:
        return _fixed_score(self, xs)


FIXED_CLASSES = {"B16W10": Fixed, "B16W20": FixedB16W20, "B4W20": FixedB4W20}  # spec["cls"] -> the class it runs
# (max_batch_size, wait_ms) of each class, as in its decorator: records are stamped from this, never from the spec
FIXED_BW = {"B16W10": (specs.VALIDATION_BATCH, specs.VALIDATION_WAIT_MS), "B16W20": (specs.TIERC_BATCH, specs.TIERC_WAIT_MS),
            "B4W20": (specs.TIERC_B4_BATCH, specs.TIERC_WAIT_MS)}


# Load generators run inside Modal on a small CPU function: O2/O3 with 40 KB bodies need 30-130 Mbit/s of upload,
# which a home client cannot sustain, and validation needs open-loop arrivals without client jitter. The GPU classes
# are in the same app, so the function calls them directly (docs: "Refer to a Cls on the same App").
@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=1800, min_containers=0,
              secrets=SECRETS, **OH_REGION_KW)
def o2_o3_driver(spec: dict) -> dict:
    import threading as th

    where = container_meta()
    body = "x" * specs.PAYLOAD_BYTES["std"]
    out = {"client": {"where": "modal cpu function", **where, "cpu": specs.DRIVER_CPU}}
    t_all = time.time()
    # O1 from inside Modal: the co-located client the spec asks for (near-zero, stable WAN). This value drives the
    # converter and the O1 abort rule; the home client's O1 is stored for information only.
    o1c = O1Noop()
    first_call(o1c.noop.remote, body)  # warm; queue time ends here, GPU billing starts (a timeout raises ScheduleTimeout)
    t_o1 = time.time()
    oh, rs = [], []
    for _ in range(specs.NOOP_CALLS):
        t1 = time.perf_counter()
        r = o1c.noop.remote(body)
        rs.append(r)
        oh.append((time.perf_counter() - t1) * 1000 - r["handler_ms"])
    q = statistics.quantiles(oh, n=4)
    # O1 is taken in the same driver call sequence as O3, on a separate no-op container (a batched class cannot hold a
    # second method, and a no-op through O3Score would add its 100 ms wait_ms); regions are recorded and compared.
    out["o1_modal"] = {"bytes": len(body), "median_ms": statistics.median(oh), "iqr_ms": q[2] - q[0], **where_of(rs),
                       "p90_ms": sorted(oh)[int(0.9 * (len(oh) - 1))], "samples_ms": [round(x, 3) for x in oh]}
    out["o1_modal_wall_s"] = time.time() - t_o1
    # O2: b closed-loop threads firing together into the batched no-op; per-request overhead vs b
    o2c, o2 = O2Noop(), {}
    o2_rs = [first_call(o2c.noop.remote, body)]  # warm: the cold start must not land inside the rounds
    t = time.time()
    for b in specs.O2_BATCHES:
        per = []
        for _ in range(specs.O2_ROUNDS):
            res = [None] * b

            def one(i, res=res):
                t1 = time.perf_counter()
                r = o2c.noop.remote(body)
                o2_rs.append(r)
                res[i] = (time.perf_counter() - t1) * 1000 - r["handler_ms"]
            ths = [th.Thread(target=one, args=(i,)) for i in range(b)]
            [x.start() for x in ths]
            [x.join() for x in ths]
            per += res
        q = statistics.quantiles(per, n=4) if len(per) > 3 else [0, 0, 0]
        o2[str(b)] = {"median_ms": statistics.median(per), "iqr_ms": q[2] - q[0],
                      "note": "includes the 50 ms batch wait_ms when the batch is not full"}
    out["o2"], out["o2_wall_s"], out["o2_where"] = o2, time.time() - t, where_of(o2_rs)
    # O3: saturate one container with realistic request bodies; count only completions inside the window
    o3c = O3Score()
    warm = first_call(o3c.score.remote, body)  # warm and wait: boot + image + model load must not land inside the 60 s window
    out["warm_meta"] = {k: warm[k] for k in ("model_key", "hf_id", "revision")}
    out["warm_where"] = where_of([warm])
    results, lock = [], th.Lock()
    t_start = time.time()
    t_win0, stop = t_start + specs.O3_SKIP_S, t_start + specs.O3_DURATION_S

    def worker():
        while time.time() < stop:
            r = o3c.score.remote(body)
            with lock:
                results.append((time.time(), r))

    ths = [th.Thread(target=worker) for _ in range(specs.O3_THREADS)]
    [x.start() for x in ths]
    [x.join() for x in ths]
    done = [r for tt, r in results if t_win0 <= tt <= stop]  # drain tail after `stop` is excluded
    out["o3"] = {"window_s": stop - t_win0, "requests": len(done),
                 "upload_mbit_s": len(done) * specs.PAYLOAD_BYTES["std"] * 8 / 1e6 / (stop - t_win0),
                 "batches": list({r["batch_id"]: {"start": r["start"], "end": r["end"], "n": r["n"]} for r in done}.values()),
                 "first_meta": {k: done[0][k] for k in ("model_key", "hf_id", "revision")} if done else None,
                 "where": where_of(done)}
    out["o3_wall_s"], out["driver_s"] = time.time() - t_start, time.time() - t_all
    return out


# One driver per region: the CPU driver must run where the GPU container actually landed (a decorator's region is
# static). validation_driver keeps the --pin-overhead-region / unpinned behaviour; the two below serve pinned runs.
# Their timeout covers a B1.8a phase pair (specs.B18A_DRIVER_TIMEOUT_S: two 660 s phases, O1 calls, schedule limit).
@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=specs.B18A_DRIVER_TIMEOUT_S,
              min_containers=0, secrets=SECRETS, **OH_REGION_KW)
def validation_driver(spec: dict) -> dict:
    return _validation_body(spec)


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=specs.B18A_DRIVER_TIMEOUT_S,
              min_containers=0, secrets=SECRETS, region="us-east")
def validation_driver_east(spec: dict) -> dict:
    return _validation_body(spec)


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=specs.B18A_DRIVER_TIMEOUT_S,
              min_containers=0, secrets=SECRETS, region="us-west")
def validation_driver_west(spec: dict) -> dict:
    return _validation_body(spec)


# Tier (c) B = 4 (ruling R1): its own item and container, one 660 s phase and no O1, so its own timeout
# (specs.TIERC_B4_DRIVER_TIMEOUT_S >= calibration + boot + schedule limit + phase + drain). Pinned like B1.8a: us-west.
@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=specs.TIERC_B4_DRIVER_TIMEOUT_S,
              min_containers=0, secrets=SECRETS, region="us-west")
def tierc_b4_driver(spec: dict) -> dict:
    return _validation_body(spec)


def _validation_body(spec: dict) -> dict:
    """Tier 1: open-loop Poisson arrivals at 50% and 80% of capacity against the fixed GPU container. B1.8a runs pass
    `duration_s` (specs.B18A_PHASE_S) and one arrival seed per load (`seeds`); legacy runs: VALIDATION_S and `seed`.
    Tier (c) specs (tierc.driver_spec) also pass `cls` (the FIXED_CLASSES key; its B and W, FIXED_BW, are stamped on
    every record, and the entrypoint checks the spec's `max_batch` and `wait_ms` against them), the ordered
    `loads` with their `rates_rps`, `o1` (False: no O1Noop at all) and `legacy_sims` False (ruling R21: no live sim,
    so no sim-vs-measured number is computed, stored or printed). Absent keys keep the B1.8a behaviour."""
    import threading as th
    from concurrent.futures import ThreadPoolExecutor

    import validate as V

    t_all = time.time()  # includes the Fixed container's start-up and its host calibration
    median_table = {int(b): v for b, v in spec["table"].items()}  # median over sweep containers, blocking included
    cls = spec.get("cls", "B16W10")
    mb, wait_w = FIXED_BW[cls]  # the B and W of the class that runs (default: Fixed's, VALIDATION_BATCH / _WAIT_MS)
    loads, sims = spec.get("loads", specs.VALIDATION_LOADS), spec.get("legacy_sims", True)
    fx = FIXED_CLASSES[cls]()  # the class the entrypoint probed
    # The entrypoint already called it once (to learn its region), so the container is warm; a cold one would hit the
    # same schedule limit here. The reply carries the model identity and the host's own timings.
    first = first_call(fx.score.remote, -1)  # probe id -1: never a phase request id (addendum 3)
    # Per-host validation: this container timed the table keys on its own GPU, so the simulation uses THIS host's table
    # (its handler time per B plus the blocking overhead). The median table is reported next to it, as host variance.
    table = V.host_table(first["cal_ms"], spec["blocking_ms"])
    cap = V.capacity_rps(table, mb)  # 50% / 80% of this host's capacity (unless the spec gives the rates)
    out, fx_rs = [], []
    o1_driver, nonblock, o1_rs = None, 0.0, None
    if spec.get("o1", True):  # tier (c) B = 4: no O1Noop container, nothing booked for it
        # this client sits inside Modal, so measure its own no-op overhead instead of using the home client's O1
        o1c, body, oh, o1_rs = O1Noop(), "x" * specs.PAYLOAD_BYTES["std"], [], []
        first_call(o1c.noop.remote, body)
        for _ in range(specs.NOOP_CALLS // 2 + 100):  # 200 sequential calls
            t1 = time.perf_counter()
            r = o1c.noop.remote(body)
            o1_rs.append(r)
            oh.append((time.perf_counter() - t1) * 1000 - r["handler_ms"])
        o1_driver = statistics.median(oh)
        nonblock = max(0.0, o1_driver - spec["blocking_ms"])  # blocking part is already in the table
    dur = spec.get("duration_s", specs.VALIDATION_S)
    for li, load in enumerate(loads):
        seed = spec["seeds"][li] if "seeds" in spec else spec["seed"]
        rate = spec["rates_rps"][li] if "rates_rps" in spec else load * cap
        arr = V.poisson_arrivals(rate, dur, seed)
        lat, lock, load_rs, reqs, mismatch = [], th.Lock(), [], [], [0]
        rid0 = (li + 1) * 1_000_000  # addendum 3: request id = phase x 1e6 + arrival rank (probes send -1)

        def fire(job):
            i, t_sched = job
            wait = t_sched - (time.perf_counter() - t0)  # one client clock: schedule, send and latency (addendum 3)
            if wait > 0:
                time.sleep(wait)
            t1 = time.perf_counter()
            r = fx.score.remote(rid0 + i)
            t2 = time.perf_counter()
            with lock:
                lat.append((t2 - t1) * 1000)
                load_rs.append(r)
                mismatch[0] += r.get("x") != rid0 + i
                # [t_sched s, latency ms, serving batch id, actual send s, request id]: B1.8 block bootstrap by
                # arrival; addendum 3 exact attribution and the send-side clock envelope
                reqs.append([round(t_sched, 6), round(lat[-1], 3), r["batch_id"], round(t1 - t0, 6), rid0 + i])

        t_start = time.time()  # the phase's wall-clock start (the gap model's time-of-day, the run window)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=512) as ex:
            list(ex.map(fire, enumerate(arr)))
        fx_rs += load_rs
        print(f"{specs.B18A_PHASE_MARKER}{load}", flush=True)  # evidence for the runner if the run fails later
        rec = {"load": load, "rate_rps": rate, "n": len(arr), "seed": seed, "duration_s": dur}
        if sims:  # B1.8a's live check (ruling R21: never for tier (c), whose records hold no sim-vs-measured number)
            measured = V.p95(lat)
            sim_host = V.p95(V.simulate(arr, table, mb, wait_w, nonblock))
            sim_median = V.p95(V.simulate(arr, median_table, mb, wait_w, nonblock))
            rec.update({**V.compare(sim_host, measured),  # ok / rel_error: against this host's own table
                        "median_table": V.compare(sim_median, measured)})  # host variance: the same load, median table
        rec["host_table_ms"] = {str(k): round(v, 3) for k, v in table.items()}
        if sims:
            rec["host_vs_median_ratio"] = {str(k): round(table[k] / median_table[k], 4) for k in table if k in median_table}
        out.append({**rec, "batches": V.batches_from_replies(load_rs), "requests": sorted(reqs), "attribution": "exact",
                    "container_ids": sorted({r["container_id"] for r in load_rs}), "reply_mismatch": mismatch[0],
                    "max_batch": mb, "wait_ms": wait_w, "phase_index": li, "t_start_unix": t_start})
    where = {"fixed": where_of([first] + fx_rs), "o1noop": where_of(o1_rs) if o1_rs is not None else None}
    # flagged, not hidden; with no O1Noop there is no second GPU container to disagree with
    where["region_mismatch"] = where["o1noop"] is not None and where["fixed"]["regions"] != where["o1noop"]["regions"]
    return {"results": out, "where": where, "client": {"where": "modal cpu function", **container_meta()},
            "fixed_up_s": time.time() - first["t_enter"],  # GPU container time from its own start (queue time excluded)
            "host": {"cal_ms": first["cal_ms"], "fp_before": first["fp_before"], "fp_after": first["fp_after"]},
            "overheads": {"o1_home_ms": spec["o1_home_ms"], "o1_driver_ms": o1_driver, "blocking_ms": spec["blocking_ms"],
                          "nonblocking_used_ms": nonblock},
            "model": {k: first[k] for k in ("model_key", "hf_id", "revision")},
            "driver_s": time.time() - t_all}


# ---------------------------------------------------------------------------------------------- region gap probe
# CPU-only @modal.batched no-ops (no GPU, no model). The in-container gap between consecutive full batches is measured
# with the same closed-loop driver as O3. A batched class takes static wait_ms and region, so one class per pair.
_GAP = dict(image=image, cpu=specs.GAP_CPU, memory=specs.GAP_MEM_MIB, max_containers=1, min_containers=0,
            scaledown_window=2, secrets=SECRETS)


def _gap_batch(xs):
    t0 = time.perf_counter()
    time.sleep(specs.GAP_HANDLER_MS / 1000)  # fixed handler time: capacity = batch / (handler + gap)
    t1 = time.perf_counter()
    bid = time.perf_counter_ns()
    return [{"n": len(xs), "batch_id": bid, "start": t0, "end": t1, **container_meta()} for _ in xs]


@app.cls(region="us-east", timeout=300, **_GAP)
class GapEast10:
    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=10)
    def f(self, xs: list[str]) -> list[dict]:
        return _gap_batch(xs)


@app.cls(region="us-east", timeout=300, **_GAP)
class GapEast100:
    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=100)
    def f(self, xs: list[str]) -> list[dict]:
        return _gap_batch(xs)


@app.cls(region="us-west", timeout=300, **_GAP)
class GapWest10:
    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=10)
    def f(self, xs: list[str]) -> list[dict]:
        return _gap_batch(xs)


@app.cls(region="us-west", timeout=300, **_GAP)
class GapWest100:
    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=100)
    def f(self, xs: list[str]) -> list[dict]:
        return _gap_batch(xs)


GAP_CLASSES = {("us-east", 10): GapEast10, ("us-east", 100): GapEast100,
               ("us-west", 10): GapWest10, ("us-west", 100): GapWest100}


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=1500, min_containers=0,
              secrets=SECRETS, region=specs.GAP_DRIVER_REGION)
def gap_driver(spec: dict) -> dict:
    """8 cells, one after the other: class region x wait_ms x payload. Closed loop, GAP_THREADS callers, GAP_WINDOW_S."""
    import threading as th
    import validate as V

    out = {"driver": {**container_meta(), "region_requested": spec.get("driver_region", specs.GAP_DRIVER_REGION)}, "cells": []}
    t_all = time.time()
    for region in specs.GAP_CLASS_REGIONS:
        for wait in specs.GAP_WAITS_MS:
            for pname, nbytes in specs.GAP_PAYLOADS.items():
                t_cell = time.time()
                inst = GAP_CLASSES[(region, wait)]()
                body = "x" * nbytes
                inst.f.remote(body)  # container start
                t_start = time.time()
                t_end = t_start + specs.GAP_WINDOW_S
                done, lock = [], th.Lock()

                def worker():
                    mine = []
                    while time.time() < t_end:
                        r = inst.f.remote(body)
                        mine.append((time.time(), r))
                    with lock:
                        done.extend(mine)

                ts = [th.Thread(target=worker) for _ in range(specs.GAP_THREADS)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join()
                kept = [r for t, r in done if t >= t_start + specs.GAP_SKIP_S]
                batches = {(r["container_id"], r["batch_id"]): r for r in kept}
                st = V.gap_stats(list(batches.values()), specs.O3_BATCH)
                full = [b for b in batches.values() if b["n"] == specs.O3_BATCH]
                handler_ms = statistics.median((b["end"] - b["start"]) * 1000 for b in full) if full else None
                rps = len(kept) / (specs.GAP_WINDOW_S - specs.GAP_SKIP_S)
                cap = (specs.O3_BATCH / ((handler_ms + st["median_gap_ms"]) / 1000)
                       if handler_ms is not None and st["median_gap_ms"] is not None else None)
                ratio = rps / cap if cap else None
                seq = []  # one caller at a time: the batch waits its full wait_ms, so this includes wait_ms
                for _ in range(specs.GAP_SEQ_CALLS):
                    t1 = time.perf_counter()
                    inst.f.remote(body)
                    seq.append((time.perf_counter() - t1) * 1000)
                out["cells"].append({
                    "class_region": region, "wait_ms": wait, "payload": pname, "payload_bytes": nbytes,
                    "threads": specs.GAP_THREADS, "window_s": specs.GAP_WINDOW_S, "requests": len(kept),
                    "rps": rps, **st, "handler_ms": handler_ms, "capacity_rps": cap, "achieved_over_capacity": ratio,
                    "saturated": st["full_frac"] >= specs.O3_MIN_FULL_FRAC and st["n_gaps"] > 0,
                    # the client (this driver) is the limit when batches are not full or it delivers < 90% of capacity
                    "client_limited": not (st["full_frac"] >= specs.O3_MIN_FULL_FRAC and st["n_gaps"] > 0)
                    or (ratio is not None and ratio < specs.GAP_CLIENT_LIMIT_RATIO),
                    "single_call_median_ms": statistics.median(seq),
                    **where_of(kept), "cell_wall_s": time.time() - t_cell})
    out["driver_s"] = time.time() - t_all
    return out


# ---------------------------------------------------------------------------------------------- Task 6 probes (CPU only)
_PROBE = dict(image=image, cpu=specs.GAP_CPU, memory=specs.GAP_MEM_MIB, max_containers=1, min_containers=0,
              secrets=SECRETS, region=specs.PROBE_REGION)


# Input-plane probe (B1.3 condition 2): does Modal deliver Poisson input to a container in clumps? The sink does no work
# and takes many inputs at once, so its timestamp is the delivery time, not a queue position.
@app.function(image=image, cpu=specs.GAP_CPU, memory=specs.GAP_MEM_MIB, max_containers=1, min_containers=0,
              timeout=300, scaledown_window=2, secrets=SECRETS, region=specs.PROBE_REGION)
@modal.concurrent(max_inputs=specs.INPUTPLANE_MAX_INPUTS)
def inputplane_sink(i: int) -> dict:
    return {"i": i, "t_recv": time.time(), **container_meta()}


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=600, min_containers=0,
              secrets=SECRETS, region=specs.PROBE_REGION)
def inputplane_driver(spec: dict) -> dict:
    """Open-loop Poisson client (rate_rps for duration_s) into the one sink container; send and receive times."""
    import threading as th
    from concurrent.futures import ThreadPoolExecutor

    import validate as V

    t_all = time.time()
    first_call(inputplane_sink.remote, -1)  # container start, outside the window
    arr = V.poisson_arrivals(spec["rate_rps"], spec["duration_s"], spec["seed"])
    recv, sent, lock = [], [], th.Lock()

    def fire(t_sched):
        wait = t_sched - (time.time() - t0)
        if wait > 0:
            time.sleep(wait)
        ts = time.time()
        r = inputplane_sink.remote(0)
        with lock:
            sent.append(ts)
            recv.append(r)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=256) as ex:
        list(ex.map(fire, arr))
    return {"recv": recv, "sent": sent, "client": container_meta(), "driver_s": time.time() - t_all}


# wait_ms probe (G2). Modal fixes wait_ms per batched method and a with_batching variant autoscales on its own, so one
# container cannot serve both values: each level gets one container, kept warm (scaledown 60 s) across alternating
# blocks. Time drift is separated from wait_ms; container identity is not (recorded as confounded_with_container).
@app.cls(timeout=900, scaledown_window=specs.WAITPROBE_SCALEDOWN_S, **_PROBE)
class Wait10:
    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=10)
    def f(self, xs: list[str]) -> list[dict]:
        return _gap_batch(xs)


@app.cls(timeout=900, scaledown_window=specs.WAITPROBE_SCALEDOWN_S, **_PROBE)
class Wait100:
    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=100)
    def f(self, xs: list[str]) -> list[dict]:
        return _gap_batch(xs)


WAIT_CLASSES = {10: Wait10, 100: Wait100}


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=900, min_containers=0,
              secrets=SECRETS, region=specs.PROBE_REGION)
def wait_driver(spec: dict) -> dict:
    """WAITPROBE_BLOCKS rounds of (wait 10, wait 100) blocks, closed loop at saturation; per-block median gap."""
    import threading as th

    import validate as V

    t_all, body, blocks = time.time(), "x" * specs.PAYLOAD_BYTES["std"], []
    insts = {w: WAIT_CLASSES[w]() for w in specs.WAITPROBE_WAITS_MS}
    for rep in range(specs.WAITPROBE_BLOCKS):
        for w in specs.WAITPROBE_WAITS_MS:
            inst = insts[w]
            first_call(inst.f.remote, body)  # start (first block) or keep-warm call
            t_start = time.time()
            t_end = t_start + specs.WAITPROBE_BLOCK_S
            done, lock = [], th.Lock()

            def worker(inst=inst, t_end=t_end, done=done, lock=lock):
                mine = []
                while time.time() < t_end:
                    r = inst.f.remote(body)
                    mine.append((time.time(), r))
                with lock:
                    done.extend(mine)

            ts = [th.Thread(target=worker) for _ in range(specs.GAP_THREADS)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            kept = [r for t, r in done if t >= t_start + specs.WAITPROBE_SKIP_S]
            batches = {(r["container_id"], r["batch_id"]): r for r in kept}
            st = V.gap_stats(list(batches.values()), specs.O3_BATCH)
            blocks.append({"rep": rep, "wait_ms": w, "requests": len(kept), "median_gap_ms": st["median_gap_ms"],
                           "iqr_ms": st["iqr_ms"], "n_gaps": st["n_gaps"], "full_frac": st["full_frac"],
                           "saturated": st["full_frac"] >= specs.O3_MIN_FULL_FRAC and st["n_gaps"] > 0, **where_of(kept)})
    return {"blocks": blocks, "client": container_meta(), "driver_s": time.time() - t_all}


def _rearm_batch(xs):
    t0, w0 = time.perf_counter(), time.time()
    time.sleep(specs.REARM_HANDLER_MS / 1000)  # long enough for the queued calls to arrive while it runs
    t1, w1 = time.perf_counter(), time.time()
    bid = time.perf_counter_ns()
    return [{"n": len(xs), "batch_id": bid, "start": t0, "end": t1, "wstart": w0, "wend": w1, **container_meta()}
            for _ in xs]


@app.cls(timeout=900, scaledown_window=specs.WAITPROBE_SCALEDOWN_S, **_PROBE)
class Rearm10:
    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=10)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


@app.cls(timeout=900, scaledown_window=specs.WAITPROBE_SCALEDOWN_S, **_PROBE)
class Rearm100:
    @modal.batched(max_batch_size=specs.O3_BATCH, wait_ms=100)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


REARM_CLASSES = {10: Rearm10, 100: Rearm100}


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=900, min_containers=0,
              secrets=SECRETS, region=specs.PROBE_REGION)
def rearm_driver(spec: dict) -> dict:
    """REARM_ROUNDS rounds of (wait 10, wait 100): one call, REARM_LEAD_S later REARM_QUEUED more, then REARM_PAUSE_S
    idle. Every reply (its batch's size, id and in-container start and end), per round."""
    from concurrent.futures import ThreadPoolExecutor

    t_all, body, rounds = time.time(), "x" * specs.PAYLOAD_BYTES["std"], []
    insts = {w: REARM_CLASSES[w]() for w in specs.WAITPROBE_WAITS_MS}
    with ThreadPoolExecutor(max_workers=specs.REARM_QUEUED + 1) as ex:
        for w, inst in insts.items():
            first_call(inst.f.remote, body)  # container start, outside the rounds
        for rep in range(specs.REARM_ROUNDS):
            for w, inst in insts.items():
                lead = ex.submit(inst.f.remote, body)
                time.sleep(specs.REARM_LEAD_S)
                rest = [ex.submit(inst.f.remote, body) for _ in range(specs.REARM_QUEUED)]
                rounds.append({"rep": rep, "wait_ms": w, "replies": [f.result() for f in (lead, *rest)]})
                time.sleep(specs.REARM_PAUSE_S)
    return {"rounds": rounds, "client": container_meta(), "driver_s": time.time() - t_all}


# Re-arm probe, design 3: one class per (max_batch_size, wait_ms), since Modal fixes both per batched method; each
# container index is its own with_options variant, so it gets a fresh container.
@app.cls(timeout=900, scaledown_window=specs.REARM3_SCALEDOWN_S, **_PROBE)
class Rearm3B16W0:
    @modal.batched(max_batch_size=16, wait_ms=0)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


@app.cls(timeout=900, scaledown_window=specs.REARM3_SCALEDOWN_S, **_PROBE)
class Rearm3B16W10:
    @modal.batched(max_batch_size=16, wait_ms=10)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


@app.cls(timeout=900, scaledown_window=specs.REARM3_SCALEDOWN_S, **_PROBE)
class Rearm3B16W20:
    @modal.batched(max_batch_size=16, wait_ms=20)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


@app.cls(timeout=900, scaledown_window=specs.REARM3_SCALEDOWN_S, **_PROBE)
class Rearm3B16W50:
    @modal.batched(max_batch_size=16, wait_ms=50)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


@app.cls(timeout=900, scaledown_window=specs.REARM3_SCALEDOWN_S, **_PROBE)
class Rearm3B16W100:
    @modal.batched(max_batch_size=16, wait_ms=100)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


@app.cls(timeout=900, scaledown_window=specs.REARM3_SCALEDOWN_S, **_PROBE)
class Rearm3B4W20:
    @modal.batched(max_batch_size=4, wait_ms=20)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


@app.cls(timeout=900, scaledown_window=specs.REARM3_SCALEDOWN_S, **_PROBE)
class Rearm3B1W20:
    @modal.batched(max_batch_size=1, wait_ms=20)
    def f(self, xs: list[str]) -> list[dict]:
        return _rearm_batch(xs)


REARM3_CLASSES = {(16, 0): Rearm3B16W0, (16, 10): Rearm3B16W10, (16, 20): Rearm3B16W20, (16, 50): Rearm3B16W50, (16, 100): Rearm3B16W100, (4, 20): Rearm3B4W20, (1, 20): Rearm3B1W20}
assert set(REARM3_CLASSES) == {(specs.REARM3_BATCH, w) for w in specs.REARM3_WAITS_MS} | set(specs.REARM3_SIZE_CTRL)


def _rearm3_stream(job):
    """One fresh container: REARM3_ROUNDS rounds alternating full-queued and partial-queued (by container index), each
    a lone spawned lead call, REARM_LEAD_S later the queued calls spawned at once (their acceptance time recorded),
    then REARM_PAUSE_S idle. Size 1 has only full rounds. An error ends this stream only, keeping its rounds so far."""
    from concurrent.futures import ThreadPoolExecutor

    b, w, idx = job[:3]
    via = job[3] if len(job) > 3 else "spawn"  # design 4 passes "remote"
    body, t_out, rounds = "x" * specs.PAYLOAD_BYTES["std"], specs.REARM3_GET_TIMEOUT_S, []
    try:
        inst = REARM3_CLASSES[(b, w)].with_options(env={"CB_REARM3_CONTAINER": str(idx)})()
        first_call(inst.f.remote, body)  # container start, outside the rounds

        def spawn(_):
            fc = inst.f.spawn(body)
            return fc, time.time()

        def call(_):
            t = time.time()
            return inst.f.remote(body), t

        with ThreadPoolExecutor(max_workers=b + 1) as ex:
            for rep in range(specs.REARM3_ROUNDS):
                kind = "full" if b // 2 == 0 or (rep + idx) % 2 == 0 else "partial"
                q = b if kind == "full" else b // 2
                if via == "remote":  # design 4: the benchmark's path; the send time is recorded, not acceptance
                    lead = ex.submit(inst.f.remote, body)
                    time.sleep(specs.REARM_LEAD_S)
                    rest = [ex.submit(call, i) for i in range(q)]
                    got = [f.result(timeout=t_out) for f in rest]
                    replies, times = [lead.result(timeout=t_out)] + [r for r, _ in got], [t for _, t in got]
                else:
                    lead = inst.f.spawn(body)
                    time.sleep(specs.REARM_LEAD_S)
                    rest = list(ex.map(spawn, range(q)))
                    replies = [lead.get(timeout=t_out)] + [fc.get(timeout=t_out) for fc, _ in rest]
                    times = [t for _, t in rest]
                rounds.append({"rep": rep, "batch": b, "wait_ms": w, "index": idx, "kind": kind, "queued": q,
                               ("sent" if via == "remote" else "accepted"): times, "replies": replies})
                time.sleep(specs.REARM_PAUSE_S)
    except Exception as e:  # noqa: BLE001  the other streams carry on
        rounds.append({"error": repr(e), "batch": b, "wait_ms": w, "index": idx})
    return rounds


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=900, min_containers=0,
              secrets=SECRETS, region=specs.PROBE_REGION)
def rearm3_driver(spec: dict) -> dict:
    """Every (max_batch_size, wait_ms, container index) stream in parallel; every round's replies."""
    from concurrent.futures import ThreadPoolExecutor

    t_all = time.time()
    jobs = [(specs.REARM3_BATCH, w, i) for w in specs.REARM3_WAITS_MS for i in range(specs.REARM3_CONTAINERS)]
    jobs += [(b, w, i) for b, w in specs.REARM3_SIZE_CTRL for i in range(specs.REARM3_SIZE_CONTAINERS)]
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        rounds = [r for rs in ex.map(_rearm3_stream, jobs) for r in rs]
    return {"rounds": rounds, "client": container_meta(), "driver_s": time.time() - t_all}


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=1800, min_containers=0,
              secrets=SECRETS, region=specs.PROBE_REGION)
def rearm4_driver(spec: dict) -> dict:
    """Design 4: design 3's streams through .remote, REARM4_PARALLEL at a time, each wave mixing the classes."""
    from concurrent.futures import ThreadPoolExecutor

    t_all = time.time()
    jobs = [(b, w, i, "remote") for i in range(specs.REARM3_CONTAINERS) for (b, w) in REARM3_CLASSES
            if i < (specs.REARM3_CONTAINERS if b == specs.REARM3_BATCH else specs.REARM3_SIZE_CONTAINERS)]
    with ThreadPoolExecutor(max_workers=specs.REARM4_PARALLEL) as ex:
        rounds = [r for rs in ex.map(_rearm3_stream, jobs) for r in rs]
    return {"rounds": rounds, "client": container_meta(), "driver_s": time.time() - t_all}


# ---------------------------------------------------------------------------------------------- echo probe (GPU)
# Task 7 (owner go-ahead needed before any run): the Clipper method. A no-op handler on this process's GPU, the
# production request body, timestamps at client send, handler entry, handler exit and client receive. Each container
# index gets its own with_options variant, which autoscales on its own, so every container is fresh (ids recorded).
@app.cls(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, max_containers=1, min_containers=0, timeout=600,
         scaledown_window=specs.ECHO_SCALEDOWN_S, secrets=SECRETS, region=specs.PROBE_REGION)
class EchoNoop:
    @modal.batched(max_batch_size=1, wait_ms=0)
    def echo(self, payloads: list[str]) -> list[dict]:
        t_entry = time.time()
        meta = container_meta()
        return [{"t_entry": t_entry, "t_exit": time.time(), "echo_bytes": len(p), **meta} for p in payloads]


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=specs.ECHO_DRIVER_TIMEOUT_S,
              min_containers=0, secrets=SECRETS, region=specs.PROBE_REGION)
def echo_driver(spec: dict) -> dict:
    """ECHO_CONTAINERS fresh containers in turn; per container ECHO_WARMUP untimed then ECHO_CALLS timed calls."""
    t_all, body, containers = time.time(), "x" * specs.PAYLOAD_BYTES["std"], []
    for i in range(spec["containers"]):
        inst = EchoNoop.with_options(env={"CB_ECHO_CONTAINER": str(i)})()  # a new variant: a fresh container
        first_call(inst.echo.remote, body, limit=specs.SCHEDULE_TIMEOUT_S)  # boot, outside the timed calls
        for _ in range(specs.ECHO_WARMUP):
            inst.echo.remote(body)
        calls = []
        for _ in range(specs.ECHO_CALLS):
            t_send = time.time()
            r = inst.echo.remote(body)
            calls.append({**r, "t_send": t_send, "t_recv": time.time()})
        containers.append({"index": i, "calls": calls})
    return {"containers": containers, "client": container_meta(), "driver_s": time.time() - t_all}


# ---------------------------------------------------------------------------------------------- entrypoints
def _plan():
    from modal_profiling import plan, runner

    return plan, runner


def _spawn_sweep(spec):
    """Spawn one sweep container; give up if it does not report `started` within the queue limit (A100 rule)."""
    with modal.Dict.ephemeral() as started:
        fc = Sweeper().sweep.spawn(spec, started)
        t0 = time.time()
        while True:
            try:
                return fc.get(timeout=5)
            except TimeoutError:
                if "started" not in started and time.time() - t0 > specs.A100_SCHEDULE_TIMEOUT_S:
                    fc.cancel()
                    raise ScheduleTimeout(f"{GPU} not scheduled within {specs.A100_SCHEDULE_TIMEOUT_S // 60} min")


def _schedule_failed(e) -> bool:
    """A first call gave up waiting for a GPU: print the marker the runner reads (same path as the sweep rule)."""
    if specs.SCHEDULE_MSG in str(e):
        _, runner = _plan()
        print(runner.SCHEDULE_MARKER)
        return True
    return False


def _finish(kind, guard, out_dir, session=None, ledger=None):
    """Always report the cost actually booked, and log it to the ledger when run by hand (not by the driver)."""
    _, runner = _plan()
    runner.record_spend(kind, GPU, MODEL_KEY, guard.spent_usd, out_dir, session, ledger)
    print(f"CB_COST_USD={guard.spent_usd:.4f}")


@app.local_entrypoint()
def sweep(budget_usd: float, containers: int = 3, dense: bool = False, out_dir: str = "data/measured"):
    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd, runner.ledger_total(os.environ.get("CB_LEDGER") or os.path.join(out_dir, "spend_ledger.json")))
    mult = specs.region_mult(os.environ.get("CB_REGION", ""))
    it = plan.Item("sweep", GPU, MODEL_KEY, containers, dense=dense, region="us-east" if REGION_KW else "")
    guard.check_estimate(plan.Plan("sweep", [it]))
    path = runner.measurement_path(MODEL_KEY, out_dir)
    schedule_fails = 0
    try:
        for ci in range(containers):
            d = dense and ci == 0
            grids = plan.sweep_grids(MODEL_KEY, d, keys_only=ci > 0)  # container 1: full + dense; others: table keys
            spec = {
                "model_key": MODEL_KEY, "tokens": list(grids), "grid": {str(t): g for t, g in grids.items()},
                "seed": 1000 + ci, "dense": d, "ceiling_ms": specs.LATENCY_CEILING_MS,
                "deadline_epoch": time.time() + plan.sweep_budget_s(guard.remaining_seconds(GPU, mult)),
            }
            while True:  # "A100 not scheduled within 15 min, twice" -> stop with the marker the driver reads
                try:
                    rec = _spawn_sweep(spec)  # single_use_containers: a fresh container per call
                    break
                except ScheduleTimeout:
                    schedule_fails += 1
                    if schedule_fails >= 2:
                        print(runner.SCHEDULE_MARKER)
                        raise
                except Exception:
                    # the container's cost is unknown: book the estimate rather than lose it
                    guard.charge(GPU, plan.sweep_seconds(GPU, MODEL_KEY, d, keys_only=ci > 0), mult, enforce=False)
                    raise
            runner.check_model_record(rec, MODEL_KEY)
            runner.merge_measurement(path, MODEL_KEY, GPU, "containers", [rec])  # save first, then charge
            guard.charge(GPU, rec["container_s"] + plan.BOOT_S, mult, enforce=False)
            print(f"container {ci + 1}/{containers}: {rec['container_id']} {rec['gpu_name']} spent ${guard.spent_usd:.3f}"
                  f"{' (ABORTED at deadline, partial data kept)' if rec['aborted'] else ''}")
            if guard.spent_usd > guard.budget_usd:
                raise plan.BudgetExceeded(f"spent ${guard.spent_usd:.4f} exceeds budget ${guard.budget_usd:.2f}")
    finally:
        _finish("sweep", guard, out_dir)


@app.local_entrypoint()
def cold(budget_usd: float, samples: int = 5, session: int = 1, out_dir: str = "data/measured"):
    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd, runner.ledger_total(os.environ.get("CB_LEDGER") or os.path.join(out_dir, "spend_ledger.json")))
    path = runner.measurement_path(MODEL_KEY, out_dir)
    seen, out = set(), []
    try:
        reused = 0
        while len(out) < samples:
            time.sleep(specs.COLD_WAIT_S * (1 + reused))  # let the previous container (scaledown_window=2) die
            t0 = time.time()
            r = first_call(Cold().first.remote)  # schedule limit; queue time is not booked (the sample cost is fixed)
            t_ret = time.time()
            guard.charge(GPU, plan.COLD_SAMPLE_BILLED_S, enforce=False)
            runner.check_model_record(r, MODEL_KEY)
            if r["container_id"] in seen:  # Modal kept the container past scaledown_window: not a cold start
                reused += 1
                print(f"cold sample discarded: container {r['container_id']} reused ({reused}/{specs.COLD_REUSE_RETRIES})")
                assert reused <= specs.COLD_REUSE_RETRIES, "cold-start sample reused a container"
                continue
            seen.add(r["container_id"])
            t0b = time.time()
            Cold().first.remote()  # immediate second call: warm round trip for the skew-free cross-check
            warm_rt = (time.time() - t0b) * 1000
            out.append({**r, "session": session, "t0": t0, "t_return": t_ret, "cold_ms": (r["t_loaded"] - t0) * 1000,
                        "client_cold_ms": (t_ret - t0) * 1000, "warm_round_trip_ms": warm_rt,
                        "phases_ms": {"import": (r["t_imports_done"] - r["t_enter"]) * 1000,
                                      "load": (r["t_loaded"] - r["t_imports_done"]) * 1000,
                                      "first_call": (r["t_first_done"] - r["t_first_start"]) * 1000}})
            if guard.spent_usd > guard.budget_usd:
                raise plan.BudgetExceeded(f"spent ${guard.spent_usd:.4f} exceeds budget ${guard.budget_usd:.2f}")
    finally:
        if out:
            runner.merge_measurement(path, MODEL_KEY, GPU, "cold_starts", out)
        _finish("cold", guard, out_dir)


def _iqr(xs):
    q = statistics.quantiles(xs, n=4)
    return q[2] - q[0]


@app.local_entrypoint()
def o3(budget_usd: float, noop_calls: int = specs.NOOP_CALLS, out_dir: str = "data/measured"):
    """O1 (no-op round trip per payload size, from this machine), then O2 and O3 from a Modal CPU function.

    O1 stays local: it is sequential (about 0.4 Mbit/s) and the overhead as seen by a real client is what the
    task cares about; the client location is recorded. O2/O3 need far more upload, so they run inside Modal.
    """
    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd, runner.ledger_total(os.environ.get("CB_LEDGER") or os.path.join(out_dir, "spend_ledger.json")))
    mult = specs.region_mult(OH_REGION)
    path = runner.measurement_path(MODEL_KEY, out_dir)
    try:
        o1c = O1Noop()
        first_call(o1c.noop.remote, "x")  # queue time (not billed) ends with this call; a timeout books nothing
        t_o1 = time.time()  # GPU billing clock: the container is up
        for _ in range(specs.NOOP_WARMUP - 1):  # warm up the container and the client path
            o1c.noop.remote("x")
        o1 = {}
        for name, nbytes in specs.PAYLOAD_BYTES.items():
            payload = "x" * nbytes
            oh = []
            for _ in range(noop_calls):
                t = time.perf_counter()
                r = o1c.noop.remote(payload)
                oh.append((time.perf_counter() - t) * 1000 - r["handler_ms"])
            o1[name] = {"bytes": nbytes, "median_ms": statistics.median(oh), "iqr_ms": _iqr(oh),
                        "p90_ms": sorted(oh)[int(0.9 * (len(oh) - 1))], "samples_ms": [round(x, 3) for x in oh]}
        guard.charge(GPU, plan.BOOT_S + (time.time() - t_o1) + 2, mult, enforce=False)  # container idles scaledown_window=2
        client_o1 = {"where": "local machine (modal run client)", "pinned_region": False}
        runner.merge_measurement(path, MODEL_KEY, GPU, "overhead", {  # save local O1 (information only) before the long phase
            "o1_local": o1, "client_o1_local": client_o1})
        t_drv = time.time()
        try:
            d = o2_o3_driver.remote({})
        except Exception as e:
            if _schedule_failed(e):  # nothing ran on a GPU: book only the CPU driver time actually used
                guard.charge_usd((time.time() - t_drv) * plan.driver_price_per_s() * mult)
                raise
            # driver time is unknown: book the rest of the step's estimate (O1 part is already booked)
            guard.charge(GPU, plan.O3_BILLED_S - (plan.BOOT_S + 2), mult, enforce=False)
            guard.charge_usd(plan.DRIVER_S["o3"] * plan.driver_price_per_s() * mult)
            raise
        guard.charge(GPU, 2 * plan.BOOT_S + d["o1_modal_wall_s"] + d["o2_wall_s"] + d["o3_wall_s"] + 12, mult, enforce=False)
        guard.charge_usd(d["driver_s"] * plan.driver_price_per_s() * mult)  # the CPU load generator
        std = d["o1_modal"]  # used everywhere O1 is used (abort rule, blocking clip, converter)
        runner.check_model_record(d["warm_meta"], MODEL_KEY)
        first = d["o3"]["first_meta"]
        if first is None:
            raise RuntimeError("O3 produced no completions inside the window")
        runner.check_model_record({"model_key": first["model_key"], "hf_id": first["hf_id"], "revision": first["revision"]},
                                  MODEL_KEY)
        o3d = d["o3"]
        batches = o3d["batches"]
        full = [b for b in batches if b["n"] == specs.O3_BATCH]
        handler_ms = statistics.median((b["end"] - b["start"]) * 1000 for b in full) if full else float("nan")
        throughput = o3d["requests"] / o3d["window_s"]
        gaps = plan.blocking_from_gaps(batches, std["median_ms"])
        verdict = plan.o3_verdict(throughput, handler_ms, std["median_ms"], gaps=gaps)
        verdict.update({"threads": specs.O3_THREADS, "window_s": o3d["window_s"], "requests": o3d["requests"],
                        "full_batches": len(full), "k": specs.O3_K, "tokens": specs.O3_TOKENS,
                        "payload_bytes": specs.PAYLOAD_BYTES["std"], "upload_mbit_s": o3d["upload_mbit_s"],
                        "client": d["client"], "pinned_region": OH_REGION or None,
                        # O1 comes from a separate no-op container: flag when its placement differs from the scorer's
                        "where": {"o1": std["regions"], "o2": d["o2_where"]["regions"], "o3": o3d["where"]["regions"],
                                  "o3_container_ids": o3d["where"]["container_ids"]},
                        "region_mismatch": std["regions"] != o3d["where"]["regions"]})
        runner.merge_measurement(path, MODEL_KEY, GPU, "overhead", {
            "o1_median_ms": std["median_ms"], "o1_iqr_ms": std["iqr_ms"], "o1_source": "modal cpu function",
            "o1_modal": std, "o1_local": o1, "o2": d["o2"], "o3": verdict,
            "client_o1_local": client_o1, "client_o1_modal": d["client"], "client_o2_o3": d["client"]})
        print(verdict)
    finally:
        _finish("o3", guard, out_dir)


@app.local_entrypoint()
def validate(budget_usd: float, out_dir: str = "data/measured", profiles: str = "data/v2/profiles_measured.json",
             seed: int = -1, container_index: int = -1):
    """Tier 1: one fixed container at 50% and 80% load. The load generator runs in a Modal CPU function; the
    driver builds `profiles` from the measured records first. seed -1: a fresh arrival seed per run (V.next_run, from
    the run_index stored in this GPU's earlier entries); runs before run_index was stored all used seed 7.
    container_index >= 0: a B1.8a container (the plan item's): 660 s phases, per-(GPU, load) seeds, records stamped
    protocol B1.8a and stored unanalysed (the runner analyses them after this app has stopped)."""
    import json

    import validate as V

    if not specs.B18A_READY:  # before any spend: see specs.B18A_READY and the preregistration B1.8a addendum
        raise RuntimeError("validate is blocked: the B1.8a execution prerequisites are implemented, but "
                           "specs.B18A_READY has not been set by the owner")
    if container_index < 0:  # addendum 2 item 7: once READY, only the registered B1.8a protocol spends on validation
        raise RuntimeError("legacy (non-B1.8a) validate runs are refused once specs.B18A_READY is True: pass the plan "
                           "item's --container-index, or use run_plan --b18a; nothing was run or booked")
    plan, runner = _plan()
    ledger = os.environ.get("CB_LEDGER") or os.path.join(out_dir, "spend_ledger.json")
    mpath = runner.measurement_path(MODEL_KEY, out_dir)
    prior = (json.load(open(mpath)).get("gpus", {}).get(GPU, {}).get("validation", [])) if os.path.exists(mpath) else []
    b18a = container_index >= 0
    if b18a and seed >= 0:
        raise ValueError("a B1.8a run uses its registered seeds; --seed is for legacy runs only")
    if b18a:
        run_index, seeds = V.next_run(prior, gpu=GPU, container_index=container_index)
    else:
        run_index, derived = V.next_run(prior)
        seed = derived if seed < 0 else seed
    guard = plan.BudgetGuard(budget_usd, runner.ledger_total(ledger))
    mult = specs.region_mult(OH_REGION)  # the Fixed, O1Noop and driver functions are all pinned together

    def model_ok(rec):  # a mismatch is a plan stop for the runner (specs.B18A_MODEL_MARKER), never an excluded container
        try:
            runner.check_model_record({k: rec.get(k) for k in ("model_key", "hf_id", "revision")}, MODEL_KEY)
        except ValueError:
            print(f"{specs.B18A_MODEL_MARKER}1", flush=True)
            raise

    # Ruling L-4: a manual run holds the run_plan session lock (a runner-launched child's parent already holds it)
    lock = runner._b18a_session_lock(out_dir) if os.environ.get("CB_DRIVER") != "1" else None
    try:  # before any Modal object or spend: a B1.8a GPU, a stored stop, a done item, then the caps at its booked cost
        if GPU not in plan.B18A_GPU_ORDER:
            raise RuntimeError(f"{GPU} is not a B1.8a GPU {plan.B18A_GPU_ORDER}; nothing was run or booked")
        runner._refuse_after_b18a_stop(out_dir)
        item, b18a_spent = plan.b18a_item(GPU, container_index), runner.b18a_spent_usd(ledger, measured=mpath)
        if guard.prior_total_usd + item.cost_usd() > specs.TOTAL_CAP_USD:  # M4: the project total cap
            raise RuntimeError(f"B1.8a {GPU} container {container_index}: ${guard.prior_total_usd:.2f} total spend + "
                               f"${item.cost_usd():.2f} would pass the ${specs.TOTAL_CAP_USD:.0f} total cap; "
                               "nothing was run or booked")
        if runner.item_done(item, out_dir):  # Ruling L-5: a second host group for one index is never analysable
            raise RuntimeError(f"B1.8a {GPU} container {container_index} is already done (both phases or its exclusion "
                               "are stored); a rerun is refused; nothing was run or booked")
        if not runner.b18a_budget_ok(item, b18a_spent):
            raise RuntimeError(f"B1.8a {GPU} container {container_index}: ${b18a_spent:.2f} spent + "
                               f"${item.cost_usd():.2f} would pass the ${specs.B18A_BUDGET_USD:.0f} B1.8a cap; "
                               "nothing was run or booked")
    except BaseException:
        if lock is not None:
            lock.close()
        raise
    try:
        gpus = json.load(open(profiles))["rerank-std"]["gpus"]
        if GPU not in gpus:
            raise RuntimeError(f"{profiles} has no rerank-std table for {GPU}; build it from the measured records first")
        raw = gpus[GPU]
        blk = float(raw.get("overhead_blocking_ms", 0.0))
        if os.environ.get("CB_DECLARED_BLOCKING_MS"):  # pre-registered gap, declared before the run (run_plan --declared-blocking-ms)
            blk = float(os.environ["CB_DECLARED_BLOCKING_MS"])
        spec = {"table": raw["latency_ms"], "blocking_ms": blk, "o1_home_ms": blk + float(raw.get("overhead_nonblocking_ms", 0.0)),
                **({"duration_s": specs.B18A_PHASE_S, "seeds": [seeds[ld][0] for ld in specs.VALIDATION_LOADS]} if b18a
                   else {"seed": seed})}
        # Bring the GPU container up first (schedule limit; queue time is not billed) to learn where it landed, then run
        # the CPU driver in that same region. The container stays warm (scaledown 300 s) and the driver reuses it.
        fx = Fixed()
        try:
            probe = first_call(fx.score.remote, -1)  # probe id -1: never a phase request id (addendum 3)
        except ScheduleTimeout as e:
            _schedule_failed(e)
            raise  # nothing ran: nothing booked
        try:  # before any probe or phase marker: the reply carries the model identity
            model_ok(probe)
        except ValueError:
            guard.charge(GPU, time.time() - probe["t_enter"] + plan.BOOT_S, mult, enforce=False)
            raise
        name = (probe.get("fp_before") or {}).get("name")  # missing: proceed, the analysis flags it (gpu_name_missing)
        if b18a and name and not V.gpu_name_matches(GPU, name):  # addendum 2 item 1, decided at probe time
            print(specs.B18A_WRONG_GPU_MARKER + json.dumps({"name": name, "region": probe.get("region"),
                                                            "container_id": probe.get("container_id")}), flush=True)
            guard.charge(GPU, time.time() - probe["t_enter"] + plan.BOOT_S, mult, enforce=False)  # the probe only
            raise RuntimeError(f"B1.8a {GPU} container {container_index}: the host reports {name!r} (wrong_gpu); "
                               "excluded and replaced once by run_plan")
        gpu_region = probe.get("region")
        if b18a:  # evidence for the runner: the GPU container answered, and where
            print(specs.B18A_PROBE_MARKER + json.dumps({"region": gpu_region, "container_id": probe.get("container_id")}),
                  flush=True)
        drivers = {"us-east": (validation_driver_east, "us-east"), "us-west": (validation_driver_west, "us-west")}
        driver, driver_cfg = drivers.get(gpu_region, (validation_driver, OH_REGION)) if OH_REGION else (validation_driver, "")
        drv_mult = specs.region_mult(driver_cfg)
        t_drv = time.time()
        try:
            d = driver.remote(spec)
        except Exception as e:
            if _schedule_failed(e):  # the driver's own first calls timed out: GPU is up (booked from its start), nothing else ran
                guard.charge(GPU, time.time() - probe["t_enter"] + plan.BOOT_S, mult, enforce=False)
                guard.charge_usd((time.time() - t_drv) * plan.driver_price_per_s() * drv_mult)
                raise
            # driver time unknown: book the whole step's estimate (a B1.8a step: its 660 s phases)
            guard.charge(GPU, plan.b18a_billed_s() if b18a else plan.VALIDATE_BILLED_S, mult, enforce=False)
            guard.charge_usd((plan.b18a_billed_s() if b18a else plan.DRIVER_S["validate"]) * plan.driver_price_per_s() * drv_mult)
            raise
        # Fixed from its own start (queue time excluded) + boot allowance, O1Noop boot + calls, the CPU driver at its region
        guard.charge(GPU, d["fixed_up_s"] + plan.BOOT_S + plan.BOOT_S + 20, mult, enforce=False)
        guard.charge_usd(d["driver_s"] * plan.driver_price_per_s() * drv_mult)
        for r in d["results"] if b18a else []:
            print(f"{specs.B18A_PHASE_MARKER}{r['load']}", flush=True)
        d["region"] = {"gpu_region": gpu_region, "driver_region": d["client"].get("region"), "driver_config": driver_cfg or None,
                       "pinned_region": OH_REGION or None}
        d["region"]["gpu_driver_mismatch"] = d["region"]["gpu_region"] != d["region"]["driver_region"]
        d["where"]["region_mismatch"] = d["where"]["region_mismatch"] or d["region"]["gpu_driver_mismatch"]
        model_ok(d["model"])
        recs = [{**r, "client": d["client"], "overheads": d["overheads"], "where": d["where"],
                 "host": d["host"], "region_mismatch": d["where"]["region_mismatch"], "regions": d["region"],
                 "pinned_region": OH_REGION or None, "run_index": run_index}
                for r in d["results"]]
        for rec in recs if b18a else []:  # addendum item 6: the protocol stamp; items 8(b) and 9: this run's seeds
            rec.update({"protocol": specs.B18A_PROTOCOL, "container_index": container_index,
                        "pit_seed_base": seeds[rec["load"]][1]})

        for rec in recs if container_index < 0 else []:  # B1.8 (R13) on legacy runs: `ok_point` kept, `ok` None
            try:
                V.apply_b18(rec)
            except Exception as e:  # never lose a paid record: no paired result, so it never enters the family verdict
                rec["ok_point"], rec["ok"], rec["b18_error"] = rec.get("ok_point", rec["ok"]), None, repr(e)
        runner.merge_measurement(runner.measurement_path(MODEL_KEY, out_dir), MODEL_KEY, GPU, "validation", recs)
        print([{k: r.get(k) for k in ("load", "rel_error", "ok_point", "ok")} | {"mechanism": r.get("mechanism"),
                                                                            "pit": (r.get("pit") or {}).get("pit")}
               for r in recs])
    finally:
        try:  # Ruling L-4: a manual B1.8a run books under "b18a" in the ledger its cap check read
            _finish("validate", guard, out_dir, session="b18a", ledger=ledger)
        finally:
            if lock is not None:
                lock.close()


@app.local_entrypoint()
def gap(budget_usd: float, out_dir: str = "data/measured"):
    """Region gap probe (CPU only): 8 cells, driver in us-east. Writes <out_dir>/gap_probe.json."""
    import json

    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd, runner.ledger_total(os.environ.get("CB_LEDGER") or os.path.join(out_dir, "spend_ledger.json")))
    try:
        try:
            d = gap_driver.remote({"driver_region": specs.GAP_DRIVER_REGION})
        except Exception:  # unknown run time: book the step's estimate
            guard.charge_usd(plan.gap_cost_usd())
            raise
        guard.charge_usd(plan.gap_cost_usd() * d["driver_s"] / (specs.GAP_CELLS * specs.GAP_CELL_S + plan.BOOT_S / 2))
        for c in d["cells"]:
            c["region_mismatch"] = c["regions"] != [c["class_region"]]  # the container ran somewhere else than requested
        path = os.path.join(out_dir, runner.gap_file())
        os.makedirs(out_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"date": time.strftime("%Y-%m-%d"), "driver_region": specs.GAP_DRIVER_REGION, **d}, f, indent=1)
        for c in d["cells"]:
            print({k: c[k] for k in ("class_region", "wait_ms", "payload", "median_gap_ms", "full_frac", "rps", "saturated",
                                      "single_call_median_ms", "regions", "achieved_over_capacity", "client_limited")})
    finally:
        _finish("gap", guard, out_dir)


def _probe_run(kind, driver, spec, budget_usd, out_dir):
    """Run one CPU probe driver; book its cost (the estimate scaled by the driver's wall time, or the whole estimate
    when the run time is unknown)."""
    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd, runner.ledger_total(os.environ.get("CB_LEDGER") or os.path.join(out_dir, "spend_ledger.json")))
    est = plan.probe_cost_usd(kind)
    guard.check_estimate(plan.probe_plan(kind))
    try:
        try:
            d = driver.remote(spec)
        except Exception:
            guard.charge_usd(est)
            raise
        guard.charge_usd(est * d["driver_s"] / plan.PROBE_DRIVER_S[kind])
        return d
    finally:
        _finish(kind, guard, out_dir)


def _write(out_dir, name, doc):
    import json

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name), "w") as f:
        json.dump(doc, f, indent=1)


@app.local_entrypoint()
def probe_inputplane(budget_usd: float, out_dir: str = "data/measured"):
    """Poisson client at INPUTPLANE_RPS for INPUTPLANE_S s into one CPU container; writes INPUTPLANE_FILE, the
    --modal-probe input of analysis/fit_subsecond.py (`not_contradicted` = `clumped`, ruling R11)."""
    import validate as V

    spec = {"rate_rps": specs.INPUTPLANE_RPS, "duration_s": specs.INPUTPLANE_S, "seed": specs.INPUTPLANE_SEED}
    d = _probe_run("probe_inputplane", inputplane_driver, spec, budget_usd, out_dir)
    st = V.inputplane_stats([r["t_recv"] for r in d["recv"]])
    doc = {"date": time.strftime("%Y-%m-%d"), **spec, "region": specs.PROBE_REGION, **st,
           "rule": "clumped = idc_10ms > 1.5 and share_sub_ms > 0.15; not_contradicted = clumped (R11)",
           "client_send": V.inputplane_stats(d["sent"]), **where_of(d["recv"]), "client": d["client"]}
    _write(out_dir, specs.INPUTPLANE_FILE, doc)
    print({k: doc[k] for k in ("n", "idc_10ms", "idc_1s", "share_sub_ms", "clumped", "not_contradicted", "regions")})


@app.local_entrypoint()
def waitprobe(budget_usd: float, out_dir: str = "data/measured"):
    """wait_ms 10 and 100 in alternating blocks, one warm container per level; writes WAITPROBE_FILE."""
    import validate as V

    d = _probe_run("waitprobe", wait_driver, {}, budget_usd, out_dir)
    doc = {"date": time.strftime("%Y-%m-%d"), "region": specs.PROBE_REGION, "block_s": specs.WAITPROBE_BLOCK_S,
           "blocks": d["blocks"], **V.wait_probe_summary(d["blocks"]), "client": d["client"]}
    _write(out_dir, specs.WAITPROBE_FILE, doc)
    print({k: doc[k] for k in ("median_gap_ms", "block_range_ms", "diff_10_minus_100_ms", "confounded_with_container")})


@app.local_entrypoint()
def rearmprobe(budget_usd: float, out_dir: str = "data/measured"):
    """Does Modal re-arm wait_ms for a batch that queued while the container was busy? Writes REARM_FILE."""
    import validate as V

    d = _probe_run("rearmprobe", rearm_driver, {}, budget_usd, out_dir)
    doc = {"date": time.strftime("%Y-%m-%d"), "region": specs.PROBE_REGION, "rounds": d["rounds"],
           **V.rearm_probe_summary(d["rounds"]), "client": d["client"]}
    _write(out_dir, specs.REARM_FILE, doc)
    print({k: doc[k] for k in ("median_gap_ms", "n_counted", "diff_100_minus_10_ms", "rearm")})


@app.local_entrypoint()
def rearmprobe3(budget_usd: float, out_dir: str = "data/measured"):
    """Design 3: Delta(W), the extra start delay of a partial queued batch over a full one, per container, at every
    grid wait_ms and 10; plus the full-queued gap at max_batch_size 1, 4 and 16. Writes REARM3_FILE."""
    import validate as V

    d = _probe_run("rearmprobe3", rearm3_driver, {}, budget_usd, out_dir)
    doc = {"date": time.strftime("%Y-%m-%d"), "region": specs.PROBE_REGION, "rounds": d["rounds"],
           **V.rearm3_summary(d["rounds"]), "client": d["client"]}
    _write(out_dir, specs.REARM3_FILE, doc)
    print({k: doc[k] for k in ("n_counted", "delta_by_wait", "fit", "full_gap_by_batch", "transport_ok", "grader_delta_ms")})


@app.local_entrypoint()
def rearmprobe4(budget_usd: float, out_dir: str = "data/measured"):
    """Design 4: design 3 through .remote, REARM4_PARALLEL containers at a time. Writes REARM4_FILE."""
    import validate as V

    d = _probe_run("rearmprobe4", rearm4_driver, {}, budget_usd, out_dir)
    doc = {"date": time.strftime("%Y-%m-%d"), "region": specs.PROBE_REGION, "rounds": d["rounds"],
           **V.rearm3_summary(d["rounds"], t_field="sent", full_transport=specs.REARM4_FULL_TRANSPORT_MS),
           "client": d["client"]}
    _write(out_dir, specs.REARM4_FILE, doc)
    print({k: doc[k] for k in ("n_counted", "delta_by_wait", "fit", "full_gap_by_batch", "transport_ok",
                               "full_transport_ok", "grader_delta_ms", "errors")})


@app.local_entrypoint()
def echo(budget_usd: float, out_dir: str = "data/measured"):
    """Echo probe on CB_GPU (Task 7): writes ECHO_FILE for this GPU. Never run without the owner's go-ahead."""
    import validate as V

    plan, runner = _plan()
    guard = plan.BudgetGuard(budget_usd, runner.ledger_total(os.environ.get("CB_LEDGER") or os.path.join(out_dir, "spend_ledger.json")))
    item = next(i for i in plan.probe_plan("echo").items if i.gpu == GPU)
    guard.check_estimate(plan.Plan("probe-echo-" + GPU, [item]))
    try:
        try:
            d = echo_driver.remote({"containers": item.count})
        except Exception:
            guard.charge_usd(item.cost_usd())
            raise
        guard.charge_usd(item.cost_usd() * d["driver_s"] / plan.ECHO_DRIVER_S)
    finally:
        _finish("echo", guard, out_dir)
    per = [{"index": c["index"], **V.echo_container_stats(c["calls"])} for c in d["containers"]]
    ids = [x for c in per for x in c["container_ids"]]
    doc = {"date": time.strftime("%Y-%m-%d"), "gpu": GPU, "region": specs.PROBE_REGION,
           "payload_bytes": specs.PAYLOAD_BYTES["std"], "containers": per, "all_fresh": len(ids) == len(set(ids)),
           "calls": d["containers"], "client": d["client"]}
    _write(out_dir, specs.ECHO_FILE.format(gpu=GPU), doc)
    print({"gpu": GPU, "all_fresh": doc["all_fresh"], "outside_handler_median_ms": [c["outside_handler_ms"]["median"] for c in per]})


@app.local_entrypoint()
def tierc(budget_usd: float, out_dir: str = "data/measured/tierc", profiles: str = "data/v2/profiles_rebuilt.json",
          container_index: int = -1, variant: str = "pair", first_load: float = 0.5):
    """Tier (c): one plan item, the pair (B = 16, W = 20 at both loads, first_load first) or the report-only B = 4 phase
    (B = 4, W = 20 at load 0.8, its own fresh container), on CB_GPU in us-west. validate's sequence: the probe, the
    model and wrong-GPU checks, the CPU driver, the phase markers. The records are stamped with the item's protocol
    and stored unanalysed (the runner checks them after this app has stopped). Ruling R21: nothing computes or prints a
    simulated-vs-measured number here. Spend is booked under the "tierc" ledger session."""
    import json
    from pathlib import Path

    import validate as V

    if not specs.TIERC_READY:  # before any spend: see specs.TIERC_READY
        raise RuntimeError("tierc is blocked: specs.TIERC_READY has not been set by the owner; nothing was run or booked")
    if container_index < 0:
        raise RuntimeError("tierc needs the plan item's --container-index; nothing was run or booked")
    if OH_REGION != specs.B18A_REGION:  # the classes and the pair's driver take the region from CB_OVERHEAD_REGION
        raise RuntimeError(f"tierc runs pinned to {specs.B18A_REGION}: set CB_OVERHEAD_REGION={specs.B18A_REGION} "
                           "(run_plan --tierc does); nothing was run or booked")
    plan, runner = _plan()
    from modal_profiling import tierc as TC

    # tier (c) records go only to a tier (c) measured dir, never into the B1.8a calibration file
    if (Path(out_dir).name != specs.TIERC_DIR
            or runner.measurement_path(MODEL_KEY, out_dir).resolve() == runner.measurement_path(MODEL_KEY).resolve()):
        raise RuntimeError(f"tierc --out-dir must be a {specs.TIERC_DIR!r} directory apart from {runner.MEASURED_DIR}, "
                           f"not {out_dir!r}; nothing was run or booked")

    b4 = variant == "b4"
    try:  # the rebuilt profile (its registered sha256), the spec (variant, GPU, first_load) and the plan item
        if GPU not in specs.TIERC_K:
            raise ValueError(f"{GPU} is not a tier (c) GPU {tuple(specs.TIERC_K)}")
        prof = TC.profile_inputs(profiles)
        spec = TC.driver_spec(GPU, container_index, variant, first_load, prof)
        item = plan.tierc_b4_item(GPU, container_index) if b4 else plan.tierc_item(GPU, container_index, first_load)
        if FIXED_BW.get(spec["cls"]) != (spec["max_batch"], spec["wait_ms"]):  # the class run must be the spec's B, W
            raise ValueError(f"class {spec['cls']} runs (B, W) = {FIXED_BW.get(spec['cls'])}, but the spec says "
                             f"({spec['max_batch']}, {spec['wait_ms']})")
    except Exception as e:
        raise RuntimeError(f"tierc {GPU} container {container_index} ({variant}): {e}; nothing was run or booked") from e
    ledger = os.environ.get("CB_LEDGER") or str(runner.LEDGER_PATH)  # the shared ledger, never out_dir's
    mpath = runner.measurement_path(MODEL_KEY, out_dir)
    guard = plan.BudgetGuard(budget_usd, runner.ledger_total(ledger))
    mult = specs.region_mult(OH_REGION)  # the Fixed, O1Noop and driver functions are all pinned together
    label = f"tier (c) {variant} {GPU} container {container_index}"

    def model_ok(rec):  # a mismatch is a plan stop for the runner (specs.B18A_MODEL_MARKER), never an excluded container
        try:
            runner.check_model_record({k: rec.get(k) for k in ("model_key", "hf_id", "revision")}, MODEL_KEY)
        except ValueError:
            print(f"{specs.B18A_MODEL_MARKER}1", flush=True)
            raise

    # a manual run holds the run_plan session lock (a runner-launched child's parent already holds it)
    lock = runner._b18a_session_lock(out_dir) if os.environ.get("CB_DRIVER") != "1" else None
    try:  # before any Modal object or spend: a stored stop, a done item, then both caps at the item's booked cost
        runner._refuse_after_b18a_stop(out_dir, protocol=specs.TIERC_PROTOCOL)
        if runner.item_done(item, out_dir):
            raise RuntimeError(f"{label} is already done; a rerun is refused; nothing was run or booked")
        if guard.prior_total_usd + item.cost_usd() > specs.TOTAL_CAP_USD:
            raise RuntimeError(f"{label}: ${guard.prior_total_usd:.2f} total spend + ${item.cost_usd():.2f} would pass "
                               f"the ${specs.TOTAL_CAP_USD:.0f} total cap; nothing was run or booked")
        spent = runner.tierc_spent_usd(ledger, measured=mpath)
        if not runner.tierc_budget_ok(item, spent):
            raise RuntimeError(f"{label}: ${spent:.2f} spent + ${item.cost_usd():.2f} would pass the "
                               f"${specs.TIERC_BUDGET_USD:.0f} tier (c) cap; nothing was run or booked")
    except BaseException:
        if lock is not None:
            lock.close()
        raise
    try:
        fx = FIXED_CLASSES[spec["cls"]]()
        try:
            probe = first_call(fx.score.remote, -1)  # probe id -1: never a phase request id (addendum 3)
        except ScheduleTimeout as e:
            _schedule_failed(e)
            # a container that started late may still be in @modal.enter (boot, then the host calibration) when the
            # limit fires, and Modal bills from container start: book that much (final review Minor 1)
            guard.charge(GPU, plan.BOOT_S + specs.CAL_BILLED_S, mult, enforce=False)
            raise
        try:  # before any probe or phase marker: the reply carries the model identity
            model_ok(probe)
        except ValueError:
            guard.charge(GPU, time.time() - probe["t_enter"] + plan.BOOT_S, mult, enforce=False)
            raise
        name = (probe.get("fp_before") or {}).get("name")  # missing: proceed, the analysis flags it (gpu_name_missing)
        if name and not V.gpu_name_matches(GPU, name):  # decided at probe time, as B1.8a
            print(specs.B18A_WRONG_GPU_MARKER + json.dumps({"name": name, "region": probe.get("region"),
                                                            "container_id": probe.get("container_id")}), flush=True)
            guard.charge(GPU, time.time() - probe["t_enter"] + plan.BOOT_S, mult, enforce=False)  # the probe only
            raise RuntimeError(f"{label}: the host reports {name!r} (wrong_gpu); excluded by run_plan")
        gpu_region = probe.get("region")
        print(specs.B18A_PROBE_MARKER + json.dumps({"region": gpu_region, "container_id": probe.get("container_id")}),
              flush=True)
        if b4:  # its own driver: one phase and no O1, so a shorter timeout; pinned to us-west
            driver, driver_cfg = tierc_b4_driver, specs.B18A_REGION
        else:
            drivers = {"us-east": (validation_driver_east, "us-east"), "us-west": (validation_driver_west, "us-west")}
            driver, driver_cfg = drivers.get(gpu_region, (validation_driver, OH_REGION))
        drv_mult = specs.region_mult(driver_cfg)
        t_drv = time.time()
        try:
            d = driver.remote(spec)
        except Exception as e:  # driver error, Modal timeout or schedule error: the planned cost or the time elapsed, if more
            _schedule_failed(e)  # the runner's marker when the driver's own first calls timed out
            t_fail = time.time()
            billed = plan.tierc_b4_billed_s() if b4 else plan.b18a_billed_s()  # the item's planned GPU and driver s
            guard.charge(GPU, max(billed, t_fail - probe["t_enter"] + plan.BOOT_S), mult, enforce=False)
            guard.charge_usd(max(billed, t_fail - t_drv) * plan.driver_price_per_s() * drv_mult)
            raise
        # Fixed from its own start (queue time excluded) + its boot; the pair adds O1Noop's boot and calls
        guard.charge(GPU, d["fixed_up_s"] + plan.BOOT_S + (0 if b4 else plan.BOOT_S + 20), mult, enforce=False)
        guard.charge_usd(d["driver_s"] * plan.driver_price_per_s() * drv_mult)
        for r in d["results"]:
            print(f"{specs.B18A_PHASE_MARKER}{r['load']}", flush=True)
        d["region"] = {"gpu_region": gpu_region, "driver_region": d["client"].get("region"), "driver_config": driver_cfg,
                       "pinned_region": OH_REGION}
        d["region"]["gpu_driver_mismatch"] = d["region"]["gpu_region"] != d["region"]["driver_region"]
        d["where"]["region_mismatch"] = d["where"]["region_mismatch"] or d["region"]["gpu_driver_mismatch"]
        model_ok(d["model"])
        session_id = os.environ.get("CB_SESSION_ID") or "manual-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        recs = [{**r, "client": d["client"], "overheads": d["overheads"], "where": d["where"], "host": d["host"],
                 "region_mismatch": d["where"]["region_mismatch"], "regions": d["region"], "pinned_region": OH_REGION,
                 "protocol": specs.TIERC_B4_PROTOCOL if b4 else specs.TIERC_PROTOCOL,
                 "container_index": container_index, "run_index": container_index, "variant": variant,
                 "load_order": list(spec["loads"]), "profiles_sha256": prof["sha256"], "session_id": session_id}
                for r in d["results"]]
        runner.merge_measurement(mpath, MODEL_KEY, GPU, "validation", recs)
        print([{k: r.get(k) for k in ("load", "n", "rate_rps", "excluded")} for r in recs])  # no per-record ratio (R21)
    finally:
        try:
            _finish("tierc", guard, out_dir, session=specs.TIERC_SESSION, ledger=ledger)
        finally:
            if lock is not None:
                lock.close()

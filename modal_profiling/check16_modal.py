"""Spec 16 (docs/tasks/16-l40s-a100-check.md): the Modal side of the L40S/A100 folded-profile hardware check.
NOTHING here runs unless you run `modal run` (prefer `python -m modal_profiling.run_check16`, which books the spend,
applies the cap and stops its apps).

    CB_GPU=A100-40GB CB16_APP=cb16-a100-40gb-b4-c0 modal run modal_profiling/check16_modal.py::check16 \
        --batch 4 --container-index 0

It reuses the tier (c) harness unchanged: profile_modal's image (pinned software, baked weights; profile_modal added as
a local source), Scorer, calibrate, fingerprint, first_call, _fixed_score and the driver body _validation_body. New
here: two batched classes at W = 0 and the rerank-deep shape, a us-west CPU driver and the entrypoint.
"""
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import modal  # noqa: E402

import profile_modal as PM  # noqa: E402  (the tier (c) harness; its own app is never run from here)
import specs  # noqa: E402

GPU = PM.GPU  # from CB_GPU, as the tier (c) harness reads it
APP_NAME = os.environ.get("CB16_APP", f"cb16-{GPU.lower()}")
REGION = "us-west"  # pinned like tier (c): the driver sits with the GPU; a GPU elsewhere is excluded (reason region)
SHAPE = specs.SHAPES["rerank-deep"]  # (512 tokens, k 50)
BW = {"DeepB4W0": (4, 0), "DeepB16W0": (16, 0)}  # spec["cls"] -> (max_batch_size, wait_ms), as in the decorators
CLS_TIMEOUT_S = 900  # per input (and @modal.enter), as tier (c)'s Fixed classes
BOOT_S = 60.0  # plan.BOOT_S (the local side imports plan; the container does not)

app = modal.App(APP_NAME)
image = PM.image.add_local_python_source("profile_modal")
SECRETS = [modal.Secret.from_dict({**PM.CONTAINER_ENV, "CB16_APP": APP_NAME})]
_ONE = dict(image=image, gpu=GPU, cpu=PM.CPU, memory=PM.MEMORY, max_containers=1, min_containers=0, secrets=SECRETS,
            region=REGION)


def _deep_enter(self):
    """profile_modal._fixed_enter at the rerank-deep shape: warm-up, the host fingerprint and calibration."""
    self.t_enter = time.time()  # container start: GPU billing starts here
    self.sc = PM.Scorer()
    self.tokens, self.k = SHAPE
    qs, ps = self.sc.texts(16 * self.k, self.tokens)
    for _ in range(5):
        self.sc.handler(qs, ps, self.tokens)
    self.fp_before = PM.fingerprint()
    self.cal = PM.calibrate(self.sc, self.tokens, self.k)
    self.fp_after = PM.fingerprint()
    self.seq, self.prev = 0, None


@app.cls(timeout=CLS_TIMEOUT_S, scaledown_window=300, **_ONE)
class DeepB4W0:
    """Spec 16: one fixed container, max_batch_size 4, wait 0 ms, rerank-deep shape."""

    @modal.enter()
    def load(self):
        _deep_enter(self)

    @modal.batched(max_batch_size=4, wait_ms=0)
    def score(self, xs: list[int]) -> list[dict]:
        return PM._fixed_score(self, xs)


@app.cls(timeout=CLS_TIMEOUT_S, scaledown_window=300, **_ONE)
class DeepB16W0:
    """Spec 16: one fixed container, max_batch_size 16, wait 0 ms, rerank-deep shape."""

    @modal.enter()
    def load(self):
        _deep_enter(self)

    @modal.batched(max_batch_size=16, wait_ms=0)
    def score(self, xs: list[int]) -> list[dict]:
        return PM._fixed_score(self, xs)


CLASSES = {"DeepB4W0": DeepB4W0, "DeepB16W0": DeepB16W0}


@app.function(image=image, cpu=specs.DRIVER_CPU, memory=specs.DRIVER_MEM_MIB, timeout=specs.B18A_DRIVER_TIMEOUT_S,
              min_containers=0, secrets=SECRETS, region=REGION)
def check16_driver(spec: dict) -> dict:
    """Tier (c)'s open-loop driver body, unchanged, with this app's classes registered in its dispatch tables."""
    PM.FIXED_CLASSES.update(CLASSES)
    PM.FIXED_BW.update(BW)
    return PM._validation_body(spec)


@app.local_entrypoint()
def check16(batch: int, container_index: int, out_dir: str = "data/measured/check16"):
    """One plan item on CB_GPU: probe (schedule limit), model and GPU-name checks, the two load phases, the records
    stamped and merged into out_dir, and CB_COST_USD printed. No ledger write (the runner books) and no
    simulated-versus-measured number (tier (c) ruling R21)."""
    import validate as V

    from modal_profiling import check16 as C
    from modal_profiling import plan, runner

    if GPU not in C.GPUS:
        raise RuntimeError(f"{GPU} is not a spec 16 GPU {C.GPUS}; nothing was run")
    prof = C.profile_inputs()
    spec = C.driver_spec(prof, GPU, batch, container_index)
    if BW[spec["cls"]] != (spec["max_batch"], spec["wait_ms"]) or C.CLASSES_BW != BW:
        raise RuntimeError(f"class {spec['cls']} runs {BW[spec['cls']]}, the spec says ({spec['max_batch']}, "
                           f"{spec['wait_ms']}); nothing was run")
    gpu_rate = plan.price_per_s(GPU, C.REGION_MULT)
    drv_rate = plan.driver_price_per_s() * C.REGION_MULT
    cost = [0.0]
    try:
        fx = CLASSES[spec["cls"]]()
        try:
            probe = PM.first_call(fx.score.remote, -1)
        except Exception as e:  # a late container may have started its @enter, which Modal bills from its start
            if isinstance(e, PM.ScheduleTimeout):
                print(specs.SCHEDULE_MSG + "=1", flush=True)
            cost[0] += (BOOT_S + specs.CAL_BILLED_S) * gpu_rate
            raise
        try:
            runner.check_model_record({k: probe.get(k) for k in ("model_key", "hf_id", "revision")}, PM.MODEL_KEY)
        except ValueError:
            print(f"{specs.B18A_MODEL_MARKER}1", flush=True)
            cost[0] += (time.time() - probe["t_enter"] + BOOT_S) * gpu_rate
            raise
        name = (probe.get("fp_before") or {}).get("name")
        if name and not V.gpu_name_matches(GPU, name):
            print(specs.B18A_WRONG_GPU_MARKER + json.dumps({"name": name, "region": probe.get("region"),
                                                            "container_id": probe.get("container_id")}), flush=True)
            cost[0] += (time.time() - probe["t_enter"] + BOOT_S) * gpu_rate
            raise RuntimeError(f"the host reports {name!r} (wrong_gpu)")
        print(specs.B18A_PROBE_MARKER + json.dumps({"region": probe.get("region"),
                                                    "container_id": probe.get("container_id")}), flush=True)
        t_drv = time.time()
        try:
            d = check16_driver.remote(spec)
        except Exception:
            cost[0] += max(C.ITEM_S, time.time() - probe["t_enter"] + BOOT_S) * gpu_rate
            cost[0] += max(C.ITEM_S, time.time() - t_drv) * drv_rate
            raise
        cost[0] += (d["fixed_up_s"] + BOOT_S) * gpu_rate + d["driver_s"] * drv_rate
        runner.check_model_record(d["model"], PM.MODEL_KEY)
        for r in d["results"]:
            print(f"{specs.B18A_PHASE_MARKER}{r['load']}", flush=True)
        d["region"] = {"gpu_region": probe.get("region"), "driver_region": d["client"].get("region"),
                       "driver_config": REGION, "pinned_region": REGION}
        d["region"]["gpu_driver_mismatch"] = d["region"]["gpu_region"] != d["region"]["driver_region"]
        d["where"]["region_mismatch"] = d["where"]["region_mismatch"] or d["region"]["gpu_driver_mismatch"]
        session_id = os.environ.get("CB_SESSION_ID") or "manual-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        recs = [{**r, "client": d["client"], "overheads": d["overheads"], "where": d["where"], "host": d["host"],
                 "region_mismatch": d["where"]["region_mismatch"], "regions": d["region"], "pinned_region": REGION,
                 "protocol": C.PROTOCOL, "container_index": container_index, "run_index": container_index,
                 "profile": C.PROFILE, "load_order": list(spec["loads"]), "profiles_sha256": prof["sha256"],
                 "session_id": session_id, "app_name": APP_NAME, "model": d["model"]}
                for r in d["results"]]
        runner.merge_measurement(runner.measurement_path(PM.MODEL_KEY, out_dir), PM.MODEL_KEY, GPU, "validation", recs)
        print([{k: r.get(k) for k in ("load", "n", "rate_rps", "max_batch", "wait_ms")} for r in recs])
    finally:
        print(f"CB_COST_USD={cost[0]:.4f}", flush=True)

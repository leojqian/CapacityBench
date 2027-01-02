"""The graded rerank-std rebuild from the B1.8a in-run data (design revision 3.1, D2 and D3). No Modal import.

batch_rows(doc) reads every usable B1.8a phase (validate._b18a_pairs) on its exact attribution and registered clock
line, and returns one row per batch that starts after warm-up and has a consecutive predecessor (the registered _inrun
rule). rebuild(doc) runs the estimators on those rows:
- h(b): the host-effect fit log h_jb = a_b + u_j over (container, size) cells of >= 5 busy batches, median u_j = 0,
  keys reached by >= key_floor containers, then weighted PAVA;
- gamma: per container the OLS slope through the per-size medians of the partial-queued gap (sizes with >= 5
  batches), then the median over containers;
- g_c(16): the median over the container's partial-queued batches of gap - R - W + gamma (16 - b); g_c(1) =
  g_c(16) - 15 gamma; g_gpu(.) the median over containers; g_common the median of g_gpu(1) over GPUs;
- the table h'(b) = h(b) + (g_gpu(1) - g_common) + gamma (b - 1), weighted PAVA, and h'(32) from the sweep;
- the log-t gap model and the profile non-blocking overhead nb; checks 1, 2 and 2b (report-only).
"""
from __future__ import annotations

import bisect
import math

import numpy as np

from capacitybench.generate_v2 import V2_REARM_MS
from modal_profiling import specs as S
from modal_profiling import validate as V
from modal_profiling.build_profiles import pav

INRUN_RULE = "b18a-inrun-rev3.1"
INRUN_RULE_TEXT = ("design revision 3.1 D2-D3 on the B1.8a in-run data: host-effect h(b) + weighted PAVA; gamma = "
                   "median over containers of the slope through per-size medians of the partial-queued gap; g_c(16) = "
                   "median(gap - R - W + gamma (16 - b)) over partial-queued batches; h' = h + (g_gpu(1) - g_common) + "
                   "gamma (b - 1), weighted PAVA; h'(32) = sweep h(32) x h(16) / sweep h(16) + offset + 31 gamma "
                   "(unvalidated); log-t(8) gap model at g_common; nb = median over GPUs of (o1_gpu - g_gpu(1))")
B_MAX = S.VALIDATION_BATCH  # B1.8a ran max_batch_size 16
IDLE_MS = 250.0  # an idle batch's first member was sent at least this long after the previous handler ended
MIN_BATCHES = V.INRUN_MIN_BATCHES  # 5: a (container, size) cell, or a size in the gamma fit
CHECK1_MIN_FULL = 3  # check 1 reads containers with at least 3 full-queued batches
STOP_MS = 15.0  # checks 1, 2 and 2b: the registered stop rule
GAP_DF, GAP_LO_Q, GAP_CAP_MULT = 8.0, 0.001, 1.5
FULL, PARTIAL, IDLE, OTHER = "full_queued", "partial_queued", "idle", "other"


def _phases(doc: dict, select=None):
    """(gpu, container_index, host, load, session, record) of every usable B1.8a phase, sorted; `select(gpu,
    container, load, session)` keeps a subset. session is the record's own `session` field (None when not stored)."""
    out = []
    for (gpu, ci, host), loads in V._b18a_pairs(doc).items():
        for load, e in loads.items():
            if select is None or select(gpu, ci, load, e.get("session")):
                out.append((gpu, ci, host, load, e.get("session"), e))
    return sorted(out, key=lambda p: (p[0], p[1], p[2], p[3]))


def _phase_rows(gpu, ci, host, load, session, e) -> tuple[list[dict], list[float]]:
    """The rows of one phase, and (latency - handler) ms of every request served by an idle b = 1 row (check 2b).

    first_ms / last_ms: the batch's earliest and latest cited member's send time, mapped onto the container clock by
    the registered clock line, minus the previous batch's handler end. A batch no row cites is "other"."""
    if not V.is_exact(e):
        raise ValueError(f"{gpu} container {ci} load {load}: not an exact-attribution B1.8a record")
    line = V.clock_line(e)
    if line.get("excluded"):
        raise ValueError(f"{gpu} container {ci} load {load}: its clock line is excluded ({line.get('reason')})")
    arr, _, _ = V.run_trace(e)
    b, sizes, _, off = V._fifo(arr, e["batches"], line)
    off = np.broadcast_to(off, len(b))
    r = V._requests(e)
    pos = {int(x): k for k, x in enumerate(b[:, 3].astype(int))}
    k_of = np.array([pos[int(x)] for x in r[:, 2]])
    first, last = np.full(len(b), np.inf), np.full(len(b), -np.inf)
    np.minimum.at(first, k_of, r[:, 3])
    np.maximum.at(last, k_of, r[:, 3])
    first, last = first + off, last + off  # container clock
    keep = np.concatenate([[False], line["_consecutive"]]) & (b[:, 0] - off >= V.WARMUP_S)
    rows, idle1 = [], []
    for k in np.flatnonzero(keep):
        prev_end = b[k - 1, 1]
        cited = np.isfinite(first[k])
        f_ms = float((first[k] - prev_end) * 1000) if cited else None
        l_ms = float((last[k] - prev_end) * 1000) if cited else None
        if not cited:
            kind = OTHER
        elif l_ms < 0:  # every cited member was sent before the previous handler ended (so the first one too)
            kind = FULL if sizes[k] == B_MAX else PARTIAL
        elif f_ms >= IDLE_MS:
            kind = IDLE
        else:
            kind = OTHER
        h_ms = float((b[k, 1] - b[k, 0]) * 1000)
        rows.append({"gpu": gpu, "container": ci, "host": host, "load": load, "session": session, "b": int(sizes[k]),
                     "gap_ms": float((b[k, 0] - prev_end) * 1000), "handler_ms": h_ms, "first_ms": f_ms,
                     "last_ms": l_ms, "start_minus_first_ms": float((b[k, 0] - first[k]) * 1000) if cited else None,
                     "kind": kind})
        if kind == IDLE and sizes[k] == 1:
            idle1 += [float(x) - h_ms for x in r[k_of == k, 1]]
    return rows, idle1


def collect(doc: dict, select=None) -> tuple[list[dict], list[dict]]:
    """(rows, phases): batch_rows plus one dict per phase {gpu, container, host, load, session, o1_ms, idle1_ms}
    (o1_ms: the record's overheads.o1_driver_ms; idle1_ms: latency - handler of its idle b = 1 requests)."""
    rows, phases = [], []
    for gpu, ci, host, load, session, e in _phases(doc, select):
        rs, idle1 = _phase_rows(gpu, ci, host, load, session, e)
        rows += rs
        phases.append({"gpu": gpu, "container": ci, "host": host, "load": load, "session": session,
                       "o1_ms": float(e["overheads"]["o1_driver_ms"]), "idle1_ms": idle1})
    return rows, phases


def batch_rows(doc: dict, select=None) -> list[dict]:
    """One row per post-warm-up batch with a consecutive predecessor, of the usable B1.8a phases (see collect):
    gpu, container, host, load, session, b, gap_ms (start - previous handler end), handler_ms, first_ms, last_ms,
    start_minus_first_ms and kind (full_queued, partial_queued, idle or other; design revision 3.1, Definitions)."""
    return collect(doc, select)[0]


def _busy(r: dict) -> bool:
    """The registered _inrun back-to-back rule: the first member was sent before the previous handler ended."""
    return r["first_ms"] is not None and r["first_ms"] < 0


def container_gamma(rows: list[dict]) -> float | None:
    """One container's gamma: the OLS slope through the per-size medians of its partial-queued gaps, over sizes
    with at least 5 such batches; None with fewer than 2 such sizes."""
    by: dict[int, list[float]] = {}
    for r in rows:
        if r["kind"] == PARTIAL:
            by.setdefault(r["b"], []).append(r["gap_ms"])
    ks = sorted(k for k, v in by.items() if len(v) >= MIN_BATCHES)
    if len(ks) < 2:
        return None
    return float(np.polyfit(ks, [float(np.median(by[k])) for k in ks], 1)[0])


def handler_table(rows: list[dict], key_floor: int = 3) -> dict:
    """One GPU's h(b) (D3): log of each (container, size) cell's median handler over its busy batches (cells of at
    least 5), fitted as a_b + u_j by least squares over the keys at least key_floor containers reach; median u_j = 0;
    h(b) = exp(a_b), then PAVA weighted by containers per key. Returns h, the containers per key and the host SD."""
    cell: dict[tuple, list[float]] = {}
    for r in rows:
        if _busy(r) and 1 <= r["b"] <= B_MAX:
            cell.setdefault((r["container"], r["b"]), []).append(r["handler_ms"])
    cell = {k: v for k, v in cell.items() if len(v) >= MIN_BATCHES}
    n_c: dict[int, int] = {}
    for _, b in cell:
        n_c[b] = n_c.get(b, 0) + 1
    keys = sorted(b for b, n in n_c.items() if n >= key_floor)
    if not keys:
        return {"h": {}, "n_containers": {}, "host_sd": None}
    cells = sorted((c, b) for c, b in cell if b in keys)
    cs = sorted({c for c, _ in cells})
    X = np.zeros((len(cells), len(keys) + len(cs)))
    y = np.zeros(len(cells))
    for i, (c, b) in enumerate(cells):
        X[i, keys.index(b)] = 1.0
        X[i, len(keys) + cs.index(c)] = 1.0
        y[i] = math.log(float(np.median(cell[(c, b)])))
    if np.linalg.matrix_rank(X) < len(keys) + len(cs) - 1:  # one constant is free (fixed by median u = 0); more is not
        raise ValueError("disconnected container × key panel: the host-effect fit has no unique levels")
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    shift = float(np.median(beta[len(keys):]))
    a, u = beta[:len(keys)] + shift, beta[len(keys):] - shift
    w = [n_c[b] for b in keys]
    h = pav([math.exp(x) for x in a], weights=w)
    return {"h": dict(zip(keys, h)), "n_containers": {b: n_c[b] for b in keys},
            "host_sd": float(np.std(u, ddof=1)) if len(u) > 1 else None}


def _median_or_none(v) -> float | None:
    return float(np.median(v)) if len(v) else None


def sweep_interp(table: dict[int, float], b: int) -> float:
    """The sweep handler at batch size b by schema.interp_latency's rule: exact at a key, linear between the
    neighbouring keys; ValueError outside the table."""
    ks = sorted(table)
    if b < ks[0] or b > ks[-1]:
        raise ValueError(f"batch size {b} outside the sweep table {ks}")
    i = bisect.bisect_left(ks, b)
    if ks[i] == b:
        return float(table[b])
    lo, hi = ks[i - 1], ks[i]
    return float(table[lo] + (table[hi] - table[lo]) * (b - lo) / (hi - lo))


def estimate(rows: list[dict], phases: list[dict], rearm_ms: float = V2_REARM_MS, wait_ms: float = 10.0, key_floor: int = 3,
             sweep: dict | None = None, extrapolate_top: bool = False) -> dict:
    """The D2-D3 estimators on collected rows and phases (rebuild). sweep: {gpu: {b: h}}, the pre-rebuild sweep
    handler table (sweep_handler). Raises ValueError, never returns a partial table, when key 1 or 16 is missing, a
    GPU has no gamma or no g_c(16), fewer than 2 containers give the gap scale, or h' <= 0 at any key.

    extrapolate_top (the cross-load fold only, controller ruling R5): key 16 may be missing. With K the largest key
    reaching the floor, every key K < b <= 16 takes h(b) = h(K) s(b) / s(K), s the sweep handler at b and K by
    sweep_interp (its PAVA weight: K's container count); h'(32) then follows as usual (= h(K) s(32) / s(K) + ...).
    Key 1 is still required."""
    if sweep is None:
        sweep = sweep_handler(_default_profiles())
    gpus = sorted({p["gpu"] for p in phases})
    est: dict = {}
    for gpu in gpus:
        gr = [r for r in rows if r["gpu"] == gpu]
        conts = sorted({r["container"] for r in gr})
        pq = {c: [r for r in gr if r["container"] == c and r["kind"] == PARTIAL] for c in conts}
        slopes = {c: container_gamma(pq[c]) for c in conts}
        sl = [s for s in slopes.values() if s is not None]
        if not sl:
            raise ValueError(f"{gpu}: no container has partial-queued batches at 2 sizes with >= {MIN_BATCHES} each")
        gamma = float(np.median(sl))
        gc16 = {c: float(np.median([r["gap_ms"] - rearm_ms - wait_ms + gamma * (B_MAX - r["b"]) for r in pq[c]]))
                for c in conts if pq[c]}
        if not gc16:
            raise ValueError(f"{gpu}: no partial-queued batch")
        g16 = float(np.median(list(gc16.values())))
        ht = handler_table(gr, key_floor)
        need = (1,) if extrapolate_top else (1, B_MAX)
        miss = [b for b in need if b not in ht["h"]]
        if miss:
            raise ValueError(f"{gpu}: missing key {miss} (fewer than {key_floor} containers with >= {MIN_BATCHES} "
                             f"busy batches): the table needs {' and '.join(map(str, need))}")
        top, extra = max(ht["h"]), []
        if extrapolate_top and top < B_MAX:
            if gpu not in sweep:
                raise ValueError(f"{gpu}: not in the sweep table (extrapolating above key {top} needs it)")
            extra = list(range(top + 1, B_MAX + 1))
            s_top = sweep_interp(sweep[gpu], top)
            ht = {**ht, "h": {**ht["h"], **{b: ht["h"][top] * sweep_interp(sweep[gpu], b) / s_top for b in extra}}}
        o1 = float(np.median([p["o1_ms"] for p in phases if p["gpu"] == gpu]))
        est[gpu] = {"gamma": gamma, "g16": g16, "g1": g16 - 15 * gamma, "gc16": gc16, "slopes": slopes, "ht": ht,
                    "o1": o1, "top": top, "extra": extra}
    g_common = float(np.median([est[g]["g1"] for g in gpus]))
    out_gpus, checks, host_sd, lg = {}, {}, {}, []
    for gpu in gpus:
        e = est[gpu]
        offset = e["g1"] - g_common
        h, nck = e["ht"]["h"], e["ht"]["n_containers"]
        keys = sorted(h)
        wt = [nck.get(b, nck[e["top"]]) for b in keys]  # an extrapolated key weighs as K
        hp = dict(zip(keys, pav([h[b] + offset + e["gamma"] * (b - 1) for b in keys], weights=wt)))
        if gpu not in sweep:
            raise ValueError(f"{gpu}: not in the sweep table (h'(32) needs the sweep's h(16) and h(32))")
        sw = sweep[gpu]
        hp[32] = sw[32] * h[B_MAX] / sw[B_MAX] + offset + 31 * e["gamma"]
        bad = {b: v for b, v in hp.items() if not v > 0}
        if bad:
            raise ValueError(f"{gpu}: h′ <= 0 at {sorted(bad)} ({', '.join(f'{v:.1f}' for v in bad.values())} ms); "
                             "nothing is written")
        gr = [r for r in rows if r["gpu"] == gpu]
        fq: dict = {}
        for r in gr:
            if r["kind"] == FULL:
                fq.setdefault(r["container"], []).append(r["gap_ms"])
        direct = [float(np.median(v)) for _, v in sorted(fq.items()) if len(v) >= CHECK1_MIN_FULL]
        idle_delay = [r["start_minus_first_ms"] for r in gr if r["kind"] == IDLE and r["b"] == 1]
        lat_h = [x - p["o1_ms"] - wait_ms for p in phases if p["gpu"] == gpu for x in p["idle1_ms"]]
        c1 = e["g16"] - float(np.median(direct)) if direct else None
        c2 = _median_or_none(idle_delay)
        c2b = _median_or_none(lat_h)
        checks[gpu] = {"check1": c1, "check2": None if c2 is None else c2 - wait_ms - rearm_ms,
                       "check2b": None if c2b is None else c2b - rearm_ms,
                       "n_check1_containers": len(direct), "n_check2": len(idle_delay), "n_check2b": len(lat_h)}
        host_sd[gpu] = e["ht"]["host_sd"]
        g1c = np.array([v - 15 * e["gamma"] for _, v in sorted(e["gc16"].items())])
        if np.any(g1c <= 0):
            raise ValueError(f"{gpu}: g_c(1) <= 0 for some container")
        lg += list(np.log(g1c) - np.mean(np.log(g1c)))
        rises = [b for i, b in enumerate(keys[1:], 1) if h[b] / b > h[keys[i - 1]] / keys[i - 1]]
        out_gpus[gpu] = {"gamma": e["gamma"], "g16": e["g16"], "g1": e["g1"], "offset": offset, "o1": e["o1"],
                         "o1_minus_g1": e["o1"] - e["g1"], "latency_ms": hp, "overhead_blocking_ms": e["g1"],
                         "h_ms": dict(h), "n_containers_per_key": dict(nck), "h_over_b_rises": rises,
                         "pava_changed_h_prime": any(abs(hp[b] - (h[b] + offset + e["gamma"] * (b - 1))) > 1e-9
                                                     for b in keys),
                         "gc16": {str(c): v for c, v in sorted(e["gc16"].items())},
                         "container_slopes": {str(c): v for c, v in sorted(e["slopes"].items())},
                         "sweep_h_ms": {B_MAX: sw[B_MAX], 32: sw[32]}, "top_key": e["top"],
                         "extrapolated_keys": e["extra"]}
    vals = [v for c in checks.values() for k, v in c.items() if k.startswith("check") and v is not None]
    checks["stop"] = bool(any(abs(v) > STOP_MS for v in vals))
    if len(lg) < 2:
        raise ValueError("the gap scale needs g_c(1) from at least 2 containers")
    scale = float(np.std(lg, ddof=1))
    nb = round(float(np.median([out_gpus[g]["o1_minus_g1"] for g in gpus])), 1)
    gap_model = {"family": "log_t", "median_ms": g_common, "scale": scale, "df": GAP_DF,
                 "lo_ms": g_common * math.exp(scale * V.t_ppf(GAP_LO_Q, int(GAP_DF))),
                 "cap_ms": GAP_CAP_MULT * g_common}
    return {"gpus": out_gpus, "g_common": g_common, "nonblocking_overhead_ms": nb, "gap_model": gap_model,
            "checks": checks, "host_sd": host_sd, "rearm_ms": rearm_ms, "wait_ms": wait_ms, "key_floor": key_floor}


def rebuild(doc: dict, rearm_ms: float = V2_REARM_MS, wait_ms: float = 10.0, select=None, key_floor: int = 3,
            sweep: dict | None = None, extrapolate_top: bool = False) -> dict:
    """The graded rerank-std rebuild from a B1.8a measurement file (estimate on collect). select(gpu, container,
    load, session) restricts the phases (cross-validation folds). sweep defaults to sweep_handler of
    data/v2/profiles_measured.json."""
    rows, phases = collect(doc, select)
    return estimate(rows, phases, rearm_ms, wait_ms, key_floor, sweep, extrapolate_top)


def sweep_handler(profiles: dict, profile: str = "rerank-std") -> dict:
    """{gpu: {b: h}}: the pre-rebuild sweep handler, latency_ms[b] - overhead_blocking_ms at every key of the table
    (controller rulings R2, R5). A profile already rebuilt carries its sweep values in provenance.inrun.sweep_h_ms,
    which are used instead, so a rebuild never reads its own output as the sweep."""
    p = profiles[profile]
    stored = (p.get("provenance") or {}).get("inrun", {}).get("sweep_h_ms")
    if stored is not None:
        return {g: {int(b): float(v) for b, v in t.items()} for g, t in stored.items()}
    return {g: {int(b): float(v) - float(o["overhead_blocking_ms"])
                for b, v in sorted(o["latency_ms"].items(), key=lambda kv: int(kv[0]))}
            for g, o in p["gpus"].items()}


def _default_profiles() -> dict:
    import json
    from modal_profiling.build_profiles import OUT_PATH

    return json.loads(OUT_PATH.read_text())

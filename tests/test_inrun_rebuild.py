"""build_profiles --inrun: the graded rerank-std rebuild from the B1.8a in-run data (design revision 3.1, D2-D3).

Every test reads a synthetic B1.8a file built from known parameters (synthetic_b18a_doc); none reads the real one.
"""
import bisect
import copy
import functools
import hashlib
import json
import math

import numpy as np
import pytest

from capacitybench.schema import GapModel, GpuOption, interp_latency
from modal_profiling import build_profiles as BP
from modal_profiling import inrun_rebuild as IR
from modal_profiling import specs as S
from modal_profiling import validate as V

# ------------------------------------------------------------------------------------------- the synthetic truth

R_TRUE, W_TRUE, B_MAX, NB_TRUE = 61.3, 10.0, 16, 63.87
U_TRUE = (-0.02, 0.0, 0.02)  # multiplicative host effect on the handler, per container (median 0)
G_OFF = (-2.0, 0.0, 2.0)  # per-container g_c(1) offset from the GPU's g(1), ms (median 0)
O1_OFF = (-3.0, 0.0, 3.0)  # per-container o1 offset from g(1) + NB_TRUE, ms (median 0)
DUR_S = 660.0  # the B1.8a phase length (specs.B18A_PHASE_S)
HEAVY = ("T4", 2)  # this container's gaps carry a heavy right tail: p = 0.2, 15 b (1 + Exp(1)) ms, growing with b
VARIANTS = {
    # gpu: (h(b) = a + s b ms, gamma ms/req, g(1) ms)
    "base": {"T4": (150.0, 120.0, 1.75, 71.3), "L4": (100.0, 70.0, 1.60, 64.0)},
    # L4's offset (20 - 400) / 2 = -190 ms exceeds its h(1) = 170 ms: h'(1) < 0
    "negative": {"T4": (150.0, 120.0, 1.75, 400.0), "L4": (100.0, 70.0, 1.60, 20.0)},
}


def true_h(gpu: str, variant: str = "base") -> dict[int, float]:
    a, s, _, _ = VARIANTS[variant][gpu]
    return {b: a + s * b for b in range(1, B_MAX + 1)}


def _kind(first_arr, last_arr, prev_end, b):
    if first_arr < prev_end and last_arr < prev_end:
        return "full_queued" if b == B_MAX else "partial_queued"
    return "idle" if first_arr - prev_end >= 0.25 else "other"


def _phase(rng, h, gamma, g1, u, o1, cap_rps, level, heavy, w_ms=W_TRUE):
    """One phase on one container, on the client's clock. Arrivals: Poisson with a sawtooth rate (period 60 s, from
    0.05 to 1.4 x `level` x capacity, as the 0.7 power of the phase), so every size 1..16, full batches and idle
    batches all occur. A request reaches the container d_in = U(2, 4) ms after it is sent. With E = end of the
    previous handler and g(b) = g1 + gamma (b-1) + eps (eps ~ N(0, 1.5 ms) per batch, plus the heavy tail): a batch
    already full at E starts at E + g(16); a partial one (n_q queued at E) at E + g(n_q) + W + R, or at
    max(fill, E + g(16)) if it fills first; a batch opened by an arrival a after E at max(a, E + g(1)) + W + R, or at
    the fill. Members: everything arrived by the start, at most 16. Handler h(b) e^u e^N(0, 0.01); the reply returns o1 - 3 + gamma (b - 1) + U(-1, 1) ms after the handler
    ends, so latency - handler = wait + o1 + gamma (b - 1): the D2 fold is the truth."""
    period, hi = 60.0, 1.4 * level * cap_rps
    n_max = int(hi * DUR_S * 1.3) + 50
    t = np.cumsum(rng.exponential(1 / hi, n_max))
    t = t[t < DUR_S]
    rate = cap_rps * level * (0.05 + 1.35 * ((t % period) / period) ** 0.7)
    send = np.sort(t[rng.random(len(t)) < rate / hi])
    n = len(send)
    arr_t = send + rng.uniform(0.002, 0.004, n)
    order = np.argsort(arr_t, kind="stable")
    arr = arr_t[order]
    W, R = w_ms / 1000, R_TRUE / 1000
    batches, members, kinds = [], [], []
    i, end_prev = 0, -math.inf
    while i < n:
        eps = rng.normal(0, 1.5)
        if heavy and rng.random() < 0.2:
            n_q = min(B_MAX, max(1, int(np.searchsorted(arr, end_prev, side="left")) - i))
            eps += 15.0 * n_q * (1 + rng.exponential())
        g = lambda b: max(1.0, g1 + gamma * (b - 1) + eps) / 1000  # noqa: E731
        fill = arr[i + B_MAX - 1] if i + B_MAX - 1 < n else math.inf
        if arr[i] < end_prev:
            n_q = min(B_MAX, int(np.searchsorted(arr, end_prev, side="left")) - i)
            deadline = end_prev + g(B_MAX) if n_q >= B_MAX else end_prev + g(n_q) + W + R
        else:
            deadline = max(arr[i], end_prev + g(1)) + W + R
        if fill <= deadline:
            b, start = B_MAX, max(fill, end_prev + g(B_MAX))
        else:
            b, start = min(B_MAX, bisect.bisect_right(arr, deadline, lo=i) - i), deadline
        b = max(b, 1)
        end = start + h[b] * math.exp(u + rng.normal(0, 0.01)) / 1000
        kinds.append(_kind(arr[i], arr[i + b - 1], end_prev, b) if end_prev > -math.inf else "other")
        batches.append((start, end, b))
        members.append(order[i:i + b])
        i, end_prev = i + b, end
    return send, batches, members, kinds


def _entry(gpu, ci, load, gi, variant, w_ms=W_TRUE):
    a, s, gamma, g1_gpu = VARIANTS[variant][gpu]
    h = true_h(gpu, variant)
    g1 = g1_gpu + G_OFF[ci]
    o1 = g1_gpu + NB_TRUE + O1_OFF[ci]
    cap = 16 / (h[16] + g1_gpu + 15 * gamma) * 1000
    seed = 1000 * gi + 10 * ci + (0 if load == 0.5 else 1)
    rng = np.random.default_rng(seed)
    send, batches, members, kinds = _phase(rng, h, gamma, g1, U_TRUE[ci], o1, cap, 0.8 if load == 0.5 else 1.0,
                                           (gpu, ci) == HEAVY, w_ms)
    clock = lambda t: 500.0 + t * (1 + 10e-6)  # noqa: E731  the container clock: 500 s ahead, 10 ppm fast
    n = len(send)
    t_sched = send - rng.uniform(0, 0.0005, n)
    rows, bid0 = [], 2
    for k, ((st, en, b), mem) in enumerate(zip(batches, members)):
        d_out = (o1 - 3.0 + gamma * (b - 1) + rng.uniform(-1, 1, len(mem))) / 1000
        for j, dj in zip(mem, d_out):
            rows.append([round(float(t_sched[j]), 6), round(float((en + dj - send[j]) * 1000), 3), bid0 + k,
                         round(float(send[j]), 6), 1_000_000 + int(j)])
    rows.sort()
    lat = np.array([r[1] for r in rows])
    host = f"ta-{gpu}-{ci}"
    rec = {"load": load, "rate_rps": n / DUR_S, "n": n, "seed": seed, "duration_s": DUR_S, "ok": True,
           "measured_p95_ms": V.p95(lat), "protocol": S.B18A_PROTOCOL, "attribution": "exact",
           "container_ids": [host], "reply_mismatch": 0, "container_index": ci,
           "batches": [[round(clock(st), 4), round(clock(en), 4), b, bid0 + k]
                       for k, (st, en, b) in enumerate(batches)],
           "requests": rows, "overheads": {"o1_driver_ms": o1},
           "where": {"fixed": {"container_ids": [host], "regions": [S.B18A_REGION]}},
           "pit_seed_base": f"validate:r2:{gpu}:{load}:{ci}", "paired": {"excluded": False}}
    truth = {"kinds": kinds, "post": [bool(st >= V.WARMUP_S) for st, _, _ in batches], "bid0": bid0}
    return rec, truth


@functools.lru_cache(maxsize=None)
def _build(variant: str, w_ms: float = W_TRUE) -> tuple[str, str]:
    doc, truth = {"gpus": {}}, {}
    for gi, gpu in enumerate(VARIANTS[variant]):
        doc["gpus"][gpu] = {"validation": []}
        for ci in range(3):
            for load in S.VALIDATION_LOADS:
                rec, tr = _entry(gpu, ci, load, gi, variant, w_ms)
                doc["gpus"][gpu]["validation"].append(rec)
                truth[f"{gpu}|{ci}|{load}"] = tr
    return json.dumps(doc), json.dumps(truth)


def synthetic_b18a_doc(variant: str = "base", with_truth: bool = False, w_ms: float = W_TRUE):
    """A B1.8a measurement file (2 GPUs x 3 containers x loads 0.5 and 0.8, exact attribution) from known h, u, gamma,
    g, R = 61.3 ms, W = w_ms (default 10 ms) and o1 (VARIANTS and the constants above). A fresh plain-JSON copy on
    every call."""
    d, t = _build(variant, w_ms)
    return (json.loads(d), json.loads(t)) if with_truth else json.loads(d)


def _truth_gpu(gpu, variant="base"):
    _, _, gamma, g1 = VARIANTS[variant][gpu]
    return {"gamma": gamma, "g1": g1, "g16": g1 + 15 * gamma}


@pytest.fixture(scope="module")
def doc():
    return synthetic_b18a_doc()


@pytest.fixture(scope="module")
def built(doc):
    return IR.rebuild(doc, sweep=SWEEP_H)


SWEEP_H = {"T4": {16: 250.0, 32: 500.0}, "L4": {16: 170.0, 32: 330.0}}

# ------------------------------------------------------------------------------------------------------- rows


def test_rows_classify_kinds():
    doc, truth = synthetic_b18a_doc(with_truth=True)
    rows = IR.batch_rows(doc)
    assert set(rows[0]) == {"gpu", "container", "host", "load", "session", "b", "gap_ms", "handler_ms", "first_ms",
                            "last_ms", "start_minus_first_ms", "kind"}
    assert {r["kind"] for r in rows} == {"full_queued", "partial_queued", "idle", "other"}
    agree = n = 0
    for gpu, g in doc["gpus"].items():
        for e in g["validation"]:
            tr = truth[f"{gpu}|{e['container_index']}|{e['load']}"]
            want = [k for k, post in enumerate(tr["post"]) if post and k > 0]
            got = [r for r in rows if (r["gpu"], r["container"], r["load"]) == (gpu, e["container_index"], e["load"])]
            assert len(got) == len(want)  # every post-warm-up batch with a consecutive predecessor (none unseen here)
            for k, r in zip(want, got):
                assert r["b"] == e["batches"][k][2]
                agree += r["kind"] == tr["kinds"][k]
                n += 1
            # the busy rows (first member sent before the previous handler ended) are exactly the registered _inrun set
            sizes, h, gaps = V._inrun(e, V.WARMUP_S, V.clock_line(e))
            busy = [r for r in got if r["first_ms"] is not None and r["first_ms"] < 0]
            assert [r["b"] for r in busy] == sizes.tolist()
            assert np.allclose([r["gap_ms"] for r in busy], gaps) and np.allclose([r["handler_ms"] for r in busy], h)
    assert agree / n > 0.99
    r = next(r for r in rows if r["kind"] == "partial_queued")
    assert r["last_ms"] < 0 and r["first_ms"] <= r["last_ms"] and r["b"] < B_MAX
    r = next(r for r in rows if r["kind"] == "idle")
    assert r["first_ms"] >= 250.0


def test_rows_skip_the_batch_after_an_unseen_one():
    doc = synthetic_b18a_doc()
    e = doc["gpus"]["T4"]["validation"][0]
    k = len(e["batches"]) // 2
    hidden = e["batches"].pop(k)
    e["requests"] = [r for r in e["requests"] if r[2] != hidden[3]]
    e["n"] = len(e["requests"])
    def count(d):
        return sum((r["gpu"], r["container"], r["load"]) == ("T4", 0, 0.5) for r in IR.batch_rows(d))
    n_before, n_after = count(synthetic_b18a_doc()), count(doc)
    assert n_after == n_before - 2  # the hidden batch and the one after it (no consecutive predecessor)


def test_select_restricts_phases(doc):
    sel = lambda gpu, container, load, session: not (gpu == "T4" and container == 1)  # noqa: E731
    rows = IR.batch_rows(doc, select=sel)
    assert not any(r["gpu"] == "T4" and r["container"] == 1 for r in rows)
    assert any(r["gpu"] == "T4" and r["container"] == 0 for r in rows)
    only05 = IR.batch_rows(doc, select=lambda gpu, container, load, session: load == 0.5)
    assert {r["load"] for r in only05} == {0.5}
    pruned = copy.deepcopy(doc)
    pruned["gpus"]["T4"]["validation"] = [e for e in pruned["gpus"]["T4"]["validation"] if e["container_index"] != 1]
    a = IR.rebuild(doc, select=sel, sweep=SWEEP_H, key_floor=2)
    b = IR.rebuild(pruned, sweep=SWEEP_H, key_floor=2)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ------------------------------------------------------------------------------------------------- estimators


def test_gamma_is_the_robust_slope(doc, built):
    rows = [r for r in IR.batch_rows(doc) if (r["gpu"], r["container"]) == HEAVY and r["kind"] == "partial_queued"]
    ks = sorted({r["b"] for r in rows if sum(x["b"] == r["b"] for x in rows) >= 5})
    xs = [r for r in rows if r["b"] in ks]
    ols_raw = np.polyfit([r["b"] for r in xs], [r["gap_ms"] for r in xs], 1)[0]
    assert ols_raw - 1.75 > 0.5  # the tail biases a plain OLS through the gaps
    assert IR.container_gamma(rows) == pytest.approx(1.75, abs=0.1)  # the slope through the per-size medians does not
    for gpu in ("T4", "L4"):
        assert built["gpus"][gpu]["gamma"] == pytest.approx(_truth_gpu(gpu)["gamma"], abs=0.1)


def test_g16_and_g_common_recover_truth(built):
    for gpu in ("T4", "L4"):
        t, est = _truth_gpu(gpu), built["gpus"][gpu]
        assert est["g16"] == pytest.approx(t["g16"], abs=1.0)
        assert est["g1"] == pytest.approx(est["g16"] - 15 * est["gamma"], abs=1e-9)
        assert est["g1"] == pytest.approx(t["g1"], abs=1.5)
        assert est["overhead_blocking_ms"] == est["g1"]
    g1 = [built["gpus"][g]["g1"] for g in ("T4", "L4")]
    assert built["g_common"] == pytest.approx(float(np.median(g1)), abs=1e-9)
    assert built["g_common"] == pytest.approx((71.3 + 64.0) / 2, abs=1.5)
    for gpu in ("T4", "L4"):
        assert built["gpus"][gpu]["offset"] == pytest.approx(built["gpus"][gpu]["g1"] - built["g_common"], abs=1e-9)
    gm = built["gap_model"]
    assert set(gm) == {"family", "median_ms", "scale", "df", "lo_ms", "cap_ms"}
    assert gm["family"] == "log_t" and gm["df"] == 8.0 and gm["median_ms"] == built["g_common"]
    assert gm["cap_ms"] == pytest.approx(1.5 * gm["median_ms"])
    assert gm["lo_ms"] == pytest.approx(gm["median_ms"] * math.exp(gm["scale"] * V.t_ppf(0.001, 8)))
    # the scale is the SD (ddof 1) of log g_c(1) after removing each GPU's mean; truth: offsets of -2, 0, +2 ms
    lg = np.concatenate([x - x.mean() for x in (np.log(np.array(G_OFF) + _truth_gpu(g)["g1"]) for g in ("T4", "L4"))])
    assert gm["scale"] == pytest.approx(float(np.std(lg, ddof=1)), abs=0.01)
    GapModel(**gm)  # a valid grader gap model


def test_host_effect_table_and_pava(built):
    for gpu in ("T4", "L4"):
        est, h = built["gpus"][gpu], true_h(gpu)
        assert sorted(est["h_ms"]) == list(range(1, 17))
        for b in range(1, 17):
            assert est["h_ms"][b] == pytest.approx(h[b], rel=0.01)
        assert built["host_sd"][gpu] == pytest.approx(float(np.std(U_TRUE, ddof=1)), abs=0.004)
        hv = [est["h_ms"][b] for b in range(1, 17)]
        assert all(x <= y for x, y in zip(hv, hv[1:]))
    # PAVA pools weighted by containers per key
    assert BP.pav([3.0, 1.0], weights=[1, 3]) == [1.5, 1.5]
    assert BP.pav([1.0, 3.0, 2.0]) == [1.0, 2.5, 2.5]  # unweighted: as before
    h = IR.handler_table(_cells_rows({(c, b): v for c in range(3) for b, v in ((1, 10.0), (2, 30.0), (3, 20.0))}
                                     | {(3, 2): 30.0, (4, 2): 30.0, (3, 3): 20.0}), key_floor=3)
    assert h["h"][2] == h["h"][3] == pytest.approx((30.0 * 5 + 20.0 * 4) / 9, rel=1e-6)


def test_a_disconnected_panel_raises():
    rows = _cells_rows({(0, 1): 10.0, (0, 2): 20.0, (1, 3): 30.0, (1, 4): 40.0})  # the two containers share no key
    with pytest.raises(ValueError, match="disconnected container × key panel"):
        IR.handler_table(rows, key_floor=1)
    linked = _cells_rows({(0, 1): 10.0, (0, 2): 20.0, (1, 2): 20.0, (1, 3): 30.0})  # key 2 links them
    assert IR.handler_table(linked, key_floor=1)["h"] == {1: pytest.approx(10.0), 2: pytest.approx(20.0),
                                                          3: pytest.approx(30.0)}


def test_rearm_default_is_the_registered_constant():
    import inspect

    from capacitybench.generate_v2 import V2_REARM_MS
    for f in (IR.rebuild, IR.estimate, BP.build_inrun):
        assert inspect.signature(f).parameters["rearm_ms"].default is V2_REARM_MS


def _cells_rows(cells: dict, n: int = 5, gpu: str = "T4") -> list[dict]:
    """Busy (partial-queued) rows: n batches per (container, size) cell, every one at the cell's handler value."""
    return [{"gpu": gpu, "container": c, "host": f"h{c}", "load": 0.5, "session": None, "b": b, "gap_ms": 80.0,
             "handler_ms": v, "first_ms": -5.0, "last_ms": -1.0, "start_minus_first_ms": 90.0,
             "kind": "partial_queued"} for (c, b), v in cells.items() for _ in range(n)]


def test_h_prime_is_the_fold_and_32_follows_the_sweep(built):
    for gpu in ("T4", "L4"):
        est = built["gpus"][gpu]
        assert sorted(est["latency_ms"]) == list(range(1, 17)) + [32]
        for b in range(1, 17):  # the truth is monotone: PAVA changes nothing
            assert est["latency_ms"][b] == pytest.approx(est["h_ms"][b] + est["offset"] + est["gamma"] * (b - 1))
        sw = SWEEP_H[gpu]
        h32 = sw[32] * est["h_ms"][16] / sw[16] + est["offset"] + 31 * est["gamma"]
        assert est["latency_ms"][32] == pytest.approx(h32)


SWEEP_FULL = {"T4": {1: 30.0, 8: 140.0, 12: 200.0, 16: 250.0, 32: 500.0},
              "L4": {1: 20.0, 8: 95.0, 16: 170.0, 32: 330.0}}  # L4 has no key 12: s(12) interpolates


def test_extrapolate_top_above_the_largest_key_by_the_sweep_ratio(doc):
    rows, phases = IR.collect(doc, select=lambda g, c, ld, s: ld == 0.5)
    k_top = 12
    cut = [r for r in rows if r["b"] <= k_top]  # load 0.5 with no batch above 12
    with pytest.raises(ValueError, match="missing key"):
        IR.estimate(cut, phases, sweep=SWEEP_FULL)
    out = IR.estimate(cut, phases, sweep=SWEEP_FULL, extrapolate_top=True)
    for gpu, sw in SWEEP_FULL.items():
        est = out["gpus"][gpu]
        assert est["top_key"] == k_top and est["extrapolated_keys"] == list(range(13, 17))
        s12 = 200.0 if gpu == "T4" else 95.0 + (170.0 - 95.0) * 4 / 8
        assert IR.sweep_interp(sw, 12) == pytest.approx(s12)
        h16 = est["h_ms"][12] * sw[16] / s12  # the ratio rule, by hand
        assert est["h_ms"][16] == pytest.approx(h16)
        assert est["h_ms"][14] == pytest.approx(est["h_ms"][12] * IR.sweep_interp(sw, 14) / s12)
        assert est["latency_ms"][16] == pytest.approx(h16 + est["offset"] + 15 * est["gamma"])
        h32 = est["h_ms"][12] * sw[32] / s12
        assert est["latency_ms"][32] == pytest.approx(h32 + est["offset"] + 31 * est["gamma"])
        assert sorted(est["latency_ms"]) == list(range(1, 17)) + [32]
    # with every key present the flag changes nothing
    full = IR.estimate(rows, phases, sweep=SWEEP_FULL)
    assert IR.estimate(rows, phases, sweep=SWEEP_FULL, extrapolate_top=True) == full
    assert all(full["gpus"][g]["top_key"] == 16 and full["gpus"][g]["extrapolated_keys"] == [] for g in SWEEP_FULL)


def test_sweep_interp_is_interp_latency():
    tab = SWEEP_FULL["L4"]
    opt = GpuOption(name="L4", price_per_s=1.0, cold_start_ms=1, max_batch=32, latency_ms=tab)
    for b in (1, 5, 8, 12, 16, 20, 32):
        assert IR.sweep_interp(tab, b) == pytest.approx(interp_latency(opt, b))
    with pytest.raises(ValueError):
        IR.sweep_interp(tab, 33)


def test_one_container_has_no_gap_scale(doc):
    with pytest.raises(ValueError, match="gap scale"):
        IR.rebuild(doc, sweep=SWEEP_H, key_floor=1, select=lambda g, c, ld, s: (g, c) == ("T4", 0))


def test_h_prime_positive_or_raise():
    neg = synthetic_b18a_doc("negative")
    with pytest.raises(ValueError, match="h′ <= 0"):
        IR.rebuild(neg, sweep=SWEEP_H)


def test_a_missing_key_raises(doc):
    with pytest.raises(ValueError, match="missing key"):  # no key reaches 4 containers: 1 and 16 are missing
        IR.rebuild(doc, sweep=SWEEP_H, key_floor=4)


def test_key_floor_drops_and_interpolates(doc):
    rows, phases = IR.collect(doc)
    cut = [r for r in rows if not (r["gpu"] == "T4" and r["container"] in (0, 1) and r["b"] == 5)]
    out = IR.estimate(cut, phases, sweep=SWEEP_H)
    t4 = out["gpus"]["T4"]
    assert 5 not in t4["latency_ms"] and 5 not in t4["h_ms"] and 4 in t4["latency_ms"] and 6 in t4["latency_ms"]
    assert 5 in out["gpus"]["L4"]["latency_ms"]
    opt = GpuOption(name="T4", price_per_s=1.0, cold_start_ms=1, max_batch=32, latency_ms=t4["latency_ms"])
    assert interp_latency(opt, 5) == pytest.approx((t4["latency_ms"][4] + t4["latency_ms"][6]) / 2)
    # one container still reaches key 5: out at a floor of 2, back at a floor of 1
    assert 5 not in IR.estimate(cut, phases, sweep=SWEEP_H, key_floor=2)["gpus"]["T4"]["latency_ms"]
    assert 5 in IR.estimate(cut, phases, sweep=SWEEP_H, key_floor=1)["gpus"]["T4"]["latency_ms"]


def test_nb_rounded_to_0p1(built):
    nb = built["nonblocking_overhead_ms"]
    assert nb == round(nb, 1)
    spread = {g: built["gpus"][g]["o1"] - built["gpus"][g]["g1"] for g in ("T4", "L4")}
    assert nb == round(float(np.median(list(spread.values()))), 1)
    assert nb == pytest.approx(NB_TRUE, abs=1.5)
    for gpu in ("T4", "L4"):
        assert built["gpus"][gpu]["o1"] == pytest.approx(_truth_gpu(gpu)["g1"] + NB_TRUE, abs=1e-9)
        assert built["gpus"][gpu]["o1_minus_g1"] == pytest.approx(spread[gpu])


def test_checks_are_near_zero_on_the_truth(built):
    for gpu in ("T4", "L4"):
        c = built["checks"][gpu]
        assert abs(c["check1"]) < 3.0  # g_gpu(16) against the direct full-queued median
        assert abs(c["check2"]) < 3.0  # idle start delay - (W + R)
        assert abs(c["check2b"]) < 3.0  # (latency - h - o1) - W against R
    assert built["checks"]["stop"] is False


# --------------------------------------------------------------------------------------------------- the CLI


def _profiles_file(tmp_path):
    other = {"provenance": {"model": "x"}, "gpus": {"T4": {"name": "T4", "latency_ms": {"1": 1.5, "2": 2.25}}},
             "nonblocking_overhead_ms": 0.1}
    rs = {"provenance": {"model": "bge-reranker-v2-m3", "rule": "sweep"}, "gpus": {},
          "sensitivity": {}, "skipped_gpus": {}, "nonblocking_overhead_ms": 4.2}
    for gpu, sw in SWEEP_H.items():
        rs["gpus"][gpu] = {"name": gpu, "price_per_s": 0.0002, "cold_start_ms": 9000, "max_batch": 32,
                           "overhead_blocking_ms": 129.5, "overhead_nonblocking_ms": 1.0,
                           "overhead_nonblocking_unclipped_ms": -1.0,
                           "latency_ms": {"1": 200.0, "16": sw[16] + 129.5, "32": sw[32] + 129.5},
                           "provenance": {"measured": True}}
    prof = {"_meta": {"built": "2026-12-26"}, "rerank-std": rs, "rerank-deep": other, "embed-bge-m3": other}
    p = tmp_path / "profiles_measured.json"
    p.write_text(json.dumps(prof, indent=1) + "\n")
    return p


def _measured_file(tmp_path):
    m = tmp_path / "measured.json"
    m.write_text(json.dumps(synthetic_b18a_doc()))
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({"delta_by_wait": {str(w): {"median": v} for w, v in
                                                   ((0, -15.0), (10, 55.0), (20, 66.5), (50, 97.0), (100, 145.5))}}))
    return m, probe


def test_sweep_handler_reads_the_pre_rebuild_table(tmp_path):
    prof = json.loads(_profiles_file(tmp_path).read_text())
    want = {g: {1: pytest.approx(200.0 - 129.5), 16: pytest.approx(v[16]), 32: pytest.approx(v[32])}
            for g, v in SWEEP_H.items()}  # every key of the pre-rebuild table (ruling R5)
    assert IR.sweep_handler(prof) == want


def test_build_is_deterministic(tmp_path):
    prof = _profiles_file(tmp_path)
    m, probe = _measured_file(tmp_path)
    o1, o2 = tmp_path / "a.json", tmp_path / "b.json"
    for o in (o1, o2):
        assert BP.main(["--inrun", str(m), "--sweep", str(prof), "--probe", str(probe), "--out", str(o)]) == 0
    assert o1.read_bytes() == o2.read_bytes()
    out = json.loads(o1.read_text())
    rs = out["rerank-std"]
    blk = rs["provenance"]["inrun"]
    assert blk["measured_sha256"] == hashlib.sha256(m.read_bytes()).hexdigest()
    assert blk["probe_sha256"] == hashlib.sha256(probe.read_bytes()).hexdigest()
    assert blk["rearm_ms"] == 61.3 and blk["rule"] == IR.INRUN_RULE
    assert blk["rearm_lookup_ms"] == {"10": pytest.approx(60.0), "20": pytest.approx(61.5), "50": pytest.approx(62.0),
                                      "100": pytest.approx(60.5)}
    assert blk["sweep_h_ms"] == {g: {"1": pytest.approx(70.5), "16": v[16], "32": v[32]} for g, v in SWEEP_H.items()}
    assert rs["nonblocking_overhead_ms"] == round(rs["nonblocking_overhead_ms"], 1)
    GapModel(**rs["gap_model"])
    for gpu in SWEEP_H:
        lat = rs["gpus"][gpu]["latency_ms"]
        assert list(lat) == [str(b) for b in range(1, 17)] + ["32"] and rs["gpus"][gpu]["max_batch"] == 32
    # rerunning on the rebuilt file keeps the pre-rebuild sweep (stored in the provenance): the same bytes
    o3 = tmp_path / "c.json"
    assert BP.main(["--inrun", str(m), "--sweep", str(o1), "--probe", str(probe), "--out", str(o3)]) == 0
    assert o3.read_bytes() == o1.read_bytes()


def test_other_profiles_untouched(tmp_path):
    prof = _profiles_file(tmp_path)
    m, probe = _measured_file(tmp_path)
    o = tmp_path / "out.json"
    BP.main(["--inrun", str(m), "--sweep", str(prof), "--probe", str(probe), "--out", str(o)])
    before, after = json.loads(prof.read_text()), json.loads(o.read_text())
    assert list(after) == list(before)
    for k in before:
        if k != "rerank-std":
            assert json.dumps(after[k], indent=1) == json.dumps(before[k], indent=1)
    rb, ra = before["rerank-std"], after["rerank-std"]
    for gpu in rb["gpus"]:
        for f in rb["gpus"][gpu]:
            if f not in ("latency_ms", "overhead_blocking_ms", "overhead_nonblocking_ms",
                         "overhead_nonblocking_unclipped_ms"):
                assert ra["gpus"][gpu][f] == rb["gpus"][gpu][f]
    assert {k: v for k, v in ra["provenance"].items() if k != "inrun"} == rb["provenance"]
    assert ra["sensitivity"] == rb["sensitivity"]


def test_a_gpu_missing_from_the_rebuild_raises(tmp_path):
    prof = _profiles_file(tmp_path)
    p = json.loads(prof.read_text())
    p["rerank-std"]["gpus"]["A10"] = copy.deepcopy(p["rerank-std"]["gpus"]["T4"])
    prof.write_text(json.dumps(p, indent=1) + "\n")
    m, probe = _measured_file(tmp_path)
    with pytest.raises(ValueError, match="A10"):
        BP.main(["--inrun", str(m), "--sweep", str(prof), "--probe", str(probe), "--out", str(tmp_path / "o.json")])
    assert not (tmp_path / "o.json").exists()


def test_per_gpu_nonblocking_follows_the_new_accounting_and_stale_tables_are_flagged(tmp_path):
    prof = _profiles_file(tmp_path)
    m, probe = _measured_file(tmp_path)
    o = tmp_path / "out.json"
    BP.main(["--inrun", str(m), "--sweep", str(prof), "--probe", str(probe), "--out", str(o)])
    rs = json.loads(o.read_text())["rerank-std"]
    est = rs["provenance"]["inrun"]["gpus"]
    for gpu in SWEEP_H:
        g = rs["gpus"][gpu]
        assert g["overhead_nonblocking_ms"] == round(g["overhead_nonblocking_ms"], 1)
        assert g["overhead_nonblocking_ms"] == pytest.approx(est[gpu]["o1"] - est[gpu]["g1"], abs=0.05)
        assert g["overhead_nonblocking_ms"] == pytest.approx(NB_TRUE, abs=1.5)
        assert "overhead_nonblocking_unclipped_ms" not in g
    assert rs["provenance"]["inrun"]["stale_fields"] == ["sensitivity"]
    assert "sweep-era" in rs["provenance"]["inrun"]["stale_note"]

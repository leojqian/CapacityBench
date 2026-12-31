"""Unit Q (docs/tasks/09-planner-queue-model.md): the bulk-service chain, its tagged latency and outstanding count,
the serving count per segment and the p95 mixture. AC-1's list: P3 (M/D/1), stability, truncation mass, the B = 1
reduction, the capped serving count (C1), the windowed cycle (C3) and a backlog start (HAND 150 rps: serving 8)."""
import math

import numpy as np
import pytest

from capacitybench import analytic
from capacitybench.schema import Config, TrafficSpec, interp_latency


def _cfg(**kw):
    base = dict(gpu="HAND", max_batch_size=16, wait_ms=0, min_containers=1, buffer_containers=0,
                max_containers=8, scaledown_window_s=60)
    return Config(**{**base, **kw})


def _steady(t, rps, **kw):
    return t.model_copy(update={"traffic": TrafficSpec(kind="steady", base_rps=rps, horizon_s=300), **kw})


def _mean_latency(vals, cum):
    w = np.diff(np.concatenate([[0.0], cum]))
    return float(np.dot(vals, w) / w.sum())


# ---- truncation (M1, I10)

@pytest.mark.parametrize("a", [1e-6, 0.03, 0.7, 3.0, 41.5, 900.0])
def test_poisson_truncation_mass(a):
    p = analytic._pois(a)
    assert math.isclose(p.sum(), 1.0, abs_tol=1e-14)
    K = len(p) - 1
    # exact upper tail beyond index k, summed in log space far into the tail
    def tail_after(k):
        j = np.arange(k + 1, int(a + 60 * math.sqrt(a) + 200))
        lg = np.array([math.lgamma(x + 1) for x in j])
        return float(np.exp(-a + j * math.log(a) - lg).sum())
    assert tail_after(K) < 1e-12 <= tail_after(K - 1) if K > 0 else tail_after(K) < 1e-12
    exact_k = math.exp(-a + K * math.log(a) - math.lgamma(K + 1)) if K > 0 else math.exp(-a)
    assert math.isclose(p[K], exact_k + tail_after(K), rel_tol=1e-9, abs_tol=1e-11)  # the lost mass sits on K (1 - sum: pmf rounding up to ~1e-12 at a = 900)


def test_chain_truncation_mass(hand_gpu):
    for B, W, rho in ((1, 0.0, 0.6), (16, 0.0, 0.9), (16, 50.0, 0.6), (32, 100.0, 0.8)):
        lam = rho * 1000 * B / interp_latency(hand_gpu, B)
        ch = analytic._chain_at(hand_gpu, B, W, lam)
        assert ch.stable
        assert ch.N >= 4 * B + 64 and ch.N <= 5000
        assert math.isclose(ch.pi.sum(), 1.0, abs_tol=1e-12)
        assert ch.pi[ch.N // 2:].sum() < 1e-9
        assert math.isclose(ch.o_pmf.sum(), 1.0, abs_tol=1e-9)


# ---- stability

def test_stability_at_the_rounded_rate(hand_gpu):
    mu = 1000 * 16 / interp_latency(hand_gpu, 16)         # 72.727 rps per container at full batches
    assert analytic._chain_at(hand_gpu, 16, 0.0, 0.9 * mu).stable
    assert not analytic._chain_at(hand_gpu, 16, 0.0, mu).stable
    assert not analytic._chain_at(hand_gpu, 16, 0.0, 1.2 * mu).stable
    assert not analytic._chain_at(hand_gpu, 1, 0.0, 10.0).stable   # rho = 1 at batch size 1 (s = 100 ms)


def test_prediction_infinite_only_when_unstable_at_max(tiny_task):
    mu = 1000 * 16 / 220
    assert analytic.predict_v2(_steady(tiny_task, 8.2 * mu), _cfg(max_containers=8)).p95_ms == math.inf
    assert math.isfinite(analytic.predict_v2(_steady(tiny_task, 0.9 * 8 * mu), _cfg(max_containers=8)).p95_ms)


# ---- P3: M/D/1 (Pollaczek-Khinchine), exact result

@pytest.mark.parametrize("rho", [0.3, 0.6, 0.9])
def test_p3_mean_wait_md1(hand_gpu, rho):
    s = interp_latency(hand_gpu, 1)
    lam = rho * 1000 / s
    vals, cum = analytic._latency_at(hand_gpu, 1, 0.0, lam)
    lam_r = analytic._round3(lam)
    pk = lam_r * s * s / (2 * 1000 * (1 - lam_r * s / 1000))
    assert math.isclose(_mean_latency(vals, cum) - s, pk, rel_tol=0.01)


# ---- B = 1 reduction

def test_b1_chain_is_the_md1_embedded_chain(hand_gpu):
    s = interp_latency(hand_gpu, 1)
    lam = 0.7 * 1000 / s
    ch = analytic._chain_at(hand_gpu, 1, 0.0, lam)
    N = ch.N
    p = analytic._pois(analytic._round3(lam) * s / 1000)
    P = np.zeros((N, N))
    for q in range(N):
        r = max(q, 1) - 1
        for j, pj in enumerate(p):
            P[q, min(r + j, N - 1)] += pj
    A = P.T - np.eye(N)
    A[-1, :] = 1.0
    rhs = np.zeros(N)
    rhs[-1] = 1.0
    pi = np.linalg.solve(A, rhs)
    assert np.allclose(ch.pi, pi / pi.sum(), atol=1e-12)


def test_b1_ignores_the_window_and_rearm(tiny_task):
    r = tiny_task.model_copy(update={"rearm_ms": 61.3})
    for t in (_steady(tiny_task, 4.0), _steady(r, 4.0)):
        p0 = analytic.predict_v2(t, _cfg(max_batch_size=1, wait_ms=0))
        p20 = analytic.predict_v2(t, _cfg(max_batch_size=1, wait_ms=20))
        assert p0.p95_ms == p20.p95_ms          # the queue term; billing still reads wait_ms (unchanged base)
    assert analytic._window(r, _cfg(max_batch_size=1, wait_ms=20)) == 0.0
    assert analytic._window(r, _cfg(max_batch_size=4, wait_ms=20)) == 81.3


# ---- the windowed cycle (C3)

def test_forming_outcomes(hand_gpu):
    B, W, lam = 16, 50.0, 200.0
    pr, f, b = analytic._forming(5, B, W, lam / 1000)
    assert math.isclose(pr.sum(), 1.0, abs_tol=1e-14)
    fill = b == B
    assert np.all(f[~fill] == W) and np.all(b[~fill] == 5 + np.arange((~fill).sum()))
    assert fill.sum() == 1 and f[fill][0] == min(W, 1000 * (B - 5) / lam)
    # a fill outcome only when the window can fill: fill time 1000 * 11 / 200 = 55 ms > W, so f = W
    pr2, f2, b2 = analytic._forming(15, B, W, lam / 1000)
    assert f2[b2 == B][0] == min(W, 1000 * 1 / lam) == 5.0


def test_windowed_transition_counts_only_service_arrivals(hand_gpu):
    B, W, lam = 16, 50.0, 30.0
    ch = analytic._chain_at(hand_gpu, B, W, lam)
    fam = analytic._family(hand_gpu, B, W)
    P = analytic._transition(fam, analytic._round3(lam), ch.N)
    lr = analytic._round3(lam) / 1000
    pr, f, b = analytic._forming(3, B, W, lr)
    row = np.zeros(ch.N)
    for p_, b_ in zip(pr, b):
        pb = analytic._pois(lr * interp_latency(hand_gpu, int(b_)))
        row[:len(pb)] += p_ * pb
    assert np.allclose(P[3], row, atol=1e-15)
    assert np.allclose(P[0], P[1], atol=0)                          # an idle container's first arrival makes q0 = 1
    pB = analytic._pois(lr * interp_latency(hand_gpu, B))
    assert np.allclose(P[B + 7, 7:7 + len(pB)], pB, atol=0)        # q >= B: B leave, r = q - B stay


def test_windowed_low_rate_latency_is_window_plus_one(hand_gpu):
    vals, cum = analytic._latency_at(hand_gpu, 16, 50.0, 0.01)
    assert analytic._quantile95(vals, cum) == 50.0 + interp_latency(hand_gpu, 1)
    ch = analytic._chain_at(hand_gpu, 16, 50.0, 0.01)
    assert ch.idle > 0.998 and math.isclose(ch.util, 0.01 * 100 / 1000, rel_tol=0.01)


def test_windowed_phase_shares_sum_to_one(hand_gpu):
    for W in (0.0, 20.0, 100.0):
        lam = 0.6 * 1000 * 16 / interp_latency(hand_gpu, 16)
        vals, cum = analytic._latency_at(hand_gpu, 16, W, lam)
        assert math.isclose(cum[-1], 1.0, abs_tol=1e-9)
        assert np.all(np.diff(vals) > 0)


def test_mixture_p95_nearest_rank():
    a = (np.array([1.0, 2.0]), np.array([0.5, 1.0]))
    b = (np.array([3.0]), np.array([1.0]))
    assert analytic._mix_p95([a, b], [0.9, 0.1]) == 3.0
    assert analytic._mix_p95([a, b], [0.95, 0.05]) == 2.0
    assert analytic._mix_p95([a], [1.0]) == 2.0


# ---- the serving count (C1) and the backlog start (R-4)

def test_backlog_start_hand150_serves_8(tiny_task):
    t = _steady(tiny_task, 150.0)
    serving = analytic._serving(t, _cfg(min_containers=1, buffer_containers=0, max_containers=8,
                                        scaledown_window_s=60))
    assert serving == [8]


def test_steady_search_without_backlog(tiny_task):
    # 60 rps on HAND: below one container's full-batch rate, so no backlog; the search needs 2 containers
    assert analytic._serving(_steady(tiny_task, 60.0), _cfg()) == [2]


def test_capped_serving_count(tiny_task):
    mu = 1000 * 16 / 220
    t = _steady(tiny_task, 0.9 * 4 * mu)
    c = _cfg(min_containers=0, buffer_containers=1, max_containers=4)
    serving = analytic._serving(t, c)
    assert serving == [4]                           # no k <= max - buf qualifies: capped at max, not inf
    assert math.isfinite(analytic.predict_v2(t, c).p95_ms)
    assert analytic._serving(_steady(tiny_task, 1.01 * 4 * mu), c) is None
    assert analytic.predict_v2(_steady(tiny_task, 1.01 * 4 * mu), c).p95_ms == math.inf


def test_serving_never_above_max_and_at_least_min(tiny_task):
    for rps in (0.5, 5.0, 60.0, 150.0, 250.0):
        for mn, buf, mx in ((0, 0, 4), (1, 1, 8), (4, 2, 8)):
            s = analytic._serving(_steady(tiny_task, rps), _cfg(min_containers=mn, buffer_containers=buf,
                                                                 max_containers=mx))
            if s is not None:
                assert all(mn <= x <= mx for x in s)


def test_zero_rate_segments_are_skipped(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="burst", base_rps=0.0, peak_rps=30.0, horizon_s=300,
                                                            bursts=[(50, 40), (200, 30)])})
    s = analytic._serving(t, _cfg(min_containers=0))
    segs = analytic._segments(t.traffic)
    assert len(s) == len(segs)
    assert all(x is None for (d, lam), x in zip(segs, s) if lam == 0)
    assert math.isfinite(analytic.predict_v2(t, _cfg(min_containers=0)).p95_ms)


def test_predictions_do_not_depend_on_cache_state(tiny_task):
    t = _steady(tiny_task, 60.0)
    cs = list(tiny_task.space.enumerate(tiny_task.gpus))
    first = [analytic.predict_v2(t, c) for c in cs]
    analytic._cache_clear()
    assert [analytic.predict_v2(t, c) for c in reversed(cs)] == first[::-1]


def test_trigger_when_o_support_ends_below_mB(hand_gpu):
    fam = analytic._family(hand_gpu, 16, 20.0)
    rho = 0.01                                       # windowed, 0.01 rps: the stationary tail underflows to 0
    o = analytic._chain(fam, rho).o_pmf
    assert len(o) < 32
    assert analytic._trigger(fam, rho, 2, 32) == 0.0
    assert analytic._trigger(fam, rho, 2, 1) == pytest.approx(1.0 - (o[0] ** 2), abs=1e-12)


# ---- step 3b: k containers sharing one queue (revision 6-8)

def _fam(g, B=16, W=0.0):
    return analytic._family(g, B, W)


@pytest.mark.parametrize("B, W, rho", [(1, 0.0, 0.6), (16, 0.0, 0.3), (16, 50.0, 0.6), (4, 20.0, 0.9)])
def test_step3b_k1_is_step2_bit_identical(hand_gpu, B, W, rho):
    analytic._cache_clear()
    fam = _fam(hand_gpu, B, W)
    r = analytic._round3(rho * 1000 * B / interp_latency(hand_gpu, B))
    v1, c1 = analytic._pooled(fam, 1, r)
    analytic._cache_clear()
    v2, c2 = analytic._latency(fam, r)
    assert np.array_equal(v1, v2) and np.array_equal(c1, c2)


def test_step3b_k1_prediction_is_step2(tiny_task):
    # one container pinned: the p95 is step 2's quantile exactly
    t = _steady(tiny_task, 30.0)
    c = _cfg(min_containers=1, max_containers=1)
    fam = _fam(tiny_task.gpus["HAND"])
    assert analytic._queue_p95(t, c) == analytic._quantile95(*analytic._latency(fam, analytic._round3(30.0)))


def test_erlang_c_known_values():
    assert analytic._erlang_c(2, 1.0) == pytest.approx(1 / 3, rel=1e-12)
    assert analytic._erlang_c(3, 2.0) == pytest.approx(4 / 9, rel=1e-12)
    assert analytic._erlang_c(1, 0.4) == pytest.approx(0.4, rel=1e-12)
    assert analytic._erlang_c(4, 4.0) == 1.0 and analytic._erlang_c(2, 2.5) == 1.0
    # textbook: c = 5 servers at offered load 4 Erlangs, P(wait) = 0.5541
    assert analytic._erlang_c(5, 4.0) == pytest.approx(0.554113, abs=1e-6)


def test_p_wait_is_u_at_k1():
    for u in (0.0, 0.1234, 0.7, 0.999):
        assert analytic._p_wait(1, u) == u
    assert analytic._p_wait(3, 0.4) == analytic._erlang_c(3, 3 * 0.4)


def test_fast_chain_rate_and_table(hand_gpu):
    analytic._cache_clear()
    fam = _fam(hand_gpu)
    k, r = 4, analytic._round3(60.0 / 4)
    ff = analytic._fast_family(fam, k)
    S, B, W = analytic._FAM_S[fam]
    Sf, Bf, Wf = analytic._FAM_S[ff]
    assert np.array_equal(Sf, S / k) and (Bf, Wf) == (B, W)
    analytic._pooled(fam, k, r)
    assert (ff, k * r) in analytic._CHAINS                 # the fast chain runs at k * round3(lam / k)


def test_rate_rule_keys_on_k_and_round3_lam_over_k(tiny_task):
    # 10.01 and 10.04 rps share round3(lam) = 10.0 but not round3(lam / 3) (3.34 vs 3.35): two cache entries
    analytic._cache_clear()
    fam = _fam(tiny_task.gpus["HAND"])
    c = _cfg(min_containers=3, max_containers=3)
    p = [analytic._queue_p95(_steady(tiny_task, lam), c) for lam in (10.01, 10.04)]
    assert analytic._round3(10.01) == analytic._round3(10.04)
    assert (fam, 3.34, 3) in analytic._LATS and (fam, 3.35, 3) in analytic._LATS
    ff = analytic._fast_family(fam, 3)
    assert (ff, 3 * 3.34) in analytic._CHAINS and (ff, 3 * 3.35) in analytic._CHAINS
    assert all(math.isfinite(x) for x in p)


def test_step3b_wait0_idle_arrivals_get_one_minus_pw(hand_gpu):
    # wait 0: an arrival finding a free container runs alone at s(1); every other latency is larger, so the weight
    # at s(1) is the idle weight times (1 - P_W)/(1 - U_f), and with no forming phase 1 - U_f is the idle share
    analytic._cache_clear()
    fam = _fam(hand_gpu)
    k, r = 3, analytic._round3(45.0 / 3)
    v, cum = analytic._pooled(fam, k, r)
    ch = analytic._chain(analytic._fast_family(fam, k), k * r)
    pw = analytic._erlang_c(k, k * ch.util)
    assert v[0] == interp_latency(hand_gpu, 1) and v[1] > v[0]
    assert cum[0] == pytest.approx(1.0 - pw, rel=1e-9)


def test_pooled_below_split_at_wait0(tiny_task):
    # sharing one queue beats an even split: the k = 4 pooled p95 is below the one-container p95 at lam / 4
    analytic._cache_clear()
    fam = _fam(tiny_task.gpus["HAND"])
    r = analytic._round3(120.0 / 4)
    assert analytic._quantile95(*analytic._pooled(fam, 4, r)) < analytic._quantile95(*analytic._latency(fam, r))


def test_unstable_fast_chain_gives_inf(tiny_task, monkeypatch):
    analytic._cache_clear()
    t = _steady(tiny_task, 60.0)
    c = _cfg(min_containers=3, max_containers=3)
    real = analytic._chain
    fams = set()

    def chain(fam, rho):
        if fam in fams:
            return analytic._UNSTABLE                     # as if its truncation needed N > 5000
        return real(fam, rho)

    fams.add(analytic._fast_family(_fam(tiny_task.gpus["HAND"]), 3))
    monkeypatch.setattr(analytic, "_chain", chain)
    assert analytic._queue_p95(t, c) == math.inf
    assert analytic.predict_v2(t, c).p95_ms == math.inf


def test_step3b_windowed_fill_rate_and_own_service(hand_gpu):
    # windowed k = 2: the forming phase fills at lam_f = k r (step 3b's rate rule), and the request's own batch runs
    # at the real s: an idle-phase arrival whose batch closes at the window with b requests sees W + s(b)
    analytic._cache_clear()
    B, W, k = 16, 50.0, 2
    fam = _fam(hand_gpu, B, W)
    r = analytic._round3(24.0 / k)
    v, cum = analytic._pooled(fam, k, r)
    ff = analytic._fast_family(fam, k)
    fB = analytic._form_tables(ff, k * r)[2]
    for q0 in range(1, B):
        assert fB[q0] == pytest.approx(min(W, 1000.0 * (B - q0) / (k * r)), rel=1e-12)
    # the smallest latency: a forming phase's last offset, (f - v) = W 0.5/24, plus the request's batch of 1 at the
    # real s(1) (service-phase values add a residual > 0 to an own batch of at least s(1))
    assert v[0] == pytest.approx(W * 0.5 / 24 + interp_latency(hand_gpu, 1), rel=1e-12)
    assert math.isclose(cum[-1], 1.0)


def test_step3b_change2_residual_and_elapsed_offsets(hand_gpu, monkeypatch):
    # change 2 directly: in the service phase of batch b, J's means are lam_f u_j with u_j = s(b)(1 - p_j^(1/k)), and
    # K's means at m = 0 are lam_f r_j with r_j = s(b)(1 - (1 - p_j)^(1/k)), p_j = (j + 0.5)/24, s the real table
    analytic._cache_clear()
    k = 3
    fam = _fam(hand_gpu)
    r = analytic._round3(9.0 / k)
    ff = analytic._fast_family(fam, k)
    analytic._chain(ff, k * r)                            # the chain first, so only _latency's draws are recorded
    seen = []
    real = analytic._pois_rows

    def rec(a):
        seen.append(np.array(a, dtype=float))
        return real(a)

    monkeypatch.setattr(analytic, "_pois_rows", rec)
    v, cum = analytic._pooled(fam, k, r)
    lam = k * r / 1000.0
    s1 = interp_latency(hand_gpu, 1)
    p = (np.arange(24) + 0.5) / 24
    u = s1 * (1.0 - p ** (1.0 / k))
    res = s1 * (1.0 - (1.0 - p) ** (1.0 / k))
    j_means, k_means = seen[0], seen[1].reshape(24, -1)   # batch b = 1 comes first (low load: it has weight)
    assert np.allclose(j_means, lam * u, rtol=1e-13, atol=0)
    assert np.allclose(k_means[:, 0], lam * res, rtol=1e-13, atol=0)
    # the smallest service-phase latency: the first residual plus the request's own batch of 1 at the real s(1)
    assert v[0] == s1 and v[1] == pytest.approx(res[0] + s1, rel=1e-12)

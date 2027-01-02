"""Stylised Monte Carlo: pooled cross-fitted PIT with an omitted phase-to-phase drift.

Model (log scale). Container i has two phases (A = load 0.5, B = load 0.8).
Phase-to-phase log speed difference D_i = mu + s*z_i. Cross-fitting predicts
B from A and A from B, so the prediction error is +D_i in B and -D_i in A.
Measured log p95 = predicted + (+/-)D_i + bias + e, with e ~ N(0, tau_true^2).
Simulator's predictive for log p95: N(0, tau^2) (drift omitted) or
N(+/-mu_hat, tau^2 + s_hat^2) (drift drawn in). u = Phi(.) (continuous PIT).
Drift is also measured by a separate statistic: Dm_i = D_i + eta_i, eta ~ N(0, 0.003^2).
"""
import numpy as np

rng = np.random.default_rng(20261225)
N = 32  # containers
R = 4000


def Phi(x):
    # Abramowitz-Stegun 7.1.26 via erf, |err| < 1.5e-7
    z = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    erf = np.sign(x) * y
    return 0.5 * (1.0 + erf)


def ad(u):
    u = np.clip(np.sort(u, axis=-1), 1e-10, 1 - 1e-10)
    n = u.shape[-1]
    i = np.arange(1, n + 1)
    return -n - np.mean((2 * i - 1) * (np.log(u) + np.log(1 - u[..., ::-1])), axis=-1) * 1.0


def draw(tau, mu, s, bias=0.0, tau_true=None, R=R, eta=0.003):
    tau_true = tau if tau_true is None else tau_true
    D = mu + s * rng.standard_normal((R, N))
    eB = tau_true * rng.standard_normal((R, N))
    eA = tau_true * rng.standard_normal((R, N))
    yB = D + bias + eB
    yA = -D + bias + eA
    Dm = D + eta * rng.standard_normal((R, N))
    return yA, yB, Dm


def u_omit(yA, yB, tau):
    return np.concatenate([Phi(yA / tau), Phi(yB / tau)], axis=1)


def u_loo(yA, yB, Dm, tau, eta=0.003):
    # leave-one-container-out estimates of mu and s from the measured drift
    tot = Dm.sum(1, keepdims=True)
    tot2 = (Dm ** 2).sum(1, keepdims=True)
    m = (tot - Dm) / (N - 1)
    var = ((tot2 - Dm ** 2) - (N - 1) * m ** 2) / (N - 2)
    s2 = np.maximum(var - eta ** 2, 0.0)
    sd = np.sqrt(tau ** 2 + s2)
    return np.concatenate([Phi((yA + m) / sd), Phi((yB - m) / sd)], axis=1)


def u_known(yA, yB, tau, mu, s):
    sd = np.sqrt(tau ** 2 + s ** 2)
    return np.concatenate([Phi((yA + mu) / sd), Phi((yB - mu) / sd)], axis=1)


AD_CRIT = 2.492  # textbook 5% AD critical value (case 0)


def rate(stat, crit):
    return float(np.mean(stat > crit))


if __name__ == "__main__":
    # sanity: iid uniform size
    print("iid AD size at 2.492:", rate(ad(rng.random((20000, 64))), AD_CRIT))
    # calibrate tau so that omitted s=0.013 gives ~20% false fail
    for tau in [0.010, 0.015, 0.020, 0.025, 0.030, 0.040]:
        r1 = rate(ad(u_omit(*draw(tau, 0, 0.013)[:2], tau)), AD_CRIT)
        r2 = rate(ad(u_omit(*draw(tau, 0, 0.026)[:2], tau)), AD_CRIT)
        print(f"tau={tau}: omit s=1.3% -> {r1:.3f}, s=2.6% -> {r2:.3f}")

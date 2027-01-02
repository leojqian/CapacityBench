"""Spec 16: the simulated operating characteristic of the decision rule, per GPU (written before any data).

Model: 10 containers per GPU (5 per B), each with two loads; log r = -log(true slowdown) + host effect + load noise,
the host effect shared by a container's two loads (correlation 0.5), total between-host SD `sd`. Units = containers.
Prints P(stop) for the registered rule and for the stricter "any cell's 90% upper end above 1.05".

    python -m analysis.check16_oc
"""
from __future__ import annotations

import math

import numpy as np

from modal_profiling.validate import t_ppf

L05, L10 = math.log(1.05), math.log(1.10)


def oc(sd: float, slowdown: float, b4_only: bool = False, n: int = 20000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    mu = -math.log(slowdown)
    x = rng.normal(0, sd * math.sqrt(0.5), (n, 10, 1)) + rng.normal(0, sd * math.sqrt(0.5), (n, 10, 2))
    if b4_only:
        x[:, :5, :] += mu
    else:
        x += mu
    unit = x.mean(2)
    m = unit.mean(1)
    lo = m - t_ppf(0.95, 9) * unit.std(1, ddof=1) / math.sqrt(10)
    stop = (m < -L05) | (lo < -L10)
    stricter = np.zeros(n, bool)
    for c in (x[:, :5, 0], x[:, :5, 1], x[:, 5:, 0], x[:, 5:, 1]):
        cm = c.mean(1)
        stop |= cm < -L05
        stricter |= cm - t_ppf(0.95, 4) * c.std(1, ddof=1) / math.sqrt(5) < -L05
    return {"rule": float(stop.mean()), "stricter": float(stricter.mean())}


def main() -> None:
    for sd in (0.03, 0.045, 0.06):
        for s, b4 in ((1.0, False), (1.03, False), (1.05, False), (1.08, False), (1.05, True), (1.08, True)):
            r = oc(sd, s, b4)
            print(f"sd {sd:.3f}  slowdown {s:.2f} {'B4 only' if b4 else 'all   '}  P(stop) rule {r['rule']:.3f}"
                  f"  stricter {r['stricter']:.3f}")


if __name__ == "__main__":
    main()

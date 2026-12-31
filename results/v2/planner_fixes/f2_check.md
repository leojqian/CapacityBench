# Planner F2 fidelity check (spec 08)

Before: `6c39f4ba5147ec0399f89640b6e9c3a192dab394`; after: `8c0036113b0699c70194b27330f4eeee254d0233`; limit None. Files that differ between the two commits: `capacitybench/analytic.py`, `docs/tasks/08-planner-fixes.md`, `tests/test_analytic.py`.

| file | before sha256 | after sha256 |
| --- | --- | --- |
| `capacitybench/analytic.py` | `c3e69cc21370a02980d154170fa7e70ccb63c03a8aa100e3b72a73a0a457e3b4` | `0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811` |
| `capacitybench/sim.py` | `82e1fe957b50e216f95b798da9a00092341a3ad3eb2f61f30128b221f9dff567` | `82e1fe957b50e216f95b798da9a00092341a3ad3eb2f61f30128b221f9dff567` |
| `capacitybench/grade.py` | `2b44b3dc824cf113e78da5d7e10b95e30ff4b32626165eab273e8d0decea8e4b` | `2b44b3dc824cf113e78da5d7e10b95e30ff4b32626165eab273e8d0decea8e4b` |
| `capacitybench/search.py` | `189e67e0ad544071be180714f0607df56ef7f06a048ec1e2e6a6d218d3af1fe1` | `189e67e0ad544071be180714f0607df56ef7f06a048ec1e2e6a6d218d3af1fe1` |

**Decision: adopt** (both criteria hold).

## Fidelity check (decisive)

Sample: the first 20 configs of the feasible head of the base `ranked_v2(task, 1.1)` on 86 tasks, simulated on 5 `f2check` traces each.

- Sampled configs: 1548; changed set (predicted p95 differs): **249** (at least 20 needed).
- Criterion 1: 239 of 249 fail the p95 target on at least 4 of 5 traces: share **0.9598** (needs >= 0.5): True.
- Criterion 2: median |log(sim median p95 / pred)| over the changed set: base **3.0373**, fix **0.6996** (fix must be lower): True.

By group (descriptive):

| group | sampled | changed | fail share | median abs log base | median abs log fix |
| --- | --- | --- | --- | --- | --- |
| set: dev8-rerank-deep | 416 | 68 | 1.000 | 2.661 | 0.587 |
| set: dev8-rerank-std | 334 | 52 | 0.962 | 2.943 | 0.973 |
| set: devg2-gap | 798 | 129 | 0.938 | 3.548 | 0.751 |
| scenario: burst | 640 | 236 | 1.000 | 3.078 | 0.587 |
| scenario: ramp | 434 | 0 | n/a | n/a | n/a |
| scenario: steady | 474 | 13 | 0.231 | 0.122 | 4.177 |
| traffic_kind: burst | 894 | 249 | 0.960 | 3.037 | 0.700 |
| traffic_kind: diurnal | 434 | 0 | n/a | n/a | n/a |
| traffic_kind: steady | 220 | 0 | n/a | n/a | n/a |

Changed configs on steady-scenario tasks drawn as burst kind (the spec's known direction of error): 13, of which 3 fail p95 on >= 4 of 5; base rps [11.0, 11.85].

## Diagnostic: v1 tasks, held-out seeds (calibrate_v1 grading; plan_probe at delta* = 0.0)

| margin | queueing_v2 before | after | changed | plan_probe before | after | changed |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 0.4409 (11/24) | 0.5088 (13/24) | 7 | 0.5507 (14/24) | 0.6272 (16/24) | 7 |
| 1.1 | 0.5108 (13/24) | 0.6156 (16/24) | 7 | 0.6138 (16/24) | 0.6224 (16/24) | 6 |
| 1.25 | 0.3397 (9/24) | 0.4048 (11/24) | 7 | 0.4390 (12/24) | 0.4390 (12/24) | 7 |
| 1.5 | 0.3679 (10/24) | 0.4048 (11/24) | 6 | 0.4312 (12/24) | 0.4312 (12/24) | 7 |
| 2.0 | 0.1218 (4/24) | 0.1452 (5/24) | 8 | 0.1498 (5/24) | 0.1498 (5/24) | 9 |

## Diagnostic: queueing_v2 on the fidelity tasks, `f2check` traces, oracle re-simulated

| set | tasks | changed | score before | after | passed before | after | B=1 before | after | failing traces p95/idle before | after | oracle pass rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 86 | 18 | 0.2208 | 0.2182 | 21 | 21 | 17 | 20 | 272/51 | 265/51 | 0.872 |
| dev8-rerank-deep | 22 | 3 | 0.2963 | 0.3312 | 7 | 8 | 1 | 2 | 66/6 | 61/6 | 0.818 |
| dev8-rerank-std | 23 | 5 | 0.3130 | 0.3130 | 8 | 8 | 8 | 8 | 46/31 | 44/31 | 0.957 |
| devg2-gap | 41 | 10 | 0.1287 | 0.1043 | 6 | 5 | 8 | 10 | 160/14 | 160/14 | 0.854 |

By scenario (mean score before -> after):

- all: burst (32) 0.0312 -> 0.0553; ramp (25) 0.3229 -> 0.3229; steady (29) 0.3420 -> 0.3076
- dev8-rerank-deep: burst (8) 0.0000 -> 0.0962; ramp (7) 0.5026 -> 0.5026; steady (7) 0.4286 -> 0.4286
- dev8-rerank-std: burst (8) 0.1250 -> 0.1250; ramp (7) 0.3979 -> 0.3979; steady (8) 0.4267 -> 0.4267
- devg2-gap: burst (16) 0.0000 -> 0.0000; ramp (11) 0.1609 -> 0.1609; steady (14) 0.2504 -> 0.1790

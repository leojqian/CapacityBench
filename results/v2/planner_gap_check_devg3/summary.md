# Planner gap check (spec 07)

Profiles `data/v2/profiles_rebuilt.json` sha256 `ff8806a4183d02bfe5d595181d98afe64d0c4002dab64e8ada19c18aed76feaf`; git head `b7ef6bcab68d7d2341b786512685523c123a9408`; namespace `devg3`, seed 3003; limit None.

Slots: 48; accepted gap tasks: 43; cells with tasks: 12.

**Decision: V0**

## Rule (scoring traces: 5 fresh analysis-only seeds per task)

| Variant | S_v | pass rate | choice differs from V0 | choice predicted feasible |
| --- | --- | --- | --- | --- |
| V0 | 0.3662 | 0.395 | 0 | 43 |
| V1 | 0.4192 | 0.558 | 30 | 38 |
| V2 | 0.3463 | 0.395 | 12 | 43 |

v* = V1; bound (10th percentile of S_v* - S_V0, cell bootstrap) = -0.0285; oracle pass rate on these traces 0.791.

## False-pass rates, scoring traces

Of the cheapest V0-feasible configs that each variant also predicts feasible, the fraction failing 4 of 5. Control: V0 on the task with the gap removed.

| Set | V0 | V1 | V2 | control V0 |
| --- | --- | --- | --- | --- |
| all, top20 | 0.565 (486/860) | 0.278 (68/245) | 0.552 (362/656) | 0.273 (229/840) |
| all, top5 | 0.586 (126/215) | 0.284 (19/67) | 0.601 (95/158) | 0.281 (59/210) |
| burst, top20 | 0.819 (262/320) | 0.471 (32/68) | 0.815 (207/254) | 0.303 (97/320) |
| burst, top5 | 0.775 (62/80) | 0.450 (9/20) | 0.759 (41/54) | 0.388 (31/80) |
| ramp, top20 | 0.436 (122/280) | 0.274 (23/84) | 0.407 (92/226) | 0.229 (64/280) |
| ramp, top5 | 0.486 (34/70) | 0.227 (5/22) | 0.492 (29/59) | 0.143 (10/70) |
| steady, top20 | 0.392 (102/260) | 0.140 (13/93) | 0.358 (63/176) | 0.283 (68/240) |
| steady, top5 | 0.462 (30/65) | 0.200 (5/25) | 0.556 (25/45) | 0.300 (18/60) |

| Scenario | tasks | S_V0 | S_V1 | S_V2 | differs V1 | differs V2 |
| --- | --- | --- | --- | --- | --- | --- |
| burst | 16 | 0.1875 | 0.2788 | 0.1250 | 12 | 5 |
| ramp | 14 | 0.4580 | 0.3946 | 0.5077 | 10 | 3 |
| steady | 13 | 0.4873 | 0.6186 | 0.4449 | 8 | 4 |

## False-pass rates, validation seeds (sensitivity only)

Of the cheapest V0-feasible configs that each variant also predicts feasible, the fraction failing 4 of 5. Control: V0 on the task with the gap removed.

| Set | V0 | V1 | V2 | control V0 |
| --- | --- | --- | --- | --- |
| all, top20 | 0.507 (436/860) | 0.282 (69/245) | 0.535 (351/656) | 0.249 (209/840) |
| all, top5 | 0.530 (114/215) | 0.343 (23/67) | 0.576 (91/158) | 0.262 (55/210) |
| burst, top20 | 0.819 (262/320) | 0.529 (36/68) | 0.846 (215/254) | 0.316 (101/320) |
| burst, top5 | 0.812 (65/80) | 0.650 (13/20) | 0.833 (45/54) | 0.400 (32/80) |
| ramp, top20 | 0.354 (99/280) | 0.238 (20/84) | 0.345 (78/226) | 0.143 (40/280) |
| ramp, top5 | 0.457 (32/70) | 0.227 (5/22) | 0.492 (29/59) | 0.071 (5/70) |
| steady, top20 | 0.288 (75/260) | 0.140 (13/93) | 0.330 (58/176) | 0.283 (68/240) |
| steady, top5 | 0.262 (17/65) | 0.200 (5/25) | 0.378 (17/45) | 0.300 (18/60) |

| Scenario | tasks | S_V0 | S_V1 | S_V2 | differs V1 | differs V2 |
| --- | --- | --- | --- | --- | --- | --- |
| burst | 16 | 0.1250 | 0.1782 | 0.0625 | 12 | 5 |
| ramp | 14 | 0.4454 | 0.3570 | 0.4823 | 10 | 3 |
| steady | 13 | 0.7182 | 0.6201 | 0.6696 | 8 | 4 |

Rule applied to validation seeds (sensitivity only, not the decision): v* = V0, bound n/a, would give V0; S = V0 0.4087, V1 0.3700, V2 0.3827.

## Power

n over the 20 cheapest V0-feasible configs: {1: 609, 2: 211, 3: 33, 5: 7}

By scenario: burst {1: 254, 2: 66}; ramp {1: 206, 2: 50, 3: 17, 5: 7}; steady {1: 149, 2: 95, 3: 16}

n at each variant's choice: V0 {1: 30, 2: 13}; V1 {1: 40, 2: 3}; V2 {1: 40, 2: 3}

## Slots

Rejection counts include speculative attempts run in parallel after the winning one, so an accepted slot can show rejections with higher attempt numbers.

| Slot | cell | accepted task | attempts | rejections by step |
| --- | --- | --- | --- | --- |
| devg3-steady-rerank-std-t0.8-k0 | steady-rerank-std-t0.8 | devg3-steady-rerank-std-t0.8-k0-a10 | 11 | {'oracle': 1, 'screen': 5, 'validation': 6} |
| devg3-ramp-rerank-std-t0.8-k0 | ramp-rerank-std-t0.8 | devg3-ramp-rerank-std-t0.8-k0-a2 | 3 | {'screen': 2} |
| devg3-burst-rerank-std-t0.8-k0 | burst-rerank-std-t0.8 | devg3-burst-rerank-std-t0.8-k0-a2 | 3 | {'screen': 2} |
| devg3-steady-rerank-std-t1.0-k0 | steady-rerank-std-t1.0 | devg3-steady-rerank-std-t1.0-k0-a0 | 1 | {} |
| devg3-ramp-rerank-std-t1.0-k0 | ramp-rerank-std-t1.0 | devg3-ramp-rerank-std-t1.0-k0-a3 | 4 | {'screen': 2, 'validation': 1} |
| devg3-burst-rerank-std-t1.0-k0 | burst-rerank-std-t1.0 | devg3-burst-rerank-std-t1.0-k0-a1 | 2 | {'screen': 1} |
| devg3-steady-rerank-std-t0.6-k0 | steady-rerank-std-t0.6 | devg3-steady-rerank-std-t0.6-k0-a7 | 8 | {'screen': 5, 'validation': 2} |
| devg3-ramp-rerank-std-t0.6-k0 | ramp-rerank-std-t0.6 | devg3-ramp-rerank-std-t0.6-k0-a1 | 2 | {'screen': 1} |
| devg3-burst-rerank-std-t0.6-k0 | burst-rerank-std-t0.6 | devg3-burst-rerank-std-t0.6-k0-a5 | 6 | {'screen': 5} |
| devg3-steady-rerank-std-t1.5-k0 | steady-rerank-std-t1.5 | devg3-steady-rerank-std-t1.5-k0-a2 | 3 | {'reference': 2} |
| devg3-ramp-rerank-std-t1.5-k0 | ramp-rerank-std-t1.5 | EMPTY | 15 | {'reference': 15} |
| devg3-burst-rerank-std-t1.5-k0 | burst-rerank-std-t1.5 | devg3-burst-rerank-std-t1.5-k0-a5 | 6 | {'reference': 3, 'validation': 2} |
| devg3-steady-rerank-std-t0.8-k1 | steady-rerank-std-t0.8 | devg3-steady-rerank-std-t0.8-k1-a6 | 7 | {'screen': 4, 'validation': 2} |
| devg3-ramp-rerank-std-t0.8-k1 | ramp-rerank-std-t0.8 | devg3-ramp-rerank-std-t0.8-k1-a9 | 10 | {'screen': 7, 'validation': 2} |
| devg3-burst-rerank-std-t0.8-k1 | burst-rerank-std-t0.8 | devg3-burst-rerank-std-t0.8-k1-a13 | 14 | {'screen': 10, 'validation': 3} |
| devg3-steady-rerank-std-t1.0-k1 | steady-rerank-std-t1.0 | devg3-steady-rerank-std-t1.0-k1-a1 | 2 | {'screen': 1} |
| devg3-ramp-rerank-std-t1.0-k1 | ramp-rerank-std-t1.0 | devg3-ramp-rerank-std-t1.0-k1-a0 | 1 | {} |
| devg3-burst-rerank-std-t1.0-k1 | burst-rerank-std-t1.0 | devg3-burst-rerank-std-t1.0-k1-a10 | 11 | {'reference': 6, 'screen': 2, 'validation': 2} |
| devg3-steady-rerank-std-t0.6-k1 | steady-rerank-std-t0.6 | devg3-steady-rerank-std-t0.6-k1-a1 | 2 | {'screen': 1} |
| devg3-ramp-rerank-std-t0.6-k1 | ramp-rerank-std-t0.6 | devg3-ramp-rerank-std-t0.6-k1-a0 | 1 | {} |
| devg3-burst-rerank-std-t0.6-k1 | burst-rerank-std-t0.6 | devg3-burst-rerank-std-t0.6-k1-a1 | 2 | {'screen': 1} |
| devg3-steady-rerank-std-t1.5-k1 | steady-rerank-std-t1.5 | devg3-steady-rerank-std-t1.5-k1-a0 | 1 | {} |
| devg3-ramp-rerank-std-t1.5-k1 | ramp-rerank-std-t1.5 | devg3-ramp-rerank-std-t1.5-k1-a2 | 3 | {'reference': 2, 'validation': 2} |
| devg3-burst-rerank-std-t1.5-k1 | burst-rerank-std-t1.5 | devg3-burst-rerank-std-t1.5-k1-a6 | 7 | {'baselines': 2, 'reference': 4} |
| devg3-steady-rerank-std-t0.8-k2 | steady-rerank-std-t0.8 | EMPTY | 45 | {'reference': 45} |
| devg3-ramp-rerank-std-t0.8-k2 | ramp-rerank-std-t0.8 | devg3-ramp-rerank-std-t0.8-k2-a0 | 1 | {} |
| devg3-burst-rerank-std-t0.8-k2 | burst-rerank-std-t0.8 | devg3-burst-rerank-std-t0.8-k2-a0 | 1 | {} |
| devg3-steady-rerank-std-t1.0-k2 | steady-rerank-std-t1.0 | devg3-steady-rerank-std-t1.0-k2-a0 | 1 | {} |
| devg3-ramp-rerank-std-t1.0-k2 | ramp-rerank-std-t1.0 | devg3-ramp-rerank-std-t1.0-k2-a1 | 2 | {'screen': 1} |
| devg3-burst-rerank-std-t1.0-k2 | burst-rerank-std-t1.0 | devg3-burst-rerank-std-t1.0-k2-a4 | 5 | {'screen': 3, 'validation': 1} |
| devg3-steady-rerank-std-t0.6-k2 | steady-rerank-std-t0.6 | devg3-steady-rerank-std-t0.6-k2-a4 | 5 | {'screen': 7, 'validation': 2} |
| devg3-ramp-rerank-std-t0.6-k2 | ramp-rerank-std-t0.6 | devg3-ramp-rerank-std-t0.6-k2-a1 | 2 | {'screen': 1} |
| devg3-burst-rerank-std-t0.6-k2 | burst-rerank-std-t0.6 | devg3-burst-rerank-std-t0.6-k2-a5 | 6 | {'screen': 5} |
| devg3-steady-rerank-std-t1.5-k2 | steady-rerank-std-t1.5 | devg3-steady-rerank-std-t1.5-k2-a1 | 2 | {'reference': 1} |
| devg3-ramp-rerank-std-t1.5-k2 | ramp-rerank-std-t1.5 | EMPTY | 15 | {'reference': 15} |
| devg3-burst-rerank-std-t1.5-k2 | burst-rerank-std-t1.5 | devg3-burst-rerank-std-t1.5-k2-a0 | 1 | {} |
| devg3-steady-rerank-std-t0.8-k3 | steady-rerank-std-t0.8 | devg3-steady-rerank-std-t0.8-k3-a0 | 1 | {} |
| devg3-ramp-rerank-std-t0.8-k3 | ramp-rerank-std-t0.8 | devg3-ramp-rerank-std-t0.8-k3-a1 | 2 | {'screen': 1} |
| devg3-burst-rerank-std-t0.8-k3 | burst-rerank-std-t0.8 | devg3-burst-rerank-std-t0.8-k3-a0 | 1 | {} |
| devg3-steady-rerank-std-t1.0-k3 | steady-rerank-std-t1.0 | EMPTY | 30 | {'reference': 30} |
| devg3-ramp-rerank-std-t1.0-k3 | ramp-rerank-std-t1.0 | devg3-ramp-rerank-std-t1.0-k3-a4 | 5 | {'reference': 4, 'screen': 2, 'validation': 3} |
| devg3-burst-rerank-std-t1.0-k3 | burst-rerank-std-t1.0 | devg3-burst-rerank-std-t1.0-k3-a0 | 1 | {} |
| devg3-steady-rerank-std-t0.6-k3 | steady-rerank-std-t0.6 | devg3-steady-rerank-std-t0.6-k3-a1 | 2 | {'reference': 1} |
| devg3-ramp-rerank-std-t0.6-k3 | ramp-rerank-std-t0.6 | devg3-ramp-rerank-std-t0.6-k3-a1 | 2 | {'screen': 2, 'validation': 1} |
| devg3-burst-rerank-std-t0.6-k3 | burst-rerank-std-t0.6 | devg3-burst-rerank-std-t0.6-k3-a0 | 1 | {} |
| devg3-steady-rerank-std-t1.5-k3 | steady-rerank-std-t1.5 | EMPTY | 15 | {'reference': 15} |
| devg3-ramp-rerank-std-t1.5-k3 | ramp-rerank-std-t1.5 | devg3-ramp-rerank-std-t1.5-k3-a4 | 5 | {'reference': 11, 'validation': 1} |
| devg3-burst-rerank-std-t1.5-k3 | burst-rerank-std-t1.5 | devg3-burst-rerank-std-t1.5-k3-a2 | 3 | {'baselines': 1, 'reference': 1} |

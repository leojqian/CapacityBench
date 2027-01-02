# Planner gap check (spec 07)

Profiles `data/v2/profiles_rebuilt.json` sha256 `ff8806a4183d02bfe5d595181d98afe64d0c4002dab64e8ada19c18aed76feaf`; git head `7b8af2add13c7ed7aa12aa062f65a5f1ddf871ab`; namespace `devg2`, seed 3002; limit None.

Slots: 48; accepted gap tasks: 41; cells with tasks: 12.

**Decision: V1**

## Rule (scoring traces: 5 fresh analysis-only seeds per task)

| Variant | S_v | pass rate | choice differs from V0 | choice predicted feasible |
| --- | --- | --- | --- | --- |
| V0 | 0.0811 | 0.098 | 0 | 40 |
| V1 | 0.1261 | 0.195 | 23 | 35 |
| V2 | 0.0612 | 0.073 | 8 | 38 |

v* = V1; bound (10th percentile of S_v* - S_V0, cell bootstrap) = 0.0017; oracle pass rate on these traces 0.683.

## False-pass rates, scoring traces

Of the cheapest V0-feasible configs that each variant also predicts feasible, the fraction failing 4 of 5. Control: V0 on the task with the gap removed.

| Set | V0 | V1 | V2 | control V0 |
| --- | --- | --- | --- | --- |
| all, top20 | 0.818 (653/798) | 0.951 (308/324) | 0.865 (575/665) | 0.456 (365/800) |
| all, top5 | 0.885 (177/200) | 0.940 (79/84) | 0.920 (149/162) | 0.375 (75/200) |
| burst, top20 | 0.988 (316/320) | 1.000 (100/100) | 1.000 (264/264) | 0.409 (131/320) |
| burst, top5 | 1.000 (80/80) | 1.000 (25/25) | 1.000 (61/61) | 0.300 (24/80) |
| ramp, top20 | 0.748 (163/218) | 0.962 (100/104) | 0.780 (142/182) | 0.564 (124/220) |
| ramp, top5 | 0.909 (50/55) | 1.000 (29/29) | 0.978 (45/46) | 0.545 (30/55) |
| steady, top20 | 0.669 (174/260) | 0.900 (108/120) | 0.772 (169/219) | 0.423 (110/260) |
| steady, top5 | 0.723 (47/65) | 0.833 (25/30) | 0.782 (43/55) | 0.323 (21/65) |

| Scenario | tasks | S_V0 | S_V1 | S_V2 | differs V1 | differs V2 |
| --- | --- | --- | --- | --- | --- | --- |
| burst | 16 | 0.0000 | 0.0000 | 0.0000 | 11 | 4 |
| ramp | 11 | 0.0709 | 0.1228 | 0.0000 | 5 | 2 |
| steady | 14 | 0.1817 | 0.2729 | 0.1793 | 7 | 2 |

## False-pass rates, validation seeds (sensitivity only)

Of the cheapest V0-feasible configs that each variant also predicts feasible, the fraction failing 4 of 5. Control: V0 on the task with the gap removed.

| Set | V0 | V1 | V2 | control V0 |
| --- | --- | --- | --- | --- |
| all, top20 | 0.802 (640/798) | 0.889 (288/324) | 0.839 (558/665) | 0.456 (365/800) |
| all, top5 | 0.830 (166/200) | 0.881 (74/84) | 0.858 (139/162) | 0.380 (76/200) |
| burst, top20 | 0.975 (312/320) | 1.000 (100/100) | 1.000 (264/264) | 0.422 (135/320) |
| burst, top5 | 0.988 (79/80) | 1.000 (25/25) | 1.000 (61/61) | 0.325 (26/80) |
| ramp, top20 | 0.761 (166/218) | 0.962 (100/104) | 0.797 (145/182) | 0.573 (126/220) |
| ramp, top5 | 0.909 (50/55) | 1.000 (29/29) | 0.978 (45/46) | 0.545 (30/55) |
| steady, top20 | 0.623 (162/260) | 0.733 (88/120) | 0.680 (149/219) | 0.400 (104/260) |
| steady, top5 | 0.569 (37/65) | 0.667 (20/30) | 0.600 (33/55) | 0.308 (20/65) |

| Scenario | tasks | S_V0 | S_V1 | S_V2 | differs V1 | differs V2 |
| --- | --- | --- | --- | --- | --- | --- |
| burst | 16 | 0.0000 | 0.0000 | 0.0000 | 11 | 4 |
| ramp | 11 | 0.0706 | 0.1233 | 0.0000 | 5 | 2 |
| steady | 14 | 0.2809 | 0.4208 | 0.2881 | 7 | 2 |

Rule applied to validation seeds (sensitivity only, not the decision): v* = V1, bound 0.0161, would give V1; S = V0 0.1148, V1 0.1768, V2 0.0984.

## Power

n over the 20 cheapest V0-feasible configs: {1: 541, 2: 203, 3: 46, 4: 8}

By scenario: burst {1: 272, 2: 48}; ramp {1: 98, 2: 88, 3: 32}; steady {1: 171, 2: 67, 3: 14, 4: 8}

n at each variant's choice: V0 {1: 26, 2: 13, 3: 2}; V1 {1: 26, 2: 13, 3: 2}; V2 {1: 31, 2: 8, 3: 2}

## Slots

Rejection counts include speculative attempts run in parallel after the winning one, so an accepted slot can show rejections with higher attempt numbers.

| Slot | cell | accepted task | attempts | rejections by step |
| --- | --- | --- | --- | --- |
| devg2-steady-rerank-std-t0.8-k0 | steady-rerank-std-t0.8 | devg2-steady-rerank-std-t0.8-k0-a1 | 2 | {'validation': 1} |
| devg2-ramp-rerank-std-t0.8-k0 | ramp-rerank-std-t0.8 | devg2-ramp-rerank-std-t0.8-k0-a6 | 7 | {'screen': 3, 'validation': 3} |
| devg2-burst-rerank-std-t0.8-k0 | burst-rerank-std-t0.8 | devg2-burst-rerank-std-t0.8-k0-a1 | 2 | {'validation': 1} |
| devg2-steady-rerank-std-t1.0-k0 | steady-rerank-std-t1.0 | devg2-steady-rerank-std-t1.0-k0-a3 | 4 | {'screen': 2, 'validation': 1} |
| devg2-ramp-rerank-std-t1.0-k0 | ramp-rerank-std-t1.0 | EMPTY | 30 | {'reference': 30} |
| devg2-burst-rerank-std-t1.0-k0 | burst-rerank-std-t1.0 | devg2-burst-rerank-std-t1.0-k0-a1 | 2 | {'reference': 1} |
| devg2-steady-rerank-std-t0.6-k0 | steady-rerank-std-t0.6 | devg2-steady-rerank-std-t0.6-k0-a3 | 4 | {'screen': 2, 'validation': 1} |
| devg2-ramp-rerank-std-t0.6-k0 | ramp-rerank-std-t0.6 | devg2-ramp-rerank-std-t0.6-k0-a2 | 3 | {'screen': 1, 'validation': 1} |
| devg2-burst-rerank-std-t0.6-k0 | burst-rerank-std-t0.6 | devg2-burst-rerank-std-t0.6-k0-a0 | 1 | {} |
| devg2-steady-rerank-std-t1.5-k0 | steady-rerank-std-t1.5 | devg2-steady-rerank-std-t1.5-k0-a5 | 6 | {'reference': 4, 'validation': 2} |
| devg2-ramp-rerank-std-t1.5-k0 | ramp-rerank-std-t1.5 | EMPTY | 15 | {'reference': 15} |
| devg2-burst-rerank-std-t1.5-k0 | burst-rerank-std-t1.5 | devg2-burst-rerank-std-t1.5-k0-a1 | 2 | {'reference': 1} |
| devg2-steady-rerank-std-t0.8-k1 | steady-rerank-std-t0.8 | EMPTY | 45 | {'reference': 45} |
| devg2-ramp-rerank-std-t0.8-k1 | ramp-rerank-std-t0.8 | EMPTY | 45 | {'reference': 45} |
| devg2-burst-rerank-std-t0.8-k1 | burst-rerank-std-t0.8 | devg2-burst-rerank-std-t0.8-k1-a2 | 3 | {'reference': 1, 'validation': 1} |
| devg2-steady-rerank-std-t1.0-k1 | steady-rerank-std-t1.0 | devg2-steady-rerank-std-t1.0-k1-a0 | 1 | {} |
| devg2-ramp-rerank-std-t1.0-k1 | ramp-rerank-std-t1.0 | devg2-ramp-rerank-std-t1.0-k1-a3 | 4 | {'screen': 2, 'validation': 1} |
| devg2-burst-rerank-std-t1.0-k1 | burst-rerank-std-t1.0 | devg2-burst-rerank-std-t1.0-k1-a3 | 4 | {'screen': 3} |
| devg2-steady-rerank-std-t0.6-k1 | steady-rerank-std-t0.6 | devg2-steady-rerank-std-t0.6-k1-a1 | 2 | {'screen': 1} |
| devg2-ramp-rerank-std-t0.6-k1 | ramp-rerank-std-t0.6 | devg2-ramp-rerank-std-t0.6-k1-a0 | 1 | {} |
| devg2-burst-rerank-std-t0.6-k1 | burst-rerank-std-t0.6 | devg2-burst-rerank-std-t0.6-k1-a0 | 1 | {} |
| devg2-steady-rerank-std-t1.5-k1 | steady-rerank-std-t1.5 | devg2-steady-rerank-std-t1.5-k1-a0 | 1 | {} |
| devg2-ramp-rerank-std-t1.5-k1 | ramp-rerank-std-t1.5 | devg2-ramp-rerank-std-t1.5-k1-a0 | 1 | {} |
| devg2-burst-rerank-std-t1.5-k1 | burst-rerank-std-t1.5 | devg2-burst-rerank-std-t1.5-k1-a2 | 3 | {'reference': 2} |
| devg2-steady-rerank-std-t0.8-k2 | steady-rerank-std-t0.8 | devg2-steady-rerank-std-t0.8-k2-a0 | 1 | {} |
| devg2-ramp-rerank-std-t0.8-k2 | ramp-rerank-std-t0.8 | devg2-ramp-rerank-std-t0.8-k2-a0 | 1 | {} |
| devg2-burst-rerank-std-t0.8-k2 | burst-rerank-std-t0.8 | devg2-burst-rerank-std-t0.8-k2-a2 | 3 | {'screen': 1, 'validation': 1} |
| devg2-steady-rerank-std-t1.0-k2 | steady-rerank-std-t1.0 | devg2-steady-rerank-std-t1.0-k2-a0 | 1 | {} |
| devg2-ramp-rerank-std-t1.0-k2 | ramp-rerank-std-t1.0 | EMPTY | 30 | {'reference': 30} |
| devg2-burst-rerank-std-t1.0-k2 | burst-rerank-std-t1.0 | devg2-burst-rerank-std-t1.0-k2-a0 | 1 | {} |
| devg2-steady-rerank-std-t0.6-k2 | steady-rerank-std-t0.6 | devg2-steady-rerank-std-t0.6-k2-a0 | 1 | {} |
| devg2-ramp-rerank-std-t0.6-k2 | ramp-rerank-std-t0.6 | devg2-ramp-rerank-std-t0.6-k2-a3 | 4 | {'screen': 3} |
| devg2-burst-rerank-std-t0.6-k2 | burst-rerank-std-t0.6 | devg2-burst-rerank-std-t0.6-k2-a0 | 1 | {} |
| devg2-steady-rerank-std-t1.5-k2 | steady-rerank-std-t1.5 | devg2-steady-rerank-std-t1.5-k2-a0 | 1 | {} |
| devg2-ramp-rerank-std-t1.5-k2 | ramp-rerank-std-t1.5 | devg2-ramp-rerank-std-t1.5-k2-a2 | 3 | {'baselines': 1, 'reference': 4} |
| devg2-burst-rerank-std-t1.5-k2 | burst-rerank-std-t1.5 | devg2-burst-rerank-std-t1.5-k2-a2 | 3 | {'reference': 2} |
| devg2-steady-rerank-std-t0.8-k3 | steady-rerank-std-t0.8 | EMPTY | 45 | {'reference': 45} |
| devg2-ramp-rerank-std-t0.8-k3 | ramp-rerank-std-t0.8 | EMPTY | 45 | {'reference': 45} |
| devg2-burst-rerank-std-t0.8-k3 | burst-rerank-std-t0.8 | devg2-burst-rerank-std-t0.8-k3-a4 | 5 | {'oracle': 1, 'screen': 1, 'validation': 2} |
| devg2-steady-rerank-std-t1.0-k3 | steady-rerank-std-t1.0 | devg2-steady-rerank-std-t1.0-k3-a10 | 11 | {'reference': 3, 'screen': 8, 'validation': 3} |
| devg2-ramp-rerank-std-t1.0-k3 | ramp-rerank-std-t1.0 | devg2-ramp-rerank-std-t1.0-k3-a2 | 3 | {'reference': 1, 'screen': 2} |
| devg2-burst-rerank-std-t1.0-k3 | burst-rerank-std-t1.0 | devg2-burst-rerank-std-t1.0-k3-a2 | 3 | {'reference': 1, 'validation': 1} |
| devg2-steady-rerank-std-t0.6-k3 | steady-rerank-std-t0.6 | devg2-steady-rerank-std-t0.6-k3-a6 | 7 | {'screen': 6, 'validation': 1} |
| devg2-ramp-rerank-std-t0.6-k3 | ramp-rerank-std-t0.6 | devg2-ramp-rerank-std-t0.6-k3-a0 | 1 | {} |
| devg2-burst-rerank-std-t0.6-k3 | burst-rerank-std-t0.6 | devg2-burst-rerank-std-t0.6-k3-a6 | 7 | {'screen': 4, 'validation': 2} |
| devg2-steady-rerank-std-t1.5-k3 | steady-rerank-std-t1.5 | devg2-steady-rerank-std-t1.5-k3-a0 | 1 | {'validation': 1} |
| devg2-ramp-rerank-std-t1.5-k3 | ramp-rerank-std-t1.5 | devg2-ramp-rerank-std-t1.5-k3-a8 | 9 | {'reference': 9, 'screen': 2, 'validation': 1} |
| devg2-burst-rerank-std-t1.5-k3 | burst-rerank-std-t1.5 | devg2-burst-rerank-std-t1.5-k3-a3 | 4 | {'reference': 3} |

# Planner queue model gate (spec 09)

Freeze commit `77975fc8a346350f8d1745a94a51a6062b489356`; started 2026-12-31T09:43:51Z; base source {'commit': '7df4a853520615a5da0ab90bbcb5567c4473e309', 'analytic_from': 'git show c2b8e36:capacitybench/analytic.py', 'analytic_sha': '0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811'}.
Commits: {'base': '7df4a853520615a5da0ab90bbcb5567c4473e309', 'Q': '7df4a853520615a5da0ab90bbcb5567c4473e309', 'I': '6fdb70e34323aa48993313c8fe505bf1d2c8a8e6'}. Timing met: True. Unit I: frozen.

**Decisions: Q adopt, I reject.**

Generation: 78 of 96 slots accepted in 1439.8 s; recipe {'namespace': 'q09g', 'seed': 3009, 'trace_role': 'q09check', 'sample_role': 'q09sample', 'replicates': 4, 'profiles': ['rerank-std', 'rerank-deep'], 'limit': None, 'generate_call': 'generate_v2.main_slots_v2b + generate.generate', 'sampler': 'tune_v2.sampler_for(None, data/v2/profiles_rebuilt.json)'}.

## confirmatory set, unit Q (|log(sim/pred)| on p95; 5745 configs)

- Median error: candidate 0.1095, base 0.3344.
- Largest judged cell worsening: 0.0214 (limit 0.05).
- False-pass rate: candidate 0.288 (648/2248; 90% [0.273, 0.304]); base 0.516 (1531/2968; 90% [0.501, 0.531]).
- False-pass rate in the boundary band: candidate 0.384 (564/1469; 90% [0.363, 0.405]); base 0.662 (1136/1717; 90% [0.643, 0.680]).
- False-fail rate (reported only): candidate 0.116 (405/3497; 90% [0.107, 0.125]); base 0.205 (568/2777; 90% [0.192, 0.217]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': True, '3_false_pass_no_higher': True}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| rerank-deep/burst/B1 | 224 | True | 0.5999 | 0.5785 | 0.0214 |
| rerank-deep/burst/B>1 | 982 | True | 0.1729 | 0.4343 | -0.2615 |
| rerank-deep/ramp/B1 | 120 | True | 0.0000 | 0.0000 | -0.0000 |
| rerank-deep/ramp/B>1 | 821 | True | 0.1095 | 0.2627 | -0.1533 |
| rerank-deep/steady/B1 | 113 | True | 0.0000 | 0.0000 | 0.0000 |
| rerank-deep/steady/B>1 | 534 | True | 0.1456 | 0.4251 | -0.2795 |
| rerank-std/burst/B1 | 358 | True | 0.5544 | 0.5501 | 0.0043 |
| rerank-std/burst/B>1 | 722 | True | 0.0960 | 0.4661 | -0.3701 |
| rerank-std/ramp/B1 | 150 | True | 0.0850 | 0.1034 | -0.0184 |
| rerank-std/ramp/B>1 | 864 | True | 0.0731 | 0.2286 | -0.1555 |
| rerank-std/steady/B1 | 136 | True | 0.1362 | 0.3653 | -0.2292 |
| rerank-std/steady/B>1 | 721 | True | 0.1179 | 0.3458 | -0.2279 |

## confirmatory set, unit I (|sim idle - pred idle| / idle budget; 5180 configs)

- Median error: candidate 0.0580, base 0.0910.
- Largest judged cell worsening: 0.0891 (limit 0.05).
- False-pass rate: candidate 0.022 (81/3707; 90% [0.018, 0.026]); base 0.047 (180/3834; 90% [0.042, 0.053]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': False, '3_false_pass_no_higher': True}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| rerank-deep/burst/B1 | 256 | True | 0.1205 | 0.1370 | -0.0164 |
| rerank-deep/burst/B>1 | 751 | True | 0.0630 | 0.0703 | -0.0073 |
| rerank-deep/ramp/B1 | 132 | True | 0.2812 | 0.1921 | 0.0891 |
| rerank-deep/ramp/B>1 | 735 | True | 0.0844 | 0.1005 | -0.0162 |
| rerank-deep/steady/B1 | 139 | True | 0.0175 | 0.0156 | 0.0019 |
| rerank-deep/steady/B>1 | 435 | True | 0.0607 | 0.1649 | -0.1042 |
| rerank-std/burst/B1 | 377 | True | 0.0382 | 0.0657 | -0.0275 |
| rerank-std/burst/B>1 | 635 | True | 0.0189 | 0.0211 | -0.0022 |
| rerank-std/ramp/B1 | 147 | True | 0.1346 | 0.1223 | 0.0123 |
| rerank-std/ramp/B>1 | 764 | True | 0.0527 | 0.1126 | -0.0598 |
| rerank-std/steady/B1 | 165 | True | 0.1782 | 0.2127 | -0.0344 |
| rerank-std/steady/B>1 | 644 | True | 0.0835 | 0.2571 | -0.1736 |

## secondary set, unit Q (|log(sim/pred)| on p95; 6098 configs)

- Median error: candidate 0.0952, base 0.2662.
- Largest judged cell worsening: 0.0000 (limit 0.05).
- False-pass rate: candidate 0.260 (673/2587; 90% [0.246, 0.275]); base 0.420 (1318/3140; 90% [0.405, 0.434]).
- False-pass rate in the boundary band: candidate 0.343 (606/1769; 90% [0.324, 0.361]); base 0.531 (956/1800; 90% [0.512, 0.550]).
- False-fail rate (reported only): candidate 0.173 (609/3511; 90% [0.163, 0.184]); base 0.237 (701/2958; 90% [0.224, 0.250]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': True, '3_false_pass_no_higher': True}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| dev8-rerank-deep/burst/B1 | 96 | True | 0.9250 | 0.9250 | 0.0000 |
| dev8-rerank-deep/burst/B>1 | 486 | True | 0.2603 | 0.4810 | -0.2206 |
| dev8-rerank-deep/ramp/B1 | 70 | True | 0.0000 | 0.0000 | 0.0000 |
| dev8-rerank-deep/ramp/B>1 | 466 | True | 0.0842 | 0.2176 | -0.1334 |
| dev8-rerank-deep/steady/B1 | 85 | True | 0.0000 | 0.0000 | 0.0000 |
| dev8-rerank-deep/steady/B>1 | 446 | True | 0.0759 | 0.1881 | -0.1122 |
| dev8-rerank-std/burst/B1 | 153 | True | 0.6440 | 0.6440 | 0.0000 |
| dev8-rerank-std/burst/B>1 | 417 | True | 0.0781 | 0.2200 | -0.1419 |
| dev8-rerank-std/ramp/B1 | 73 | True | 0.0000 | 0.0000 | -0.0000 |
| dev8-rerank-std/ramp/B>1 | 383 | True | 0.0496 | 0.1628 | -0.1132 |
| dev8-rerank-std/steady/B1 | 80 | True | 3.8203 | 3.8203 | 0.0000 |
| dev8-rerank-std/steady/B>1 | 380 | True | 0.0750 | 0.2420 | -0.1670 |
| devg2-rerank-std/burst/B1 | 307 | True | 0.5489 | 0.5489 | 0.0000 |
| devg2-rerank-std/burst/B>1 | 796 | True | 0.0717 | 0.4286 | -0.3569 |
| devg2-rerank-std/ramp/B1 | 128 | True | 0.0904 | 0.1000 | -0.0096 |
| devg2-rerank-std/ramp/B>1 | 680 | True | 0.0753 | 0.2436 | -0.1684 |
| devg2-rerank-std/steady/B1 | 168 | True | 0.1443 | 0.4217 | -0.2774 |
| devg2-rerank-std/steady/B>1 | 884 | True | 0.1006 | 0.3482 | -0.2476 |

## secondary set, unit I (|sim idle - pred idle| / idle budget; 5660 configs)

- Median error: candidate 0.0674, base 0.1080.
- Largest judged cell worsening: 0.7301 (limit 0.05).
- False-pass rate: candidate 0.032 (120/3793; 90% [0.027, 0.037]); base 0.053 (200/3805; 90% [0.047, 0.059]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': False, '3_false_pass_no_higher': True}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| dev8-rerank-deep/burst/B1 | 97 | True | 0.2228 | 0.1964 | 0.0265 |
| dev8-rerank-deep/burst/B>1 | 402 | True | 0.0712 | 0.0730 | -0.0019 |
| dev8-rerank-deep/ramp/B1 | 90 | True | 0.1780 | 0.1076 | 0.0704 |
| dev8-rerank-deep/ramp/B>1 | 410 | True | 0.1349 | 0.0972 | 0.0377 |
| dev8-rerank-deep/steady/B1 | 113 | True | 0.0063 | 0.0057 | 0.0006 |
| dev8-rerank-deep/steady/B>1 | 333 | True | 0.0132 | 0.0713 | -0.0581 |
| dev8-rerank-std/burst/B1 | 184 | True | 0.0675 | 0.0770 | -0.0095 |
| dev8-rerank-std/burst/B>1 | 359 | True | 0.0488 | 0.0524 | -0.0037 |
| dev8-rerank-std/ramp/B1 | 83 | True | 0.7255 | 0.6533 | 0.0722 |
| dev8-rerank-std/ramp/B>1 | 373 | True | 0.1586 | 0.2872 | -0.1286 |
| dev8-rerank-std/steady/B1 | 80 | True | 2.8636 | 2.1335 | 0.7301 |
| dev8-rerank-std/steady/B>1 | 425 | True | 0.0723 | 0.3309 | -0.2586 |
| devg2-rerank-std/burst/B1 | 352 | True | 0.0613 | 0.0871 | -0.0257 |
| devg2-rerank-std/burst/B>1 | 671 | True | 0.0249 | 0.0304 | -0.0054 |
| devg2-rerank-std/ramp/B1 | 145 | True | 0.1276 | 0.1078 | 0.0198 |
| devg2-rerank-std/ramp/B>1 | 614 | True | 0.0830 | 0.1578 | -0.0747 |
| devg2-rerank-std/steady/B1 | 163 | True | 0.7072 | 0.8249 | -0.1178 |
| devg2-rerank-std/steady/B>1 | 766 | True | 0.0459 | 0.1549 | -0.1090 |

## Billed, busy and cold time per cell (container-seconds, medians)

| set | cell | n | sim billed | sim busy | sim cold | base billed | base busy | base cold | Q billed | Q busy | Q cold | I billed | I busy | I cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirmatory | rerank-deep/burst/B1 | 256 | 2400.0 | 329.9 | 63.1 | 2413.4 | 329.9 | 12.0 | 2413.4 | 329.9 | 12.0 | 2400.0 | 329.9 | 10.1 |
| confirmatory | rerank-deep/burst/B>1 | 1018 | 1451.2 | 257.1 | 20.2 | 1473.2 | 248.5 | 0.1 | 1473.2 | 248.5 | 0.1 | 1593.6 | 262.3 | 0.2 |
| confirmatory | rerank-deep/ramp/B1 | 132 | 3509.4 | 769.7 | 71.0 | 3974.6 | 749.9 | 29.2 | 3974.6 | 749.9 | 29.2 | 4180.5 | 750.1 | 35.2 |
| confirmatory | rerank-deep/ramp/B>1 | 966 | 1382.0 | 484.2 | 8.6 | 1200.0 | 434.7 | 0.0 | 1200.0 | 434.7 | 0.0 | 1783.7 | 475.6 | 0.1 |
| confirmatory | rerank-deep/steady/B1 | 139 | 2838.9 | 1226.6 | 0.0 | 3606.3 | 1209.8 | 0.0 | 3606.3 | 1209.8 | 0.0 | 3425.7 | 1208.3 | 0.0 |
| confirmatory | rerank-deep/steady/B>1 | 582 | 2274.1 | 977.2 | 0.0 | 1800.0 | 952.0 | 0.0 | 1800.0 | 952.0 | 0.0 | 1800.0 | 929.4 | 0.0 |
| confirmatory | rerank-std/burst/B1 | 398 | 1692.6 | 174.8 | 120.9 | 1800.0 | 174.8 | 43.7 | 1800.0 | 174.8 | 43.7 | 1739.3 | 174.4 | 18.3 |
| confirmatory | rerank-std/burst/B>1 | 730 | 1420.0 | 138.5 | 10.6 | 1434.4 | 138.1 | 0.0 | 1434.4 | 138.1 | 0.0 | 1457.4 | 141.3 | 0.0 |
| confirmatory | rerank-std/ramp/B1 | 159 | 2863.4 | 803.3 | 78.7 | 3256.5 | 768.9 | 24.9 | 3256.5 | 768.9 | 24.9 | 3259.6 | 768.6 | 25.3 |
| confirmatory | rerank-std/ramp/B>1 | 970 | 1800.2 | 651.7 | 0.0 | 1800.0 | 530.2 | 0.0 | 1800.0 | 530.2 | 0.0 | 1800.0 | 706.5 | 0.0 |
| confirmatory | rerank-std/steady/B1 | 165 | 3320.3 | 1230.4 | 15.8 | 4706.7 | 1259.8 | 9.7 | 4706.7 | 1259.8 | 9.7 | 4303.1 | 1260.0 | 1.4 |
| confirmatory | rerank-std/steady/B>1 | 794 | 1801.0 | 807.8 | 0.0 | 1800.0 | 600.0 | 0.0 | 1800.0 | 600.0 | 0.0 | 2335.3 | 811.3 | 0.0 |
| secondary | dev8-rerank-deep/burst/B1 | 99 | 2598.5 | 329.8 | 110.1 | 2994.2 | 307.8 | 28.1 | 2994.2 | 307.8 | 28.1 | 2913.0 | 307.7 | 18.8 |
| secondary | dev8-rerank-deep/burst/B>1 | 510 | 1287.1 | 269.4 | 21.3 | 1200.0 | 240.1 | 0.0 | 1200.0 | 240.1 | 0.0 | 1369.4 | 274.2 | 1.5 |
| secondary | dev8-rerank-deep/ramp/B1 | 90 | 2665.1 | 816.6 | 72.7 | 2992.4 | 824.7 | 20.6 | 2992.4 | 824.7 | 20.6 | 3004.5 | 824.4 | 21.1 |
| secondary | dev8-rerank-deep/ramp/B>1 | 526 | 1601.4 | 543.0 | 15.7 | 1684.1 | 480.9 | 0.0 | 1684.1 | 480.9 | 0.0 | 1800.0 | 510.3 | 2.2 |
| secondary | dev8-rerank-deep/steady/B1 | 116 | 2402.8 | 1186.7 | 0.0 | 2400.0 | 1188.5 | 0.0 | 2400.0 | 1188.5 | 0.0 | 2400.0 | 1191.3 | 0.0 |
| secondary | dev8-rerank-deep/steady/B>1 | 454 | 1340.7 | 575.9 | 0.0 | 1200.0 | 551.4 | 0.0 | 1200.0 | 552.7 | 0.0 | 1357.8 | 578.2 | 0.0 |
| secondary | dev8-rerank-std/burst/B1 | 191 | 1936.0 | 239.9 | 126.2 | 1992.3 | 239.9 | 26.0 | 1992.3 | 239.9 | 26.0 | 1962.6 | 240.4 | 12.6 |
| secondary | dev8-rerank-std/burst/B>1 | 438 | 1444.2 | 239.1 | 10.6 | 1388.4 | 244.1 | 0.0 | 1388.4 | 244.1 | 0.0 | 1492.8 | 238.6 | 0.0 |
| secondary | dev8-rerank-std/ramp/B1 | 83 | 3998.3 | 2159.6 | 67.2 | 4800.0 | 1610.3 | 43.2 | 4800.0 | 1610.3 | 43.2 | 4800.0 | 1610.3 | 36.9 |
| secondary | dev8-rerank-std/ramp/B>1 | 469 | 1504.7 | 1052.4 | 0.0 | 1200.0 | 548.8 | 0.0 | 1200.0 | 554.9 | 0.0 | 1800.0 | 1116.1 | 0.0 |
| secondary | dev8-rerank-std/steady/B1 | 80 | 4801.9 | 1441.8 | 58.6 | 7140.0 | 1367.7 | 34.1 | 6956.4 | 1367.7 | 34.4 | 7086.3 | 1369.3 | 29.9 |
| secondary | dev8-rerank-std/steady/B>1 | 497 | 2400.4 | 1113.5 | 0.0 | 2399.7 | 600.0 | 0.0 | 2399.7 | 600.0 | 0.0 | 2400.0 | 1117.7 | 0.0 |
| secondary | devg2-rerank-std/burst/B1 | 352 | 1805.5 | 186.8 | 162.8 | 1932.2 | 188.0 | 47.6 | 1932.2 | 188.0 | 47.6 | 1800.0 | 188.0 | 24.0 |
| secondary | devg2-rerank-std/burst/B>1 | 814 | 1207.8 | 162.1 | 9.9 | 1305.5 | 168.6 | 0.0 | 1305.5 | 168.6 | 0.0 | 1204.3 | 167.8 | 0.0 |
| secondary | devg2-rerank-std/ramp/B1 | 154 | 2400.6 | 743.9 | 53.0 | 2518.6 | 736.4 | 12.9 | 2518.6 | 736.4 | 12.9 | 2400.0 | 736.3 | 16.9 |
| secondary | devg2-rerank-std/ramp/B>1 | 744 | 1800.2 | 679.7 | 0.0 | 1800.0 | 536.1 | 0.0 | 1800.0 | 536.1 | 0.0 | 2162.7 | 717.6 | 0.0 |
| secondary | devg2-rerank-std/steady/B1 | 184 | 4508.8 | 1023.2 | 50.5 | 4803.4 | 1021.7 | 16.5 | 4806.3 | 1021.7 | 16.8 | 4800.0 | 1022.1 | 16.4 |
| secondary | devg2-rerank-std/steady/B>1 | 955 | 1800.7 | 796.4 | 0.0 | 1800.0 | 590.3 | 0.0 | 1800.0 | 591.5 | 0.0 | 2275.5 | 820.4 | 0.0 |

## Diagnostic 1 addition: unit Q's e by wait and serving count band

| set | group | n | median e cand | median e base |
| --- | --- | --- | --- | --- |
| confirmatory | wait0/1 | 363 | 0.0413 | 0.5371 |
| confirmatory | wait0/2-4 | 2308 | 0.1275 | 0.2090 |
| confirmatory | wait0/5-8 | 627 | 0.1095 | 0.1503 |
| confirmatory | wait0/9+ | 237 | 0.0914 | 0.0919 |
| confirmatory | wait0/none | 32 | 0.0000 | 0.0000 |
| confirmatory | windowed/1 | 153 | 0.0454 | 0.8677 |
| confirmatory | windowed/2-4 | 1578 | 0.1095 | 0.4351 |
| confirmatory | windowed/5-8 | 316 | 0.2242 | 0.6385 |
| confirmatory | windowed/9+ | 104 | 0.5346 | 1.1825 |
| confirmatory | windowed/none | 27 | inf | 0.0511 |
| secondary | wait0/1 | 467 | 0.0268 | 0.3769 |
| secondary | wait0/2-4 | 2307 | 0.1032 | 0.2179 |
| secondary | wait0/5-8 | 684 | 0.1085 | 0.1278 |
| secondary | wait0/9+ | 270 | 0.1437 | 0.1253 |
| secondary | wait0/none | 44 | inf | 1.1751 |
| secondary | windowed/1 | 184 | 0.0172 | 0.5435 |
| secondary | windowed/2-4 | 1661 | 0.1141 | 0.3405 |
| secondary | windowed/5-8 | 340 | 0.1627 | 0.5328 |
| secondary | windowed/9+ | 118 | 0.1617 | 0.9766 |
| secondary | windowed/none | 23 | 0.0000 | 0.0000 |

## Diagnostic 2 addition: unit Q's e by predicted serving against simulated ready

| set | group | n | median e cand | median e base |
| --- | --- | --- | --- | --- |
| confirmatory | above | 1640 | 0.2601 | 0.4220 |
| confirmatory | below | 442 | 0.6640 | 0.4512 |
| confirmatory | equal | 3604 | 0.0817 | 0.2735 |
| secondary | above | 1485 | 0.3029 | 0.3892 |
| secondary | below | 523 | 0.6173 | 0.5491 |
| secondary | equal | 4023 | 0.0630 | 0.2399 |

## Diagnostic 2: predicted serving count against simulated ready count

{'wait0': {'segments': 182281, 'median_pred_over_ready': 1.0, 'share_pred_above_ready': 0.2492031533730888}, 'windowed': {'segments': 85346, 'median_pred_over_ready': 1.0, 'share_pred_above_ready': 0.3171443301384951}}

## Diagnostic 3: v1 tasks (calibrate_v1 grading)

| version | queueing_v2 m=1.0 | queueing_v2 m=1.1 | queueing_v2 m=1.25 | queueing_v2 m=1.5 | queueing_v2 m=2.0 | plan_probe (1.1, delta* 0) |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.5088 (13/24) | 0.6156 (16/24) | 0.4048 (11/24) | 0.4048 (11/24) | 0.1452 (5/24) | 0.6224 (16/24) |
| Q | 0.6664 (17/24) | 0.6585 (17/24) | 0.4609 (12/24) | 0.4048 (11/24) | 0.1634 (5/24) | 0.7580 (19/24) |
| I | 0.7874 (20/24) | 0.7249 (19/24) | 0.5188 (14/24) | 0.4461 (12/24) | 0.1634 (5/24) | 0.8331 (21/24) |

## Diagnostic 4: queueing_v2 on the secondary set (q09check traces, oracle re-simulated)

| version | mean score | passed |
| --- | --- | --- |
| base | 0.2476 | 24/86 |
| Q | 0.3798 | 36/86 |
| I | 0.4861 | 45/86 |

## Hashes

```
{
 "I": {
  "capacitybench/analytic.py": "7d1c7662194866fc44fbff1d088b5da88ed7eca1003c5de6dd3db036fcdeb849",
  "capacitybench/generate.py": "f0790222471f5c291179aab4c9f01233a76ad2156cba26b0f9de58e139b544f3",
  "capacitybench/grade.py": "2b44b3dc824cf113e78da5d7e10b95e30ff4b32626165eab273e8d0decea8e4b",
  "capacitybench/schema.py": "98ad612078bf76c998d52db666f2feaaeb0fcb8cdfaa23d49db3490af0d4ac49",
  "capacitybench/search.py": "189e67e0ad544071be180714f0607df56ef7f06a048ec1e2e6a6d218d3af1fe1",
  "capacitybench/sim.py": "82e1fe957b50e216f95b798da9a00092341a3ad3eb2f61f30128b221f9dff567",
  "capacitybench/slots.py": "4b31e861d2e40b8da633c70a6f815d1cf03b2599f8e0b9c2203c6f9badcf2606",
  "capacitybench/traffic.py": "7ed21181e861fb78ba5240d66d1e35573dd1eebc40b61c19a48f975e473f8982"
 },
 "Q": {
  "capacitybench/analytic.py": "6d377a51578dc3fa54e5f885a4f3631320f89147616f2e0eadd5f9898095230c",
  "capacitybench/generate.py": "f0790222471f5c291179aab4c9f01233a76ad2156cba26b0f9de58e139b544f3",
  "capacitybench/grade.py": "2b44b3dc824cf113e78da5d7e10b95e30ff4b32626165eab273e8d0decea8e4b",
  "capacitybench/schema.py": "98ad612078bf76c998d52db666f2feaaeb0fcb8cdfaa23d49db3490af0d4ac49",
  "capacitybench/search.py": "189e67e0ad544071be180714f0607df56ef7f06a048ec1e2e6a6d218d3af1fe1",
  "capacitybench/sim.py": "82e1fe957b50e216f95b798da9a00092341a3ad3eb2f61f30128b221f9dff567",
  "capacitybench/slots.py": "4b31e861d2e40b8da633c70a6f815d1cf03b2599f8e0b9c2203c6f9badcf2606",
  "capacitybench/traffic.py": "7ed21181e861fb78ba5240d66d1e35573dd1eebc40b61c19a48f975e473f8982"
 },
 "base": {
  "capacitybench/analytic.py": "0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811",
  "capacitybench/generate.py": "f0790222471f5c291179aab4c9f01233a76ad2156cba26b0f9de58e139b544f3",
  "capacitybench/grade.py": "2b44b3dc824cf113e78da5d7e10b95e30ff4b32626165eab273e8d0decea8e4b",
  "capacitybench/schema.py": "98ad612078bf76c998d52db666f2feaaeb0fcb8cdfaa23d49db3490af0d4ac49",
  "capacitybench/search.py": "189e67e0ad544071be180714f0607df56ef7f06a048ec1e2e6a6d218d3af1fe1",
  "capacitybench/sim.py": "82e1fe957b50e216f95b798da9a00092341a3ad3eb2f61f30128b221f9dff567",
  "capacitybench/slots.py": "4b31e861d2e40b8da633c70a6f815d1cf03b2599f8e0b9c2203c6f9badcf2606",
  "capacitybench/traffic.py": "7ed21181e861fb78ba5240d66d1e35573dd1eebc40b61c19a48f975e473f8982"
 }
}
```

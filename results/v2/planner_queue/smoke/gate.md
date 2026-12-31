# Planner queue model gate (spec 09)

Freeze commit `None`; started 2026-12-31T07:25:41Z; base source {'commit': '9c6aab38a122e25f0c91d7b3d36a7c0f5f837fd0', 'analytic_from': 'git show c2b8e36:capacitybench/analytic.py', 'analytic_sha': '0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811'}.
Commits: {'base': '9c6aab38a122e25f0c91d7b3d36a7c0f5f837fd0', 'Q': '9c6aab38a122e25f0c91d7b3d36a7c0f5f837fd0', 'I': '5627877fea746530adbb2809cf395e74e19468b7'}. Timing met: None. Unit I: frozen.

**Decisions: Q reject, I not_tested.**

Generation: 4 of 4 slots accepted in 156.6 s; recipe {'namespace': 'q09smoke', 'seed': 3010, 'trace_role': 'q09smokecheck', 'sample_role': 'q09sample', 'replicates': 4, 'profiles': ['rerank-std', 'rerank-deep'], 'limit': 4, 'generate_call': 'generate_v2.main_slots_v2b + generate.generate', 'sampler': 'tune_v2.sampler_for(None, data/v2/profiles_rebuilt.json)'}.

## confirmatory set, unit Q (|log(sim/pred)| on p95; 311 configs)

- Median error: candidate 0.0520, base 0.1277.
- Largest judged cell worsening: -0.0124 (limit 0.05).
- False-pass rate: candidate 0.027 (4/147; 90% [0.012, 0.059]); base 0.270 (33/122; 90% [0.210, 0.341]).
- False-pass rate in the boundary band: candidate 0.031 (4/129; 90% [0.014, 0.067]); base 0.298 (31/104; 90% [0.230, 0.376]).
- False-fail rate (reported only): candidate 0.091 (15/164; 90% [0.061, 0.135]); base 0.365 (69/189; 90% [0.310, 0.424]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': True, '3_false_pass_no_higher': True}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| rerank-deep/ramp/B1 | 10 | False | 0.0000 | 0.0000 | 0.0000 |
| rerank-deep/ramp/B>1 | 70 | True | 0.0560 | 0.1507 | -0.0947 |
| rerank-deep/steady/B1 | 10 | False | 0.0393 | 0.0428 | -0.0035 |
| rerank-deep/steady/B>1 | 62 | True | 0.0665 | 0.1754 | -0.1089 |
| rerank-std/ramp/B1 | 15 | False | 0.0868 | 0.0966 | -0.0099 |
| rerank-std/ramp/B>1 | 65 | True | 0.0706 | 0.0830 | -0.0124 |
| rerank-std/steady/B1 | 26 | True | 0.0517 | 0.1938 | -0.1421 |
| rerank-std/steady/B>1 | 53 | True | 0.0517 | 0.1053 | -0.0536 |

## confirmatory set, unit I (|sim idle - pred idle| / idle budget; 256 configs)

- Median error: candidate 0.0328, base 0.0355.
- Largest judged cell worsening: 0.0106 (limit 0.05).
- False-pass rate: candidate 0.015 (3/205; 90% [0.006, 0.036]); base 0.000 (0/200; 90% [0.000, 0.013]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': True, '3_false_pass_no_higher': False}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| rerank-deep/ramp/B1 | 10 | False | 0.1125 | 0.0822 | 0.0303 |
| rerank-deep/ramp/B>1 | 62 | True | 0.0601 | 0.0581 | 0.0020 |
| rerank-deep/steady/B1 | 10 | False | 0.0892 | 0.0650 | 0.0242 |
| rerank-deep/steady/B>1 | 50 | True | 0.0051 | 0.0260 | -0.0209 |
| rerank-std/ramp/B1 | 10 | False | 0.0589 | 0.0666 | -0.0076 |
| rerank-std/ramp/B>1 | 50 | True | 0.0384 | 0.0278 | 0.0106 |
| rerank-std/steady/B1 | 30 | True | 0.0020 | 0.0018 | 0.0002 |
| rerank-std/steady/B>1 | 34 | True | 0.0486 | 0.1780 | -0.1294 |

## secondary set, unit Q (|log(sim/pred)| on p95; 120 configs)

- Median error: candidate 0.0863, base 0.1920.
- Largest judged cell worsening: -0.0223 (limit 0.05).
- False-pass rate: candidate 0.071 (4/56; 90% [0.032, 0.150]); base 0.051 (2/39; 90% [0.017, 0.144]).
- False-pass rate in the boundary band: candidate 0.105 (4/38; 90% [0.048, 0.215]); base 0.074 (2/27; 90% [0.025, 0.201]).
- False-fail rate (reported only): candidate 0.297 (19/64; 90% [0.213, 0.397]); base 0.420 (34/81; 90% [0.334, 0.511]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': True, '3_false_pass_no_higher': False}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| dev8-rerank-deep/steady/B1 | 25 | True | 0.0481 | 0.1920 | -0.1439 |
| dev8-rerank-deep/steady/B>1 | 55 | True | 0.1348 | 0.1571 | -0.0223 |
| dev8-rerank-std/steady/B1 | 10 | False | 3.9155 | 3.9182 | -0.0026 |
| dev8-rerank-std/steady/B>1 | 30 | True | 0.3367 | 0.6877 | -0.3510 |

## secondary set, unit I (|sim idle - pred idle| / idle budget; 131 configs)

- Median error: candidate 0.1693, base 0.2545.
- Largest judged cell worsening: 0.2371 (limit 0.05).
- False-pass rate: candidate 0.164 (12/73; 90% [0.105, 0.247]); base 0.068 (4/59; 90% [0.031, 0.143]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': False, '3_false_pass_no_higher': False}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| dev8-rerank-deep/steady/B1 | 33 | True | 0.0012 | 0.0000 | 0.0012 |
| dev8-rerank-deep/steady/B>1 | 38 | True | 0.0934 | 0.1177 | -0.0244 |
| dev8-rerank-std/steady/B1 | 10 | False | 16.1416 | 14.5274 | 1.6142 |
| dev8-rerank-std/steady/B>1 | 50 | True | 0.8657 | 0.6286 | 0.2371 |

## Billed, busy and cold time per cell (container-seconds, medians)

| set | cell | n | sim billed | sim busy | sim cold | base billed | base busy | base cold | Q billed | Q busy | Q cold | I billed | I busy | I cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirmatory | rerank-deep/ramp/B1 | 10 | 2653.6 | 531.3 | 50.0 | 2578.2 | 546.2 | 12.1 | 2578.2 | 546.2 | 12.1 | 2672.0 | 546.0 | 12.2 |
| confirmatory | rerank-deep/ramp/B>1 | 82 | 1178.0 | 221.2 | 31.7 | 1195.8 | 232.5 | 3.5 | 1195.8 | 232.5 | 3.5 | 1200.0 | 228.8 | 5.1 |
| confirmatory | rerank-deep/steady/B1 | 10 | 3430.7 | 1099.5 | 34.4 | 3579.2 | 1096.1 | 16.9 | 3579.2 | 1096.1 | 16.9 | 3678.1 | 1096.8 | 3.6 |
| confirmatory | rerank-deep/steady/B>1 | 62 | 1234.6 | 421.7 | 0.0 | 1200.0 | 425.8 | 0.0 | 1200.0 | 425.8 | 0.0 | 1200.0 | 414.0 | 0.0 |
| confirmatory | rerank-std/ramp/B1 | 15 | 2400.0 | 327.4 | 173.3 | 2400.0 | 335.4 | 65.4 | 2400.0 | 335.4 | 65.4 | 2400.0 | 335.2 | 62.3 |
| confirmatory | rerank-std/ramp/B>1 | 65 | 1797.2 | 327.5 | 8.6 | 1800.0 | 335.4 | 0.0 | 1800.0 | 335.4 | 0.0 | 1800.0 | 332.1 | 0.0 |
| confirmatory | rerank-std/steady/B1 | 30 | 2400.4 | 710.0 | 0.0 | 2400.0 | 715.5 | 0.0 | 2400.0 | 715.5 | 0.0 | 2400.0 | 716.2 | 0.0 |
| confirmatory | rerank-std/steady/B>1 | 53 | 2400.4 | 707.0 | 0.0 | 2400.0 | 488.6 | 0.0 | 2400.0 | 488.6 | 0.0 | 2400.0 | 701.3 | 0.0 |
| secondary | dev8-rerank-deep/steady/B1 | 36 | 2400.4 | 1279.8 | 0.0 | 2400.0 | 1279.4 | 0.0 | 2400.0 | 1279.4 | 0.0 | 2400.0 | 1277.8 | 0.0 |
| secondary | dev8-rerank-deep/steady/B>1 | 55 | 2401.2 | 1165.3 | 0.0 | 2400.0 | 1167.8 | 0.0 | 2400.0 | 1167.8 | 0.0 | 2400.0 | 1101.6 | 0.0 |
| secondary | dev8-rerank-std/steady/B1 | 10 | 4801.3 | 1242.8 | 0.0 | 6445.1 | 1241.1 | 0.0 | 6445.1 | 1241.1 | 0.0 | 6529.8 | 1240.8 | 0.0 |
| secondary | dev8-rerank-std/steady/B>1 | 50 | 1800.7 | 626.3 | 0.0 | 2400.0 | 465.3 | 0.0 | 2400.0 | 465.3 | 0.0 | 2400.0 | 790.2 | 0.0 |

## Diagnostic 1 addition: unit Q's e by wait and serving count band

| set | group | n | median e cand | median e base |
| --- | --- | --- | --- | --- |
| confirmatory | wait0/2-4 | 161 | 0.0517 | 0.0790 |
| confirmatory | wait0/5-8 | 3 | 4.1530 | 4.1373 |
| confirmatory | wait0/9+ | 3 | 0.0856 | 0.0856 |
| confirmatory | windowed/1 | 3 | 0.0014 | 0.7870 |
| confirmatory | windowed/2-4 | 111 | 0.0566 | 0.2904 |
| confirmatory | windowed/5-8 | 21 | 0.0587 | 0.1149 |
| confirmatory | windowed/9+ | 9 | 0.0420 | 0.0420 |
| secondary | wait0/2-4 | 48 | 0.0481 | 0.1571 |
| secondary | wait0/5-8 | 8 | 1.0218 | 0.6558 |
| secondary | wait0/9+ | 3 | 0.0000 | 0.0000 |
| secondary | windowed/1 | 1 | 0.0045 | 0.1493 |
| secondary | windowed/2-4 | 30 | 0.2337 | 0.4345 |
| secondary | windowed/5-8 | 20 | 0.9461 | 0.6744 |
| secondary | windowed/9+ | 8 | 0.0395 | 0.9519 |
| secondary | windowed/none | 2 | 0.0000 | 0.0000 |

## Diagnostic 2 addition: unit Q's e by predicted serving against simulated ready

| set | group | n | median e cand | median e base |
| --- | --- | --- | --- | --- |
| confirmatory | above | 21 | 0.0389 | 0.0856 |
| confirmatory | below | 15 | 0.9175 | 0.5487 |
| confirmatory | equal | 275 | 0.0517 | 0.1053 |
| secondary | above | 20 | 0.1951 | 0.1571 |
| secondary | below | 22 | 1.0545 | 0.9903 |
| secondary | equal | 76 | 0.0485 | 0.1920 |

## Diagnostic 2: predicted serving count against simulated ready count

{'wait0': {'segments': 7385, 'median_pred_over_ready': 1.0, 'share_pred_above_ready': 0.16154366960054165}, 'windowed': {'segments': 5816, 'median_pred_over_ready': 1.0, 'share_pred_above_ready': 0.27114855570839064}}

## Diagnostic 3: v1 tasks (calibrate_v1 grading)

| version | queueing_v2 m=1.0 | queueing_v2 m=1.1 | queueing_v2 m=1.25 | queueing_v2 m=1.5 | queueing_v2 m=2.0 | plan_probe (1.1, delta* 0) |
| --- | --- | --- | --- | --- | --- | --- |
| base | 1.0000 (2/2) | 1.0000 (2/2) | 0.5000 (1/2) | 0.5000 (1/2) | 0.0000 (0/2) | 1.0000 (2/2) |
| Q | 1.0000 (2/2) | 1.0000 (2/2) | 0.5000 (1/2) | 0.5000 (1/2) | 0.0000 (0/2) | 1.0000 (2/2) |
| I | 1.0000 (2/2) | 1.0000 (2/2) | 0.7500 (2/2) | 0.5000 (1/2) | 0.0000 (0/2) | 1.0000 (2/2) |

## Diagnostic 4: queueing_v2 on the secondary set (q09check traces, oracle re-simulated)

| version | mean score | passed |
| --- | --- | --- |
| base | 0.4578 | 1/2 |
| Q | 0.0000 | 0/2 |
| I | 0.5000 | 1/2 |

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

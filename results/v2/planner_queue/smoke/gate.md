# Planner queue model gate (spec 09)

Freeze commit `None`; started 2026-12-31T05:26:32Z; base source {'commit': 'a1011b0eae2c6f17080f12a96e4f58ba63a93d59', 'analytic_from': 'git show c2b8e36:capacitybench/analytic.py', 'analytic_sha': '0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811'}.
Commits: {'base': 'a1011b0eae2c6f17080f12a96e4f58ba63a93d59', 'Q': 'a1011b0eae2c6f17080f12a96e4f58ba63a93d59', 'I': '9b9e611d8a29191e94f8ec2f83ac61ddf70d2177'}. Timing met: None. Unit I: frozen.

**Decisions: Q reject, I not_tested.**

Generation: 4 of 4 slots accepted in 108.8 s; recipe {'namespace': 'q09smoke', 'seed': 3010, 'trace_role': 'q09smokecheck', 'sample_role': 'q09sample', 'replicates': 4, 'profiles': ['rerank-std', 'rerank-deep'], 'limit': 4, 'generate_call': 'generate_v2.main_slots_v2b + generate.generate', 'sampler': 'tune_v2.sampler_for(None, data/v2/profiles_rebuilt.json)'}.

## confirmatory set, unit Q (|log(sim/pred)| on p95; 259 configs)

- Median error: candidate 0.4572, base 0.1719.
- Largest judged cell worsening: 0.6431 (limit 0.05).
- False-pass rate: candidate 0.000 (0/27; 90% [0.000, 0.091]); base 0.254 (33/130; 90% [0.197, 0.321]).
- False-pass rate in the boundary band: candidate 0.000 (0/26; 90% [0.000, 0.094]); base 0.287 (31/108; 90% [0.221, 0.363]).
- False-fail rate (reported only): candidate 0.358 (83/232; 90% [0.308, 0.411]); base 0.101 (13/129; 90% [0.065, 0.153]).
- Criteria: {'1_median_lower': False, '2_no_cell_worse': False, '3_false_pass_no_higher': True}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| rerank-deep/ramp/B1 | 14 | False | 0.5715 | 0.0000 | 0.5715 |
| rerank-deep/ramp/B>1 | 66 | True | 0.2598 | 0.3647 | -0.1049 |
| rerank-deep/steady/B1 | 10 | False | 0.5944 | 0.0428 | 0.5516 |
| rerank-deep/steady/B>1 | 50 | True | 0.2295 | 0.2490 | -0.0195 |
| rerank-std/ramp/B1 | 15 | False | 0.4748 | 0.0966 | 0.3782 |
| rerank-std/ramp/B>1 | 45 | True | 0.2463 | 0.0964 | 0.1500 |
| rerank-std/steady/B1 | 10 | False | 2.4508 | 2.1625 | 0.2883 |
| rerank-std/steady/B>1 | 49 | True | 0.7121 | 0.0690 | 0.6431 |

## confirmatory set, unit I (|sim idle - pred idle| / idle budget; 214 configs)

- Median error: candidate 0.0748, base 0.0979.
- Largest judged cell worsening: 0.0520 (limit 0.05).
- False-pass rate: candidate 0.019 (3/155; 90% [0.008, 0.047]); base 0.000 (0/141; 90% [0.000, 0.019]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': False, '3_false_pass_no_higher': False}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| rerank-deep/ramp/B1 | 31 | True | 0.0504 | 0.1015 | -0.0511 |
| rerank-deep/ramp/B>1 | 46 | True | 0.1138 | 0.0618 | 0.0520 |
| rerank-deep/steady/B1 | 10 | False | 0.0892 | 0.0650 | 0.0242 |
| rerank-deep/steady/B>1 | 47 | True | 0.1078 | 0.1570 | -0.0492 |
| rerank-std/ramp/B1 | 10 | False | 0.0589 | 0.0666 | -0.0076 |
| rerank-std/ramp/B>1 | 30 | True | 0.0148 | 0.0164 | -0.0016 |
| rerank-std/steady/B1 | 10 | False | 1.1557 | 1.3143 | -0.1587 |
| rerank-std/steady/B>1 | 30 | True | 0.0841 | 0.1245 | -0.0404 |

## secondary set, unit Q (|log(sim/pred)| on p95; 100 configs)

- Median error: candidate 0.4941, base 0.2405.
- Largest judged cell worsening: 0.2648 (limit 0.05).
- False-pass rate: candidate 0.000 (0/9; 90% [0.000, 0.231]); base 0.051 (2/39; 90% [0.017, 0.144]).
- False-pass rate in the boundary band: candidate 0.000 (0/5; 90% [0.000, 0.351]); base 0.074 (2/27; 90% [0.025, 0.201]).
- False-fail rate (reported only): candidate 0.505 (46/91; 90% [0.420, 0.590]); base 0.295 (18/61; 90% [0.209, 0.398]).
- Criteria: {'1_median_lower': False, '2_no_cell_worse': False, '3_false_pass_no_higher': True}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| dev8-rerank-deep/steady/B1 | 13 | False | 0.7785 | 0.2113 | 0.5673 |
| dev8-rerank-deep/steady/B>1 | 47 | True | 0.4080 | 0.1432 | 0.2648 |
| dev8-rerank-std/steady/B1 | 10 | False | 3.9364 | 3.9182 | 0.0183 |
| dev8-rerank-std/steady/B>1 | 30 | True | 0.4242 | 0.6877 | -0.2634 |

## secondary set, unit I (|sim idle - pred idle| / idle budget; 100 configs)

- Median error: candidate 0.4098, base 0.5377.
- Largest judged cell worsening: 0.2371 (limit 0.05).
- False-pass rate: candidate 0.240 (12/50; 90% [0.156, 0.351]); base 0.000 (0/28; 90% [0.000, 0.088]).
- Criteria: {'1_median_lower': True, '2_no_cell_worse': False, '3_false_pass_no_higher': False}.

| cell | n | judged | median e cand | median e base | worsening |
| --- | --- | --- | --- | --- | --- |
| dev8-rerank-deep/steady/B1 | 10 | False | 0.2134 | 0.0997 | 0.1138 |
| dev8-rerank-deep/steady/B>1 | 30 | True | 0.0525 | 0.0771 | -0.0246 |
| dev8-rerank-std/steady/B1 | 10 | False | 16.1416 | 14.5274 | 1.6142 |
| dev8-rerank-std/steady/B>1 | 50 | True | 0.8657 | 0.6286 | 0.2371 |

## Billed, busy and cold time per cell (container-seconds, medians)

| set | cell | n | sim billed | sim busy | sim cold | base billed | base busy | base cold | Q billed | Q busy | Q cold | I billed | I busy | I cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirmatory | rerank-deep/ramp/B1 | 31 | 1516.9 | 206.4 | 212.9 | 1691.5 | 212.2 | 216.2 | 1691.5 | 212.2 | 216.2 | 1478.7 | 212.2 | 135.9 |
| confirmatory | rerank-deep/ramp/B>1 | 66 | 1452.7 | 204.8 | 21.3 | 1200.0 | 212.2 | 0.0 | 1200.0 | 212.2 | 0.0 | 1663.3 | 210.6 | 10.2 |
| confirmatory | rerank-deep/steady/B1 | 10 | 3430.7 | 1099.5 | 34.4 | 3579.2 | 1096.1 | 16.9 | 3579.2 | 1096.1 | 16.9 | 3678.1 | 1096.8 | 3.6 |
| confirmatory | rerank-deep/steady/B>1 | 67 | 1537.4 | 427.0 | 0.0 | 2400.0 | 425.8 | 0.0 | 2400.0 | 425.8 | 0.0 | 2095.3 | 425.4 | 0.0 |
| confirmatory | rerank-std/ramp/B1 | 15 | 2400.0 | 327.4 | 173.3 | 2400.0 | 335.4 | 65.4 | 2400.0 | 335.4 | 65.4 | 2400.0 | 335.2 | 62.3 |
| confirmatory | rerank-std/ramp/B>1 | 45 | 1796.4 | 331.5 | 0.0 | 2179.9 | 335.4 | 0.0 | 2179.9 | 335.4 | 0.0 | 2046.5 | 332.8 | 0.0 |
| confirmatory | rerank-std/steady/B1 | 10 | 3977.3 | 665.8 | 46.4 | 6563.1 | 673.2 | 17.5 | 6563.1 | 673.2 | 17.5 | 6297.9 | 673.6 | 17.1 |
| confirmatory | rerank-std/steady/B>1 | 49 | 2400.4 | 707.0 | 0.0 | 2400.0 | 488.6 | 0.0 | 2400.0 | 488.6 | 0.0 | 2400.0 | 701.3 | 0.0 |
| secondary | dev8-rerank-deep/steady/B1 | 13 | 4803.6 | 1168.1 | 0.0 | 4800.0 | 1167.8 | 0.0 | 4800.0 | 1167.8 | 0.0 | 4800.0 | 1168.6 | 0.0 |
| secondary | dev8-rerank-deep/steady/B>1 | 47 | 2401.4 | 1200.4 | 0.0 | 2400.0 | 1167.8 | 0.0 | 2400.0 | 1167.8 | 0.0 | 2400.0 | 1161.6 | 0.0 |
| secondary | dev8-rerank-std/steady/B1 | 10 | 4801.3 | 1242.8 | 0.0 | 6445.1 | 1241.1 | 0.0 | 6445.1 | 1241.1 | 0.0 | 6529.8 | 1240.8 | 0.0 |
| secondary | dev8-rerank-std/steady/B>1 | 50 | 1800.7 | 626.3 | 0.0 | 2400.0 | 465.3 | 0.0 | 2400.0 | 465.3 | 0.0 | 2400.0 | 790.2 | 0.0 |

## Diagnostic 2: predicted serving count against simulated ready count

{'wait0': {'segments': 5434, 'median_pred_over_ready': 1.0, 'share_pred_above_ready': 0.14390872285609127}, 'windowed': {'segments': 5845, 'median_pred_over_ready': 1.0, 'share_pred_above_ready': 0.29957228400342173}}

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
| I | 0.0000 | 0/2 |

## Hashes

```
{
 "I": {
  "capacitybench/analytic.py": "868a433df75ca5d05635c7b3232754b4e4de17ca346a0eaa4884abd1972f9dd1",
  "capacitybench/generate.py": "f0790222471f5c291179aab4c9f01233a76ad2156cba26b0f9de58e139b544f3",
  "capacitybench/grade.py": "2b44b3dc824cf113e78da5d7e10b95e30ff4b32626165eab273e8d0decea8e4b",
  "capacitybench/schema.py": "98ad612078bf76c998d52db666f2feaaeb0fcb8cdfaa23d49db3490af0d4ac49",
  "capacitybench/search.py": "189e67e0ad544071be180714f0607df56ef7f06a048ec1e2e6a6d218d3af1fe1",
  "capacitybench/sim.py": "82e1fe957b50e216f95b798da9a00092341a3ad3eb2f61f30128b221f9dff567",
  "capacitybench/slots.py": "4b31e861d2e40b8da633c70a6f815d1cf03b2599f8e0b9c2203c6f9badcf2606",
  "capacitybench/traffic.py": "7ed21181e861fb78ba5240d66d1e35573dd1eebc40b61c19a48f975e473f8982"
 },
 "Q": {
  "capacitybench/analytic.py": "c64d8d36a91b1edd978c3b733be276a7b269c3b2fa0fa0121dbdf036e7748294",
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

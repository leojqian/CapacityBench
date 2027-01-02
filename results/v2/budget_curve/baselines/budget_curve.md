# Budget curve (spec 13; exploratory, descriptive, no test)

Tasks: 129 (all of --tasks). Mean score with a slot-cluster 95% t interval. B = 0 is `oneshot` (no load_test tool, different prompt), shown for reference only.

| series | mode | B | n tasks | mean [95% CI] |
|---|---|---|---|---|
| baseline:constant | n/a | 1 | 129 | 0.092 [0.036, 0.148] |
| baseline:constant | n/a | 2 | 129 | 0.092 [0.036, 0.148] |
| baseline:constant | n/a | 4 | 129 | 0.092 [0.036, 0.148] |
| baseline:constant | n/a | 8 | 129 | 0.092 [0.036, 0.148] |
| baseline:constant | n/a | 16 | 129 | 0.092 [0.036, 0.148] |
| baseline:dev_exhaustive | n/a | 1 | 129 | 0.587 [0.493, 0.681] |
| baseline:dev_exhaustive | n/a | 2 | 129 | 0.587 [0.493, 0.681] |
| baseline:dev_exhaustive | n/a | 4 | 129 | 0.587 [0.493, 0.681] |
| baseline:dev_exhaustive | n/a | 8 | 129 | 0.587 [0.493, 0.681] |
| baseline:dev_exhaustive | n/a | 16 | 129 | 0.587 [0.493, 0.681] |
| baseline:fixed_template | n/a | 1 | 129 | 0.229 [0.134, 0.325] |
| baseline:fixed_template | n/a | 2 | 129 | 0.229 [0.134, 0.325] |
| baseline:fixed_template | n/a | 4 | 129 | 0.229 [0.134, 0.325] |
| baseline:fixed_template | n/a | 8 | 129 | 0.229 [0.134, 0.325] |
| baseline:fixed_template | n/a | 16 | 129 | 0.229 [0.134, 0.325] |
| baseline:gpbo | n/a | 1 | 129 | 0.082 [0.043, 0.120] |
| baseline:gpbo | n/a | 2 | 129 | 0.105 [0.068, 0.141] |
| baseline:gpbo | n/a | 4 | 129 | 0.150 [0.108, 0.193] |
| baseline:gpbo | n/a | 8 | 129 | 0.222 [0.180, 0.265] |
| baseline:gpbo | n/a | 16 | 129 | 0.260 [0.209, 0.311] |
| baseline:local | n/a | 1 | 129 | 0.082 [0.043, 0.120] |
| baseline:local | n/a | 2 | 129 | 0.096 [0.048, 0.144] |
| baseline:local | n/a | 4 | 129 | 0.107 [0.059, 0.156] |
| baseline:local | n/a | 8 | 129 | 0.160 [0.105, 0.215] |
| baseline:local | n/a | 16 | 129 | 0.192 [0.130, 0.254] |
| baseline:local_rs | n/a | 1 | 129 | 0.040 [0.030, 0.051] |
| baseline:local_rs | n/a | 2 | 129 | 0.054 [0.042, 0.066] |
| baseline:local_rs | n/a | 4 | 129 | 0.076 [0.060, 0.092] |
| baseline:local_rs | n/a | 8 | 129 | 0.092 [0.071, 0.113] |
| baseline:local_rs | n/a | 16 | 129 | 0.130 [0.102, 0.157] |
| baseline:plan_probe | n/a | 1 | 129 | 0.364 [0.277, 0.452] |
| baseline:plan_probe | n/a | 2 | 129 | 0.452 [0.365, 0.539] |
| baseline:plan_probe | n/a | 4 | 129 | 0.488 [0.400, 0.577] |
| baseline:plan_probe | n/a | 8 | 129 | 0.511 [0.419, 0.604] |
| baseline:plan_probe | n/a | 16 | 129 | 0.504 [0.418, 0.590] |
| baseline:queueing | n/a | 1 | 129 | 0.203 [0.134, 0.272] |
| baseline:queueing | n/a | 2 | 129 | 0.203 [0.134, 0.272] |
| baseline:queueing | n/a | 4 | 129 | 0.203 [0.134, 0.272] |
| baseline:queueing | n/a | 8 | 129 | 0.203 [0.134, 0.272] |
| baseline:queueing | n/a | 16 | 129 | 0.203 [0.134, 0.272] |
| baseline:queueing_v2 | n/a | 1 | 129 | 0.364 [0.277, 0.452] |
| baseline:queueing_v2 | n/a | 2 | 129 | 0.364 [0.277, 0.452] |
| baseline:queueing_v2 | n/a | 4 | 129 | 0.364 [0.277, 0.452] |
| baseline:queueing_v2 | n/a | 8 | 129 | 0.364 [0.277, 0.452] |
| baseline:queueing_v2 | n/a | 16 | 129 | 0.364 [0.277, 0.452] |
| baseline:random | n/a | 1 | 129 | 0.035 [0.025, 0.045] |
| baseline:random | n/a | 2 | 129 | 0.069 [0.052, 0.086] |
| baseline:random | n/a | 4 | 129 | 0.122 [0.098, 0.146] |
| baseline:random | n/a | 8 | 129 | 0.199 [0.171, 0.226] |
| baseline:random | n/a | 16 | 129 | 0.314 [0.277, 0.351] |
| baseline:reference_rule | n/a | 1 | 129 | 0.021 [-0.001, 0.044] |
| baseline:reference_rule | n/a | 2 | 129 | 0.021 [-0.001, 0.044] |
| baseline:reference_rule | n/a | 4 | 129 | 0.021 [-0.001, 0.044] |
| baseline:reference_rule | n/a | 8 | 129 | 0.021 [-0.001, 0.044] |
| baseline:reference_rule | n/a | 16 | 129 | 0.021 [-0.001, 0.044] |
| baseline:sibling | n/a | 1 | 125 | 0.360 [0.268, 0.452] |
| baseline:sibling | n/a | 2 | 125 | 0.360 [0.268, 0.452] |
| baseline:sibling | n/a | 4 | 125 | 0.360 [0.268, 0.452] |
| baseline:sibling | n/a | 8 | 125 | 0.360 [0.268, 0.452] |
| baseline:sibling | n/a | 16 | 125 | 0.360 [0.268, 0.452] |
| baseline:template_probe | n/a | 1 | 129 | 0.141 [0.077, 0.204] |
| baseline:template_probe | n/a | 2 | 129 | 0.313 [0.219, 0.407] |
| baseline:template_probe | n/a | 4 | 129 | 0.548 [0.453, 0.642] |
| baseline:template_probe | n/a | 8 | 129 | 0.525 [0.442, 0.607] |
| baseline:template_probe | n/a | 16 | 129 | 0.525 [0.442, 0.607] |
| baseline:template_probe_long | n/a | 1 | 129 | 0.180 [0.116, 0.244] |
| baseline:template_probe_long | n/a | 2 | 129 | 0.295 [0.204, 0.387] |
| baseline:template_probe_long | n/a | 4 | 129 | 0.518 [0.425, 0.612] |
| baseline:template_probe_long | n/a | 8 | 129 | 0.504 [0.419, 0.589] |
| baseline:template_probe_long | n/a | 16 | 129 | 0.504 [0.419, 0.589] |
| baseline:tpe | n/a | 1 | 129 | 0.031 [0.019, 0.043] |
| baseline:tpe | n/a | 2 | 129 | 0.073 [0.055, 0.090] |
| baseline:tpe | n/a | 4 | 129 | 0.123 [0.101, 0.145] |
| baseline:tpe | n/a | 8 | 129 | 0.203 [0.174, 0.232] |
| baseline:tpe | n/a | 16 | 129 | 0.308 [0.267, 0.348] |
| baseline:tpe_warm | n/a | 1 | 129 | 0.082 [0.043, 0.120] |
| baseline:tpe_warm | n/a | 2 | 129 | 0.104 [0.067, 0.141] |
| baseline:tpe_warm | n/a | 4 | 129 | 0.143 [0.105, 0.180] |
| baseline:tpe_warm | n/a | 8 | 129 | 0.218 [0.183, 0.254] |
| baseline:tpe_warm | n/a | 16 | 129 | 0.301 [0.261, 0.340] |

| series | mode | max B vs prev | diff [95% CI] | flag |
|---|---|---|---|---|
| baseline:constant | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:dev_exhaustive | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:fixed_template | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:gpbo | n/a | 16 vs 8 | +0.038 [+0.013, +0.063] | still rising at max B (lower bound) |
| baseline:local | n/a | 16 vs 8 | +0.032 [-0.009, +0.074] | still rising at max B (lower bound) |
| baseline:local_rs | n/a | 16 vs 8 | +0.038 [+0.024, +0.052] | still rising at max B (lower bound) |
| baseline:plan_probe | n/a | 16 vs 8 | -0.008 [-0.050, +0.035] | not rising at max B |
| baseline:queueing | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:queueing_v2 | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:random | n/a | 16 vs 8 | +0.115 [+0.089, +0.142] | still rising at max B (lower bound) |
| baseline:reference_rule | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:sibling | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:template_probe | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:template_probe_long | n/a | 16 vs 8 | +0.000 [+0.000, +0.000] | not rising at max B |
| baseline:tpe | n/a | 16 vs 8 | +0.105 [+0.083, +0.126] | still rising at max B (lower bound) |
| baseline:tpe_warm | n/a | 16 vs 8 | +0.082 [+0.063, +0.101] | still rising at max B (lower bound) |

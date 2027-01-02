# Oracle structure (129 tasks, near-optimal = within 1% of oracle cost, passes >= 4/5 oracle seeds)

## Pinned knobs

| knob | pinned in | share | modal pinned value | modal share |
|---|---|---|---|---|
| gpu | 126/129 | 98% | A10 | 39% |
| max_batch_size | 65/129 | 50% | 4 | 26% |
| wait_ms | 102/129 | 79% | 0 | 79% |
| min_containers | 58/129 | 45% | 1 | 24% |
| buffer_containers | 84/129 | 65% | 0 | 45% |
| max_containers | 23/129 | 18% | 4 | 15% |
| scaledown_window_s | 56/129 | 43% | 10 | 20% |

## GPUs appearing in any near-optimal config

| GPU | tasks | share |
|---|---|---|
| A10 | 52/129 | 40% |
| A100-40GB | 38/129 | 29% |
| L4 | 4/129 | 3% |
| L40S | 38/129 | 29% |
| T4 | 0/129 | 0% |

Median near-optimal set size: 16

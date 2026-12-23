# Oracle structure (24 tasks, near-optimal = within 1% of oracle cost, passes >= 4/5 oracle seeds)

## Pinned knobs

| knob | pinned in | share | modal pinned value | modal share |
|---|---|---|---|---|
| gpu | 24/24 | 100% | L4 | 58% |
| max_batch_size | 10/24 | 42% | 32 | 29% |
| wait_ms | 17/24 | 71% | 0 | 71% |
| min_containers | 14/24 | 58% | 1 | 50% |
| buffer_containers | 12/24 | 50% | 0 | 46% |
| max_containers | 2/24 | 8% | 4 | 8% |
| scaledown_window_s | 6/24 | 25% | 10 | 21% |

## GPUs appearing in any near-optimal config

| GPU | tasks | share |
|---|---|---|
| A100-40GB | 10/24 | 42% |
| L4 | 14/24 | 58% |
| T4 | 0/24 | 0% |

Median near-optimal set size: 27

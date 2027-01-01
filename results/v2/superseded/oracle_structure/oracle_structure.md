# Oracle structure (96 tasks, near-optimal = within 1% of oracle cost, passes >= 4/5 oracle seeds)

## Pinned knobs

| knob | pinned in | share | modal pinned value | modal share |
|---|---|---|---|---|
| gpu | 96/96 | 100% | L4 | 65% |
| max_batch_size | 42/96 | 44% | 32 | 36% |
| wait_ms | 68/96 | 71% | 0 | 69% |
| min_containers | 57/96 | 59% | 1 | 52% |
| buffer_containers | 76/96 | 79% | 0 | 71% |
| max_containers | 1/96 | 1% | 4 | 1% |
| scaledown_window_s | 21/96 | 22% | 10 | 16% |

## GPUs appearing in any near-optimal config

| GPU | tasks | share |
|---|---|---|
| A100-40GB | 32/96 | 33% |
| L4 | 62/96 | 65% |
| T4 | 2/96 | 2% |

Median near-optimal set size: 18

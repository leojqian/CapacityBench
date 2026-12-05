# Per-setting loss attribution

Each answer scoring below 1 (failing, or passing but inefficient) was re-graded on the held-out seeds with one knob at a time set to the oracle's value. A knob's recovery is new score minus old score. The best knob is the one with the largest positive recovery; "none" means no single swap raised the score. Mean recovery counts "none" answers as 0.

| model | mode | attributed | gpu | max_batch_size | wait_ms | min_containers | buffer_containers | max_containers | scaledown_window_s | none | mean best recovery | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-haiku-5-5 | loadtest | 51 | 0% | 16% | 10% | 6% | 10% | 8% | 2% | 49% | 0.1687 | 0 |
| anthropic/claude-haiku-5-5 | oneshot | 54 | 2% | 44% | 6% | 0% | 9% | 2% | 2% | 35% | 0.3512 | 6 |
| anthropic/claude-opus-5-5 | loadtest | 31 | 0% | 19% | 6% | 10% | 0% | 3% | 6% | 55% | 0.1012 | 0 |
| anthropic/claude-opus-5-5 | oneshot | 30 | 0% | 17% | 0% | 17% | 13% | 0% | 0% | 53% | 0.1808 | 0 |
| anthropic/claude-sonnet-5-5 (post-freeze) | oneshot | 40 | 0% | 30% | 0% | 5% | 10% | 0% | 2% | 52% | 0.2821 | 2 |
| openai-api/cbgptoss/gpt-oss-20b | loadtest | 49 | 0% | 0% | 2% | 16% | 2% | 0% | 2% | 78% | 0.1537 | 5 |
| openai-api/cbgptoss/gpt-oss-20b | oneshot | 48 | 10% | 12% | 4% | 6% | 4% | 2% | 6% | 54% | 0.3533 | 22 |
| openai-api/cbqwen/qwen3-30b-a3b | loadtest | 57 | 2% | 0% | 7% | 9% | 9% | 0% | 14% | 60% | 0.2321 | 5 |
| openai-api/cbqwen/qwen3-30b-a3b | oneshot | 72 | 0% | 0% | 39% | 0% | 4% | 0% | 3% | 54% | 0.3811 | 0 |

Shares are of attributed answers. `invalid` counts answers not attributed (no submission, unparseable, off-grid).

Sanity check: re-graded base score differed from the logged score for 0 of 646 answers. Incomplete logs excluded: anthropic/claude-sonnet-5-5 loadtest (started).

## Reading the table

- In every model and mode except haiku oneshot, the largest single bucket is "none" (49% to 78%): setting any one knob to the oracle's value does not raise the score, so most losses need two or more knobs changed together. For haiku oneshot, `max_batch_size` (44%) is larger than none (35%).
- Where one knob does explain a loss, `max_batch_size` leads for the Anthropic models (haiku oneshot 44%, haiku loadtest 16%, opus 17% oneshot and 19% loadtest, sonnet oneshot 30%) and `wait_ms` leads for qwen3-30b-a3b oneshot (39%).
- `min_containers` is the top single knob for 16% of gpt-oss loadtest losses; `scaledown_window_s` is largest for qwen loadtest (14%).
- The `gpu` knob is almost never the best single fix (at most 10%, gpt-oss oneshot).
- Mean recovery from the best single knob is higher in oneshot (0.18 to 0.38) than in loadtest (0.10 to 0.23) for each pre-registered model.

Post-freeze rows (claude-sonnet-5-5) are outside the pre-registered comparison; its loadtest log was still running and is excluded.

# Per-setting loss attribution

Each answer scoring below 1 (failing, or passing but inefficient) was re-graded on the held-out seeds with one knob at a time set to the oracle's value. A knob's recovery is new score minus old score. The best knob is the one with the largest positive recovery; "none" means no single swap raised the score. Mean recovery counts "none" answers as 0.

| model | mode | attributed | gpu | max_batch_size | wait_ms | min_containers | buffer_containers | max_containers | scaledown_window_s | none | mean best recovery | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-haiku-5-5 | loadtest | 51 | 0% | 16% | 10% | 6% | 10% | 8% | 2% | 49% | 0.1687 | 0 |
| anthropic/claude-haiku-5-5 | oneshot | 54 | 2% | 44% | 6% | 0% | 9% | 2% | 2% | 35% | 0.3512 | 6 |
| anthropic/claude-opus-5-5 | loadtest | 31 | 0% | 19% | 6% | 10% | 0% | 3% | 6% | 55% | 0.1012 | 0 |
| anthropic/claude-opus-5-5 | oneshot | 30 | 0% | 17% | 0% | 17% | 13% | 0% | 0% | 53% | 0.1808 | 0 |
| anthropic/claude-sonnet-5-5 (post-freeze) | loadtest | 31 | 0% | 16% | 10% | 19% | 6% | 3% | 0% | 45% | 0.2217 | 0 |
| anthropic/claude-sonnet-5-5 (post-freeze) | oneshot | 40 | 0% | 30% | 0% | 5% | 10% | 0% | 2% | 52% | 0.2821 | 2 |
| openai-api/cbgptoss/gpt-oss-20b | loadtest | 49 | 0% | 0% | 2% | 16% | 2% | 0% | 2% | 78% | 0.1537 | 5 |
| openai-api/cbgptoss/gpt-oss-20b | oneshot | 48 | 10% | 12% | 4% | 6% | 4% | 2% | 6% | 54% | 0.3533 | 22 |
| openai-api/cbqwen/qwen3-30b-a3b | loadtest | 57 | 2% | 0% | 7% | 9% | 9% | 0% | 14% | 60% | 0.2321 | 7 |
| openai-api/cbqwen/qwen3-30b-a3b | oneshot | 72 | 0% | 0% | 39% | 0% | 4% | 0% | 3% | 54% | 0.3811 | 0 |

Shares are of attributed answers. `invalid` counts answers not attributed (errored/unscored sample, no submission, unparseable, off-grid, min>max, other); causes are in attribution_summary.csv.

## Reading the table (generated from the numbers above)

- anthropic/claude-haiku-5-5 loadtest: of 51 attributed answers, no single knob fixes 49%; the most frequent best single knob is max_batch_size (16%); mean best-knob recovery 0.169.
- anthropic/claude-haiku-5-5 oneshot: of 54 attributed answers, no single knob fixes 35%; the most frequent best single knob is max_batch_size (44%); mean best-knob recovery 0.351.
- anthropic/claude-opus-5-5 loadtest: of 31 attributed answers, no single knob fixes 55%; the most frequent best single knob is max_batch_size (19%); mean best-knob recovery 0.101.
- anthropic/claude-opus-5-5 oneshot: of 30 attributed answers, no single knob fixes 53%; the most frequent best single knob is max_batch_size (17%); mean best-knob recovery 0.181.
- anthropic/claude-sonnet-5-5 (post-freeze) loadtest: of 31 attributed answers, no single knob fixes 45%; the most frequent best single knob is min_containers (19%); mean best-knob recovery 0.222.
- anthropic/claude-sonnet-5-5 (post-freeze) oneshot: of 40 attributed answers, no single knob fixes 52%; the most frequent best single knob is max_batch_size (30%); mean best-knob recovery 0.282.
- openai-api/cbgptoss/gpt-oss-20b loadtest: of 49 attributed answers, no single knob fixes 78%; the most frequent best single knob is min_containers (16%); mean best-knob recovery 0.154.
- openai-api/cbgptoss/gpt-oss-20b oneshot: of 48 attributed answers, no single knob fixes 54%; the most frequent best single knob is max_batch_size (12%); mean best-knob recovery 0.353.
- openai-api/cbqwen/qwen3-30b-a3b loadtest: of 57 attributed answers, no single knob fixes 60%; the most frequent best single knob is scaledown_window_s (14%); mean best-knob recovery 0.232.
- openai-api/cbqwen/qwen3-30b-a3b oneshot: of 72 attributed answers, no single knob fixes 54%; the most frequent best single knob is wait_ms (39%); mean best-knob recovery 0.381.

Sanity check: re-graded base score differed from the logged score for 0 of 720 answers.

# Latency slack, v1 rehearsal (rehearsal, not a result)

Pipeline check on the v1 scored-run logs. Slack = largest overhead in 0, 15, 30, 45, 60, 90 ms (added to every batch latency, targets unchanged) up to which the answer still passes on >= 4 of 5 held-out traces; answers that did not pass at 0 have no slack. These numbers must not be cited as evidence for V1.

| model | mode | answers with slack | Spearman(efficiency, slack_ms) |
|---|---|---|---|
| claude-haiku-5-5 | loadtest | 51 | 0.113157 |
| claude-haiku-5-5 | oneshot | 36 | 0.0450799 |
| claude-opus-5-5 | loadtest | 67 | 0.407557 |
| claude-opus-5-5 | oneshot | 68 | 0.448771 |
| gpt-oss-20b | loadtest | 39 | -0.121267 |
| gpt-oss-20b | oneshot | 11 | -0.235211 |
| qwen3-30b-a3b | loadtest | 27 | -0.400101 |
| qwen3-30b-a3b | oneshot | 4 | 0.777778 |

Logs: `/Users/leoqian/projects/dridteam/.claude/worktrees/impl/logs`. Wall time 34 s. Per-answer rows are in `slack.csv`.

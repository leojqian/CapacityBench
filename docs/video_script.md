# CapacityBench: 2-3 Minute Video Script

## 0:00-0:25: The claim

"CapacityBench is an eval for AI agents that configure serverless inference services. The task is to choose a GPU, batching settings, container limits, and scale-down behavior. The agent gets latency, throughput, and idle-spend targets, plus traffic it has not seen before. It must meet those targets at the lowest cost."

Show: a task summary with GPU, traffic, targets, and the six deployment knobs. Do not show held-out traffic or the oracle config.

## 0:25-0:55: One burst task

"A burst changes the problem. A fleet that is too small misses p95 latency. A fleet that is too large wastes money even if it passes. CapacityBench scores both the pass and the cost."

Show: `[PENDING: insert the actual full-run burst task and answer chosen by one model]`.

If the core owner provides a clear example, show:
- the traffic burst
- the under-provisioned or over-provisioned answer
- p95, served fraction, idle spend, and cost
- the oracle answer and score

Do not invent or approximate a result in the recording.

## 0:55-1:35: Results

"We run the models in two modes: one-shot answers and load-test mode. Held-out seeds decide the final score."

Show: `[PENDING: results/summary.csv model x mode chart]`.

Narrate only values available from the real run. If the chart is not ready, describe the outcome as pending rather than showing a placeholder as a result.

## 1:35-2:10: Why the grader is trustworthy

"The score is not an LLM judging another model. It is deterministic simulator code with fixed traffic fingerprints."

Show the four checks:
- Erlang C probability of waiting: 0.598 simulated, 0.596 exact
- M/D/1 mean latency: 302 ms simulated, 300 ms exact
- pruned oracle equals exhaustive search
- 0 lower-bound violations in 1,178 passing configurations

## 2:10-2:35: Reproducibility

"The task set and grader are frozen at `frozen-v1`. The rerun command is:"

On screen:

```bash
bash scripts/run_all.sh && python analysis/report.py logs/
```

Then:

"The task SHA-256 is recorded in the README, and the grader refuses to score if held-out traffic does not match."

## 2:35-2:45: Close

"CapacityBench measures whether agents can make cloud systems that are both fast enough and cheap enough, not just systems that work."

# CapacityBench: video guide (about 1:55, limit 2:00)

Screen recording of https://capacitybench.vercel.app with voice-over, then GitHub and a terminal. Read at a calm pace (about 150 words per minute). Every number below is from `results/` or the site's own data; don't change them.

## Before you record
- Open the site in a clean browser window and zoom to about 125% so the text is readable.
- Click **Reset experiment** so the "8 tests remaining" counter is full.
- Pre-record a terminal running `bash scripts/reproduce.sh` until it prints `REPRODUCED` (about 50 s; speed it up in the edit).
- Record each beat as its own clip. Stitch them, and check the total is under 2:00.

## Beat 1. Hook (0:00–0:13)
**Show:** the top of the site.
**Do:** nothing.
**Say:** "We asked AI models to set up a GPU deployment for traffic they'd never seen, at the lowest cost. We expected them to overspend. Instead, they mostly fail, and the open-weight models say they'll pass when they won't."

## Beat 2. The task and the job (0:13–0:52)
**Show:** the interactive simulator.
**Do:** set **Traffic pattern** to **Burst** and **Endpoint profile** to **Reranker · large**. Point at the three targets.
**Say:** "Here's one task: a reranker that sits idle, then gets bursts. The targets: p95 under 895 milliseconds, 99.5% of requests served, and idle spend under 13 cents. The agent picks the GPU, batching and scaling."

**Do:** **GPU** T4, **Batch size** 4, **Warm containers** 0, **Scaling preset** Lean, then **Run load test**.
**Say:** "Too small: requests time out."

**Do:** **GPU** L4, **Batch size** 32, **Warm containers** 1, **Scaling preset** Patient, then **Run load test**.
**Say:** "Too much: latency is fine, but idle containers blow the budget."

**Do:** keep L4, 32, 1 and switch the preset to **Lean**. Click **Run load test**, then **Evaluate configuration**.
**Say:** "Just right: one warm L4. It passes on five traces it never saw, at the cheapest cost, so it scores 1.0. Only 12 of these 144 settings pass. Finding them is the agent's job."

## Beat 3. Results (0:52–1:17)
**Show:** the **Model results** section. Flip **Evaluation mode** between one-shot and 8 load tests.
**Say:** "Planning from the spec alone, Claude Opus scores 0.91 and Haiku 0.42. The open-weight models score 0.12 and 0.02, close to random guessing. With eight load tests, the weaker models climb: gpt-oss-20b goes from 0.12 to 0.47. Opus doesn't need them. And the open-weight models overclaim: most configs they said would pass, failed."

## Beat 4. Why trust the grader (1:17–1:35)
**Show:** the **Method** section.
**Say:** "Grading is pure code, with no LLM. The simulator matches queueing theory, and a test checks the optimum against exhaustive search. A one-trace check on real Modal matched 11 of 12 verdicts."

## Beat 5. Limits (1:35–1:45)
**Show:** the **Post-hoc sensitivity** note under the results.
**Say:** "The limits: our latency scale is synthetic. With slower batches, Opus's lead over Haiku is no longer detectable. That's inconclusive, not a reversal."

## Beat 6. Reproduce (1:45–1:55)
**Show:** the GitHub README (https://github.com/leojqian/CapacityBench), then the terminal clip ending in `REPRODUCED`.
**Say:** "Everything is on GitHub. One command reproduces our results."

## Numbers used, and where they come from
- Demo task `burst-rerank-large-t0.8-a1` (`website/dist/demo-data.json`): T4 · 4 · 0 · Lean serves 86% on the load test and fails held-out; L4 · 32 · 1 · Patient meets latency but spends $0.19 idle against a $0.134 budget; L4 · 32 · 1 · Lean passes 5 of 5 held-out traces, score 1.000; 12 of 144 demo settings pass.
- Scores, one-shot: Opus 0.909, Haiku 0.424, gpt-oss-20b 0.120, Qwen3-30B 0.023; random baseline 0.020. gpt-oss-20b with load tests: 0.474 (`results/summary.csv`).
- Overclaiming, one-shot: 85% (gpt-oss-20b) and 94% (Qwen3-30B) of predicted passes failed.
- Real-Modal check: 11 of 12 per-target verdicts matched (`results/calibration.md`). Sensitivity: `results/sensitivity/`.

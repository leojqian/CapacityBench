# CapacityBench: video script

**Total time: 1:52** (six beats; the form's limit is 2:00).

Three speakers: **P1** (simulator, oracle, real-Modal check), **P2** (tasks, grader, write-up), **P3** (runs and analysis). Every beat is timed at or below 160 words per minute; read at a calm pace. Every number is from `results/` or the thesis (A6, A8, A9); don't change them while reading.

---

## Beat 1. Headline (0:00–0:14), P2

**On screen:** title slide. "CapacityBench: do AI agents buy the cheapest GPU capacity that meets the SLO?" Below it: "Systems track (Modal), Frontier AI Evals Hackathon, Cornell."

**P2:** Infrastructure benchmarks check whether a service works. The costly mistakes are services sized wrong. CapacityBench asks whether AI agents can configure a Modal deployment that meets its targets on unseen traffic at the lowest cost.

---

## Beat 2. One task (0:14–0:34), P2

**On screen:** the task card for `burst-rerank-large-t0.6-a1` (near-zero traffic with two bursts of about 101 requests per second; p95 ≤ 593.9 ms; idle spend ≤ $0.28). Below it, two configs side by side:

| | Oracle | One Qwen3-30B answer |
|---|---|---|
| GPU, batch, wait | L4, 32, 20 ms | L4, 16, 50 ms |
| warm / buffer / cap | 1 / 0 / 4 | 2 / 2 / 16 |
| scale-down window | 10 s | 60 s |
| result | passes, score 1.0 | passes at about 3.5× the cost, score 0.29 |

Footer: `score = passed × min(1, oracle cost ÷ agent cost)`

**P2:** One task: a reranker that idles, then gets two bursts of a hundred requests a second. The cheapest passing config: one warm L4, no buffer. One open-weight model kept two warm containers, two buffer containers and a sixty-second window. It passed, at three and a half times the cost: score 0.29.

---

## Beat 3. Results (0:34–0:58), P3

**On screen:** `results/fig_score_by_model.png`, full screen. Caption: "Pre-registered run at `frozen-v1`: 4 models × 2 modes × 24 tasks × 3 epochs, under the stated service model."

**P3:** Under the stated service model, planning from the spec alone, Opus scores 0.91, near the ceiling; Haiku 0.42, gpt-oss-20b 0.12 and Qwen 0.02. Opus minus Haiku, our pre-registered comparison, has a confidence interval above zero in both modes. Load tests lift the weaker models, not Opus. And in one-shot, open-weight models overclaim: most of their predicted passes fail.

---

## Beat 4. Why trust the grader (0:58–1:24), P1

**On screen:** a checklist slide.
- Deterministic simulator, no LLM in grading
- Erlang C, 4 containers: P(wait) 0.598 vs 0.596; M/D/1: 302 vs 300 ms
- Exact oracle on the grid: pruned search equals exhaustive search (unit test)
- `report.py` on the committed logs reproduces the results CSVs byte for byte
- Checked against real Modal (a consistency check: one trace, one run, 4 configs on CPU sleep containers, so GPU speed is not tested): 11 of 12 per-target verdicts matched; the p95-boundary config disagreed on p95; 3 of the 4 overall matches are idle-spend fails; the oracle's real p95 margin was 6%

**P1:** The grader is a deterministic simulator, with no LLM. It matches queueing theory, including Erlang C. The oracle is exact on the grid, checked against exhaustive search. Re-running our report on the committed logs reproduces our results files byte for byte. A consistency check against real Modal, one trace, one run, on CPU containers that sleep, matched 11 of 12 per-target verdicts; the p95-boundary one did not.

---

## Beat 5. Limits (1:24–1:44), P1

**On screen:** "What we don't claim." Three lines: "Synthetic latency scale: we measure planning against a stated model, not performance on real Modal" · "Post hoc, with every batch 45 or 90 ms slower and targets raised to match: Opus's lead over Haiku is no longer detectable (inconclusive, 15 or 8 tasks)" · "The real-Modal check was one trace, one run".

**P1:** The limits: our latency scale is synthetic, so we measure planning against a stated model. In a post hoc check with every batch 45 or 90 milliseconds slower, Opus's lead over Haiku was no longer detectable. That is inconclusive, not a reversal. And the Modal check was one trace.

---

## Beat 6. Reproduce it (1:44–1:52), P3

**On screen:** a terminal showing `bash scripts/reproduce.sh`, then the repo URL, https://github.com/leojqian/CapacityBench.

**P3:** To reproduce our results files, run one command: scripts, reproduce dot s h. It needs no API keys.

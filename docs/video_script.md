# CapacityBench: video script (about 2:45)

Three speakers: **P1** (simulator, oracle, real-Modal check), **P2** (tasks, grader, write-up), **P3** (runs and analysis). The running order follows plan Task 8: claim → one burst task → results chart → grader trust → re-run, with a short limits beat added before the re-run so the video does not overclaim. Every beat is timed at or below 160 words per minute; read at a calm pace. Every number is from `results/` or the thesis (A6, A8, A9); don't change them while reading.

---

## Beat 1. The claim (0:00–0:25), P2

**On screen:** title slide. "CapacityBench: do AI agents buy the cheapest GPU capacity that meets the SLO?" Below it: "Systems track (Modal), Frontier AI Evals Hackathon, Cornell."

**P2:** Infrastructure benchmarks check whether a service works. In production, the expensive mistakes are services that work but are sized wrong: idle GPUs you keep paying for, or a latency target missed in a burst. CapacityBench asks whether AI agents can pick a Modal deployment, with Modal's real settings, that meets its targets on traffic they have never seen, at the lowest cost.

---

## Beat 2. One task (0:25–0:55), P2

**On screen:** the task card for `burst-rerank-large-t0.6-a1` (near-zero traffic with two bursts of about 101 requests per second; p95 ≤ 593.9 ms; idle spend ≤ $0.28). Below it, two configs side by side:

| | Oracle | One Qwen3-30B answer |
|---|---|---|
| GPU, batch, wait | L4, 32, 20 ms | L4, 16, 50 ms |
| warm / buffer / cap | 1 / 0 / 4 | 2 / 2 / 16 |
| scale-down window | 10 s | 60 s |
| result | passes, score 1.0 | passes at about 3.5× the cost, score 0.29 |

Footer: `score = passed × min(1, oracle cost ÷ agent cost)`

**P2:** Here is one task. A reranker sits almost idle, then gets two bursts of about a hundred requests a second. p95 must stay under 594 milliseconds. The cheapest config that passes is one warm L4, batch 32, no buffer, scale down after ten seconds. One open-weight model kept two warm containers, two buffer containers and a sixty-second window. It passed, but paid about three and a half times as much. Score: 0.29.

---

## Beat 3. Results (0:55–1:30), P3

**On screen:** `results/fig_score_by_model.png`, full screen. Caption: "Pre-registered run at `frozen-v1`: 4 models × 2 modes × 24 tasks × 3 epochs, under the stated service model."

**P3:** We froze the tasks, the grader and our hypotheses, then ran four models in two modes. Under the stated service model, planning from the spec alone, Opus scores 0.91, Haiku 0.42, gpt-oss-20b 0.12, and Qwen3-30B 0.02. Our pre-registered comparison, Opus minus Haiku, is plus 0.49 in one-shot and plus 0.26 with load tests; both intervals exclude zero. Eight load tests lift the weaker models by 0.20 to 0.35, but not Opus. And weaker models overclaim: in one-shot, 85 percent of gpt-oss-20b's predicted passes failed. For Opus, 6 percent.

---

## Beat 4. Why trust the grader (1:30–2:10), P1

**On screen:** a checklist slide.
- No LLM in grading
- M/D/1: 302 ms simulated vs 300 ms theory
- Erlang C, 4 containers: P(wait) 0.598 vs 0.596
- Oracle: pruned search equals exhaustive search (unit test)
- Every trace sha256-hashed; the grader refuses a mismatch
- Checked against one real Modal deployment (a consistency check: one trace, one run): 11 of 12 per-target verdicts matched; the p95-boundary config disagreed on p95; 3 of the 4 overall matches are idle-spend fails; the oracle's real p95 margin was 6%

**P1:** Why trust the grader? There is no LLM in it. The simulator matches queueing theory: 302 milliseconds against M/D/1's 300, and 0.598 against Erlang C's 0.596. A test checks that the pruned oracle search returns exactly what exhaustive search returns. Every trace is hashed, and the grader refuses to score if one changes. We also checked against one real Modal deployment: one trace, one run, a consistency check. 11 of 12 per-target verdicts matched; the config at the p95 boundary did not. That is weak evidence: three of the four overall matches are idle-spend fails, and the oracle's real p95 margin was only 6 percent.

---

## Beat 5. Limits (2:10–2:30), P1

**On screen:** "What we don't claim." Six lines: "The simulator is not Modal" · "Synthetic latency scale: we measure planning against a stated model, not performance on real Modal" · "+45 ms per batch makes 20 of 24 targets infeasible (+90 ms: 22 of 24); embed-small targets 28–50 ms vs 75–105 ms measured per-call overhead" · "Post hoc, with targets raised to match: Opus's lead over Haiku is no longer detectable (inconclusive, 15 or 8 tasks)" · "Simulated p95 is 10–36% optimistic" · "Opus passes 68 of 72: harder tiers next".

**P1:** What we don't claim: the simulator is not Modal. Its latency scale is synthetic, so we measure planning against a stated model, and if the service is slower than our model, Opus's lead over Haiku is no longer detectable. And Opus passes 68 of 72, so harder tiers come next.

---

## Beat 6. Re-run it (2:30–2:45), P3

**On screen:** a terminal showing:

```bash
shasum -a 256 data/tasks.jsonl                               # ad88c379...e9e5
.venv/bin/python analysis/report.py logs --out report_out    # from our committed logs
cmp report_out/summary.csv results/summary.csv               # byte-identical
bash scripts/run_all.sh                                      # full eval: your own API keys and endpoints
```

Then the repo URL and "README → Quickstart".

**P3:** To check us, verify the hash, then re-run the report from our committed logs; it matches our tables byte for byte. Or run the eval with your own keys. The README has the quickstart. Thanks for watching.

# CapacityBench: video script (target 2:30)

Three speakers: **P1** (simulator, oracle, calibration), **P2** (tasks, grader, write-up), **P3** (runs and analysis). The running order follows plan Task 8: claim → one burst task → results chart → grader trust → re-run, with a short limits beat added before the re-run so the video does not overclaim. About 370 spoken words; read at a calm pace. Every number is from `results/` or the thesis (A6, A8, A9); don't change them while reading.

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

**On screen:** `results/fig_score_by_model.png`, full screen. Caption: "Pre-registered run at `frozen-v1`: 4 models × 2 modes × 24 tasks × 3 epochs."

**P3:** We froze the tasks, the grader and our hypotheses, then ran four models in two modes. Planning from the spec alone, Opus scores 0.91, Haiku 0.42, gpt-oss-20b 0.12, and Qwen3-30B 0.02. Our pre-registered comparison, Opus minus Haiku, is plus 0.49 in one-shot and plus 0.26 with load tests; both intervals exclude zero. Eight load tests lift the weaker models by 0.20 to 0.35, but not Opus. And weaker models overclaim: 85 percent of gpt-oss-20b's predicted passes failed. For Opus, 6 percent.

---

## Beat 4. Why trust the grader (1:30–2:00), P1

**On screen:** a checklist slide.
- No LLM in grading
- M/D/1: 302 ms simulated vs 300 ms theory
- Erlang C, 4 containers: P(wait) 0.598 vs 0.596
- Oracle = exhaustive search (unit test)
- Every trace sha256-hashed; the grader refuses a mismatch
- Real Modal: 11 of 12 per-target verdicts matched (one trace, one run)

**P1:** Why trust the grader? There is no LLM in it. The simulator matches queueing theory: 302 milliseconds against M/D/1's 300, and 0.598 against Erlang C's 0.596. A test checks that the oracle search returns exactly what exhaustive search returns. Every trace is hashed, and the grader refuses to score if one changes. And on real Modal, 11 of 12 per-target verdicts matched.

---

## Beat 5. Limits (2:00–2:15), P1

**On screen:** "What we don't claim." Three lines: "The simulator is not Modal" · "Simulated p95 is 10–36% optimistic" · "Opus passes 68 of 72: harder tiers next".

**P1:** What we don't claim: the simulator is not Modal. The calibration was one trace and one run, and the one config near the p95 limit disagreed. Simulated p95 was 10 to 36 percent optimistic, so we don't predict real latency. And Opus passes 68 of 72, so the next step is harder tiers.

---

## Beat 6. Re-run it (2:15–2:30), P3

**On screen:** a terminal showing:

```bash
shasum -a 256 data/tasks.jsonl     # ad88c379...e9e5
bash scripts/run_all.sh
python analysis/report.py logs --out results
```

Then the repo URL and "README → Quickstart".

**P3:** Everything re-runs from the frozen tag. Check the hash, run one script, and the report rebuilds every table and figure. Tasks are JSONL, and the eval is a standard Inspect task. The README has the quickstart. Thanks for watching.

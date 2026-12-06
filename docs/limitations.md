# CapacityBench: limitations and disclosures

Back to the [write-up](writeup.md). The full list is in [thesis A9](thesis.md#a9-results-limitations-and-how-this-maps-to-the-judging-criteria).

## Limitations

- **The latency scale is synthetic, and the p95 targets are set from it.** Both profiles use synthetic batch-latency tables. `embed-small` was measured on real Modal GPUs, but only its cold starts are used: its real batch latencies were 3–5× faster than the table. The 12 `embed-small` tasks have p95 targets of 28–50 ms, below the roughly 75–105 ms per-call overhead we measured on Modal (CPU sleep containers). So CapacityBench measures planning against a stated service model. It does not show whether a config meets these targets on real Modal.
- **Latency sensitivity (post hoc, not pre-registered; `results/sensitivity/`).** With every batch 45 or 90 ms slower, 20 or 22 of the 24 tasks become impossible as written. Raising each target by the same amount leaves 15 or 8 tasks. On those, Opus's lead over Haiku is no longer detectable: no 95% CI excludes 0, and Haiku's point estimate is higher in 3 of 4 cells, while the same tasks favour Opus without the added latency. This is inconclusive, not a reversal: the subsets are small, not a random sample, and the agents' answers were chosen for the original latencies. The Claude models stay ahead of the open-weight models on point estimates. The pre-registered results hold for the service model the agents were given; whether the ranking of the top two models holds under other latencies is not shown.
- **The simulator is not Modal.** In one real-Modal consistency check (one trace, one run), the overall verdicts and the cost order matched, nothing more. Simulated p95 was 10–36% lower than real p95 on all 4 configs. We do not present simulated p95 as a prediction of real p95.
- **The autoscaler is a documented simplification.** On that trace, Modal spread work across containers instead of dispatching LIFO, and kept buffer containers up through gaps between requests. Simulated cost was 9.3% and 6.8% below the measured cost on the two configs that test billing.
- **Prices** are Modal's list prices as cited in our planning docs, not re-fetched at build time.
- **Opus is near saturation.** It passes 68 of 72 `oneshot` samples at about the oracle's cost, which leaves little room to rank stronger models. Harder tiers (tighter targets, several endpoints per task) are future work.
- **The heuristic baseline is a low bar.** It passes 2 of 24 tasks.
- **The oracles are concentrated.** 23 of 24 use `max_containers` 4, 23 use a 10 s scale-down window, and 22 use `wait_ms` 0, so a fixed guess at those values is often right.
- **24 tasks give wide CIs.** One endpoint per task, and no code execution for the agent.

## Disclosures

- **Post-freeze models.** Sonnet 5.5 and gpt-oss-120b were added after the frozen results were seen. They are reported separately; the pre-registered tests use the 4 frozen models.
- **G2 reserve swap.** The Opus pilot (efficiency 0.981 among passing answers) triggered the pre-registered swap rule: the 6 loosest tasks (tightness 1.5) were replaced by tightness-0.6 reserves, chosen by baseline difficulty, never by model scores. The scored set has no tightness-1.5 tasks. The 6 swapped-in tasks were chosen because the heuristic fails them, which favours the models in H6.
- **Pilot overlap.** The 6 pilot tasks were seen by Opus and Qwen3-30B before the freeze, and 2 of them by gpt-oss-20b. All 6 stayed in the set; thesis A9 lists their IDs.
- **Qwen context-length errors.** 2 Qwen3-30B `loadtest` samples hit the 32,768-token limit of our vLLM serving config (not of the model). They score 0 as invalid (ruling R25).
- **Scope of the real-Modal check.** One trace, one run, on CPU containers that sleep. There were three deviations from the plan, including a cold-start filter chosen after seeing the data; the one p95 disagreement depends on it (thesis A6).
- **Modal spend:** $7.86 of our $280 credit (`modal billing report --for today`, 16:16): $5.72 serving gpt-oss-20b and Qwen3-30B, $2.09 serving gpt-oss-120b, about $0.04 for the GPU measurement and about $0.01 for the real-Modal check. All apps were verified stopped at 16:16 (`modal app list`).

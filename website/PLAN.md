# CapacityBench website

Goal: a polished interactive demonstration and grounded results presentation.
Architecture: static HTML/CSS/JavaScript; offline Python export invokes the frozen grader. No API calls, GPU deployments, or changes to benchmark files.
Spec: docs/thesis.md A5, A6, A9; latest results from origin/docs/capacitybench-plan.

User authorized choosing scope and proceeding without design questions.

- [x] Export six t0.8 tasks (scenario × profile), sanitized metadata, development metrics, and real held-out grades for a bounded menu. Test equivalence to grade(), no private seeds/traces/oracle configuration in output, strict JSON for infinite latency, hash mismatch refusal.
- [x] Build responsive challenge: GPU, batch, warm pool, three explicit scaling presets; eight development calls; final held-out submission locks controls until restart; task changes reset challenge. Traffic chart shows analytical rate, not trace. Explain the restricted demo menu.
- [x] Present frozen four-model results with mode toggle, intervals, source links, method and limitations. No invented leaderboard data.
- [x] Verify Python suite and JS challenge state tests; package and deploy privately with Sites. Desktop/mobile browser QA unavailable (browser host unavailable).

Review focus: exhausted budgets, stale results after control changes, restart/task switching, infinite latency, mobile overflow, inaccessible controls.

Ruling: precompute 144 settings per task rather than the entire grid, with explicit scaling presets — immediate interaction without reimplementing the simulator. The benchmark oracle still comes from the full grid.

Verification: Python full suite passed (199 tests including the privacy test); JavaScript state tests passed. Reviewer checked all 864 scores and leaderboard CSV correspondence. Browser QA blocked by unavailable browser host. Local HTTP returned 200. Sites publication succeeded: https://capacitybench-lab-gngu44.inquisitivemica18.chatgpt.site

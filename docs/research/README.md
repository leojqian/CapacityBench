# Research log

How the thinking behind CapacityBench has moved, one round per folder, oldest first. Each round keeps its question, its method, what it found, and what it changed. Notes in a round are the raw evidence: dated, sourced, and not edited after the round closes. Later rounds may contradict earlier ones; when they do, the later round says so.

| # | Date | Round | Question | Outcome | What it changed |
|---|---|---|---|---|---|
| 0 | 2026-12-05 (before the event) | [Hackathon ideas](../process/reports/AI%20frontier%20evals%20hackathon%20ideas.md) ([notes](../process/research_notes/AI%20frontier%20evals%20hackathon%20ideas/)) | What should we build for the Systems track? | Chose CapacityBench | The thesis (`docs/thesis.md`) and the build plan |
| 1 | 2026-12-22 | [Paper viability](2026-12-22-paper-viability/) | Is CapacityBench publishable at a top venue or workshop if expanded? | Workshop-ready after CPU-only additions; main track (NeurIPS 2027 E&D) only with real-hardware grounding | The expansion plans: [workshop (v2)](../superpowers/plans/2026-12-22-capacitybench-v2-workshop.md), [main track (v3)](../superpowers/plans/2026-12-22-capacitybench-v3-main-track.md) |

## Adding a round

1. Make a folder `YYYY-MM-DD-<slug>/` with `README.md` (question, method, findings, verdict, open questions), `report.md` and `notes/`.
2. Add a row above. If the round overturns a finding from an earlier round, say which, in both READMEs.
3. Links to repo files are relative. No absolute local paths: the repo is public.

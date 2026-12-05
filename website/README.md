# CapacityBench website

Static presentation and interactive challenge using the existing frozen simulator.

From the repository root, with its existing environment:

```sh
python -m website.export_demo
python -m pytest website/tests/test_export.py -q
node --test website/tests/state.test.mjs
python -m http.server 4173 --directory website/dist
```

Open http://localhost:4173. No JavaScript package installation or GPU/API service is required. Fonts fall back to system fonts when Google Fonts is unavailable.

The exporter computes six pilot tasks × 144 configurations. Each configuration contains one development result and five held-out results, plus its grade from `capacitybench.grade.grade`. Non-finite metrics become JSON null and display as infinity for latency. Source trace hashes are checked by the grader; never regenerate them to bypass a mismatch.

The UI groups wait, buffer, max containers and scale-down into three visible presets. GPU, batch size and minimum containers remain independent. Every option is on the original grid. The full-grid oracle's held-out reference cost is used without modification. The demo is not an official evaluation and its downloadable precomputed results are intentionally inspectable. It exports no seeds, raw traces, or oracle configuration.

The four-model leaderboard is imported directly from `results/summary.csv`. Post-freeze model additions and probe results are excluded. The methodology references the latest thesis on the documentation branch, including synthetic latency tables and calibration limitations.

Publishing uses an isolated Sites source repository containing only the website files and `.openai/hosting.json`, not the benchmark repository or logs.

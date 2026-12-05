# results/: what each file holds

Status: **pre-registered** = the 4 frozen models at `frozen-v1`; **post-freeze extended** = adds Sonnet 5.5 and gpt-oss-120b, a separate p-value family; **post hoc** = analyses designed after the run, not pre-registered; **calibration** = the one-trace real-Modal consistency check; **probe** = the free-form probe. Commands run from the repo root with the project venv.

| File or folder | What it holds | Status | Regenerate with |
|---|---|---|---|
| `summary.csv` | Pass rate, mean score, CIs, overspend, overclaim and violations per model × mode, plus baselines | pre-registered | `python analysis/report.py logs --out results` |
| `paired_diffs.csv` | Paired bootstrap differences: H5, all pairs with Holm, H3, H6 | pre-registered | same command |
| `invalid_causes.csv` | Invalid answers by cause | pre-registered | same command |
| `report_output.txt` | Console output of the report, including the H1–H4 statistics | pre-registered | same command (its stdout) |
| `fig_score_by_model.png`, `fig_score_by_scenario.png` | Score figures with 95% CIs | pre-registered | same command |
| `extended/` | The same five kinds of output for the 4 frozen plus the 2 post-freeze models | post-freeze extended | `python analysis/report.py logs logs-extra --tasks data/tasks.jsonl --models models.txt --out results/extended` |
| `sensitivity/` | Latency-overhead sensitivity (0, 45, 90 ms per batch; targets as written and shifted): oracles, scores, H5 | post hoc | `python analysis/sensitivity.py logs/ --extra-logs logs-extra/`; add `--shift-target` for the shifted-target files |
| `attribution.md`, `attribution.csv`, `attribution_summary.csv` | Loss attribution: each sub-1.0 answer re-graded with one setting at a time set to the oracle's | post hoc | `python analysis/attribution.py logs/ --extra-logs logs-extra/ --out results/` |
| `search_pattern.md`, `search_pattern.csv` | How agents used their load tests in `loadtest` mode | post hoc | `python analysis/search_pattern.py logs/ --extra-logs logs-extra/ --out results/` |
| `calibration.md`, `calibration_tables.md`, `calibration_numbers.json` | The real-Modal consistency check: one trace, one run, 4 configs on CPU sleep containers | calibration | `python -m modal_calibration.analyze` (numbers); the replay itself needs Modal (`modal_calibration/`) |
| `probe.md`, `probe.csv`, `probe_raw.jsonl` | Free-form probe: models write a Modal app with no grid; 6 pilot tasks × 4 models, one sample each | probe | `python -m probe.score --raw results/probe_raw.jsonl --tasks data/tasks.jsonl --out results/` |

`bash scripts/reproduce.sh` checks `summary.csv`, `paired_diffs.csv` and `invalid_causes.csv` in `results/` and `results/extended/` byte for byte. The other files are not compared by that script.

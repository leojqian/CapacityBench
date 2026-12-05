# CapacityBench: reproduce step by step

The one-command version is `bash scripts/reproduce.sh` ([README](../README.md#reproduce-in-one-command)). Back to the [write-up](writeup.md).

Verified from a fresh clone on Python 3.11, on one machine: clone to green tests took about 78 s.

```bash
git clone https://github.com/leojqian/CapacityBench.git && cd CapacityBench
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python -e .
.venv/bin/pytest -q                                   # all tests pass
shasum -a 256 data/tasks.jsonl                        # ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5
.venv/bin/python -m capacitybench.generate --check data/tasks.jsonl
export ANTHROPIC_API_KEY=...                          # your key
.venv/bin/inspect eval capacitybench/inspect_task.py -T mode=oneshot --model anthropic/claude-haiku-5-5 --limit 2
.venv/bin/python analysis/report.py <logs-dir> --tasks data/tasks.jsonl --models models.txt --out report_out

# Reproduce our numbers from our committed logs, and compare with results/
.venv/bin/python analysis/report.py logs --tasks data/tasks.jsonl --models models.txt --out report_out
cmp report_out/summary.csv results/summary.csv && cmp report_out/paired_diffs.csv results/paired_diffs.csv

# Grade answers with the CLI (the oracle's own answers score 1.0)
.venv/bin/python -m capacitybench.grade --tasks data/tasks.jsonl --answers tests/fixtures/oracle_answers.jsonl --out report_out/oracle_results.jsonl

# The full run: every model in models.txt, both modes, 3 epochs (needs inspect on PATH)
source .venv/bin/activate && bash scripts/run_all.sh
```

- **What the checks show.** `generate --check` confirms that all 360 traces match their stored sha256, in about 0.7 s. Re-running `analysis/report.py` on the committed logs reproduced `summary.csv`, `paired_diffs.csv` and `invalid_causes.csv` byte for byte.
- **`--limit 2` runs 6 samples,** because the task defaults to 3 epochs. Add `--epochs 1` for 2 samples.
- **Never run `capacitybench.generate` without `--check`.** Without it, the command generates a new task set instead of checking the frozen one; with `--force` it overwrites `data/tasks.jsonl`, and it does not reproduce the G2 reserve swap.
- **Plain pip instead of uv:** `python3.11 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt && .venv/bin/pip install -e .` (not part of the fresh-clone check).
- **Where the logs live.** The eval logs are committed: `logs/` holds the pre-registered run (the 4 frozen models), `logs-extra/` the post-freeze models (Sonnet 5.5, gpt-oss-120b) and `logs-pilot/` the G2 pilot. `run_all.sh` writes one Inspect `.eval` log per model and mode to `logs/`; set `LOG_DIR` to change it (for example `MODELS_FILE=models_extra.txt LOG_DIR=logs-extra bash scripts/run_all.sh`). Every reported number comes from `analysis/report.py`, not from Inspect's console means.
- **Open-weight models** need the vLLM endpoints on Modal: see [`modal_serving/README.md`](../modal_serving/README.md). After any Modal session, run `bash scripts/modal_teardown.sh`. The full run and the Modal-served models were not part of the fresh-clone check.

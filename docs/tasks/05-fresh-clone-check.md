# 05: fresh-clone reproduction check

**Who:** a teammate; a good first task. **Cost:** $0, no Modal, no API keys. **Size:** half a day. **Can start now.**

A paper reviewer will clone the repo and try to reproduce it. This task does that first and writes down everything that breaks. Change no code: the deliverable is a report.

## Steps

Use a clean machine, or a new folder with a temporary `HOME` (`export HOME=$(mktemp -d)`), so nothing from an existing setup leaks in. You need Python 3.11 and `uv`.

```bash
git clone https://github.com/leojqian/CapacityBench && cd CapacityBench
git checkout v2-integrate
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python -e '.[dev]'
```

Then run the checks in the table below, in order, and keep each command's full output. Where something fails, try the obvious fix and record what you did, but don't commit fixes.

## Report

Write `docs/v2/fresh-clone-check.md` on branch `task-05-fresh-clone-check`. It contains:

- the date, OS, Python and `uv` versions, and the commit you checked (`git rev-parse HEAD`);
- each AC with its command, what it printed (counts and hashes; trim long logs), and pass or fail;
- every step that broke or confused you, and what fixed it;
- anything in `README.md` or `AGENTS.md` section 8 that is wrong or missing.

No absolute local paths, usernames or emails in the report (the repo is public).

## Acceptance criteria

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-1 | Install from the lock succeeds | the five set-up commands above | exit 0 |
| AC-2 | Full suite on `v2-integrate` | `PYTHONPATH=$PWD .venv/bin/python -m pytest -q -o addopts=""` | `1204 passed, 3 skipped` at `b29bf96` (later commits may add tests: record what you get) |
| AC-3 | v1 task set reproduces | `.venv/bin/python -m capacitybench.generate --check data/tasks.jsonl \| shasum -a 256` | `5cc63f699ff9f7d45f3484ece0f23e68c7744977a0def9492b04259582fd1f88` |
| AC-4 | v2 task set reproduces | `.venv/bin/python -m capacitybench.generate --check data/v2/tasks.jsonl \| shasum -a 256` | `dbb4291c325305cd2eb763675df9182f08c05b38c3df7b599839894065a1312c` |
| AC-5 | v1 results tables reproduce from the committed logs | `.venv/bin/python analysis/report.py logs/` then `git status --porcelain results/` | no changed files |
| AC-6 | The report exists and has no local paths | `test -f docs/v2/fresh-clone-check.md && grep -cE '/Users/\|/home/\|@gmail' docs/v2/fresh-clone-check.md` | file exists; `0` |

If AC-2 to AC-5 print something else, that is a finding, not a failure of your task: record it.

## Hand-back

Open a PR with just the report into `v2-integrate`. Leo reviews and merges.

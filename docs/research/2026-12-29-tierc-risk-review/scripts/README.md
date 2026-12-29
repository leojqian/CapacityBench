Read-only analysis scripts behind the tier (c) risk review (2026-12-29). Run from the repo root with
`PYTHONPATH=. python docs/research/2026-12-29-tierc-risk-review/scripts/<name>.py`. Scripts that read `rows.pkl`
expect the pickle written by the script that dumps it (see `pickle.dump` below) in the current directory.
They compute input-level statistics and replays of already-registered tables; they never change a file.

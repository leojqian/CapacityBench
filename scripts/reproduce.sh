#!/usr/bin/env bash
# One-command reproduction of CapacityBench results. No API keys needed.
# Usage: bash scripts/reproduce.sh [--live]   (--live also runs 2 real model samples if ANTHROPIC_API_KEY is set)
set -euo pipefail
cd "$(dirname "$0")/.."
LIVE=0; [ "${1:-}" = "--live" ] && LIVE=1
PY=.venv/bin/python
FROZEN_SHA=ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5
T=$(mktemp -d)
RESULTS=()
pass() { RESULTS+=("PASS  $1"); }
table() { echo; echo "== CapacityBench reproduction =="; printf '%s\n' "${RESULTS[@]}"; }
fail() { RESULTS+=("FAIL  $1"); table; echo "FAILED at step: $1"; exit 1; }
step() { local name=$1; shift; echo ">> $name"; if "$@"; then pass "$name"; else fail "$name"; fi; }

setup_env() {
  if ! { [ -x .venv/bin/inspect ] && $PY -c "import capacitybench" 2>/dev/null; }; then
    if [ ! -x $PY ]; then
      if command -v uv >/dev/null; then uv venv -p 3.11 .venv; else python3.11 -m venv .venv; fi
    fi
    if command -v uv >/dev/null; then
      uv pip install --python $PY -r requirements-lock.txt && uv pip install --python $PY -e .
    else
      .venv/bin/pip install -r requirements-lock.txt && .venv/bin/pip install -e .
    fi
  fi
}
frozen_hash() {
  local got; got=$( (shasum -a 256 data/tasks.jsonl 2>/dev/null || sha256sum data/tasks.jsonl) | cut -d' ' -f1)
  [ "$got" = "$FROZEN_SHA" ] || { echo "tasks.jsonl sha256 $got != $FROZEN_SHA"; return 1; }
  $PY -m capacitybench.generate --check data/tasks.jsonl
}
regen() {  # regen <name> <resultsdir> <logdirs...>
  local name=$1 ref=$2; shift 2
  $PY analysis/report.py "$@" --tasks data/tasks.jsonl --models models.txt --out "$T/$name" >"$T/$name.log" 2>&1 \
    || { tail -20 "$T/$name.log"; return 1; }
  for f in summary.csv paired_diffs.csv invalid_causes.csv; do
    cmp "$T/$name/$f" "$ref/$f" || return 1
  done
}
oracle_grade() {
  $PY -m capacitybench.grade --tasks data/tasks.jsonl --answers tests/fixtures/oracle_answers.jsonl --out "$T/oracle.jsonl"
  $PY - "$T/oracle.jsonl" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
bad = [r["task_id"] for r in rows if r["score"] != 1.0]
print(f"{len(rows)} oracle answers graded, {len(bad)} below 1.0")
sys.exit(1 if bad or not rows else 0)
PYEOF
}
live_run() {
  [ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "ANTHROPIC_API_KEY not set"; return 1; }
  .venv/bin/inspect eval capacitybench/inspect_task.py -T mode=oneshot --model anthropic/claude-haiku-5-5 \
    --limit 2 --epochs 1 --log-dir "$T/live"
}

step "1-2 environment (.venv, locked deps, package)"  setup_env
step "3 test suite (pytest -q)"                        .venv/bin/pytest -q
step "4 frozen task set (sha256 + generate --check)"  frozen_hash
step "5a main results regenerated == results/"         regen main results logs
step "5b extended results regenerated == results/extended/" regen extended results/extended logs logs-extra
step "6 oracle answers all score 1.0"                  oracle_grade
if [ $LIVE = 1 ]; then step "8 live smoke run (2 samples)" live_run; fi
table
echo "temp outputs: $T"
echo "REPRODUCED"

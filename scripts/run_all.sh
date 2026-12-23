#!/usr/bin/env bash
# Run every model in models.txt in both modes (oneshot, loadtest); models run in parallel.
#   EPOCHS=3 (use 2 if launching after 16:00)   LIMIT=<n tasks, for pilots>
#   MODELS_FILTER=<regex on the model string>   MODELS_FILE=models.txt   LOG_DIR=logs
#   MAX_SAMPLES=64 (tools are local CPU)         MAX_CONNECTIONS=16
#   TASKS=data/tasks.jsonl (task file, passed to inspect as -T tasks_path=$TASKS)
#   TASK_FILE=capacitybench/inspect_task.py (Inspect task file; v2 uses capacitybench/inspect_task_v2.py)
#   MODES="oneshot loadtest" (rerun one mode only, e.g. MODES=loadtest MODELS_FILTER=<model>)
# Each sample that errors is retried up to 3 times (--retry-on-error=3; Inspect records the earlier attempts in
# the sample's error_retries, and analysis/_logs.py keeps a model error such as a context overflow as the score).
# Every run writes new log files into LOG_DIR; nothing here deletes, moves or overwrites an earlier log, so a
# rerun keeps every superseded log (v2_report refuses a second success log per model and mode unless it is
# named with --allow-extra-log).
# models.txt: "<inspect model string> <generation flags>"; '#' lines and blanks ignored.
set -u
cd "$(dirname "$0")/.."

MODELS_FILE="${MODELS_FILE:-models.txt}"
LOG_DIR="${LOG_DIR:-logs}"
EPOCHS="${EPOCHS:-3}"
MAX_SAMPLES="${MAX_SAMPLES:-64}"
MAX_CONNECTIONS="${MAX_CONNECTIONS:-16}"
TASKS="${TASKS:-data/tasks.jsonl}"
TASK_FILE="${TASK_FILE:-capacitybench/inspect_task.py}"
MODES="${MODES:-oneshot loadtest}"
for mode in $MODES; do
  case "$mode" in oneshot|loadtest) ;; *) echo "[run_all] unknown mode in MODES: $mode" >&2; exit 1 ;; esac
done
mkdir -p "$LOG_DIR"
if [ ! -r "$MODELS_FILE" ]; then
  echo "[run_all] cannot read MODELS_FILE=$MODELS_FILE" >&2
  exit 1
fi

run_model() {
  local model="$1"; shift
  local mode
  for mode in $MODES; do
    echo "[run_all] start $model $mode"
    inspect eval "$TASK_FILE" -T "mode=$mode" -T "tasks_path=$TASKS" --model "$model" "$@" \
      --epochs "$EPOCHS" --log-dir "$LOG_DIR" \
      --max-samples "$MAX_SAMPLES" --max-connections "$MAX_CONNECTIONS" \
      --no-fail-on-error --retry-on-error=3 ${LIMIT:+--limit "$LIMIT"} || return 1
  done
}

pids=(); names=()
while IFS= read -r line || [ -n "$line" ]; do
  line="${line#"${line%%[![:space:]]*}"}"  # trim leading whitespace
  case "$line" in ''|'#'*) continue ;; esac
  # shellcheck disable=SC2086
  set -- $line
  model="$1"; shift
  if [ -n "${MODELS_FILTER:-}" ] && ! printf '%s\n' "$model" | grep -Eq "$MODELS_FILTER"; then
    continue
  fi
  run_model "$model" "$@" &
  pids+=("$!"); names+=("$model")
done < "$MODELS_FILE"

if [ "${#pids[@]}" -eq 0 ]; then
  echo "[run_all] no models launched (empty/commented $MODELS_FILE, or MODELS_FILTER='${MODELS_FILTER:-}' matched nothing)" >&2
  exit 1
fi
fail=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then echo "[run_all] FAILED: ${names[$i]}" >&2; fail=1; fi
done
echo "[run_all] done (fail=$fail). Next: python analysis/report.py $LOG_DIR; bash scripts/modal_teardown.sh"
exit "$fail"

#!/usr/bin/env bash
# Stop every Modal app whose name starts with "capacitybench", then list apps.
set -u
MODAL="${MODAL:-modal}"
command -v "$MODAL" >/dev/null 2>&1 || MODAL="$(dirname "$0")/../.venv/bin/modal"
ids=$("$MODAL" app list --json 2>/dev/null | python3 -c '
import json, sys
for a in json.load(sys.stdin):
    n = a.get("description") or a.get("Description") or a.get("name") or ""
    s = str(a.get("State") or a.get("state") or "")
    if n.startswith("capacitybench") and "stopped" not in s.lower():
        print(a.get("App ID") or a.get("app_id"))
')
for id in $ids; do
  echo "stopping $id"
  "$MODAL" app stop -y "$id"
done
"$MODAL" app list

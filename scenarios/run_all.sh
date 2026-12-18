#!/usr/bin/env bash
# Runs every scenario. Starts a server on $URL (default port 8000) if none is running,
# and stops it again at the end. Run from WSL / Linux.
set -uo pipefail
source "$(dirname "$0")/common.sh"
started=""
if ! curl -sf "$URL/health" >/dev/null; then
    port="${URL##*:}"
    echo "Starting server on port $port (log: /tmp/erl_server.log)..."
    (cd "$SERVER_DIR" && "$SERVER_DIR/.linux-venv/bin/uvicorn" main:app --host 127.0.0.1 --port "$port" \
        >/tmp/erl_server.log 2>&1) &
    started=$!
    for _ in $(seq 1 120); do curl -sf "$URL/health" >/dev/null && break; sleep 2; done
fi
failed=()
for s in "$SCENARIO_DIR"/0*.sh; do
    echo; echo "=================== $(basename "$s")"
    bash "$s" || failed+=("$(basename "$s")")
done
[ -n "$started" ] && kill "$started" 2>/dev/null && pkill -P "$started" 2>/dev/null
echo
if [ ${#failed[@]} -eq 0 ]; then echo "All scenarios ran."; else echo "FAILED: ${failed[*]}"; exit 1; fi

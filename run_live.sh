#!/usr/bin/env bash
# Starts the inference server and the train-das web app (Live page) together, in WSL.
#
#   bash run_live.sh            then open http://localhost:5174 in the Windows browser
#   Ctrl+C                      stops both
#
# Settings (environment variables):
#   API_PORT   inference server port (default 8000)
#   WEB_DIR    the web app folder    (default ../train-das/web)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
API_PORT="${API_PORT:-8000}"
WEB_DIR="$(cd "${WEB_DIR:-$HERE/../train-das/web}" && pwd)"
LOGS="$HERE/logs"
mkdir -p "$LOGS"

# Node.js: use the one in ~/.local/node if it is there, otherwise whatever is on PATH.
[ -d "$HOME/.local/node/bin" ] && export PATH="$HOME/.local/node/bin:$PATH"
if ! command -v node >/dev/null; then
  echo "Node.js is not installed in WSL. Install it once with:"
  echo "  mkdir -p ~/.local/node && curl -fsSL https://nodejs.org/dist/v22.12.0/node-v22.12.0-linux-x64.tar.xz | tar -xJ -C ~/.local/node --strip-components=1"
  exit 1
fi
[ -x "$HERE/.linux-venv/bin/uvicorn" ] || { echo "Missing $HERE/.linux-venv (Python environment with requirements.txt)."; exit 1; }

# First run only: download the web app's libraries (node_modules).
if [ ! -d "$WEB_DIR/node_modules/vite" ]; then
  echo "Installing the web app's libraries (first run, takes a minute)..."
  (cd "$WEB_DIR" && npm ci --no-audit --no-fund --fetch-retries=5 --fetch-timeout=120000)
fi

for port in "$API_PORT" 5174; do
  if curl -s -o /dev/null "http://localhost:$port"; then
    echo "Port $port is already in use (an earlier run still going?). Stop it first, e.g.: pkill -f uvicorn; pkill -f vite"
    exit 1
  fi
done

pids=()
cleanup() { echo; echo "Stopping..."; kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT INT TERM

echo "Starting the inference server on port $API_PORT (log: logs/server.log)"
(cd "$HERE" && exec .linux-venv/bin/uvicorn main:app --host 0.0.0.0 --port "$API_PORT") >"$LOGS/server.log" 2>&1 &
pids+=($!)

echo "Starting the web app on port 5174 (log: logs/web.log)"
# CHOKIDAR_USEPOLLING: WSL does not see file changes made from Windows on /mnt/d without polling
(cd "$WEB_DIR" && CHOKIDAR_USEPOLLING=1 exec node node_modules/vite/bin/vite.js --host 0.0.0.0) >"$LOGS/web.log" 2>&1 &
pids+=($!)

echo "Waiting for both to be ready (the server takes about a minute to load the model)..."
for _ in $(seq 1 240); do
  curl -s -o /dev/null "http://localhost:$API_PORT/health" && curl -s -o /dev/null http://localhost:5174 && break
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || { echo "A process stopped. Last log lines:"; tail -20 "$LOGS"/*.log; exit 1; }; done
  sleep 1
done

cat <<EOF

Ready.
  Web app:          http://localhost:5174       (open in your Windows browser)
  Server API docs:  http://localhost:$API_PORT/docs
In the web app, set "Server URL" to http://localhost:$API_PORT if it is not already.
Press Ctrl+C to stop both.
EOF
wait -n "${pids[@]}"
echo "One of the processes stopped. Last log lines:"
tail -20 "$LOGS"/*.log

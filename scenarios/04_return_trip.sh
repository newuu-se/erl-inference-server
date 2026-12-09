#!/usr/bin/env bash
# Scenario 4: the return trip (path reversed, its own checkpoint and 7560 s deadline),
# 300 calls one second apart. Expect: deadline 7560 in the session line, all calls logged.
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
"$PYTHON" "$SERVER_DIR/tests/replay.py" --url "$URL" \
    --nodes "$NODES" --links "$LINKS" --geo "$GEO" --trains "$TRAINS_RETURN" --trip return \
    --every 1 --max-calls "${MAX_CALLS:-300}"

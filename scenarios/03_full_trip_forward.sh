#!/usr/bin/env bash
# Scenario 3: replay a whole forward trip. A separate NeTrainSim run at 85 % of the
# limit plays the real train; its speed and (x, y) go to /predict every 5 s of trip time.
# Expect: ~1,370 calls, all logged, (x, y) -> distance error ~0 m, the driver sim
# never coasts, and the rl sim ends using less energy than the driver sim.
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
"$PYTHON" "$SERVER_DIR/tests/replay.py" --url "$URL" \
    --nodes "$NODES" --links "$LINKS" --geo "$GEO" --trains "$TRAINS" --trip forward --every "${EVERY:-5}"

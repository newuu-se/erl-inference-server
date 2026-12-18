#!/usr/bin/env bash
# Scenario 5: the real driver goes faster than the speed limit.
# Expect: driver.ratio > 1, driver command clipped to target_frac 1.0 (never coast).
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
"$PYTHON" "$SCENARIO_DIR/overspeed.py" --url "$URL" --nodes "$NODES" --links "$LINKS" --trains "$TRAINS" --geo "$GEO"

#!/usr/bin/env bash
# Scenario 2: one /predict call 30 s into the trip, at the route's first node,
# accelerating from 2.0 to 2.5 m/s. Starts a fresh session first.
# Expect: distance_m ~0, 19 named features, rl.output in [0, 1], both sim states
# at timestep 30, driver.command = target_frac (never coast).
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
start_session "$TRAINS" forward >/dev/null
# coordinates of the first node in the nodes file (3rd line)
read -r X Y < <(awk 'NR==3 {print $2, $3}' "$NODES")
curl -sf -H 'content-type: application/json' "$URL/predict" \
     -d "{\"speed_mps\": 2.5, \"prev_speed_mps\": 2.0, \"x\": $X, \"y\": $Y, \"time_s\": 30}" | pretty

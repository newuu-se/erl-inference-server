#!/usr/bin/env bash
# Scenario 2: one /predict call 30 s into the trip, at the GPS position of the first
# row of the lon/lat table, accelerating from 2.0 to 2.5 m/s. Starts a fresh session.
# Expect: distance_m ~0, gps_offset_m ~0, 19 named features, rl.output in [0, 1],
# both sim states at timestep 30 with their lonlat, driver.command = target_frac.
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
start_session "$TRAINS" forward >/dev/null
read -r LON LAT < <("$PYTHON" -c "
import sys; sys.path.insert(0, sys.argv[1])
from geo import parse_geo_table
_, pts = parse_geo_table(open(sys.argv[2]).read()); print(*pts[0])" "$SERVER_DIR" "$GEO")
curl -sf -H 'content-type: application/json' "$URL/predict" \
     -d "{\"speed_mps\": 2.5, \"prev_speed_mps\": 2.0, \"longitude\": $LON, \"latitude\": $LAT, \"time_s\": 30}" | pretty

#!/usr/bin/env bash
# Scenario 7: error handling. Expect, in order:
#   400 unreadable links file, 400 lon/lat track ~2 km too short (route length check),
#   409 /predict with no session, 409 wrong session_id,
#   422 negative speed, 422 latitude out of range.
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
code() { curl -s -o /tmp/erl_scenario_body -w '%{http_code}' "$@"; echo " $(cat /tmp/erl_scenario_body)"; }
files=(-F "nodes_file=@$NODES" -F "trains_file=@$TRAINS;filename=t.dat")
echo "bad links file:";          code "${files[@]}" -F "links_file=@$NODES" -F "geo_file=@$GEO" "$URL/route"
short_geo=$(mktemp); head -n 1460 "$GEO" > "$short_geo"
echo "lon/lat track too short:"; code "${files[@]}" -F "links_file=@$LINKS" -F "geo_file=@$short_geo" "$URL/route"
rm -f "$short_geo"
curl -s -X DELETE "$URL/session" >/dev/null || true
json=(-H 'content-type: application/json')
echo "no session:";   code "${json[@]}" -d '{"speed_mps": 1, "prev_speed_mps": 0, "longitude": 69.23, "latitude": 41.26}' "$URL/predict"
start_session "$TRAINS" forward >/dev/null
echo "wrong id:";     code "${json[@]}" -d '{"speed_mps": 1, "prev_speed_mps": 0, "longitude": 69.23, "latitude": 41.26, "session_id": "nope"}' "$URL/predict"
echo "bad speed:";    code "${json[@]}" -d '{"speed_mps": -1, "prev_speed_mps": 0, "longitude": 69.23, "latitude": 41.26}' "$URL/predict"
echo "bad latitude:"; code "${json[@]}" -d '{"speed_mps": 1, "prev_speed_mps": 0, "longitude": 69.23, "latitude": 141.26}' "$URL/predict"

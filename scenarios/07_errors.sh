#!/usr/bin/env bash
# Scenario 7: error handling. Expect, in order:
#   400 for an unreadable links file, 409 for /predict with no session,
#   409 for a wrong session_id, 422 for a negative speed.
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
code() { curl -s -o /tmp/erl_scenario_body -w '%{http_code}' "$@"; echo " $(cat /tmp/erl_scenario_body)"; }
echo "bad links file:"; code -F "nodes_file=@$NODES" -F "links_file=@$NODES" -F "trains_file=@$TRAINS;filename=t.dat" "$URL/session"
curl -s -X DELETE "$URL/session" >/dev/null || true
body='{"speed_mps": 1, "prev_speed_mps": 0, "x": 0, "y": 0}'
echo "no session:";  code -H 'content-type: application/json' -d "$body" "$URL/predict"
start_session "$TRAINS" forward >/dev/null
echo "wrong id:";    code -H 'content-type: application/json' -d '{"speed_mps": 1, "prev_speed_mps": 0, "x": 0, "y": 0, "session_id": "nope"}' "$URL/predict"
echo "bad speed:";   code -H 'content-type: application/json' -d '{"speed_mps": -1, "prev_speed_mps": 0, "x": 0, "y": 0}' "$URL/predict"

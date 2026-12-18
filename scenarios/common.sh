# Shared settings for the scenario scripts. Source it; do not run it.
# Every path can be overridden from the environment, e.g.
#   NODES=/path/to/nodes.dat ./scenarios/03_full_trip_forward.sh
# Defaults assume the china-trains layout: dockerize/ next to data/ and train-routes/.

SCENARIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(cd "$SCENARIO_DIR/.." && pwd)"
ROOT_DIR="$(cd "$SERVER_DIR/.." && pwd)"
ROUTE_DIR="${ROUTE_DIR:-$ROOT_DIR/train-routes/tash-khodji/netrainsim_v2}"

URL="${URL:-http://127.0.0.1:8000}"
NODES="${NODES:-$ROOT_DIR/data/nodesFile_24_stations.dat}"
LINKS="${LINKS:-$ROUTE_DIR/linksFile_v2_fixed_speed.dat}"
TRAINS="${TRAINS:-$ROUTE_DIR/trainsFile_rl.dat}"
TRAINS_RETURN="${TRAINS_RETURN:-$ROUTE_DIR/trainsFile_rl _return.dat}"
# real lon/lat of the track (made with tools/nodes_to_lonlat.py)
GEO="${GEO:-$SERVER_DIR/samples/nodes_lonlat.csv}"
PYTHON="${PYTHON:-$SERVER_DIR/.linux-venv/bin/python}"

for f in "$NODES" "$LINKS" "$TRAINS" "$GEO"; do
    [ -f "$f" ] || { echo "Route file not found: $f (set NODES / LINKS / TRAINS / GEO)" >&2; exit 1; }
done

require_server() {
    curl -sf "$URL/health" >/dev/null || {
        echo "No server at $URL. Start it first:" >&2
        echo "  cd $SERVER_DIR && .linux-venv/bin/uvicorn main:app --port 8000" >&2
        exit 1
    }
}

# stop_all_sessions: the server runs several sessions at once; the scenarios test one
# train at a time and leave out session_id, so they start from an empty server
stop_all_sessions() {
    local id
    for id in $(curl -sf "$URL/health" | "$PYTHON" -c "import json,sys; print(*json.load(sys.stdin)['session_ids'])"); do
        curl -sf -X DELETE "$URL/session?session_id=$id" >/dev/null || true
    done
}

# start_session <trains file> [trip]: stops any running session, then POST /session, prints the response
start_session() {
    stop_all_sessions
    curl -sf -F "nodes_file=@$NODES" -F "links_file=@$LINKS" \
         -F "trains_file=@$1;filename=$(basename "$1")"  -F "geo_file=@$GEO" \
         -F "trip=${2:-forward}" "$URL/session"
}

pretty() { "$PYTHON" -m json.tool; }

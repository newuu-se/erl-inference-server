#!/usr/bin/env bash
# Scenario 8: what the database holds: sessions, and the last 5 predictions of the
# most recent session that has any (policy output, both commands, both simulators' position and energy).
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON" - "${DATABASE_PATH:-$SERVER_DIR/data/inference.db}" <<'PY'
import json, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
print("sessions:")
for r in db.execute("SELECT id, created_at, trip, deadline_s FROM sessions ORDER BY created_at"):
    n = db.execute("SELECT COUNT(*) FROM predictions WHERE session_id = ?", (r[0],)).fetchone()[0]
    print(f"  {r[0]}  {r[1]}  {r[2]:7s}  deadline {r[3]} s  {n} predictions")
last = db.execute("SELECT session_id FROM predictions ORDER BY id DESC LIMIT 1").fetchone()
if last:
    print(f"last 5 predictions of {last[0]}:")
    q = ("SELECT time_s, distance_m, rl_output, rl_command, driver_ratio, driver_command, "
         "rl_sim_state, driver_sim_state FROM predictions WHERE session_id = ? ORDER BY id DESC LIMIT 5")
    for t, d, a, rc, ratio, dc, rs, ds in db.execute(q, last):
        rs, ds = json.loads(rs or "{}"), json.loads(ds or "{}")
        print(f"  t={t:6.0f}s pos={d:7.0f}m a={a:.3f} {rc:24s} ratio={ratio:.3f} {dc:22s} "
              f"rl sim {rs.get('position_m', 0):7.0f}m {rs.get('energy_consumed_kwh_cum', 0):6.1f}kWh | "
              f"driver sim {ds.get('position_m', 0):7.0f}m {ds.get('energy_consumed_kwh_cum', 0):6.1f}kWh")
PY

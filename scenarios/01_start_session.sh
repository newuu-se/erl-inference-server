#!/usr/bin/env bash
# Scenario 1: upload the route files and the lon/lat table, start a forward-trip session.
# Expect: session_id, route length ~74,889 m, deadline 7680 s, normalization scales,
# geo mapping "node ids" with the lon/lat track ~30 m longer than the route, and the
# first-second state of both simulators. The route geometry is summarised.
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
start_session "$TRAINS" forward | "$PYTHON" -c "
import json, sys
r = json.load(sys.stdin)
route = r.pop('route')
print(json.dumps(r, indent=2))
print('route geometry:', len(route['line']), 'line points,', len(route['stations']), 'stations,',
      len(route['profile']), 'links')"

#!/usr/bin/env bash
# Scenario 1: upload the route files and start a forward-trip session.
# Expect: session_id, route length ~74,889 m, deadline 7680 s, normalization scales,
# and the first-second state of both simulators.
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_server
start_session "$TRAINS" forward | pretty

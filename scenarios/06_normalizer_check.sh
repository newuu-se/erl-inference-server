#!/usr/bin/env bash
# Scenario 6 (no server needed): drive a full trip through erl/rl/train_env.py and
# rebuild every observation with the server's normalizer. Expect "OK": 15 features
# equal, grade/curvature/limit/next stop equal >= 90 % of the time (see README).
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON" "$SERVER_DIR/tests/check_normalizer.py" --nodes "$NODES" --links "$LINKS" \
    --trains "$TRAINS" --target "${TARGET:-0.75}"

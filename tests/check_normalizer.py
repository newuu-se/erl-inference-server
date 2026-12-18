"""Checks the route normalizer against the training environment, in WSL.

Drives one NeTrainSim trip through erl/rl/train_env.NeTrainSimEnv and, at every
decision, builds the observation a second time with route.Normalizer from the
same simulator state. The two must agree; any feature that differs is printed.

    cd dockerize
    .linux-venv/bin/python tests/check_normalizer.py \
        --nodes ../data/nodesFile_24_stations.dat \
        --links "../train-routes/tash-khodji/netrainsim_v2/linksFile_v2_fixed_speed.dat" \
        --trains "../train-routes/tash-khodji/netrainsim_v2/trainsFile_rl.dat"
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

parser = argparse.ArgumentParser()
parser.add_argument("--nodes", required=True)
parser.add_argument("--links", required=True)
parser.add_argument("--trains", required=True)
parser.add_argument("--return-trip", action="store_true")
parser.add_argument("--deadline", type=int, default=7680)
parser.add_argument("--target", type=float, default=0.75)
args = parser.parse_args()

bin_path = (HERE / "../NeTrainSim/build-linux/src/NeTrainSimConsole/NeTrainSim").resolve()
os.environ.update(
    NETRAINSIM_BIN=str(bin_path),
    NODE_FILE=str(Path(args.nodes).resolve()),
    LINK_FILE=str(Path(args.links).resolve()),
    TRAIN_FILE="" if args.return_trip else str(Path(args.trains).resolve()),
    TRAIN_RETURN_FILE=str(Path(args.trains).resolve()) if args.return_trip else "/nonexistent",
    LD_LIBRARY_PATH=str(bin_path.parent),
    RL_TARGET_SEMANTICS="floor",
    NETRAINSIM_OUTPUT_DIR="/tmp/check_normalizer_sim",
)
# the deadline training used: schedule - margin
trip = "return" if args.return_trip else "forward"
os.environ["RL_ARRIVAL_MARGIN_S"] = "0"
os.environ[f"RL_SCHEDULE_{trip.upper()}_S"] = str(args.deadline)
sys.path.insert(0, str((HERE / "../erl").resolve()))

from rl import train_env  # noqa: E402

from route import OBSERVATION_NAMES, Normalizer, Route, pace_schedule, parse_links, parse_nodes, parse_train  # noqa: E402

route = Route(
    parse_nodes(Path(args.nodes).read_text()),
    parse_links(Path(args.links).read_text()),
    parse_train(Path(args.trains).read_text()),
)
env = train_env.NeTrainSimEnv(trains_file=str(Path(args.trains).resolve()))
obs_env, _ = env.reset()
schedule = train_env._PACE_SCHEDULE[env.trip]
positions_m = None
norm = Normalizer(route, env._deadline, schedule)
print(f"route {route.length_m:.1f} m (env {train_env.TOTAL_ROUTE_LENGTH_M:.1f} m), "
      f"train {route.train.length_m} m, deadline {env._deadline} s")

# The simulator keeps reporting the previous link (grade, curvature, limit, next
# station) for a few metres after the tip crosses a node, so those four features
# may differ for a second near a node; they must agree almost everywhere.
BOUNDARY = [2, 3, 5, 16]
STRICT = [i for i in range(19) if i not in BOUNDARY]
worst = np.zeros(19)
agree = np.zeros(19)
n = 0
shown = 0
done = False
prev = None
while not done:
    st = env._last_state
    mine, _ = norm.observation(
        speed_mps=float(st["speed_mps"]),
        acceleration_mps2=float(st["acceleration_mps2"]),
        distance_m=float(st["position_m"]),
        step_s=env._step_count,
        step_energy_kwh=env._last_step_energy_kwh,
        notch=float(st["notch"]),
        notch_max=float(st["notch_max"]),
        prev_target=prev,
    )
    diff = np.abs(mine - obs_env)
    if diff.max() > 1e-4 and shown < 15:
        shown += 1
        bad = {OBSERVATION_NAMES[i]: (float(obs_env[i]), float(mine[i]))
               for i in np.flatnonzero(diff > 1e-4)}
        print(f"t={env._step_count} pos={st['position_m']:.1f}: (env, mine) {bad}")
    worst = np.maximum(worst, diff)
    agree += diff <= 1e-4
    n += 1
    a = args.target
    obs_env, _, done, _, _ = env.step(np.array([a], dtype=np.float32))
    prev = train_env.effective_target(a)
env.close()

print(f"{n} decisions compared; largest difference and share of equal values per feature:")
for name, w, g in zip(OBSERVATION_NAMES, worst, agree / n):
    print(f"  {name:28s} {w:.2e}  {100 * g:5.1f} %")
ok = worst[STRICT].max() < 1e-3 and (agree[BOUNDARY] / n).min() >= 0.9
print("OK" if ok else "MISMATCH")

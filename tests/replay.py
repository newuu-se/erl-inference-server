"""End-to-end test against a running server: replays a simulated "real" trip.

A separate NeTrainSim run (constant target, default 85 % of the limit) stands in
for the real train. Its speed and position, turned into (x, y) on the nodes
file's coordinates, are sent to /predict every --every seconds of trip time.

    # terminal 1 (WSL)
    .linux-venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000
    # terminal 2 (WSL)
    .linux-venv/bin/python tests/replay.py --nodes ... --links ... --trains ...
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from geo import GeoTrack, parse_geo_table  # noqa: E402
from route import Route, parse_links, parse_nodes, parse_train  # noqa: E402
from simulator import Simulator  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--nodes", required=True)
parser.add_argument("--links", required=True)
parser.add_argument("--trains", required=True)
parser.add_argument("--geo", required=True, help="lon/lat table of the track")
parser.add_argument("--trip", default="forward")
parser.add_argument("--driver-target", type=float, default=0.85)
parser.add_argument("--every", type=int, default=5, help="seconds of trip time per /predict")
parser.add_argument("--max-calls", type=int, default=0, help="stop after this many calls (0 = whole trip)")
args = parser.parse_args()

files = {k: Path(getattr(args, k)) for k in ("nodes", "links", "trains", "geo")}
route = Route(parse_nodes(files["nodes"].read_text()), parse_links(files["links"].read_text()),
              parse_train(files["trains"].read_text()))
geo = GeoTrack(*parse_geo_table(files["geo"].read_text()), route)


def to_lonlat(distance_m: float) -> tuple[float, float]:
    lon, lat = geo.lonlat_at(distance_m)
    return lon, lat


client = httpx.Client(base_url=args.url, timeout=120)
t0 = time.time()
with (files["nodes"].open("rb") as n, files["links"].open("rb") as l,
      files["trains"].open("rb") as t, files["geo"].open("rb") as g):
    r = client.post("/session", files={"nodes_file": n, "links_file": l, "trains_file": t,
                                       "geo_file": g},
                    data={"trip": args.trip})
r.raise_for_status()
session = r.json()
print(f"session {session['session_id']} in {time.time() - t0:.1f} s: "
      f"route {session['route_length_m']:.0f} m, deadline {session['deadline_s']} s, "
      f"scales {session['normalization']}")

bin_path = HERE / "../NeTrainSim/build-linux/src/NeTrainSimConsole/NeTrainSim"
real = Simulator(str(bin_path.resolve()), files["nodes"].resolve(), files["links"].resolve(),
                 files["trains"].resolve(), Path(tempfile.mkdtemp()), "real")
state = real.step({"coast": True})
prev_speed = 0.0
calls, worst_offset, latencies, outputs = 0, 0.0, [], []
t0 = time.time()
while not state["terminated"]:
    for _ in range(args.every):
        prev_speed = state["speed_mps"]
        state = real.step({"target_frac": args.driver_target})
        if state["terminated"]:
            break
    lon, lat = to_lonlat(state["position_m"])
    c0 = time.time()
    r = client.post("/predict", json={
        "speed_mps": state["speed_mps"], "prev_speed_mps": prev_speed, "longitude": lon, "latitude": lat,
        "time_s": state["timestep"], "session_id": session["session_id"],
    })
    latencies.append(time.time() - c0)
    if r.status_code != 200:
        print("ERROR", r.status_code, r.text)
        sys.exit(1)
    p = r.json()
    calls += 1
    if "coast" in p["driver"]["command"]:
        print("ERROR: driver simulator was sent coast", p["driver"]["command"])
        sys.exit(1)
    outputs.append(p["rl"]["output"])
    worst_offset = max(worst_offset, abs(p["distance_m"] - state["position_m"]))
    if calls in (1, 2) or calls % 200 == 0:
        print(f"t={p['time_s']:.0f}s real pos={state['position_m']:.0f} m v={state['speed_mps']:.2f} "
              f"| mapped {p['distance_m']:.0f} m limit {p['speed_limit_mps']:.2f} | "
              f"rl a={p['rl']['output']:.3f} {p['rl']['command']} -> sim pos "
              f"{p['rl']['state']['position_m']:.0f} m, {p['rl']['state']['energy_consumed_kwh_cum']:.1f} kWh | "
              f"driver ratio={p['driver']['ratio']:.3f} {p['driver']['command']} -> sim pos "
              f"{p['driver']['state']['position_m']:.0f} m, {p['driver']['state']['energy_consumed_kwh_cum']:.1f} kWh")
    if args.max_calls and calls >= args.max_calls:
        break
real.close()

print(f"\n{calls} calls in {time.time() - t0:.1f} s, latency median "
      f"{1000 * np.median(latencies):.1f} ms, max {1000 * max(latencies):.1f} ms")
print(f"largest GPS -> distance error: {worst_offset:.3f} m")
print(f"policy output a: min {min(outputs):.3f} mean {np.mean(outputs):.3f} max {max(outputs):.3f}")
for name in ("rl", "driver"):
    s = p[name]["state"]
    print(f"{name:6s} sim: t={s['timestep']:.0f} s pos={s['position_m']:.0f} m "
          f"consumed={s['energy_consumed_kwh_cum']:.1f} kWh terminated={s['terminated']}")
logged = client.get("/predictions", params={"limit": 10_000}).json()
print(f"logged rows for this session: {len(logged)} (expected {calls})")
assert len(logged) == calls

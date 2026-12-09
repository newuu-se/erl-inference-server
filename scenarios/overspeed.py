"""Scenario 5: the real driver runs above the speed limit for a minute.

Starts a session, then sends 12 calls 5 s apart at 1.2 x the limit of the point
the train is at. Checks that driver.ratio > 1, the driver simulator gets
target_frac 1.0 and never coasts, and the rl simulator gets a valid command.
"""

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from geo import GeoTrack, parse_geo_table  # noqa: E402
from route import Route, parse_links, parse_nodes, parse_train  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8000")
p.add_argument("--nodes", required=True)
p.add_argument("--links", required=True)
p.add_argument("--trains", required=True)
p.add_argument("--geo", required=True)
args = p.parse_args()

route = Route(parse_nodes(Path(args.nodes).read_text()), parse_links(Path(args.links).read_text()),
              parse_train(Path(args.trains).read_text()))
geo = GeoTrack(*parse_geo_table(Path(args.geo).read_text()), route)

client = httpx.Client(base_url=args.url, timeout=60)
with (open(args.nodes, "rb") as n, open(args.links, "rb") as l, open(args.trains, "rb") as t,
      open(args.geo, "rb") as g):
    client.post("/session", files={"nodes_file": n, "links_file": l, "trains_file": t,
                                   "geo_file": g}).raise_for_status()

distance, speed = 500.0, 0.0
failures = 0
for i in range(12):
    limit = route.speed_limit(distance)
    prev, speed = speed, 1.2 * limit
    distance += speed * 5
    lon, lat = geo.lonlat_at(distance)
    r = client.post("/predict", json={"speed_mps": speed, "prev_speed_mps": prev, "dt_s": 5,
                                      "longitude": lon, "latitude": lat, "time_s": 60 + 5 * i})
    r.raise_for_status()
    out = r.json()
    d, rl = out["driver"], out["rl"]
    ok = d["ratio"] > 1 and d["command"] == {"target_frac": 1.0} and "coast" not in d["command"]
    ok &= rl["command"] == {"coast": True} or 0 < rl["command"].get("target_frac", 0) <= 1
    failures += not ok
    print(f"{'ok ' if ok else 'BAD'} t={out['time_s']:.0f}s pos={out['distance_m']:.0f}m "
          f"v={speed:.2f} limit={out['speed_limit_mps']:.2f} driver ratio={d['ratio']:.2f} "
          f"{d['command']} | rl a={rl['output']:.3f} {rl['command']}")
print("PASS" if failures == 0 else f"FAIL ({failures} bad calls)")
sys.exit(1 if failures else 0)

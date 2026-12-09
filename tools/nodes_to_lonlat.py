"""Make a lon/lat node table from a NeTrainSim nodes file whose x/y are UTM metres.

The route files of this project are in UTM zone 42N (WGS84), so converting every
node gives a table of real node positions that POST /session accepts as geo_file:

    python tools/nodes_to_lonlat.py ../data/nodesFile_24_stations.dat > samples/nodes_lonlat.csv

Only numpy is needed (inverse transverse Mercator, Snyder 1987).
"""

import argparse
import math
import sys

import numpy as np

A = 6_378_137.0  # WGS84
F = 1 / 298.257223563
K0 = 0.9996


def utm_to_lonlat(x: np.ndarray, y: np.ndarray, zone: int, north: bool = True):
    e2 = F * (2 - F)
    ep2 = e2 / (1 - e2)
    x = x - 500_000.0
    if not north:
        y = y - 10_000_000.0
    m = y / K0
    mu = m / (A * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * np.sin(2 * mu)
            + (21 * e1**2 / 16 - 55 * e1**4 / 32) * np.sin(4 * mu)
            + (151 * e1**3 / 96) * np.sin(6 * mu) + (1097 * e1**4 / 512) * np.sin(8 * mu))
    n1 = A / np.sqrt(1 - e2 * np.sin(phi1) ** 2)
    t1 = np.tan(phi1) ** 2
    c1 = ep2 * np.cos(phi1) ** 2
    r1 = A * (1 - e2) / (1 - e2 * np.sin(phi1) ** 2) ** 1.5
    d = x / (n1 * K0)
    lat = phi1 - (n1 * np.tan(phi1) / r1) * (
        d**2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1**2 - 9 * ep2) * d**4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1**2 - 252 * ep2 - 3 * c1**2) * d**6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d**3 / 6
           + (5 - 2 * c1 + 28 * t1 - 3 * c1**2 + 8 * ep2 + 24 * t1**2) * d**5 / 120) / np.cos(phi1)
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    return np.degrees(lon0 + lon), np.degrees(lat)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nodes_file")
    p.add_argument("--zone", type=int, default=42)
    p.add_argument("--south", action="store_true")
    args = p.parse_args()
    lines = [l.split() for l in open(args.nodes_file).read().splitlines()[1:] if l.strip()]
    sx, sy = (float(lines[0][1]), float(lines[0][2])) if len(lines[0]) > 2 else (1.0, 1.0)
    rows = lines[1:]
    ids = [int(r[0]) for r in rows]
    x = np.array([float(r[1]) for r in rows]) * sx
    y = np.array([float(r[2]) for r in rows]) * sy
    lon, lat = utm_to_lonlat(x, y, args.zone, not args.south)
    out = sys.stdout
    out.write("node_id,lon,lat\n")
    for i, lo, la in zip(ids, lon, lat):
        out.write(f"{i},{lo:.7f},{la:.7f}\n")


if __name__ == "__main__":
    main()

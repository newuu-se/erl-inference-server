"""Reads the built-in route: NeTrainSim files per trip and the track's lon/lat table."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from app.domain.geo import GeoTrack
from app.domain.route import Route, parse_links, parse_nodes, parse_train


class RouteFiles:
    def __init__(self, route_dir: Path, geo_file: Path):
        self.route_dir = route_dir
        self.geo_file = geo_file

    def paths(self, trip: str) -> dict[str, Path]:
        """The NeTrainSim nodes, links and trains files of a trip."""
        return {
            "nodes": self.route_dir / "nodes.dat",
            "links": self.route_dir / "links.dat",
            "trains": self.route_dir / f"trains_{trip}.dat",
        }

    def load(self, trip: str) -> tuple[Route, GeoTrack]:
        text = {k: p.read_text(encoding="utf-8-sig") for k, p in self.paths(trip).items()}
        route = Route(parse_nodes(text["nodes"]), parse_links(text["links"]), parse_train(text["trains"]))
        return route, GeoTrack(*read_lonlat_csv(self.geo_file), route)


def read_lonlat_csv(path: Path) -> tuple[list[int], np.ndarray]:
    """(node ids, array of [lon, lat]) from a CSV with columns node_id,lon,lat."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["node_id"]) for r in rows]
    return ids, np.array([[float(r["lon"]), float(r["lat"])] for r in rows])

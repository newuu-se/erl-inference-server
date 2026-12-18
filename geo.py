"""GPS (longitude, latitude) <-> distance along the route.

The route files (nodes/links) give the distances the simulator and the policy use;
a separate table of real longitude/latitude points gives the track's shape on the
earth. A GPS fix is projected onto that polyline, and the distance along the
polyline is converted to a route distance:

- if the table has node ids that match nodes of the train's path, each matched
  node is pinned to its route distance and the distance in between is
  interpolated (per-segment lengths may differ from the links file);
- otherwise the polyline is scaled as a whole to the route length.

Either way the polyline's total length must be within LENGTH_TOLERANCE_M of the
route length, or the table is rejected.
"""

from __future__ import annotations

import csv
import io
import json
import math

import numpy as np

EARTH_RADIUS_M = 6_371_008.8
WGS84_A = 6_378_137.0
WGS84_E2 = 6.69437999014e-3
LENGTH_TOLERANCE_M = 50.0
LON_NAMES = ("lon", "lng", "long", "longitude")
LAT_NAMES = ("lat", "latitude")
ID_NAMES = ("node_id", "node", "id", "nodeid")


class GeoTableError(ValueError):
    pass


def parse_geo_table(text: str) -> tuple[list[int | None], np.ndarray]:
    """(node ids or Nones, array of [lon, lat]) from a CSV/TSV table or a GeoJSON
    LineString. Rows must follow the track from one end to the other.

    CSV: a header naming the columns (lon/lng/longitude, lat/latitude and,
    optionally, node_id/id), or no header with columns lon,lat or id,lon,lat."""
    stripped = text.lstrip()
    if stripped.startswith("{"):
        return _parse_geojson(stripped)
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) < 2:
        raise GeoTableError("the lon/lat table needs at least 2 rows")
    sample = "\n".join(lines[:20])
    delimiter = next((d for d in (",", "\t", ";") if d in sample), None)
    rows = [
        [c.strip() for c in (r if delimiter else r[0].split())]
        for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter or ",")
    ]
    header = [c.lower() for c in rows[0]]
    has_header = any(not _is_number(c) for c in header)
    if has_header:
        lon_i = _column(header, LON_NAMES)
        lat_i = _column(header, LAT_NAMES)
        if lon_i is None or lat_i is None:
            raise GeoTableError(
                f"the lon/lat table header {rows[0]} needs a longitude column "
                f"({'/'.join(LON_NAMES)}) and a latitude column ({'/'.join(LAT_NAMES)})"
            )
        id_i = _column(header, ID_NAMES)
        rows = rows[1:]
    elif len(header) == 2:
        id_i, lon_i, lat_i = None, 0, 1
    elif len(header) >= 3:
        id_i, lon_i, lat_i = 0, 1, 2
    else:
        raise GeoTableError("the lon/lat table needs columns lon,lat or id,lon,lat")

    ids: list[int | None] = []
    points = []
    for n, r in enumerate(rows, start=2 if has_header else 1):
        try:
            lon, lat = float(r[lon_i]), float(r[lat_i])
            node = int(float(r[id_i])) if id_i is not None and r[id_i] != "" else None
        except (ValueError, IndexError):
            raise GeoTableError(f"lon/lat table row {n}: cannot read {r}") from None
        ids.append(node)
        points.append((lon, lat))
    return ids, _validated(np.array(points, dtype=float))


def _parse_geojson(text: str) -> tuple[list[int | None], np.ndarray]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GeoTableError(f"invalid GeoJSON: {exc}") from None
    stack = [obj]
    while stack:
        o = stack.pop(0)
        if not isinstance(o, dict):
            continue
        if o.get("type") == "LineString":
            pts = np.array([c[:2] for c in o.get("coordinates", [])], dtype=float)
            return [None] * len(pts), _validated(pts)
        if o.get("type") == "Feature":
            stack.append(o.get("geometry"))
        if o.get("type") == "FeatureCollection":
            stack.extend(o.get("features", []))
    raise GeoTableError("GeoJSON has no LineString")


def _validated(points: np.ndarray) -> np.ndarray:
    if len(points) < 2 or points.ndim != 2:
        raise GeoTableError("the lon/lat table needs at least 2 points")
    if not np.isfinite(points).all():
        raise GeoTableError("the lon/lat table has non-numeric values")
    if (np.abs(points[:, 0]) > 180).any() or (np.abs(points[:, 1]) > 90).any():
        raise GeoTableError("longitudes must be within ±180 and latitudes within ±90 "
                            "(are the columns swapped, or are these projected coordinates?)")
    return points


def _column(header: list[str], names: tuple[str, ...]) -> int | None:
    return next((i for i, h in enumerate(header) if h in names), None)


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def ellipsoid_segment_lengths(lonlat: np.ndarray) -> np.ndarray:
    lon, lat = np.radians(lonlat[:, 0]), np.radians(lonlat[:, 1])
    mid = (lat[:-1] + lat[1:]) / 2
    w = np.sqrt(1 - WGS84_E2 * np.sin(mid) ** 2)
    m = WGS84_A * (1 - WGS84_E2) / w**3  # meridional radius
    n = WGS84_A / w  # prime-vertical radius
    return np.hypot(m * np.diff(lat), n * np.cos(mid) * np.diff(lon))


class GeoTrack:
    """A lon/lat polyline mapped onto a route's distances."""

    def __init__(self, ids: list[int | None], lonlat: np.ndarray, route) -> None:
        # drop repeated points (zero-length segments)
        keep = np.concatenate([[True], (np.abs(np.diff(lonlat, axis=0)) > 1e-12).any(axis=1)])
        lonlat, ids = lonlat[keep], [i for i, k in zip(ids, keep) if k]
        self.lonlat = lonlat
        self.lat0 = math.radians(float(lonlat[:, 1].mean()))
        self.xy = self._to_xy(lonlat)
        # segment lengths on the WGS84 ellipsoid (local meridional / prime-vertical
        # radii at each segment's mid-latitude; a sphere is off by ~0.1 %, ~75 m here).
        # The local x/y above is only used to find the closest point of a segment.
        seg = ellipsoid_segment_lengths(lonlat)
        self.geo_cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.geo_length_m = float(self.geo_cum[-1])
        self.route_length_m = route.length_m

        diff = self.geo_length_m - route.length_m
        if abs(diff) > LENGTH_TOLERANCE_M:
            raise GeoTableError(
                f"the lon/lat track is {self.geo_length_m:,.0f} m long but the route in the "
                f"links file is {route.length_m:,.0f} m ({diff:+,.0f} m; at most "
                f"±{LENGTH_TOLERANCE_M:.0f} m allowed). Is it the same line?"
            )

        # anchors: (distance along the polyline, route distance)
        path_index = {n: i for i, n in enumerate(route.path_nodes)}
        matched = [(self.geo_cum[k], route.cum[path_index[n]])
                   for k, n in enumerate(ids) if n is not None and n in path_index]
        anchors = None
        if len(matched) >= 2:
            g, d = np.array(matched).T
            step = np.diff(d)
            if (step > 0).all() or (step < 0).all():
                anchors = (g, d)
        if anchors is not None:
            g, d = anchors
            sign = 1.0 if d[-1] > d[0] else -1.0
            # extend past the first/last matched node at the same scale
            g = np.concatenate([[0.0], g, [self.geo_length_m]])
            d = np.concatenate([[d[0] - sign * g[1]], d, [d[-1] + sign * (self.geo_length_m - g[-2])]])
            self.mapping = "node ids"
            self.matched_nodes = len(matched)
        else:
            # whole-line scaling; the table runs in the nodes file's order, so a train
            # whose path runs against that order sees it reversed
            order = {n: i for i, n in enumerate(route.nodes)}
            reversed_path = order[route.path_nodes[0]] > order[route.path_nodes[-1]]
            g = np.array([0.0, self.geo_length_m])
            d = np.array([route.length_m, 0.0] if reversed_path else [0.0, route.length_m])
            self.mapping = "scaled, reversed" if reversed_path else "scaled"
            self.matched_nodes = 0
        self._g, self._d = g, d
        self._d_increasing = d[-1] > d[0]

    def _to_xy(self, lonlat: np.ndarray) -> np.ndarray:
        lon = np.radians(lonlat[..., 0])
        lat = np.radians(lonlat[..., 1])
        return np.stack([EARTH_RADIUS_M * lon * math.cos(self.lat0), EARTH_RADIUS_M * lat], axis=-1)

    def route_distance(self, geo_m: float) -> float:
        return float(np.clip(np.interp(geo_m, self._g, self._d), 0.0, self.route_length_m))

    def geo_distance(self, route_m: float) -> float:
        if self._d_increasing:
            return float(np.interp(route_m, self._d, self._g))
        return float(np.interp(route_m, self._d[::-1], self._g[::-1]))

    def locate(self, lon: float, lat: float, near_route_m: float | None = None,
               window_m: float = 2_000.0) -> tuple[float, float]:
        """(route distance in m, distance of the fix from the track in m)."""
        p = self._to_xy(np.array([lon, lat]))
        a, b = self.xy[:-1], self.xy[1:]
        d = b - a
        t = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d ** 2).sum(axis=1), 1e-12), 0, 1)
        closest = a + t[:, None] * d
        dist2 = ((closest - p) ** 2).sum(axis=1)
        candidates = np.arange(len(dist2))
        if near_route_m is not None:
            g = self.geo_distance(near_route_m)
            mask = (self.geo_cum[1:] >= g - window_m) & (self.geo_cum[:-1] <= g + window_m)
            if mask.any():
                candidates = candidates[mask]
        i = int(candidates[np.argmin(dist2[candidates])])
        geo_m = self.geo_cum[i] + t[i] * (self.geo_cum[i + 1] - self.geo_cum[i])
        return self.route_distance(geo_m), float(math.sqrt(dist2[i]))  # offset: local x/y

    def lonlat_at(self, route_m: float) -> list[float]:
        g = self.geo_distance(route_m)
        lon = float(np.interp(g, self.geo_cum, self.lonlat[:, 0]))
        lat = float(np.interp(g, self.geo_cum, self.lonlat[:, 1]))
        return [round(lon, 7), round(lat, 7)]

    def geometry(self, route, max_points: int = 4000) -> dict:
        """What a client needs to draw the route: the line ordered from the start of
        the train's path, its stations and the link profile (limits, grades)."""
        step = max(1, len(self.lonlat) // max_points)
        idx = list(range(0, len(self.lonlat), step))
        if idx[-1] != len(self.lonlat) - 1:
            idx.append(len(self.lonlat) - 1)
        line = [
            {"distance_m": round(self.route_distance(self.geo_cum[i]), 1),
             "lon": round(float(self.lonlat[i, 0]), 7), "lat": round(float(self.lonlat[i, 1]), 7)}
            for i in idx
        ]
        line.sort(key=lambda p: p["distance_m"])
        stations = [
            {"node_id": n, "distance_m": round(float(route.cum[i]), 1),
             "lonlat": self.lonlat_at(float(route.cum[i]))}
            for i, n in enumerate(route.path_nodes)
            if route.nodes[n].is_terminal or i in (0, len(route.path_nodes) - 1)
        ]
        profile = [
            {"start_m": round(float(route.cum[i]), 1), "end_m": round(float(route.cum[i + 1]), 1),
             "speed_limit_mps": l.speed_limit_mps, "grade_perc": round(float(route.path_grades[i]), 4)}
            for i, l in enumerate(route.path_links)
        ]
        return {
            "route_length_m": route.length_m,
            "geo_length_m": self.geo_length_m,
            "length_difference_m": self.geo_length_m - route.length_m,
            "mapping": self.mapping,
            "matched_nodes": self.matched_nodes,
            "line": line,
            "stations": stations,
            "profile": profile,
        }

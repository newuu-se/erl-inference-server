import numpy as np
import pytest

from app.domain.geo import GeoTrack
from tests.conftest import LAT, LON0, N_NODES, ROUTE_LENGTH_M, gps, node_lonlat

DEG_LAT_PER_M = 1 / 111_000  # roughly, enough for an offset check


def test_ids_pin_nodes_to_route_distances(geo):
    assert geo.mapping == "node ids"
    assert geo.matched_nodes == N_NODES
    assert geo.geo_length_m == pytest.approx(ROUTE_LENGTH_M, abs=1.0)


@pytest.mark.parametrize("distance", [0.0, 750.0, 2500.0, 4999.0])
def test_a_fix_on_the_track_maps_to_its_distance(geo, distance):
    fix = gps(distance)
    d, offset = geo.locate(fix["longitude"], fix["latitude"])
    assert d == pytest.approx(distance, abs=1.0)
    assert offset == pytest.approx(0.0, abs=0.5)


def test_offset_is_the_distance_from_the_track(geo):
    fix = gps(1000.0)
    _, offset = geo.locate(fix["longitude"], fix["latitude"] + 100 * DEG_LAT_PER_M)
    assert offset == pytest.approx(100.0, rel=0.02)


def test_lonlat_at_is_the_inverse_of_locate(geo):
    lon, lat = geo.lonlat_at(1234.0)
    d, _ = geo.locate(lon, lat)
    assert d == pytest.approx(1234.0, abs=0.5)


def test_a_track_of_the_wrong_length_is_rejected(route):
    ids = list(range(1, N_NODES + 1))
    lonlat = np.array([node_lonlat(n) for n in ids])
    lonlat[:, 0] = LON0 + (lonlat[:, 0] - LON0) * 1.05  # 5 % (250 m) too long
    with pytest.raises(ValueError, match="long"):
        GeoTrack(ids, lonlat, route)


def test_geometry_lists_line_stations_and_profile(geo, route):
    g = geo.geometry(route)
    assert [s["node_id"] for s in g["stations"]] == [1, 6, 11]
    assert len(g["profile"]) == N_NODES - 1
    assert g["line"][0]["distance_m"] == 0.0
    assert g["line"][-1]["lat"] == LAT


@pytest.mark.parametrize(("trip", "mapping"), [("forward", "scaled"), ("return", "scaled, reversed")])
def test_without_matching_node_ids_the_track_is_scaled(route_files, trip, mapping):
    route, _ = route_files.load(trip)
    ids = [n + 100 for n in range(1, N_NODES + 1)]  # ids of another numbering
    track = GeoTrack(ids, np.array([node_lonlat(n) for n in range(1, N_NODES + 1)]), route)
    assert track.mapping == mapping
    assert track.matched_nodes == 0
    # the forward trip starts at node 1, the return trip at node 11
    fix = gps(1000.0)
    expected = 1000.0 if trip == "forward" else ROUTE_LENGTH_M - 1000.0
    assert track.locate(fix["longitude"], fix["latitude"])[0] == pytest.approx(expected, abs=1.0)


def test_geometry_keeps_the_last_point_when_thinned(geo, route):
    line = geo.geometry(route, max_points=3)["line"]
    assert len(line) < N_NODES
    assert line[0]["distance_m"] == 0.0
    assert line[-1]["distance_m"] == pytest.approx(ROUTE_LENGTH_M, abs=1.0)

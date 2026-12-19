"""Shared fixtures: a small synthetic route, a fake simulator and a stub policy.

The route is a straight 5 km line of 11 nodes, 500 m apart, with stations at
0, 2.5 and 5 km. The first half allows 20 m/s, the second half 10 m/s.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.domain.geo import WGS84_A, WGS84_E2
from app.domain.route import Route
from app.infrastructure.route_files import RouteFiles
from app.main import create_app

TESTS_DIR = Path(__file__).resolve().parent
FAKE_SIMULATOR = TESTS_DIR / "fake_netrainsim.py"

NODE_SPACING_M = 500.0
N_NODES = 11
ROUTE_LENGTH_M = NODE_SPACING_M * (N_NODES - 1)
STATIONS = {1, 6, 11}
GRADES = [0.5, -0.5, 1.0, 0.0, -1.0, 0.2, 0.0, 0.3, -0.3, 0.0]  # per link, % in the 1 -> 11 direction
LAT = 41.0
LON0 = 69.0
DEADLINE_S = 600


def limit_of_link(i: int) -> float:
    return 20.0 if i < (N_NODES - 1) // 2 else 10.0


def _degrees_lon_per_m(lat: float) -> float:
    phi = math.radians(lat)
    prime_vertical = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(phi) ** 2)
    return 180 / math.pi / (prime_vertical * math.cos(phi))


def node_lonlat(node_id: int) -> tuple[float, float]:
    return LON0 + (node_id - 1) * NODE_SPACING_M * _degrees_lon_per_m(LAT), LAT


def _write_route(d: Path) -> None:
    nodes = [
        f"{n}\t{500000 + (n - 1) * NODE_SPACING_M}\t4500000\t{int(n in STATIONS)}\t0\tND" for n in range(1, N_NODES + 1)
    ]
    links = [
        f"{i + 1}\t{i + 1}\t{i + 2}\t{NODE_SPACING_M}\t{limit_of_link(i)}\t0\t{GRADES[i]}\t0.0\t2\t0\t1"
        for i in range(N_NODES - 1)
    ]
    (d / "nodes.dat").write_text("Test nodes\n" + f"{N_NODES}\t1\t1\n" + "\n".join(nodes) + "\n")
    (d / "links.dat").write_text("Test links\n" + f"{N_NODES - 1}\t1\t1\n" + "\n".join(links) + "\n")
    consist = "3,1213,0.9,4,0.0024,15.02,19.6,60,1\t2,4,0.0005,15.02,19.6,39,39,0"
    for trip, path in (("forward", f"1,{N_NODES}"), ("return", f"{N_NODES},1")):
        (d / f"trains_{trip}.dat").write_text(f"Test trains\n1\n1\t{path}\t0\t0.25\t{consist}\n")
    rows = ["node_id,lon,lat"] + [f"{n},{node_lonlat(n)[0]:.9f},{LAT}" for n in range(1, N_NODES + 1)]
    (d / "nodes_lonlat.csv").write_text("\n".join(rows) + "\n")


@pytest.fixture(scope="session")
def route_files(tmp_path_factory) -> RouteFiles:
    d = tmp_path_factory.mktemp("route")
    _write_route(d)
    return RouteFiles(d, d / "nodes_lonlat.csv")


@pytest.fixture(scope="session")
def forward_route(route_files):
    return route_files.load("forward")


@pytest.fixture(scope="session")
def route(forward_route) -> Route:
    return forward_route[0]


@pytest.fixture(scope="session")
def geo(forward_route):
    return forward_route[1]


# ── API ────────────────────────────────────────────────────────────────────
class StubPolicy:
    """Deterministic stand-in for the trained actor. It returns `raw` (by default 0.6:
    drive at 80 % of the limit) and records every observation it is given."""

    def __init__(self, checkpoint: Path, raw: float = 0.6):
        self.checkpoint = checkpoint
        self.raw = raw
        self.observations: list[np.ndarray] = []

    def act(self, obs: np.ndarray, stochastic: bool = False) -> tuple[float, float]:
        self.observations.append(obs.copy())
        return self.raw, (self.raw + 1) / 2

    def default_deadline_s(self) -> int | None:
        cfg = self.checkpoint.parent / "run_config.json"  # as Policy reads it
        return json.loads(cfg.read_text()).get("deadline_s") if cfg.is_file() else None


class StubPolicyStore:
    """One StubPolicy per checkpoint, as PolicyStore loads each checkpoint once."""

    def __init__(self) -> None:
        self.policies: dict[Path, StubPolicy] = {}

    def get(self, checkpoint: Path) -> StubPolicy:
        return self.policies.setdefault(checkpoint, StubPolicy(checkpoint))


def make_settings(tmp_path: Path, route_files: RouteFiles, **overrides) -> Settings:
    checkpoints = {}
    for trip in ("forward", "return"):
        d = tmp_path / "models" / trip
        d.mkdir(parents=True)
        (d / "run_config.json").write_text(json.dumps({"deadline_s": DEADLINE_S}))
        checkpoints[trip] = d / "policy.pth"
    values = dict(
        checkpoints=checkpoints,
        simulator_bin=FAKE_SIMULATOR,
        database_path=tmp_path / "data" / "inference.db",
        sessions_dir=tmp_path / "data" / "sessions",
        route_dir=route_files.route_dir,
        geo_file=route_files.geo_file,
        max_sessions=3,
        session_idle_timeout_s=0,
        cors_origins=["*"],
    )
    return Settings(**{**values, **overrides})


@pytest.fixture
def settings(tmp_path, route_files) -> Settings:
    return make_settings(tmp_path, route_files)


@pytest.fixture
def policies() -> StubPolicyStore:
    return StubPolicyStore()


@pytest.fixture
def forward_policy(policies, settings) -> StubPolicy:
    """The stub the forward-trip sessions of `client` use."""
    return policies.get(settings.checkpoints["forward"])


@pytest.fixture
def client(settings, policies):
    with TestClient(create_app(settings, policies=policies)) as c:
        yield c


@pytest.fixture
def session_id(client) -> str:
    r = client.post("/session", data={"trip": "forward", "label": "T1"})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def gps(distance_m: float) -> dict:
    """GPS fix on the synthetic track, distance_m from node 1."""
    lon = LON0 + distance_m * _degrees_lon_per_m(LAT)
    return {"longitude": lon, "latitude": LAT}

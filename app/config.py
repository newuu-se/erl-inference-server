"""Settings, read from environment variables.

The defaults are the paths inside the Docker image. Relative paths are resolved
from the project root (/app in the image).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRIPS = ("forward", "return")
# Release version: bump VERSION in the pull request into main (see README)
VERSION = (PROJECT_DIR / "VERSION").read_text().strip()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _path(name: str, default: str) -> Path:
    p = Path(_env(name, default)).expanduser()
    return p if p.is_absolute() else PROJECT_DIR / p


@dataclass(frozen=True)
class Settings:
    checkpoints: dict[str, Path]  # trip -> policy checkpoint
    simulator_bin: Path
    database_path: Path
    sessions_dir: Path  # simulator output, one folder per session
    route_dir: Path  # NeTrainSim nodes, links and trains files
    geo_file: Path  # the track's lon/lat table
    max_sessions: int
    session_idle_timeout_s: float  # stop a session after this long without a call; 0 = never
    cors_origins: list[str]

    @classmethod
    def from_env(cls) -> Settings:
        models_dir = _path("MODELS_DIR", "/opt/uzrail/models")
        route_dir = _path("ROUTE_DIR", "/opt/uzrail/route")
        return cls(
            checkpoints={trip: models_dir / trip / "policy.pth" for trip in TRIPS},
            simulator_bin=_path("NETRAINSIM_BIN", "/opt/netrainsim/bin/NeTrainSim"),
            database_path=_path("DATABASE_PATH", "data/inference.db"),
            sessions_dir=_path("SESSIONS_DIR", "data/sessions"),
            route_dir=route_dir,
            geo_file=route_dir / "nodes_lonlat.csv",
            max_sessions=int(_env("MAX_SESSIONS", "10")),
            session_idle_timeout_s=float(_env("SESSION_IDLE_TIMEOUT_S", "1800")),
            cors_origins=[o.strip() for o in _env("CORS_ORIGINS", "*").split(",") if o.strip()],
        )

"""Settings, read from environment variables. Relative paths are from the project root."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRIPS = ("forward", "return")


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
    route_dir: Path
    geo_file: Path
    max_sessions: int
    session_idle_timeout_s: float  # stop a session after this long without a call; 0 = never
    cors_origins: list[str]

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            checkpoints={
                "forward": _path("MODEL_CHECKPOINT_PATH", "checkpoints/policy_best.pth"),
                "return": _path("MODEL_CHECKPOINT_PATH_RETURN", "checkpoints/return/policy_best.pth"),
            },
            simulator_bin=_path("NETRAINSIM_BIN", "../NeTrainSim/build-linux/src/NeTrainSimConsole/NeTrainSim"),
            database_path=_path("DATABASE_PATH", "data/inference.db"),
            sessions_dir=_path("SESSIONS_DIR", "sessions"),
            route_dir=PROJECT_DIR / "samples" / "route",
            geo_file=PROJECT_DIR / "samples" / "nodes_lonlat.csv",
            max_sessions=int(_env("MAX_SESSIONS", "10")),
            session_idle_timeout_s=float(_env("SESSION_IDLE_TIMEOUT_S", "1800")),
            cors_origins=[o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()],
        )

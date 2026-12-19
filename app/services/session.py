"""A running session: one train, its normalizer, its policy and its two simulators."""

from __future__ import annotations

import contextlib
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.domain.geo import GeoTrack
from app.domain.normalizer import Normalizer
from app.infrastructure.policy import Policy
from app.infrastructure.simulator import Simulator

HISTORY_POINTS = 300  # energy-history points per series in GET /sessions (downsampled)


@dataclass
class Session:
    id: str
    label: str
    trip: str
    directory: Path
    normalizer: Normalizer
    geo: GeoTrack
    policy: Policy
    rl_sim: Simulator
    driver_sim: Simulator
    started_monotonic: float = field(default_factory=time.monotonic)
    created_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    sim_time_s: int = 0
    prev_target: float | None = None
    last_distance_m: float | None = None
    predictions: int = 0
    # latest /predict: real speed, recommendation, position (for GET /sessions)
    latest: dict | None = None
    # [t, energy consumed so far (kWh)] for every simulated second of each simulator
    rl_energy: list = field(default_factory=list)
    driver_energy: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def checkpoint(self) -> Path:
        return self.policy.checkpoint

    def close(self) -> None:
        for sim in (self.rl_sim, self.driver_sim):
            with contextlib.suppress(Exception):
                sim.close()

    # ── simulator records ──────────────────────────────────────────────────
    def sim_lonlat(self, sim: Simulator) -> list[float] | None:
        return self.geo.lonlat_at(float(sim.state["position_m"])) if sim.state else None

    def record_step(self, sim: Simulator) -> dict:
        """The simulator's last second, also appended to its energy history."""
        st = sim.state or {}
        pos = float(st.get("position_m", 0.0))
        lon, lat = self.geo.lonlat_at(pos)
        cmd = sim.last_command or {}
        rec = {
            "t": self.sim_time_s,
            "position_m": pos,
            "speed_mps": float(st.get("speed_mps", 0.0)),
            "energy_kwh": float(st.get("energy_consumed_kwh_cum", sim.consumed_cum_kwh)),
            "lon": lon,
            "lat": lat,
            "command": None if "coast" in cmd else cmd.get("target_frac"),
        }
        history = self.rl_energy if sim is self.rl_sim else self.driver_energy
        history.append([rec["t"], rec["energy_kwh"]])
        return rec

    # ── views ──────────────────────────────────────────────────────────────
    def info(self) -> dict:
        r = self.normalizer.route
        return {
            "session_id": self.id,
            "label": self.label,
            "trip": self.trip,
            "checkpoint": str(self.checkpoint),
            "deadline_s": self.normalizer.deadline_s,
            "route_length_m": r.length_m,
            "path_nodes": len(r.path_nodes),
            "train_length_m": r.train.length_m,
            "geo": {
                "mapping": self.geo.mapping,
                "matched_nodes": self.geo.matched_nodes,
                "geo_length_m": self.geo.geo_length_m,
                "length_difference_m": self.geo.geo_length_m - r.length_m,
            },
            "normalization": {
                "speed_scale_mps": self.normalizer.speed_scale,
                "max_route_speed_limit_mps": r.max_speed_limit_mps,
                "max_abs_route_grade_perc": r.max_abs_grade_perc,
            },
            "sim_time_s": self.sim_time_s,
            "predictions": self.predictions,
        }

    def summary(self, points: int = HISTORY_POINTS) -> dict:
        """Latest speeds, recommendation, energies and positions, for GET /sessions."""
        return {
            "session_id": self.id,
            "label": self.label,
            "trip": self.trip,
            "created_at": self.created_at,
            "last_seen_s": round(time.time() - self.last_seen, 1),
            "predictions": self.predictions,
            "sim_time_s": self.sim_time_s,
            "deadline_s": self.normalizer.deadline_s,
            "route_length_m": self.normalizer.route.length_m,
            "current": self.latest,
            "rl": self._sim_summary(self.rl_sim),
            "driver": self._sim_summary(self.driver_sim),
            "energy_history": {
                "rl": downsample(self.rl_energy, points),
                "driver": downsample(self.driver_energy, points),
            },
        }

    def _sim_summary(self, sim: Simulator) -> dict:
        st = sim.state or {}
        return {
            "position_m": float(st.get("position_m", 0.0)),
            "speed_mps": float(st.get("speed_mps", 0.0)),
            "energy_kwh": float(st.get("energy_consumed_kwh_cum", sim.consumed_cum_kwh)),
            "lonlat": self.sim_lonlat(sim),
            "arrived": sim.finished,
        }


def downsample(points: list, n: int) -> list:
    """At most about n points, evenly spaced, always keeping the last one."""
    if len(points) <= n:
        return list(points)
    k = math.ceil(len(points) / n)
    out = points[::k]
    if out[-1] is not points[-1]:
        out.append(points[-1])
    return out

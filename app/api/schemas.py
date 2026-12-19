"""Request and response bodies."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    speed_mps: float = Field(ge=0, description="Current real-train speed (m/s)")
    prev_speed_mps: float = Field(ge=0, description="Previous real-train speed (m/s)")
    longitude: float = Field(ge=-180, le=180, description="GPS longitude (degrees, WGS84)")
    latitude: float = Field(ge=-90, le=90, description="GPS latitude (degrees, WGS84)")
    dt_s: float = Field(1.0, gt=0, description="Seconds between the previous and current speed")
    time_s: float | None = Field(
        None, ge=0,
        description="Seconds since departure. The simulators are advanced to this time. "
                    "Default: wall-clock time since POST /session.",
    )
    session_id: str | None = Field(
        None, description="The session from POST /session. May be left out only while a single session runs")
    stochastic: bool = Field(False, description="Sample the policy instead of taking its mean")


class SimStep(BaseModel):
    """One simulated second."""
    t: int = Field(description="Simulator time (s)")
    position_m: float
    speed_mps: float
    energy_kwh: float = Field(description="Energy consumed so far (kWh)")
    lon: float
    lat: float
    command: float | None = Field(description="target fraction of the limit, null = coast")


class SimOutput(BaseModel):
    command: dict
    state: dict | None
    lonlat: list[float] | None = Field(None, description="Where the simulated train is, [lon, lat]")
    steps: list[SimStep] = Field(
        default_factory=list,
        description="Every second simulated by this call, oldest first (the last one is `state`)")


class RLOutput(SimOutput):
    output: float = Field(description="Policy output a in [0, 1], target as a fraction of the limit")
    raw_action: float
    effective_target: float = Field(description="0 when a < 0.1 (coast), else a")


class DriverOutput(SimOutput):
    ratio: float = Field(description="Real speed / current speed limit (can exceed 1)")


class PredictResponse(BaseModel):
    session_id: str
    prediction_id: int
    time_s: float
    sim_time_s: int
    sim_steps: int
    distance_m: float
    gps_offset_m: float = Field(description="Distance of the GPS fix from the track")
    lonlat: list[float] = Field(description="The GPS fix snapped onto the track, [lon, lat]")
    speed_limit_mps: float
    acceleration_mps2: float
    observation: dict[str, float]
    rl: RLOutput
    driver: DriverOutput


class FinishResponse(BaseModel):
    session_id: str
    sim_time_s: int
    sim_steps: int
    arrived: bool
    rl: SimOutput

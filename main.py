"""FastAPI inference server for the ERL continuous-target policy.

Flow:
  POST /route     check the nodes, links, trains and lon/lat files and return the
                  route to draw, without starting anything.
  POST /session   start a new session from the built-in sample route files. The
                  server builds the route normalizer, measures the pace schedule (one
                  full-speed simulator trip, as in training) and starts two NeTrainSim
                  processes in interactive mode (-n, -l, -t, -I):
                    "rl"     driven by the policy's target,
                    "driver" driven by the real driver's speed / speed limit.
                  Several sessions (trains) run at the same time, each with its own
                  normalizer and its own two simulators.
  POST /predict   session id, real-train speed, previous speed and GPS longitude/latitude.
                  The server builds the 19 normalized features, runs the policy, advances
                  that session's simulators to the current trip time and returns both
                  states. Every call is logged to SQLite.
  GET  /sessions  every running session with its latest speeds, energies, positions and
                  energy history (for the dashboard).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic
from torch.distributions import Independent, Normal

from db import Database
from geo import GeoTableError, GeoTrack, parse_geo_table
from route import OBSERVATION_NAMES, TIME_MAX, Normalizer, Route, pace_schedule, parse_links, parse_nodes, parse_train
from simulator import Simulator, SimulatorError, floor_command, full_speed_positions, step_together

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

OBSERVATION_SIZE = 19
HIDDEN_SIZES = [256, 128, 64]
COAST_BELOW = 0.1  # policy outputs below this coast (train_env.COAST_BELOW)
FLOOR_BAND_MPS = 0.01  # train_env.FLOOR_BAND_MPS
MIN_DRIVER_FRAC = 0.001  # driver target at standstill (the simulator rejects 0)
MAX_ADVANCE_S = 6 * 3600  # one /predict never advances the simulators more than this
HISTORY_POINTS = 300  # energy-history points per series in GET /sessions (downsampled)
DEVICE = torch.device("cpu")


def _path(name: str, default: str) -> Path:
    p = Path(os.environ.get(name, "").strip() or default).expanduser()
    return p if p.is_absolute() else PROJECT_DIR / p


CHECKPOINTS = {
    "forward": _path("MODEL_CHECKPOINT_PATH", "checkpoints/policy_best.pth"),
    "return": _path("MODEL_CHECKPOINT_PATH_RETURN", "checkpoints/return/policy_best.pth"),
}
SIMULATOR_BIN = _path(
    "NETRAINSIM_BIN", "../NeTrainSim/build-linux/src/NeTrainSimConsole/NeTrainSim"
)
DATABASE_PATH = _path("DATABASE_PATH", "data/inference.db")
SESSIONS_DIR = _path("SESSIONS_DIR", "sessions")
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "").strip() or 10)
# a session that gets no call for this long is stopped (0 = never)
SESSION_IDLE_TIMEOUT_S = float(os.environ.get("SESSION_IDLE_TIMEOUT_S", "").strip() or 1800)
SAMPLE_DIR = PROJECT_DIR / "samples"


def session_route_files(trip: str) -> dict[str, Path]:
    return {
        "nodes": SAMPLE_DIR / "route" / "nodes.dat",
        "links": SAMPLE_DIR / "route" / "links.dat",
        "trains": SAMPLE_DIR / "route" / f"trains_{trip}.dat",
        "geo": SAMPLE_DIR / "nodes_lonlat.csv",
    }


# ── Policy ──────────────────────────────────────────────────────────────────
def load_actor(checkpoint_path: Path) -> ContinuousActorProbabilistic:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    prefix = next(
        (p for p in ("policy.actor.", "actor.")
         if isinstance(checkpoint, dict) and p + "sigma_param" in checkpoint),
        None,
    )
    if prefix is None:
        raise ValueError(f"{checkpoint_path} is not a continuous-policy checkpoint")
    actor = ContinuousActorProbabilistic(
        preprocess_net=Net(state_shape=(OBSERVATION_SIZE,), hidden_sizes=HIDDEN_SIZES),
        action_shape=(1,),
        unbounded=True,
    ).to(DEVICE)
    actor.load_state_dict(
        {k.removeprefix(prefix): v for k, v in checkpoint.items() if k.startswith(prefix)},
        strict=True,
    )
    actor.eval()
    return actor


def run_policy(actor, obs: np.ndarray, stochastic: bool) -> tuple[float, float]:
    """(raw Gaussian output, action a in [0, 1]); a = (clip(raw, -1, 1) + 1) / 2."""
    with torch.inference_mode():
        loc_scale, _ = actor(torch.as_tensor(obs, device=DEVICE).unsqueeze(0))
        dist = Independent(Normal(*loc_scale), 1)
        raw = float((dist.sample() if stochastic else dist.mode).reshape(-1)[0])
    return raw, (float(np.clip(raw, -1.0, 1.0)) + 1.0) / 2.0


def run_config(checkpoint_path: Path) -> dict:
    cfg = checkpoint_path.parent / "run_config.json"
    return json.loads(cfg.read_text()) if cfg.is_file() else {}


# ── Session ─────────────────────────────────────────────────────────────────
def downsample(points: list, n: int) -> list:
    """At most about n points, evenly spaced, always keeping the last one."""
    if len(points) <= n:
        return list(points)
    k = math.ceil(len(points) / n)
    out = points[::k]
    if out[-1] is not points[-1]:
        out.append(points[-1])
    return out


@dataclass
class Session:
    id: str
    label: str
    trip: str
    checkpoint: Path
    directory: Path
    normalizer: Normalizer
    geo: GeoTrack
    actor: ContinuousActorProbabilistic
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

    def close(self):
        for sim in (self.rl_sim, self.driver_sim):
            try:
                sim.close()
            except Exception:
                pass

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

    def _sim_summary(self, sim: Simulator) -> dict:
        st = sim.state or {}
        pos = float(st.get("position_m", 0.0))
        return {
            "position_m": pos,
            "speed_mps": float(st.get("speed_mps", 0.0)),
            "energy_kwh": float(st.get("energy_consumed_kwh_cum", sim.consumed_cum_kwh)),
            "lonlat": self.geo.lonlat_at(pos) if sim.state else None,
            "arrived": sim.finished,
        }

    def summary(self, points: int = HISTORY_POINTS) -> dict:
        """What the dashboard shows: latest speeds, recommendation, energies, positions."""
        now = time.time()
        return {
            "session_id": self.id,
            "label": self.label,
            "trip": self.trip,
            "created_at": self.created_at,
            "last_seen_s": round(now - self.last_seen, 1),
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


def _read_upload(upload: UploadFile) -> str:
    try:
        return upload.file.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, f"{upload.filename}: not a text file") from None


def _read_session_route_files(files: dict[str, Path]) -> tuple[str, str, str, str]:
    texts: list[str] = []
    for name, path in files.items():
        try:
            texts.append(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            raise HTTPException(500, f"Required session route file not found: {path}") from None
        except UnicodeDecodeError:
            raise HTTPException(500, f"Required session route file is not text: {path}") from None
    return texts[0], texts[1], texts[2], texts[3]


def build_route(nodes_text: str, links_text: str, trains_text: str,
                geo_text: str) -> tuple[Route, GeoTrack]:
    try:
        route = Route(parse_nodes(nodes_text), parse_links(links_text), parse_train(trains_text))
    except (ValueError, IndexError, KeyError) as exc:
        raise HTTPException(400, f"Could not read the route files: {exc}") from None
    try:
        geo = GeoTrack(*parse_geo_table(geo_text), route)
    except GeoTableError as exc:
        raise HTTPException(400, f"lon/lat table: {exc}") from None
    return route, geo


_actors_lock = threading.Lock()


def create_session(nodes_text: str, links_text: str, trains_text: str, geo_text: str,
                   trip: str, deadline_s: int | None, actors: dict, label: str = "") -> Session:
    route, geo = build_route(nodes_text, links_text, trains_text, geo_text)

    checkpoint = CHECKPOINTS[trip]
    with _actors_lock:  # the policy is loaded once and shared by all sessions of that trip
        if checkpoint not in actors:
            actors[checkpoint] = load_actor(checkpoint)
    if deadline_s is None:
        deadline_s = run_config(checkpoint).get("deadline_s")
    if not deadline_s:
        raise HTTPException(400, "deadline_s is required (no run_config.json next to the checkpoint)")

    sid = uuid.uuid4().hex[:12]
    directory = SESSIONS_DIR / sid
    directory.mkdir(parents=True)
    label = label.strip() or f"Train {sid[:4]}"
    files = {"nodes": nodes_text, "links": links_text, "trains": trains_text, "geo": geo_text}
    paths = {}
    for name, text in files.items():
        paths[name] = directory / (f"{name}.dat" if name != "geo" else "geo.txt")
        paths[name].write_text(text)
    args = (str(SIMULATOR_BIN), paths["nodes"], paths["links"], paths["trains"], directory)

    try:
        positions = full_speed_positions(*args, max_steps=2 * deadline_s)
        normalizer = Normalizer(route, int(deadline_s), pace_schedule(positions, int(deadline_s)))
        rl_sim = Simulator(*args, name="rl")
        driver_sim = Simulator(*args, name="driver")
        # first second coasts, as train_env.reset() does
        step_together([rl_sim, driver_sim], [{"coast": True}, {"coast": True}])
    except SimulatorError as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(500, f"Simulator failed to start: {exc}") from None

    s = Session(
        id=sid, label=label, trip=trip, checkpoint=checkpoint, directory=directory,
        normalizer=normalizer, geo=geo, actor=actors[checkpoint],
        rl_sim=rl_sim, driver_sim=driver_sim, sim_time_s=1,
    )
    s.rl_energy.append([1, rl_sim.consumed_cum_kwh])
    s.driver_energy.append([1, driver_sim.consumed_cum_kwh])
    return s


# ── App ─────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not SIMULATOR_BIN.is_file():
        raise RuntimeError(f"NeTrainSim binary not found: {SIMULATOR_BIN} (set NETRAINSIM_BIN)")
    app.state.db = Database(DATABASE_PATH)
    app.state.actors = {CHECKPOINTS["forward"]: load_actor(CHECKPOINTS["forward"])}
    app.state.sessions = {}  # id -> Session
    app.state.sessions_lock = threading.Lock()
    stop_reaper = threading.Event()
    if SESSION_IDLE_TIMEOUT_S > 0:
        threading.Thread(target=_reap_idle_sessions, args=(app, stop_reaper), daemon=True).start()
    yield
    stop_reaper.set()
    with app.state.sessions_lock:
        sessions = list(app.state.sessions.values())
        app.state.sessions.clear()
    for s in sessions:
        with s.lock:
            s.close()
    app.state.db.close()


def _remove_session(app: FastAPI, s: Session) -> bool:
    """Take a session out of the registry and stop its simulators."""
    with app.state.sessions_lock:
        if app.state.sessions.get(s.id) is not s:
            return False
        del app.state.sessions[s.id]
    with s.lock:
        s.close()
    return True


def _reap_idle_sessions(app: FastAPI, stop: threading.Event) -> None:
    while not stop.wait(30):
        cutoff = time.time() - SESSION_IDLE_TIMEOUT_S
        with app.state.sessions_lock:
            idle = [s for s in app.state.sessions.values() if s.last_seen < cutoff]
        for s in idle:
            _remove_session(app, s)


app = FastAPI(
    title="ERL Inference API",
    description="Train-control policy inference with two NeTrainSim shadow simulations.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)

ROUTE_FILES_DOC = {
    "nodes_file": "NeTrainSim nodes file (-n)",
    "links_file": "NeTrainSim links file (-l)",
    "trains_file": "NeTrainSim trains file (-t)",
    "geo_file": "Real longitude/latitude of the track: CSV with lon,lat columns (and "
                "optionally node_id), rows in order along the line, or a GeoJSON LineString. "
                "Its length must match the route within 50 m.",
}


def _session(request: Request, session_id: str | None = None) -> Session:
    """The session with this id. Without an id, the only running session, if there is one."""
    sessions: dict[str, Session] = request.app.state.sessions
    if session_id is None:
        if len(sessions) == 1:
            return next(iter(sessions.values()))
        if not sessions:
            raise HTTPException(409, "No session: POST /session first")
        raise HTTPException(400, f"session_id is required: {len(sessions)} sessions are running")
    s = sessions.get(session_id)
    if s is None:
        raise HTTPException(409, f"Session {session_id} is not running (stopped, idle too long, or the server restarted)")
    return s


def _check_live(request: Request, s: Session) -> None:
    """Call with s.lock held: the session may have been stopped while we waited for it."""
    if request.app.state.sessions.get(s.id) is not s:
        raise HTTPException(409, f"Session {s.id} was stopped")
    s.last_seen = time.time()


@app.get("/health")
def health(request: Request) -> dict:
    ids = list(request.app.state.sessions)
    return {"status": "ok", "sessions": len(ids), "session_ids": ids,
            "session_id": ids[0] if len(ids) == 1 else None}


@app.post("/session")
def start_session(
    request: Request,
    trip: Literal["forward", "return"] = Form("forward", description="Which policy checkpoint to use"),
    deadline_s: int | None = Form(None, description="Trip deadline in s; default from the checkpoint's run_config.json"),
    label: str = Form("", max_length=60, description="Name shown on the dashboard, e.g. the train number"),
) -> dict:
    """Start a new session: its own normalizer and its own two simulators.
    Other running sessions are left alone; pass the returned session_id to /predict."""
    if len(request.app.state.sessions) >= MAX_SESSIONS:
        raise HTTPException(429, f"{MAX_SESSIONS} sessions are already running (MAX_SESSIONS); stop one first")
    files = session_route_files(trip)
    texts = _read_session_route_files(files)
    # slow (pace trip + two simulators): done outside the registry lock, so other
    # sessions keep working while this one starts
    s = create_session(*texts, trip, deadline_s, request.app.state.actors, label)
    with request.app.state.sessions_lock:
        full = len(request.app.state.sessions) >= MAX_SESSIONS
        if not full:
            request.app.state.sessions[s.id] = s
    if full:
        s.close()
        raise HTTPException(429, f"{MAX_SESSIONS} sessions are already running (MAX_SESSIONS); stop one first")
    request.app.state.db.add_session(
        id=s.id, trip=s.trip, checkpoint=str(s.checkpoint),
        deadline_s=s.normalizer.deadline_s, route_length_m=s.normalizer.route.length_m,
        nodes_file=str(files["nodes"]), links_file=str(files["links"]),
        trains_file=str(files["trains"]), geo_file=str(files["geo"]),
    )
    return {**s.info(), "route": s.geo.geometry(s.normalizer.route),
            "rl_sim_state": s.rl_sim.state, "driver_sim_state": s.driver_sim.state}


@app.post("/route")
def preview_route(
    nodes_file: UploadFile = File(..., description=ROUTE_FILES_DOC["nodes_file"]),
    links_file: UploadFile = File(..., description=ROUTE_FILES_DOC["links_file"]),
    trains_file: UploadFile = File(..., description=ROUTE_FILES_DOC["trains_file"]),
    geo_file: UploadFile = File(..., description=ROUTE_FILES_DOC["geo_file"]),
) -> dict:
    """Check the four files and return the route to draw (line, stations, limits,
    grades), without starting a session."""
    route, geo = build_route(*[_read_upload(f) for f in (nodes_file, links_file, trains_file, geo_file)])
    return geo.geometry(route)


@app.get("/session/route")
def session_route(request: Request, session_id: str | None = None) -> dict:
    s = _session(request, session_id)
    return s.geo.geometry(s.normalizer.route)


@app.get("/session")
def get_session(request: Request, session_id: str | None = None) -> dict:
    return _session(request, session_id).info()


@app.delete("/session")
def stop_session(request: Request, session_id: str | None = None) -> dict:
    s = _session(request, session_id)
    if not _remove_session(request.app, s):
        raise HTTPException(409, f"Session {s.id} was already stopped")
    return {"stopped": s.id}


@app.get("/sessions")
def list_sessions(request: Request, points: int = HISTORY_POINTS) -> list[dict]:
    """Every running session, oldest first: the latest real and recommended speed,
    position, energy of both simulators and the energy history (downsampled to
    about `points` points per simulator)."""
    with request.app.state.sessions_lock:
        sessions = list(request.app.state.sessions.values())
    points = min(max(points, 2), 5000)
    # no session lock: a summary may be one step behind a /predict running right now
    return [s.summary(points) for s in sorted(sessions, key=lambda s: s.created_at)]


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


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    s = _session(request, payload.session_id)
    with s.lock:
        _check_live(request, s)
        n = s.normalizer
        elapsed = (payload.time_s if payload.time_s is not None
                   else time.monotonic() - s.started_monotonic)
        distance, offset = s.geo.locate(payload.longitude, payload.latitude,
                                        near_route_m=s.last_distance_m)
        acceleration = (payload.speed_mps - payload.prev_speed_mps) / payload.dt_s

        # energy and notch come from the RL simulator: the real train reports neither
        rl_state = s.rl_sim.state or {}
        obs, feats = n.observation(
            speed_mps=payload.speed_mps,
            acceleration_mps2=acceleration,
            distance_m=distance,
            step_s=elapsed,
            step_energy_kwh=s.rl_sim.last_step_energy_kwh,
            notch=float(rl_state.get("notch", 0)),
            notch_max=float(rl_state.get("notch_max", 8)),
            prev_target=s.prev_target,
        )
        raw, a = run_policy(s.actor, obs, payload.stochastic)
        target = 0.0 if a < COAST_BELOW else a
        limit = feats["speed_limit_mps"]

        # RL simulator: hold a × limit, but coast whenever the SIMULATED train is
        # faster than that (+ band), re-decided every simulated second from the RL
        # simulator's own state: the "floor" rule the policy was trained with.
        rl_command = floor_command(s.rl_sim, target, FLOOR_BAND_MPS)
        rl_step = lambda sim: floor_command(sim, target, FLOOR_BAND_MPS)  # noqa: E731
        # driver simulator: always the real driver's speed as a fraction of the
        # limit, never coast. The simulator needs a fraction in (0, 1].
        ratio = payload.speed_mps / limit if limit > 0 else 0.0
        driver_command = {"target_frac": round(min(max(ratio, MIN_DRIVER_FRAC), 1.0), 6)}

        steps = min(max(0, int(math.floor(elapsed)) - s.sim_time_s), MAX_ADVANCE_S)
        rl_steps: list[dict] = []
        driver_steps: list[dict] = []
        try:
            for _ in range(steps):
                if s.rl_sim.finished and s.driver_sim.finished:
                    break
                was = (s.rl_sim.finished, s.driver_sim.finished)
                step_together([s.rl_sim, s.driver_sim], [rl_step, driver_command])
                s.sim_time_s += 1
                if not was[0]:
                    rl_steps.append(rec := _step_record(s, s.rl_sim))
                    s.rl_energy.append([rec["t"], rec["energy_kwh"]])
                if not was[1]:
                    driver_steps.append(rec := _step_record(s, s.driver_sim))
                    s.driver_energy.append([rec["t"], rec["energy_kwh"]])
        except SimulatorError as exc:
            raise HTTPException(500, str(exc)) from None

        if steps and s.rl_sim.last_command is not None:
            rl_command = s.rl_sim.last_command  # the command of the last simulated second
        s.prev_target = target
        s.last_distance_m = distance
        s.predictions += 1
        s.latest = {
            "time_s": elapsed, "speed_mps": payload.speed_mps, "speed_limit_mps": limit,
            "rl_output": a, "coast": target == 0.0,
            "recommended_speed_mps": None if target == 0.0 else a * limit,
            "distance_m": distance, "lonlat": s.geo.lonlat_at(distance),
            "gps_lonlat": [payload.longitude, payload.latitude], "gps_offset_m": offset,
            "updated_at": time.time(),
        }
        pid = request.app.state.db.add_prediction(
            session_id=s.id, time_s=elapsed,
            speed_mps=payload.speed_mps, prev_speed_mps=payload.prev_speed_mps,
            longitude=payload.longitude, latitude=payload.latitude,
            gps_offset_m=offset, distance_m=distance, speed_limit_mps=limit,
            observation=obs.tolist(), raw_action=raw, rl_output=a, rl_command=rl_command,
            driver_ratio=ratio, driver_command=driver_command, sim_steps=steps,
            rl_sim_state=s.rl_sim.state, driver_sim_state=s.driver_sim.state,
            rl_sim_steps=rl_steps, driver_sim_steps=driver_steps,
        )
        return PredictResponse(
            session_id=s.id, prediction_id=pid, time_s=elapsed,
            sim_time_s=s.sim_time_s, sim_steps=steps,
            distance_m=distance, gps_offset_m=offset, lonlat=s.geo.lonlat_at(distance),
            speed_limit_mps=limit,
            acceleration_mps2=acceleration,
            observation=dict(zip(OBSERVATION_NAMES, obs.tolist())),
            rl=RLOutput(output=a, raw_action=raw, effective_target=target,
                        command=rl_command, state=s.rl_sim.state,
                        lonlat=_sim_lonlat(s, s.rl_sim), steps=rl_steps),
            driver=DriverOutput(ratio=ratio, command=driver_command, state=s.driver_sim.state,
                                lonlat=_sim_lonlat(s, s.driver_sim), steps=driver_steps),
        )


def _step_record(s: Session, sim: Simulator) -> dict:
    st = sim.state or {}
    pos = float(st.get("position_m", 0.0))
    lon, lat = s.geo.lonlat_at(pos)
    cmd = sim.last_command or {}
    return {
        "t": s.sim_time_s, "position_m": pos, "speed_mps": float(st.get("speed_mps", 0.0)),
        "energy_kwh": float(st.get("energy_consumed_kwh_cum", sim.consumed_cum_kwh)),
        "lon": lon, "lat": lat,
        "command": None if "coast" in cmd else cmd.get("target_frac"),
    }


class FinishResponse(BaseModel):
    session_id: str
    sim_time_s: int
    sim_steps: int
    arrived: bool
    rl: SimOutput


@app.post("/session/finish", response_model=FinishResponse)
def finish(request: Request, session_id: str | None = None) -> FinishResponse:
    """After the real train has arrived: run the RL simulator to the end of the route.

    From here the policy drives on its own simulator's state (speed, position,
    acceleration, energy, notch), one decision per simulated second with the same
    floor rule, as in training. Stops on arrival or at 2 x deadline.
    The driver simulator is left as it is."""
    s = _session(request, session_id)
    with s.lock:
        _check_live(request, s)
        n, sim = s.normalizer, s.rl_sim
        limit_s = int(TIME_MAX * n.deadline_s)
        steps: list[dict] = []
        target = s.prev_target or 0.0
        try:
            while not sim.finished and s.sim_time_s < limit_s:
                st = sim.state or {}
                obs, _ = n.observation(
                    speed_mps=float(st.get("speed_mps", 0.0)),
                    acceleration_mps2=float(st.get("acceleration_mps2", 0.0)),
                    distance_m=float(st.get("position_m", 0.0)),
                    step_s=s.sim_time_s,
                    step_energy_kwh=sim.last_step_energy_kwh,
                    notch=float(st.get("notch", 0)),
                    notch_max=float(st.get("notch_max", 8)),
                    prev_target=s.prev_target,
                )
                _, a = run_policy(s.actor, obs, False)
                target = 0.0 if a < COAST_BELOW else a
                step_together([sim], [floor_command(sim, target, FLOOR_BAND_MPS)])
                s.sim_time_s += 1
                s.prev_target = target
                steps.append(rec := _step_record(s, sim))
                s.rl_energy.append([rec["t"], rec["energy_kwh"]])
        except SimulatorError as exc:
            raise HTTPException(500, str(exc)) from None
        st = sim.state or {}
        pos = float(st.get("position_m", 0.0))
        lon, lat = s.geo.lonlat_at(pos)
        request.app.state.db.add_prediction(
            session_id=s.id, source="rl_finish", time_s=float(s.sim_time_s),
            speed_mps=float(st.get("speed_mps", 0.0)), prev_speed_mps=0.0,
            longitude=lon, latitude=lat, gps_offset_m=0.0, distance_m=pos,
            speed_limit_mps=float(st.get("speed_limit_mps", 0.0)),
            observation=[], raw_action=0.0, rl_output=target,
            rl_command=sim.last_command or {}, driver_ratio=0.0, driver_command={},
            sim_steps=len(steps), rl_sim_state=sim.state, driver_sim_state=s.driver_sim.state,
            rl_sim_steps=steps, driver_sim_steps=[],
        )
        return FinishResponse(
            session_id=s.id, sim_time_s=s.sim_time_s, sim_steps=len(steps),
            arrived=bool(sim.finished),
            rl=SimOutput(command=sim.last_command or {}, state=sim.state,
                         lonlat=[lon, lat], steps=steps),
        )


def _sim_lonlat(s: Session, sim: Simulator) -> list[float] | None:
    return s.geo.lonlat_at(float(sim.state["position_m"])) if sim.state else None


@app.get("/predictions")
def list_predictions(request: Request, session_id: str | None = None, limit: int = 100) -> list[dict]:
    """Logged /predict calls, newest first (default: the only running session).
    Works for stopped sessions too, given their id."""
    sid = session_id or _session(request).id
    return request.app.state.db.predictions(sid, min(max(limit, 1), 10_000))

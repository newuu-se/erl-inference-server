"""FastAPI inference server for the ERL continuous-target policy.

Flow:
  POST /session   upload the nodes, links and trains files. The server builds the
                  route normalizer, measures the pace schedule (one full-speed
                  simulator trip, as in training) and starts two NeTrainSim
                  processes in interactive mode (-n, -l, -t, -I):
                    "rl"     driven by the policy's target,
                    "driver" driven by the real driver's speed / speed limit.
  POST /predict   real-train speed, previous speed and (x, y) position. The server
                  builds the 19 normalized features, runs the policy, advances both
                  simulators to the current trip time and returns both states.
                  Every call is logged to SQLite.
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
from pydantic import BaseModel, Field
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic
from torch.distributions import Independent, Normal

from db import Database
from route import OBSERVATION_NAMES, Normalizer, Route, pace_schedule, parse_links, parse_nodes, parse_train
from simulator import Simulator, SimulatorError, floor_command, full_speed_positions, step_together

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

OBSERVATION_SIZE = 19
HIDDEN_SIZES = [256, 128, 64]
COAST_BELOW = 0.1  # policy outputs below this coast (train_env.COAST_BELOW)
FLOOR_BAND_MPS = 0.01  # train_env.FLOOR_BAND_MPS
MIN_DRIVER_FRAC = 0.001  # driver target at standstill (the simulator rejects 0)
MAX_ADVANCE_S = 6 * 3600  # one /predict never advances the simulators more than this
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
@dataclass
class Session:
    id: str
    trip: str
    checkpoint: Path
    directory: Path
    normalizer: Normalizer
    actor: ContinuousActorProbabilistic
    rl_sim: Simulator
    driver_sim: Simulator
    started_monotonic: float = field(default_factory=time.monotonic)
    sim_time_s: int = 0
    prev_target: float | None = None
    last_distance_m: float | None = None
    predictions: int = 0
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
            "trip": self.trip,
            "checkpoint": str(self.checkpoint),
            "deadline_s": self.normalizer.deadline_s,
            "route_length_m": r.length_m,
            "path_nodes": len(r.path_nodes),
            "train_length_m": r.train.length_m,
            "normalization": {
                "speed_scale_mps": self.normalizer.speed_scale,
                "max_route_speed_limit_mps": r.max_speed_limit_mps,
                "max_abs_route_grade_perc": r.max_abs_grade_perc,
            },
            "sim_time_s": self.sim_time_s,
            "predictions": self.predictions,
        }


def _read_upload(upload: UploadFile) -> str:
    try:
        return upload.file.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, f"{upload.filename}: not a text file") from None


def create_session(nodes_text: str, links_text: str, trains_text: str,
                   trip: str, deadline_s: int | None, actors: dict) -> Session:
    try:
        route = Route(parse_nodes(nodes_text), parse_links(links_text), parse_train(trains_text))
    except (ValueError, IndexError) as exc:
        raise HTTPException(400, f"Could not read the route files: {exc}") from None

    checkpoint = CHECKPOINTS[trip]
    if checkpoint not in actors:
        actors[checkpoint] = load_actor(checkpoint)
    if deadline_s is None:
        deadline_s = run_config(checkpoint).get("deadline_s")
    if not deadline_s:
        raise HTTPException(400, "deadline_s is required (no run_config.json next to the checkpoint)")

    sid = uuid.uuid4().hex[:12]
    directory = SESSIONS_DIR / sid
    directory.mkdir(parents=True)
    files = {"nodes": nodes_text, "links": links_text, "trains": trains_text}
    paths = {}
    for name, text in files.items():
        paths[name] = directory / f"{name}.dat"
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

    return Session(
        id=sid, trip=trip, checkpoint=checkpoint, directory=directory,
        normalizer=normalizer, actor=actors[checkpoint],
        rl_sim=rl_sim, driver_sim=driver_sim, sim_time_s=1,
    )


# ── App ─────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not SIMULATOR_BIN.is_file():
        raise RuntimeError(f"NeTrainSim binary not found: {SIMULATOR_BIN} (set NETRAINSIM_BIN)")
    app.state.db = Database(DATABASE_PATH)
    app.state.actors = {CHECKPOINTS["forward"]: load_actor(CHECKPOINTS["forward"])}
    app.state.session = None
    app.state.session_lock = threading.Lock()
    yield
    if app.state.session is not None:
        app.state.session.close()
    app.state.db.close()


app = FastAPI(
    title="ERL Inference API",
    description="Train-control policy inference with two NeTrainSim shadow simulations.",
    lifespan=lifespan,
)


def _session(request: Request, session_id: str | None = None) -> Session:
    s: Session | None = request.app.state.session
    if s is None:
        raise HTTPException(409, "No session: POST /session with the route files first")
    if session_id is not None and session_id != s.id:
        raise HTTPException(409, f"Session {session_id} is not the active session ({s.id})")
    return s


@app.get("/health")
def health(request: Request) -> dict:
    s = request.app.state.session
    return {"status": "ok", "session_id": s.id if s else None}


@app.post("/session")
def start_session(
    request: Request,
    nodes_file: UploadFile = File(..., description="NeTrainSim nodes file (-n)"),
    links_file: UploadFile = File(..., description="NeTrainSim links file (-l)"),
    trains_file: UploadFile = File(..., description="NeTrainSim trains file (-t)"),
    trip: Literal["forward", "return"] = Form("forward", description="Which policy checkpoint to use"),
    deadline_s: int | None = Form(None, description="Trip deadline in s; default from the checkpoint's run_config.json"),
) -> dict:
    """Set up the normalizer from the route files and start both simulators.
    Replaces any running session."""
    texts = [_read_upload(f) for f in (nodes_file, links_file, trains_file)]
    with request.app.state.session_lock:
        old = request.app.state.session
        request.app.state.session = None
        if old is not None:
            with old.lock:
                old.close()
        s = create_session(*texts, trip, deadline_s, request.app.state.actors)
        request.app.state.db.add_session(
            id=s.id, trip=s.trip, checkpoint=str(s.checkpoint),
            deadline_s=s.normalizer.deadline_s, route_length_m=s.normalizer.route.length_m,
            nodes_file=nodes_file.filename or "", links_file=links_file.filename or "",
            trains_file=trains_file.filename or "",
        )
        request.app.state.session = s
    return {**s.info(), "rl_sim_state": s.rl_sim.state, "driver_sim_state": s.driver_sim.state}


@app.get("/session")
def get_session(request: Request) -> dict:
    return _session(request).info()


@app.delete("/session")
def stop_session(request: Request) -> dict:
    with request.app.state.session_lock:
        s = _session(request)
        with s.lock:
            s.close()
        request.app.state.session = None
    return {"stopped": s.id}


class PredictRequest(BaseModel):
    speed_mps: float = Field(ge=0, description="Current real-train speed (m/s)")
    prev_speed_mps: float = Field(ge=0, description="Previous real-train speed (m/s)")
    x: float = Field(description="Current position, same coordinate system as the nodes file")
    y: float = Field(description="Current position, same coordinate system as the nodes file")
    dt_s: float = Field(1.0, gt=0, description="Seconds between the previous and current speed")
    time_s: float | None = Field(
        None, ge=0,
        description="Seconds since departure. The simulators are advanced to this time. "
                    "Default: wall-clock time since POST /session.",
    )
    session_id: str | None = Field(None, description="Optional check that this is the active session")
    stochastic: bool = Field(False, description="Sample the policy instead of taking its mean")


class SimOutput(BaseModel):
    command: dict
    state: dict | None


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
    lateral_offset_m: float
    speed_limit_mps: float
    acceleration_mps2: float
    observation: dict[str, float]
    rl: RLOutput
    driver: DriverOutput


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    s = _session(request, payload.session_id)
    with s.lock:
        if request.app.state.session is not s:
            raise HTTPException(409, "Session was replaced")
        n = s.normalizer
        elapsed = (payload.time_s if payload.time_s is not None
                   else time.monotonic() - s.started_monotonic)
        distance, offset = n.route.project(payload.x, payload.y, near_m=s.last_distance_m)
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
        try:
            for _ in range(steps):
                if s.rl_sim.finished and s.driver_sim.finished:
                    break
                step_together([s.rl_sim, s.driver_sim], [rl_step, driver_command])
                s.sim_time_s += 1
        except SimulatorError as exc:
            raise HTTPException(500, str(exc)) from None

        if steps and s.rl_sim.last_command is not None:
            rl_command = s.rl_sim.last_command  # the command of the last simulated second
        s.prev_target = target
        s.last_distance_m = distance
        s.predictions += 1
        pid = request.app.state.db.add_prediction(
            session_id=s.id, time_s=elapsed,
            speed_mps=payload.speed_mps, prev_speed_mps=payload.prev_speed_mps,
            x=payload.x, y=payload.y, distance_m=distance, speed_limit_mps=limit,
            observation=obs.tolist(), raw_action=raw, rl_output=a, rl_command=rl_command,
            driver_ratio=ratio, driver_command=driver_command, sim_steps=steps,
            rl_sim_state=s.rl_sim.state, driver_sim_state=s.driver_sim.state,
        )
        return PredictResponse(
            session_id=s.id, prediction_id=pid, time_s=elapsed,
            sim_time_s=s.sim_time_s, sim_steps=steps,
            distance_m=distance, lateral_offset_m=offset, speed_limit_mps=limit,
            acceleration_mps2=acceleration,
            observation=dict(zip(OBSERVATION_NAMES, obs.tolist())),
            rl=RLOutput(output=a, raw_action=raw, effective_target=target,
                        command=rl_command, state=s.rl_sim.state),
            driver=DriverOutput(ratio=ratio, command=driver_command, state=s.driver_sim.state),
        )


@app.get("/predictions")
def list_predictions(request: Request, session_id: str | None = None, limit: int = 100) -> list[dict]:
    """Logged /predict calls, newest first (default: the active session)."""
    sid = session_id or _session(request).id
    return request.app.state.db.predictions(sid, min(max(limit, 1), 10_000))

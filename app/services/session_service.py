"""Session use cases: start, predict, finish, stop and the idle-session reaper.

Several sessions (trains) run at once; each has its own normalizer and its own two
NeTrainSim simulators: "rl", driven by the policy, and "driver", driven by the real
driver's speed.
"""

from __future__ import annotations

import math
import shutil
import threading
import time
import uuid

from app.config import Settings
from app.domain.control import coast, driver_command, effective_target, floor_command
from app.domain.geo import GeoTrack
from app.domain.normalizer import OBSERVATION_NAMES, TIME_MAX, Normalizer, pace_schedule
from app.domain.route import Route
from app.infrastructure.database import Database
from app.infrastructure.policy import PolicyStore
from app.infrastructure.route_files import RouteFiles
from app.infrastructure.simulator import Simulator, SimulatorError, full_speed_positions, step_together
from app.services.errors import (
    AmbiguousSessionError,
    InvalidRequestError,
    NoSessionError,
    SessionNotRunningError,
    TooManySessionsError,
)
from app.services.session import HISTORY_POINTS, Session

MAX_ADVANCE_S = 6 * 3600  # one /predict never advances the simulators more than this
REAP_INTERVAL_S = 30


class SessionService:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        policies: PolicyStore,
        route_files: RouteFiles,
        routes: dict[str, tuple[Route, GeoTrack]],
    ):
        self._settings = settings
        self._db = db
        self._policies = policies
        self._route_files = route_files
        self._routes = routes
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        self._stop_reaper = threading.Event()

    # ── lifecycle ──────────────────────────────────────────────────────────
    def start_reaper(self) -> None:
        if self._settings.session_idle_timeout_s > 0:
            threading.Thread(target=self._reap_idle_sessions, daemon=True).start()

    def shutdown(self) -> None:
        self._stop_reaper.set()
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for s in sessions:
            with s.lock:
                s.close()

    def _reap_idle_sessions(self) -> None:
        while not self._stop_reaper.wait(REAP_INTERVAL_S):
            cutoff = time.time() - self._settings.session_idle_timeout_s
            with self._lock:
                idle = [s for s in self._sessions.values() if s.last_seen < cutoff]
            for s in idle:
                self._remove(s)

    # ── lookup ─────────────────────────────────────────────────────────────
    def session_ids(self) -> list[str]:
        return list(self._sessions)

    def get(self, session_id: str | None = None) -> Session:
        """The session with this id. Without an id, the only running session, if there is one."""
        if session_id is None:
            if len(self._sessions) == 1:
                return next(iter(self._sessions.values()))
            if not self._sessions:
                raise NoSessionError("No session: POST /session first")
            raise AmbiguousSessionError(f"session_id is required: {len(self._sessions)} sessions are running")
        s = self._sessions.get(session_id)
        if s is None:
            raise SessionNotRunningError(
                f"Session {session_id} is not running (stopped, idle too long, or the server restarted)"
            )
        return s

    def summaries(self, points: int = HISTORY_POINTS) -> list[dict]:
        """Every running session, oldest first."""
        with self._lock:
            sessions = list(self._sessions.values())
        points = min(max(points, 2), 5000)
        # no session lock: a summary may be one step behind a /predict running right now
        return [s.summary(points) for s in sorted(sessions, key=lambda s: s.created_at)]

    def predictions(self, session_id: str | None, limit: int) -> list[dict]:
        sid = session_id or self.get().id
        return self._db.predictions(sid, min(max(limit, 1), 10_000))

    # ── start / stop ───────────────────────────────────────────────────────
    def start(self, trip: str, deadline_s: int | None, label: str = "") -> Session:
        """Start a new session; other running sessions are left alone."""
        self._check_capacity()
        # slow (pace trip + two simulators): done outside the registry lock, so other
        # sessions keep working while this one starts
        s = self._create(trip, deadline_s, label)
        with self._lock:
            full = len(self._sessions) >= self._settings.max_sessions
            if not full:
                self._sessions[s.id] = s
        if full:
            s.close()
            raise self._full_error()
        files = self._route_files.paths(trip)
        self._db.add_session(
            id=s.id,
            trip=s.trip,
            checkpoint=str(s.checkpoint),
            deadline_s=s.normalizer.deadline_s,
            route_length_m=s.normalizer.route.length_m,
            nodes_file=str(files["nodes"]),
            links_file=str(files["links"]),
            trains_file=str(files["trains"]),
            geo_file=str(self._route_files.geo_file),
        )
        return s

    def stop(self, session_id: str | None) -> str:
        s = self.get(session_id)
        if not self._remove(s):
            raise SessionNotRunningError(f"Session {s.id} was already stopped")
        return s.id

    def _check_capacity(self) -> None:
        if len(self._sessions) >= self._settings.max_sessions:
            raise self._full_error()

    def _full_error(self) -> TooManySessionsError:
        n = self._settings.max_sessions
        return TooManySessionsError(f"{n} sessions are already running (MAX_SESSIONS); stop one first")

    def _create(self, trip: str, deadline_s: int | None, label: str) -> Session:
        route, geo = self._routes[trip]
        policy = self._policies.get(self._settings.checkpoints[trip])
        deadline_s = deadline_s if deadline_s is not None else policy.default_deadline_s()
        if not deadline_s:
            raise InvalidRequestError("deadline_s is required (no run_config.json next to the checkpoint)")

        sid = uuid.uuid4().hex[:12]
        directory = self._settings.sessions_dir / sid
        directory.mkdir(parents=True)
        files = self._route_files.paths(trip)
        args = (str(self._settings.simulator_bin), files["nodes"], files["links"], files["trains"], directory)
        try:
            positions = full_speed_positions(*args, max_steps=2 * deadline_s)
            normalizer = Normalizer(route, int(deadline_s), pace_schedule(positions, int(deadline_s)))
            rl_sim = Simulator(*args, name="rl")
            driver_sim = Simulator(*args, name="driver")
            # the first second coasts, as train_env.reset() does
            step_together([rl_sim, driver_sim], [coast(), coast()])
        except SimulatorError as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise SimulatorError(f"Simulator failed to start: {exc}") from None

        s = Session(
            id=sid,
            label=label.strip() or f"Train {sid[:4]}",
            trip=trip,
            directory=directory,
            normalizer=normalizer,
            geo=geo,
            policy=policy,
            rl_sim=rl_sim,
            driver_sim=driver_sim,
            sim_time_s=1,
        )
        s.rl_energy.append([1, rl_sim.consumed_cum_kwh])
        s.driver_energy.append([1, driver_sim.consumed_cum_kwh])
        return s

    def _remove(self, s: Session) -> bool:
        """Take a session out of the registry and stop its simulators."""
        with self._lock:
            if self._sessions.get(s.id) is not s:
                return False
            del self._sessions[s.id]
        with s.lock:
            s.close()
        return True

    def _touch(self, s: Session) -> None:
        """Call with s.lock held: the session may have been stopped while we waited for it."""
        if self._sessions.get(s.id) is not s:
            raise SessionNotRunningError(f"Session {s.id} was stopped")
        s.last_seen = time.time()

    # ── predict ────────────────────────────────────────────────────────────
    def predict(
        self,
        *,
        speed_mps: float,
        prev_speed_mps: float,
        longitude: float,
        latitude: float,
        dt_s: float = 1.0,
        time_s: float | None = None,
        session_id: str | None = None,
        stochastic: bool = False,
    ) -> dict:
        """Run the policy on the real train's state and advance both simulators to time_s."""
        s = self.get(session_id)
        with s.lock:
            self._touch(s)
            elapsed = time_s if time_s is not None else time.monotonic() - s.started_monotonic
            distance, offset = s.geo.locate(longitude, latitude, near_route_m=s.last_distance_m)
            acceleration = (speed_mps - prev_speed_mps) / dt_s

            # energy and notch come from the rl simulator: the real train reports neither
            rl_state = s.rl_sim.state or {}
            obs, feats = s.normalizer.observation(
                speed_mps=speed_mps,
                acceleration_mps2=acceleration,
                distance_m=distance,
                step_s=elapsed,
                step_energy_kwh=s.rl_sim.last_step_energy_kwh,
                notch=float(rl_state.get("notch", 0)),
                notch_max=float(rl_state.get("notch_max", 8)),
                prev_target=s.prev_target,
            )
            raw, a = s.policy.act(obs, stochastic)
            target = effective_target(a)
            limit = feats["speed_limit_mps"]
            rl_command = floor_command(s.rl_sim, target)
            ratio, drv_command = driver_command(speed_mps, limit)

            steps = min(max(0, math.floor(elapsed) - s.sim_time_s), MAX_ADVANCE_S)
            rl_steps, driver_steps = self._advance(s, steps, target, drv_command)
            if steps and s.rl_sim.last_command is not None:
                rl_command = s.rl_sim.last_command  # the command of the last simulated second

            s.prev_target = target
            s.last_distance_m = distance
            s.predictions += 1
            s.latest = {
                "time_s": elapsed,
                "speed_mps": speed_mps,
                "speed_limit_mps": limit,
                "rl_output": a,
                "coast": target == 0.0,
                "recommended_speed_mps": None if target == 0.0 else a * limit,
                "distance_m": distance,
                "lonlat": s.geo.lonlat_at(distance),
                "gps_lonlat": [longitude, latitude],
                "gps_offset_m": offset,
                "updated_at": time.time(),
            }
            pid = self._db.add_prediction(
                session_id=s.id,
                time_s=elapsed,
                speed_mps=speed_mps,
                prev_speed_mps=prev_speed_mps,
                longitude=longitude,
                latitude=latitude,
                gps_offset_m=offset,
                distance_m=distance,
                speed_limit_mps=limit,
                observation=obs.tolist(),
                raw_action=raw,
                rl_output=a,
                rl_command=rl_command,
                driver_ratio=ratio,
                driver_command=drv_command,
                sim_steps=steps,
                rl_sim_state=s.rl_sim.state,
                driver_sim_state=s.driver_sim.state,
                rl_sim_steps=rl_steps,
                driver_sim_steps=driver_steps,
            )
            return {
                "session_id": s.id,
                "prediction_id": pid,
                "time_s": elapsed,
                "sim_time_s": s.sim_time_s,
                "sim_steps": steps,
                "distance_m": distance,
                "gps_offset_m": offset,
                "lonlat": s.geo.lonlat_at(distance),
                "speed_limit_mps": limit,
                "acceleration_mps2": acceleration,
                "observation": dict(zip(OBSERVATION_NAMES, obs.tolist(), strict=True)),
                "rl": {
                    "output": a,
                    "raw_action": raw,
                    "effective_target": target,
                    "command": rl_command,
                    "state": s.rl_sim.state,
                    "lonlat": s.sim_lonlat(s.rl_sim),
                    "steps": rl_steps,
                },
                "driver": {
                    "ratio": ratio,
                    "command": drv_command,
                    "state": s.driver_sim.state,
                    "lonlat": s.sim_lonlat(s.driver_sim),
                    "steps": driver_steps,
                },
            }

    @staticmethod
    def _advance(s: Session, steps: int, target: float, drv_command: dict) -> tuple[list[dict], list[dict]]:
        """Step both simulators together, one second at a time. The rl simulator holds
        target x limit but coasts whenever its own train is faster, re-decided every
        simulated second: the "floor" rule the policy was trained with."""
        rl_steps: list[dict] = []
        driver_steps: list[dict] = []
        for _ in range(steps):
            if s.rl_sim.finished and s.driver_sim.finished:
                break
            rl_was_done, driver_was_done = s.rl_sim.finished, s.driver_sim.finished
            step_together([s.rl_sim, s.driver_sim], [lambda sim: floor_command(sim, target), drv_command])
            s.sim_time_s += 1
            if not rl_was_done:
                rl_steps.append(s.record_step(s.rl_sim))
            if not driver_was_done:
                driver_steps.append(s.record_step(s.driver_sim))
        return rl_steps, driver_steps

    # ── finish ─────────────────────────────────────────────────────────────
    def finish(self, session_id: str | None) -> dict:
        """After the real train has arrived: let the policy drive the rl simulator to the
        end of the route on the simulator's own state, one decision per simulated
        second with the floor rule, as in training. Stops on arrival or at 2 x deadline.
        The driver simulator is left as it is."""
        s = self.get(session_id)
        with s.lock:
            self._touch(s)
            n, sim = s.normalizer, s.rl_sim
            limit_s = int(TIME_MAX * n.deadline_s)
            steps: list[dict] = []
            target = s.prev_target or 0.0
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
                _, a = s.policy.act(obs)
                target = effective_target(a)
                step_together([sim], [floor_command(sim, target)])
                s.sim_time_s += 1
                s.prev_target = target
                steps.append(s.record_step(sim))

            st = sim.state or {}
            pos = float(st.get("position_m", 0.0))
            lon, lat = s.geo.lonlat_at(pos)
            self._db.add_prediction(
                session_id=s.id,
                source="rl_finish",
                time_s=float(s.sim_time_s),
                speed_mps=float(st.get("speed_mps", 0.0)),
                prev_speed_mps=0.0,
                longitude=lon,
                latitude=lat,
                gps_offset_m=0.0,
                distance_m=pos,
                speed_limit_mps=float(st.get("speed_limit_mps", 0.0)),
                observation=[],
                raw_action=0.0,
                rl_output=target,
                rl_command=sim.last_command or {},
                driver_ratio=0.0,
                driver_command={},
                sim_steps=len(steps),
                rl_sim_state=sim.state,
                driver_sim_state=s.driver_sim.state,
                rl_sim_steps=steps,
                driver_sim_steps=[],
            )
            return {
                "session_id": s.id,
                "sim_time_s": s.sim_time_s,
                "sim_steps": len(steps),
                "arrived": bool(sim.finished),
                "rl": {"command": sim.last_command or {}, "state": sim.state, "lonlat": [lon, lat], "steps": steps},
            }

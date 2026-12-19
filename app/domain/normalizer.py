"""The policy's 19-float observation, normalized exactly like in training
(rl/train_env.py in uzrail-energy-saving-rl-model), so the policy sees real-train
data the same way it saw the simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.domain.route import Route

# ── Normalization constants (from training) ─────────────────────────────────
SPEED_HEADROOM = 0.95  # speed / (max route limit / 0.95)
ENERGY_MAX = 1.5  # kWh per simulator second
MAXSPEED_MAX = 22.22  # m/s, speed-limit features
TIME_MAX = 2.0  # time_frac cap
ACC_MAX = 2.0  # m/s²
NEXT_STOP_MAX = 10_000.0  # m
# NeTrainSim reads the tip's link (grade, curvature, speed limit, next station)
# BEFORE it moves the train each second, so the state it reports, which the policy
# was trained on, describes where the train was one second earlier. The normalizer
# reads those four features at distance - speed * REPORT_LAG_S to match. Measured
# on the training route: this agrees with the simulator's link 93 % of the time,
# the current position only 80 %. Set to 0 to use the current position.
REPORT_LAG_S = 1.0

OBS_LOW = np.array(
    [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]
    + [-1.0] * 3 + [0.0] * 3 + [0.0] + [0.0] * 2,
    dtype=np.float32,
)
OBS_HIGH = np.array(
    [2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0]
    + [1.0] * 3 + [2.0] * 3 + [1.0] + [1.0] * 2,
    dtype=np.float32,
)
OBSERVATION_NAMES = [
    "speed",
    "position",
    "grade",
    "curvature",
    "step_energy",
    "speed_limit",
    "time_frac",
    "behind_frac",
    "acceleration",
    "notch",
    "grade_ahead_500m",
    "grade_ahead_1km",
    "grade_ahead_2km",
    "speed_limit_min_ahead_500m",
    "speed_limit_min_ahead_1km",
    "speed_limit_min_ahead_2km",
    "next_stop",
    "prev_target",
    "prev_coast",
]
OBSERVATION_SIZE = len(OBSERVATION_NAMES)


# ── Pace schedule (train_env._pace_schedule) ────────────────────────────────
def pace_schedule(full_speed_positions: list[float], deadline_s: int) -> np.ndarray:
    """Schedule position (m) after each second 0..deadline: the full-speed trip
    stretched to arrive exactly at the deadline."""
    full_s = len(full_speed_positions) - 1
    stretched = np.arange(deadline_s + 1) * full_s / deadline_s
    return np.interp(stretched, np.arange(full_s + 1), full_speed_positions)


# ── Observation ─────────────────────────────────────────────────────────────
@dataclass
class Normalizer:
    route: Route
    deadline_s: int
    schedule: np.ndarray

    @property
    def speed_scale(self) -> float:
        return self.route.max_speed_limit_mps / SPEED_HEADROOM

    def behind_frac(self, step: float, position_m: float) -> float:
        s = int(step)
        target = float(self.schedule[s]) if s < len(self.schedule) else self.route.length_m
        return max(0.0, target - position_m) / self.route.length_m

    def observation(
        self,
        *,
        speed_mps: float,
        acceleration_mps2: float,
        distance_m: float,
        step_s: float,
        step_energy_kwh: float,
        notch: float,
        notch_max: float,
        prev_target: float | None,
    ) -> tuple[np.ndarray, dict]:
        r = self.route
        f = r.features(distance_m, max(0.0, distance_m - speed_mps * REPORT_LAG_S))
        prev = [0.0, 0.0] if prev_target is None else [prev_target, float(prev_target == 0.0)]
        obs = np.array(
            [
                speed_mps / self.speed_scale,
                distance_m / r.length_m,
                f["grade_perc"] / r.max_abs_grade_perc,
                f["curvature_perc"],
                step_energy_kwh / ENERGY_MAX,
                f["speed_limit_mps"] / MAXSPEED_MAX,
                min(step_s / self.deadline_s, TIME_MAX),
                self.behind_frac(step_s, distance_m),
                acceleration_mps2 / ACC_MAX,
                notch / max(1.0, notch_max),
                *[g / r.max_abs_grade_perc for g in f["grade_ahead_perc"]],
                *[v / MAXSPEED_MAX for v in f["speed_limit_min_ahead_mps"]],
                min(f["next_stop_m"], NEXT_STOP_MAX) / NEXT_STOP_MAX,
                *prev,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, OBS_LOW, OBS_HIGH), f

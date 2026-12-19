"""How policy outputs and real speeds become simulator commands, as in training
(rl/train_env.py in uzrail-energy-saving-rl-model).

A command is {"target_frac": f} (hold f x the speed limit) or {"coast": True}.
"""

from __future__ import annotations

from typing import Protocol

COAST_BELOW = 0.1  # policy outputs below this coast (train_env.COAST_BELOW)
FLOOR_BAND_MPS = 0.01  # train_env.FLOOR_BAND_MPS
MIN_DRIVER_FRAC = 0.001  # driver target at standstill (the simulator rejects 0)


class SimulatedTrain(Protocol):
    state: dict | None
    last_command: dict | None
    last_step_energy_kwh: float
    last_step_regen_kwh: float


def coast() -> dict:
    return {"coast": True}


def effective_target(action: float) -> float:
    """The policy's target as a fraction of the limit; 0 means coast."""
    return 0.0 if action < COAST_BELOW else action


def floor_command(sim: SimulatedTrain, target: float, band_mps: float = FLOOR_BAND_MPS) -> dict:
    """train_env.NeTrainSimEnv._command under "floor" semantics, from the
    simulator's own last state: hold target x limit, but coast when the simulated
    train is faster than that (+ band) or braked in the last second."""
    if target <= 0.0:
        return coast()
    st = sim.state or {}
    faster = float(st.get("speed_mps", 0.0)) > target * float(st.get("speed_limit_mps", 0.0)) + band_mps
    braked = (
        sim.last_command is not None
        and "coast" not in sim.last_command
        and sim.last_step_regen_kwh > 1e-9
        and sim.last_step_energy_kwh <= 1e-9
    )
    return coast() if faster or braked else {"target_frac": round(target, 6)}


def driver_command(speed_mps: float, limit_mps: float) -> tuple[float, dict]:
    """(real speed / limit, the driver simulator's command). The driver never coasts;
    the simulator needs a fraction in (0, 1]."""
    ratio = speed_mps / limit_mps if limit_mps > 0 else 0.0
    return ratio, {"target_frac": round(min(max(ratio, MIN_DRIVER_FRAC), 1.0), 6)}

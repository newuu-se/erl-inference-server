from types import SimpleNamespace

import pytest

from app.domain.control import COAST_BELOW, driver_command, effective_target, floor_command


def sim(speed=10.0, limit=20.0, last_command=None, energy=0.1, regen=0.0):
    return SimpleNamespace(
        state={"speed_mps": speed, "speed_limit_mps": limit},
        last_command=last_command,
        last_step_energy_kwh=energy,
        last_step_regen_kwh=regen,
    )


def test_small_policy_outputs_mean_coast():
    assert effective_target(COAST_BELOW - 0.01) == 0.0
    assert effective_target(0.5) == 0.5


def test_floor_command_holds_the_target_while_slower():
    assert floor_command(sim(speed=10.0), 0.8) == {"target_frac": 0.8}


def test_floor_command_coasts_when_faster_than_the_target():
    assert floor_command(sim(speed=17.0), 0.8) == {"coast": True}


def test_floor_command_coasts_after_braking():
    braked = sim(speed=10.0, last_command={"target_frac": 0.8}, energy=0.0, regen=0.2)
    assert floor_command(braked, 0.8) == {"coast": True}


def test_zero_target_coasts():
    assert floor_command(sim(), 0.0) == {"coast": True}


@pytest.mark.parametrize(
    ("speed", "limit", "ratio", "frac"),
    [
        (10.0, 20.0, 0.5, 0.5),
        (24.0, 20.0, 1.2, 1.0),  # over the limit: ratio reported, command clipped
        (0.0, 20.0, 0.0, 0.001),  # standstill: the simulator rejects 0
        (5.0, 0.0, 0.0, 0.001),  # no limit
    ],
)
def test_driver_command(speed, limit, ratio, frac):
    r, command = driver_command(speed, limit)
    assert r == pytest.approx(ratio)
    assert command == {"target_frac": frac}

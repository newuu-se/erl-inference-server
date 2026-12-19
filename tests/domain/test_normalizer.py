import numpy as np
import pytest

from app.domain.normalizer import (
    OBS_HIGH,
    OBS_LOW,
    OBSERVATION_NAMES,
    OBSERVATION_SIZE,
    SPEED_HEADROOM,
    Normalizer,
    pace_schedule,
)

DEADLINE_S = 600


@pytest.fixture
def normalizer(route):
    full_speed = list(np.linspace(0.0, route.length_m, 301))  # arrives in 300 s
    return Normalizer(route, DEADLINE_S, pace_schedule(full_speed, DEADLINE_S))


def observe(normalizer, **overrides):
    values = dict(
        speed_mps=10.0,
        acceleration_mps2=0.5,
        distance_m=1000.0,
        step_s=120.0,
        step_energy_kwh=0.3,
        notch=4,
        notch_max=8,
        prev_target=None,
    )
    obs, _ = normalizer.observation(**{**values, **overrides})
    return dict(zip(OBSERVATION_NAMES, obs, strict=True))


def test_pace_schedule_stretches_the_full_speed_trip_to_the_deadline():
    schedule = pace_schedule([0.0, 10.0, 20.0], deadline_s=4)
    assert schedule.tolist() == [0.0, 5.0, 10.0, 15.0, 20.0]


def test_observation_has_19_features_within_bounds(normalizer):
    obs, features = normalizer.observation(
        speed_mps=50.0,
        acceleration_mps2=-9.0,
        distance_m=1000.0,
        step_s=10_000.0,
        step_energy_kwh=9.0,
        notch=8,
        notch_max=8,
        prev_target=0.7,
    )
    assert obs.shape == (OBSERVATION_SIZE,) == (19,)
    assert (obs >= OBS_LOW).all()
    assert (obs <= OBS_HIGH).all()
    assert features["speed_limit_mps"] == 20.0


def test_features_are_normalized_like_training(normalizer, route):
    o = observe(normalizer)
    assert o["speed"] == pytest.approx(10.0 / (route.max_speed_limit_mps / SPEED_HEADROOM))
    assert o["position"] == pytest.approx(1000.0 / route.length_m)
    assert o["time_frac"] == pytest.approx(120.0 / DEADLINE_S)
    assert o["notch"] == pytest.approx(0.5)
    assert o["acceleration"] == pytest.approx(0.25)


def test_behind_frac_measures_lag_against_the_schedule(normalizer, route):
    # at 120 s the schedule is at 1000 m (the full-speed trip stretched 2x)
    assert observe(normalizer, step_s=120.0, distance_m=1000.0)["behind_frac"] == pytest.approx(0.0, abs=1e-6)
    assert observe(normalizer, step_s=120.0, distance_m=500.0)["behind_frac"] == pytest.approx(500.0 / route.length_m)
    assert observe(normalizer, step_s=120.0, distance_m=2000.0)["behind_frac"] == 0.0


@pytest.mark.parametrize(("prev_target", "expected"), [(None, (0.0, 0.0)), (0.0, (0.0, 1.0)), (0.6, (0.6, 0.0))])
def test_previous_target_and_coast_flag(normalizer, prev_target, expected):
    o = observe(normalizer, prev_target=prev_target)
    assert (o["prev_target"], o["prev_coast"]) == pytest.approx(expected)

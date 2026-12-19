import pytest

from app.infrastructure.simulator import Simulator, SimulatorError, full_speed_positions, step_together
from tests.conftest import FAKE_SIMULATOR, ROUTE_LENGTH_M


@pytest.fixture
def files(route_files):
    p = route_files.paths("forward")
    return str(FAKE_SIMULATOR), p["nodes"], p["links"], p["trains"]


@pytest.fixture
def sim(files, tmp_path):
    s = Simulator(*files, tmp_path, name="rl")
    yield s
    s.close()


def test_one_command_advances_one_second(sim):
    state = sim.step({"target_frac": 1.0})
    assert state["time_s"] == 1
    assert sim.state is state
    assert sim.last_command == {"target_frac": 1.0}


def test_energy_is_tracked_per_step(sim):
    sim.step({"target_frac": 1.0})
    first = sim.consumed_cum_kwh
    sim.step({"target_frac": 1.0})
    assert sim.last_step_energy_kwh == pytest.approx(sim.consumed_cum_kwh - first)
    assert sim.last_step_energy_kwh > 0


def test_step_together_accepts_commands_and_callables(files, tmp_path):
    a, b = Simulator(*files, tmp_path, name="a"), Simulator(*files, tmp_path, name="b")
    try:
        step_together([a, b], [{"target_frac": 1.0}, lambda s: {"coast": True}])
        assert a.state["speed_mps"] > 0
        assert b.state["speed_mps"] == 0
    finally:
        a.close()
        b.close()


def test_full_speed_trip_arrives(files, tmp_path):
    positions = full_speed_positions(*files, tmp_path, max_steps=2000)
    assert positions[0] == 0.0
    assert positions[-1] == pytest.approx(ROUTE_LENGTH_M)


def test_full_speed_trip_that_never_arrives_fails(files, tmp_path):
    with pytest.raises(SimulatorError, match="did not arrive"):
        full_speed_positions(*files, tmp_path, max_steps=10)


def test_a_simulator_that_exits_raises(tmp_path, files):
    _, nodes, links, trains = files
    crashing = tmp_path / "crash.sh"
    crashing.write_text("#!/bin/sh\nexit 3\n")
    crashing.chmod(0o755)
    s = Simulator(str(crashing), nodes, links, trains, tmp_path, name="x")
    try:
        with pytest.raises(SimulatorError):
            s.step({"coast": True})
    finally:
        s.close()


def test_a_closed_simulator_raises(sim):
    sim.close()
    with pytest.raises(SimulatorError, match="closed"):
        sim.step({"coast": True})
    sim.close()  # closing twice is harmless

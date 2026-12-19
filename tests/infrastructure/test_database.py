import pytest

from app.infrastructure.database import Database


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "sub" / "inference.db")
    d.add_session(id="s1", trip="forward", checkpoint="c", deadline_s=600, route_length_m=5000.0,
                  nodes_file="n", links_file="l", trains_file="t", geo_file="g")
    yield d
    d.close()


def add(db, time_s, **extra):
    row = dict(session_id="s1", time_s=time_s, speed_mps=1.0, prev_speed_mps=0.0, longitude=69.0,
               latitude=41.0, gps_offset_m=0.0, distance_m=10.0, speed_limit_mps=20.0,
               observation=[0.1, 0.2], raw_action=0.3, rl_output=0.65, rl_command={"target_frac": 0.65},
               driver_ratio=0.05, driver_command={"target_frac": 0.05}, sim_steps=1,
               rl_sim_state={"position_m": 1.0}, driver_sim_state=None,
               rl_sim_steps=[{"t": 1}], driver_sim_steps=[])
    return db.add_prediction(**{**row, **extra})


def test_json_columns_round_trip(db):
    add(db, 1.0)
    (row,) = db.predictions("s1", 10)
    assert row["observation"] == [0.1, 0.2]
    assert row["rl_command"] == {"target_frac": 0.65}
    assert row["driver_sim_state"] is None
    assert row["source"] == "gps"


def test_predictions_are_newest_first_and_limited(db):
    ids = [add(db, float(t)) for t in range(5)]
    rows = db.predictions("s1", 3)
    assert [r["id"] for r in rows] == ids[::-1][:3]


def test_predictions_of_another_session_are_not_returned(db):
    add(db, 1.0)
    assert db.predictions("other", 10) == []

import sqlite3
from contextlib import closing

import pytest

from app.infrastructure.database import Database


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "sub" / "inference.db")
    d.add_session(
        id="s1",
        trip="forward",
        checkpoint="c",
        deadline_s=600,
        route_length_m=5000.0,
        nodes_file="n",
        links_file="l",
        trains_file="t",
        geo_file="g",
    )
    yield d
    d.close()


def add(db, time_s, **extra):
    row = dict(
        session_id="s1",
        time_s=time_s,
        speed_mps=1.0,
        prev_speed_mps=0.0,
        longitude=69.0,
        latitude=41.0,
        gps_offset_m=0.0,
        distance_m=10.0,
        speed_limit_mps=20.0,
        observation=[0.1, 0.2],
        raw_action=0.3,
        rl_output=0.65,
        rl_command={"target_frac": 0.65},
        driver_ratio=0.05,
        driver_command={"target_frac": 0.05},
        sim_steps=1,
        rl_sim_state={"position_m": 1.0},
        driver_sim_state=None,
        rl_sim_steps=[{"t": 1}],
        driver_sim_steps=[],
    )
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


def test_predictions_keep_the_session_id_column_name(db):
    add(db, 1.0)
    (row,) = db.predictions("s1", 10)
    assert row["session_id"] == "s1"
    assert "session" not in row


# The schema of the first release, before source, rl_sim_steps and driver_sim_steps
FIRST_RELEASE_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, trip TEXT NOT NULL, checkpoint TEXT NOT NULL,
    deadline_s INTEGER NOT NULL, route_length_m REAL NOT NULL, nodes_file TEXT NOT NULL,
    links_file TEXT NOT NULL, trains_file TEXT NOT NULL, geo_file TEXT NOT NULL
);
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id),
    created_at TEXT NOT NULL, time_s REAL NOT NULL, speed_mps REAL NOT NULL,
    prev_speed_mps REAL NOT NULL, longitude REAL NOT NULL, latitude REAL NOT NULL,
    gps_offset_m REAL NOT NULL, distance_m REAL NOT NULL, speed_limit_mps REAL NOT NULL,
    observation TEXT NOT NULL, raw_action REAL NOT NULL, rl_output REAL NOT NULL,
    rl_command TEXT NOT NULL, driver_ratio REAL NOT NULL, driver_command TEXT NOT NULL,
    sim_steps INTEGER NOT NULL, rl_sim_state TEXT, driver_sim_state TEXT
);
CREATE INDEX predictions_session ON predictions(session_id, id);
INSERT INTO sessions VALUES ('s1', 't0', 'forward', 'c', 600, 5000.0, 'n', 'l', 't', 'g');
INSERT INTO predictions (session_id, created_at, time_s, speed_mps, prev_speed_mps, longitude, latitude,
    gps_offset_m, distance_m, speed_limit_mps, observation, raw_action, rl_output, rl_command,
    driver_ratio, driver_command, sim_steps)
VALUES ('s1', 't1', 1.0, 1.0, 0.0, 69.0, 41.0, 0.0, 10.0, 20.0, '[0.5]', 0.3, 0.65, '{}', 0.05, '{}', 1);
"""


def test_a_first_release_database_gains_the_newer_columns(tmp_path):
    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(FIRST_RELEASE_SCHEMA)
    d = Database(path)
    try:
        (old,) = d.predictions("s1", 10)
        assert old["observation"] == [0.5]
        assert (old["source"], old["rl_sim_steps"], old["driver_sim_steps"]) == ("gps", None, None)
        new_id = add(d, 2.0)
        assert new_id == old["id"] + 1
        assert d.predictions("s1", 1)[0]["rl_sim_steps"] == [{"t": 1}]
    finally:
        d.close()


def test_opening_a_database_twice_changes_nothing(tmp_path):
    path = tmp_path / "inference.db"
    Database(path).close()
    with closing(sqlite3.connect(path)) as conn:
        before = conn.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall()
    Database(path).close()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall() == before

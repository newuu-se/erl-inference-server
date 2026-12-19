"""The HTTP API end to end, with the fake simulator and the stub policy."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.config import VERSION
from app.main import create_app
from tests.conftest import DEADLINE_S, ROUTE_LENGTH_M, StubPolicyStore, gps, make_settings


def predict(client, session_id=None, distance=100.0, time_s=10, speed=8.0, **extra):
    body = {"speed_mps": speed, "prev_speed_mps": speed - 0.5, "time_s": time_s, **gps(distance), **extra}
    if session_id:
        body["session_id"] = session_id
    return client.post("/predict", json=body)


def test_health(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "version": VERSION,
        "sessions": 0,
        "session_ids": [],
        "session_id": None,
    }


def test_start_session(client):
    r = client.post("/session", data={"trip": "return", "label": "  Train 7  "})
    assert r.status_code == 200
    s = r.json()
    assert (s["trip"], s["label"], s["deadline_s"]) == ("return", "Train 7", DEADLINE_S)
    assert s["route_length_m"] == ROUTE_LENGTH_M
    assert s["sim_time_s"] == 1
    assert [st["node_id"] for st in s["route"]["stations"]] == [11, 6, 1]
    assert s["rl_sim_state"]["time_s"] == 1


def test_deadline_can_be_overridden(client):
    assert client.post("/session", data={"deadline_s": 900}).json()["deadline_s"] == 900


def test_predict_advances_both_simulators_to_the_trip_time(client, session_id):
    r = predict(client, session_id, distance=100.0, time_s=10)
    assert r.status_code == 200
    p = r.json()
    assert p["sim_time_s"] == 10
    assert len(p["rl"]["steps"]) == len(p["driver"]["steps"]) == 9
    assert p["distance_m"] == pytest.approx(100.0, abs=1.0)
    assert p["rl"]["output"] == 0.8
    assert p["driver"]["ratio"] == 8.0 / 20.0
    assert p["driver"]["command"] == {"target_frac": 0.4}
    assert len(p["observation"]) == 19


def test_predict_never_goes_back_in_time(client, session_id):
    predict(client, session_id, time_s=20)
    p = predict(client, session_id, time_s=15).json()
    assert p["sim_steps"] == 0
    assert p["sim_time_s"] == 20


def test_predict_without_a_session(client):
    r = predict(client)
    assert r.status_code == 409
    assert r.json()["detail"] == "No session: POST /session first"


def test_session_id_may_be_left_out_with_one_session(client, session_id):
    assert predict(client).json()["session_id"] == session_id


def test_session_id_is_required_with_several_sessions(client, session_id):
    client.post("/session")
    r = predict(client)
    assert r.status_code == 400
    assert "2 sessions are running" in r.json()["detail"]


def test_unknown_session(client, session_id):
    r = predict(client, "nope")
    assert r.status_code == 409
    assert "nope is not running" in r.json()["detail"]


def test_invalid_input(client, session_id):
    assert predict(client, session_id, speed=-1).status_code == 422
    assert predict(client, session_id, latitude=141.0).status_code == 422
    assert client.post("/session", data={"trip": "sideways"}).status_code == 422


def test_session_limit(client):
    for _ in range(3):  # max_sessions in the test settings
        assert client.post("/session").status_code == 200
    r = client.post("/session")
    assert r.status_code == 429
    assert "MAX_SESSIONS" in r.json()["detail"]


def test_finish_drives_the_rl_train_to_the_end(client, session_id):
    predict(client, session_id, time_s=30)
    r = client.post("/session/finish", params={"session_id": session_id})
    assert r.status_code == 200
    f = r.json()
    assert f["arrived"] is True
    assert f["rl"]["state"]["position_m"] == ROUTE_LENGTH_M
    assert f["sim_time_s"] < 2 * DEADLINE_S
    logged = client.get("/predictions", params={"session_id": session_id, "limit": 1}).json()
    assert logged[0]["source"] == "rl_finish"


def test_every_call_is_logged(client, session_id):
    ids = [predict(client, session_id, time_s=t).json()["prediction_id"] for t in (5, 10, 15)]
    rows = client.get("/predictions", params={"session_id": session_id}).json()
    assert [r["id"] for r in rows] == ids[::-1]
    assert len(rows[0]["observation"]) == 19


def test_sessions_dashboard(client, session_id):
    predict(client, session_id, time_s=50)
    (s,) = client.get("/sessions", params={"points": 10}).json()
    assert s["session_id"] == session_id
    assert s["current"]["recommended_speed_mps"] == 0.8 * 20.0
    assert len(s["energy_history"]["rl"]) <= 11
    assert s["energy_history"]["rl"][-1][0] == 50


def test_get_session_and_route(client, session_id):
    assert client.get("/session").json()["session_id"] == session_id
    assert len(client.get("/session/route").json()["profile"]) == 10


def test_stop_session(client, session_id):
    assert client.delete("/session", params={"session_id": session_id}).json() == {"stopped": session_id}
    assert client.delete("/session", params={"session_id": session_id}).status_code == 409
    assert predict(client, session_id).status_code == 409
    # the log outlives the session
    assert client.get("/predictions", params={"session_id": session_id}).status_code == 200


def test_sessions_run_concurrently(client):
    with ThreadPoolExecutor(3) as pool:
        starts = list(pool.map(lambda i: client.post("/session", data={"label": f"T{i}"}), range(3)))
    ids = [r.json()["session_id"] for r in starts]
    assert len(set(ids)) == 3

    def drive(sid):
        return [predict(client, sid, distance=t * 8.0, time_s=t).status_code for t in range(10, 200, 10)]

    with ThreadPoolExecutor(3) as pool:
        assert all(code == 200 for codes in pool.map(drive, ids) for code in codes)
    assert {s["session_id"] for s in client.get("/sessions").json()} == set(ids)


def test_idle_sessions_are_stopped(tmp_path, route_files, monkeypatch):
    monkeypatch.setattr("app.services.session_service.REAP_INTERVAL_S", 0.05)
    settings = make_settings(tmp_path, route_files, session_idle_timeout_s=0.1)
    with TestClient(create_app(settings, policies=StubPolicyStore())) as client:
        client.post("/session")
        deadline = time.time() + 5
        while client.get("/health").json()["sessions"] and time.time() < deadline:
            time.sleep(0.05)
        assert client.get("/health").json()["sessions"] == 0

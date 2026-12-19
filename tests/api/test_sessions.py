"""The HTTP API end to end, with the fake simulator and the stub policy."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.config import VERSION
from app.domain.normalizer import OBSERVATION_NAMES
from app.main import create_app
from app.services.session_service import SessionService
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

    times = range(10, 200, 10)

    def drive(sid):
        return [predict(client, sid, distance=t * 8.0, time_s=t).status_code for t in times]

    with ThreadPoolExecutor(3) as pool:
        assert all(code == 200 for codes in pool.map(drive, ids) for code in codes)
    assert {s["session_id"] for s in client.get("/sessions").json()} == set(ids)
    # every call was logged to its own session, and each session's simulators kept their own time
    for sid in ids:
        rows = client.get("/predictions", params={"session_id": sid}).json()
        assert {r["session_id"] for r in rows} == {sid}
        assert [r["time_s"] for r in rows] == [float(t) for t in reversed(times)]
        assert client.get("/session", params={"session_id": sid}).json()["sim_time_s"] == times[-1]


def test_idle_sessions_are_stopped(tmp_path, route_files, monkeypatch):
    monkeypatch.setattr("app.services.session_service.REAP_INTERVAL_S", 0.05)
    settings = make_settings(tmp_path, route_files, session_idle_timeout_s=0.1)
    with TestClient(create_app(settings, policies=StubPolicyStore())) as client:
        client.post("/session")
        deadline = time.time() + 5
        while client.get("/health").json()["sessions"] and time.time() < deadline:
            time.sleep(0.05)
        assert client.get("/health").json()["sessions"] == 0


# ── the policy's inputs ────────────────────────────────────────────────────
def test_the_policy_gets_the_observation_the_response_reports(client, session_id, forward_policy):
    p = predict(client, session_id, distance=300.0, time_s=20).json()
    (obs,) = forward_policy.observations
    assert list(p["observation"]) == list(OBSERVATION_NAMES)
    assert list(p["observation"].values()) == pytest.approx(obs.tolist())


def test_the_previous_target_is_fed_back_to_the_policy(client, session_id, forward_policy):
    first = predict(client, session_id, time_s=10).json()["observation"]
    second = predict(client, session_id, time_s=20).json()["observation"]
    assert (first["prev_target"], first["prev_coast"]) == (0.0, 0.0)  # no previous call
    assert (second["prev_target"], second["prev_coast"]) == pytest.approx((0.8, 0.0))


def test_a_small_policy_output_coasts(client, session_id, forward_policy):
    forward_policy.raw = -1.0  # a = 0: below the coast threshold
    p = predict(client, session_id, time_s=10).json()
    assert p["rl"]["effective_target"] == 0.0
    assert p["rl"]["steps"][-1]["command"] is None  # null = coast
    (s,) = client.get("/sessions").json()
    assert s["current"]["coast"] is True
    assert s["current"]["recommended_speed_mps"] is None
    nxt = predict(client, session_id, time_s=20).json()["observation"]
    assert (nxt["prev_target"], nxt["prev_coast"]) == (0.0, 1.0)


def test_finish_asks_the_policy_once_per_simulated_second(client, session_id, forward_policy):
    predict(client, session_id, time_s=30)
    f = client.post("/session/finish").json()
    assert len(forward_policy.observations) == 1 + f["sim_steps"]
    assert [step["t"] for step in f["rl"]["steps"]] == list(range(31, f["sim_time_s"] + 1))


# ── edge cases ─────────────────────────────────────────────────────────────
def test_predict_without_time_s_uses_the_time_since_the_session_started(client, session_id):
    body = {"speed_mps": 0.0, "prev_speed_mps": 0.0, **gps(0.0)}
    p = client.post("/predict", json=body).json()
    assert 0.0 <= p["time_s"] < 60.0
    assert p["sim_time_s"] == max(1, int(p["time_s"]))


def test_finish_twice_and_predict_after_finish(client, session_id):
    predict(client, session_id, time_s=30)
    first = client.post("/session/finish").json()
    again = client.post("/session/finish").json()
    assert again["arrived"] is True
    assert again["sim_steps"] == 0
    assert again["sim_time_s"] == first["sim_time_s"]
    # the real train may still report: only the driver simulator moves on
    p = predict(client, session_id, distance=2000.0, time_s=first["sim_time_s"] + 5).json()
    assert p["rl"]["steps"] == []
    assert len(p["driver"]["steps"]) == 5


def test_list_limits_are_clamped(client, session_id):
    for t in (5, 10, 15):
        predict(client, session_id, time_s=t)
    assert len(client.get("/predictions", params={"limit": 0}).json()) == 1
    assert len(client.get("/predictions", params={"limit": 10**9}).json()) == 3
    (s,) = client.get("/sessions", params={"points": 0}).json()
    assert 1 <= len(s["energy_history"]["rl"]) <= 3


def test_label_is_at_most_60_characters(client):
    assert client.post("/session", data={"label": "x" * 61}).status_code == 422
    assert client.post("/session", data={"label": "x" * 60}).json()["label"] == "x" * 60


# ── failures ───────────────────────────────────────────────────────────────
def test_the_app_does_not_start_without_the_simulator(tmp_path, route_files):
    settings = make_settings(tmp_path, route_files, simulator_bin=tmp_path / "missing")
    with (
        pytest.raises(RuntimeError, match="NeTrainSim binary not found"),
        TestClient(create_app(settings, policies=StubPolicyStore())),
    ):
        pass


def test_a_simulator_that_fails_to_start_leaves_nothing_behind(tmp_path, route_files):
    crashing = tmp_path / "crash.sh"
    crashing.write_text("#!/bin/sh\nexit 3\n")
    crashing.chmod(0o755)
    settings = make_settings(tmp_path, route_files, simulator_bin=crashing)
    with TestClient(create_app(settings, policies=StubPolicyStore())) as client:
        r = client.post("/session")
        assert r.status_code == 500
        assert r.json()["detail"].startswith("Simulator failed to start")
        assert client.get("/health").json()["sessions"] == 0
    assert list(settings.sessions_dir.iterdir()) == []


def test_deadline_is_required_without_run_config(client, settings):
    (settings.checkpoints["forward"].parent / "run_config.json").unlink()
    r = client.post("/session")
    assert r.status_code == 400
    assert "deadline_s is required" in r.json()["detail"]
    assert client.post("/session", data={"deadline_s": 900}).status_code == 200


def test_sessions_that_fill_up_while_starting_are_refused(client, monkeypatch):
    # several sessions may pass the capacity check together, then fill the last slot
    # while they start: the late ones must be refused and stopped
    monkeypatch.setattr(SessionService, "_check_capacity", lambda self: None)
    for _ in range(3):
        assert client.post("/session").status_code == 200
    r = client.post("/session")
    assert r.status_code == 429
    assert client.get("/health").json()["sessions"] == 3

"""Smoke test for concurrent sessions: starts several sessions at once, drives each
along its route with /predict from its own thread, then checks GET /sessions.

    python tests/multi_session.py [URL] [N_SESSIONS] [SECONDS] [--keep]

Uses only the standard library. Each fake train runs at its own constant fraction of
the speed limit, so the sessions end up at different places with different energies.
--keep leaves the sessions running (to look at the dashboard), otherwise they are stopped.
"""

from __future__ import annotations

import bisect
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

args = [a for a in sys.argv[1:] if not a.startswith("--")]
URL = args[0] if args else "http://127.0.0.1:8000"
N = int(args[1]) if len(args) > 1 else 3
SECONDS = int(args[2]) if len(args) > 2 else 900
KEEP = "--keep" in sys.argv
STEP_S = 10


def call(method: str, path: str, body: dict | None = None, form: dict | None = None):
    data, headers = None, {}
    if body is not None:
        data, headers = json.dumps(body).encode(), {"content-type": "application/json"}
    elif form is not None:
        data = urllib.parse.urlencode(form).encode()
        headers = {"content-type": "application/x-www-form-urlencoded"}
    req = urllib.request.Request(URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def lonlat_at(line: list[dict], d: float) -> tuple[float, float]:
    ds = [p["distance_m"] for p in line]
    i = min(max(bisect.bisect_left(ds, d), 1), len(ds) - 1)
    a, b = line[i - 1], line[i]
    f = 0.0 if b["distance_m"] == a["distance_m"] else (d - a["distance_m"]) / (b["distance_m"] - a["distance_m"])
    f = min(max(f, 0.0), 1.0)
    return a["lon"] + f * (b["lon"] - a["lon"]), a["lat"] + f * (b["lat"] - a["lat"])


def limit_at(profile: list[dict], d: float) -> float:
    for p in profile:
        if p["start_m"] <= d < p["end_m"]:
            return p["speed_limit_mps"]
    return profile[-1]["speed_limit_mps"]


def drive(i: int, session: dict, errors: list):
    sid, route = session["session_id"], session["route"]
    frac = 0.55 + 0.15 * i  # each train drives at its own fraction of the limit
    d, v_prev = 0.0, 0.0
    for t in range(STEP_S, SECONDS + 1, STEP_S):
        v = min(frac * limit_at(route["profile"], d), v_prev + 0.5 * STEP_S)
        d += (v + v_prev) / 2 * STEP_S
        lon, lat = lonlat_at(route["line"], d)
        code, r = call("POST", "/predict", {
            "session_id": sid, "speed_mps": v, "prev_speed_mps": v_prev, "dt_s": STEP_S,
            "longitude": lon, "latitude": lat, "time_s": t})
        if code != 200:
            errors.append(f"{sid} t={t}: {code} {r}")
            return
        assert r["session_id"] == sid
        v_prev = v


def main():
    code, h = call("GET", "/health")
    print("health:", h)

    # start N sessions at the same time
    started: list = [None] * N
    def start(i):
        started[i] = call("POST", "/session", form={
            "trip": "return" if i == N - 1 and N > 1 else "forward", "label": f"Test train {i + 1}"})
    t0 = time.time()
    threads = [threading.Thread(target=start, args=(i,)) for i in range(N)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print(f"started {N} sessions in {time.time() - t0:.1f} s")
    for code, s in started:
        assert code == 200, (code, s)
        print(f"  {s['session_id']} {s['label']!r} trip={s['trip']} deadline={s['deadline_s']}")
    sessions = [s for _, s in started]
    assert len({s["session_id"] for s in sessions}) == N

    # without session_id the server must refuse when several run
    code, r = call("POST", "/predict", {"speed_mps": 1, "prev_speed_mps": 0, "longitude": 69.2, "latitude": 41.3})
    print("predict without session_id:", code, r.get("detail"))
    assert N == 1 or code == 400

    errors: list = []
    t0 = time.time()
    threads = [threading.Thread(target=drive, args=(i, s, errors)) for i, s in enumerate(sessions)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print(f"drove {N} sessions x {SECONDS} s concurrently in {time.time() - t0:.1f} s")
    assert not errors, errors

    code, listing = call("GET", "/sessions?points=50")
    assert code == 200
    print(f"GET /sessions: {len(listing)} sessions")
    for s in listing:
        c = s["current"]
        rec = "coast" if c["coast"] else f"{c['recommended_speed_mps'] * 3.6:.0f} km/h"
        print(f"  {s['label']}: real {c['speed_mps'] * 3.6:.0f} km/h, recommended {rec}, "
              f"at {c['distance_m'] / 1000:.2f} km; energy rl {s['rl']['energy_kwh']:.1f} kWh, "
              f"driver {s['driver']['energy_kwh']:.1f} kWh; history {len(s['energy_history']['rl'])} pts")
    assert {s["session_id"] for s in listing} >= {s["session_id"] for s in sessions}

    if not KEEP:
        for s in sessions:
            code, r = call("DELETE", f"/session?session_id={s['session_id']}")
            assert code == 200, (code, r)
        code, r = call("POST", "/predict", {"session_id": sessions[0]["session_id"], "speed_mps": 1,
                                            "prev_speed_mps": 0, "longitude": 69.2, "latitude": 41.3})
        print("predict on a stopped session:", code, r.get("detail"))
        assert code == 409
    print("OK")


if __name__ == "__main__":
    main()

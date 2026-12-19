"""SQLite log: one row per session and one per /predict call (RL output + both sim states)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id            TEXT PRIMARY KEY,
    created_at    TEXT NOT NULL,
    trip          TEXT NOT NULL,
    checkpoint    TEXT NOT NULL,
    deadline_s    INTEGER NOT NULL,
    route_length_m REAL NOT NULL,
    nodes_file    TEXT NOT NULL,
    links_file    TEXT NOT NULL,
    trains_file   TEXT NOT NULL,
    geo_file      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       TEXT NOT NULL REFERENCES sessions(id),
    created_at       TEXT NOT NULL,
    time_s           REAL NOT NULL,
    speed_mps        REAL NOT NULL,
    prev_speed_mps   REAL NOT NULL,
    longitude        REAL NOT NULL,
    latitude         REAL NOT NULL,
    gps_offset_m     REAL NOT NULL,
    distance_m       REAL NOT NULL,
    speed_limit_mps  REAL NOT NULL,
    observation      TEXT NOT NULL,
    raw_action       REAL NOT NULL,
    rl_output        REAL NOT NULL,
    rl_command       TEXT NOT NULL,
    driver_ratio     REAL NOT NULL,
    driver_command   TEXT NOT NULL,
    sim_steps        INTEGER NOT NULL,
    rl_sim_state     TEXT,
    driver_sim_state TEXT,
    source           TEXT NOT NULL DEFAULT 'gps',
    rl_sim_steps     TEXT,
    driver_sim_steps TEXT
);
CREATE INDEX IF NOT EXISTS predictions_session ON predictions(session_id, id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            # databases made by earlier versions: add the newer columns
            have = {r[1] for r in self._conn.execute("PRAGMA table_info(predictions)")}
            for col, decl in (("source", "TEXT NOT NULL DEFAULT 'gps'"),
                              ("rl_sim_steps", "TEXT"), ("driver_sim_steps", "TEXT")):
                if col not in have:
                    self._conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} {decl}")
            self._conn.commit()

    def add_session(self, **row) -> None:
        self._insert("sessions", {"created_at": now(), **row})

    def add_prediction(self, **row) -> int:
        for key in ("observation", "rl_command", "driver_command",
                    "rl_sim_state", "driver_sim_state", "rl_sim_steps", "driver_sim_steps"):
            if row.get(key) is not None:
                row[key] = json.dumps(row[key])
        return self._insert("predictions", {"created_at": now(), **row})

    def predictions(self, session_id: str, limit: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM predictions WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for key in ("observation", "rl_command", "driver_command",
                        "rl_sim_state", "driver_sim_state", "rl_sim_steps", "driver_sim_steps"):
                if d.get(key) is not None:
                    d[key] = json.loads(d[key])
            out.append(d)
        return out

    def _insert(self, table: str, row: dict) -> int:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self._lock, self._conn:
            cur = self._conn.execute(
                f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(row.values())
            )
            return cur.lastrowid

    def close(self):
        self._conn.close()

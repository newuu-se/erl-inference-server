"""SQLite log: one row per session and one per /predict call (RL output + both sim states).

The tables are Peewee models. Their names, columns and index match the schema of the
earlier hand-written SQL, so a database made by an earlier version opens unchanged.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from peewee import (
    SQL,
    FloatField,
    ForeignKeyField,
    IntegerField,
    Model,
    SqliteDatabase,
    TextField,
)
from playhouse.migrate import SqliteMigrator, migrate
from playhouse.sqlite_ext import AutoIncrementField


def now() -> str:
    return datetime.now(UTC).isoformat()


class JSONField(TextField):
    """Any JSON value, stored as text. None stays SQL NULL."""

    def db_value(self, value: Any) -> str | None:
        return None if value is None else json.dumps(value)

    def python_value(self, value: str | None) -> Any:
        return None if value is None else json.loads(value)


class BaseModel(Model):
    class Meta:
        # bound to a database by Database, per call: see Database._bound
        database = None


class SessionRecord(BaseModel):
    id = TextField(primary_key=True)
    created_at = TextField(default=now)
    trip = TextField()
    checkpoint = TextField()
    deadline_s = IntegerField()
    route_length_m = FloatField()
    nodes_file = TextField()
    links_file = TextField()
    trains_file = TextField()
    geo_file = TextField()

    class Meta:
        table_name = "sessions"


class PredictionRecord(BaseModel):
    id = AutoIncrementField()
    session = ForeignKeyField(SessionRecord, column_name="session_id", index=False, lazy_load=False)
    created_at = TextField(default=now)
    time_s = FloatField()
    speed_mps = FloatField()
    prev_speed_mps = FloatField()
    longitude = FloatField()
    latitude = FloatField()
    gps_offset_m = FloatField()
    distance_m = FloatField()
    speed_limit_mps = FloatField()
    observation = JSONField()
    raw_action = FloatField()
    rl_output = FloatField()
    rl_command = JSONField()
    driver_ratio = FloatField()
    driver_command = JSONField()
    sim_steps = IntegerField()
    rl_sim_state = JSONField(null=True)
    driver_sim_state = JSONField(null=True)
    # added after the first release: see Database._add_missing_columns
    source = TextField(default="gps", constraints=[SQL("DEFAULT 'gps'")])
    rl_sim_steps = JSONField(null=True)
    driver_sim_steps = JSONField(null=True)

    class Meta:
        table_name = "predictions"


PredictionRecord.add_index(
    PredictionRecord.index(PredictionRecord.session, PredictionRecord.id, name="predictions_session")
)

MODELS = (SessionRecord, PredictionRecord)
# columns that databases made by earlier versions may lack
LATER_COLUMNS = ("source", "rl_sim_steps", "driver_sim_steps")

# The models are shared by every Database: binding them is global, so every use of
# the models, in any Database, holds this lock.
_LOCK = threading.Lock()


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # one connection, shared by the request threads under _LOCK, as before
        self._db = SqliteDatabase(str(path), thread_safe=False, check_same_thread=False)
        self._db.connect()
        with self._bound():
            self._db.create_tables(MODELS, safe=True)
            self._add_missing_columns()

    def add_session(self, **row: Any) -> None:
        with self._bound():
            SessionRecord.insert(**row).execute()

    def add_prediction(self, **row: Any) -> int:
        with self._bound():
            return PredictionRecord.insert(**row).execute()

    def predictions(self, session_id: str, limit: int) -> list[dict]:
        """The newest `limit` predictions of a session, newest first."""
        with self._bound():
            query = (
                PredictionRecord.select()
                .where(PredictionRecord.session == session_id)
                .order_by(PredictionRecord.id.desc())
                .limit(limit)
                .dicts()
            )
            return [_with_session_id(r) for r in cast("list[dict]", list(query))]

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _bound(self) -> Iterator[None]:
        """Hold the lock, with the models bound to this database, in one transaction."""
        with _LOCK, self._db.bind_ctx(MODELS), self._db.atomic():
            yield

    def _add_missing_columns(self) -> None:
        have = {c.name for c in self._db.get_columns(PredictionRecord._meta.table_name)}
        missing = [name for name in LATER_COLUMNS if name not in have]
        if missing:
            migrator = SqliteMigrator(self._db)
            migrate(
                *(
                    migrator.add_column(PredictionRecord._meta.table_name, name, PredictionRecord._meta.fields[name])
                    for name in missing
                )
            )


def _with_session_id(row: dict) -> dict:
    """Peewee names the key after the field (session); the API returns the column name."""
    return {("session_id" if k == "session" else k): v for k, v in row.items()}

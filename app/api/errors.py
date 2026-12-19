"""Maps service errors to HTTP responses ({"detail": message}, like HTTPException)."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.infrastructure.simulator import SimulatorError
from app.services.errors import (
    AmbiguousSessionError,
    InvalidRequestError,
    NoSessionError,
    SessionNotRunningError,
    TooManySessionsError,
)

STATUS_CODES: dict[type[Exception], int] = {
    InvalidRequestError: 400,
    AmbiguousSessionError: 400,
    NoSessionError: 409,
    SessionNotRunningError: 409,
    TooManySessionsError: 429,
    SimulatorError: 500,
}


def register_error_handlers(app: FastAPI) -> None:
    for error, status in STATUS_CODES.items():
        app.add_exception_handler(error, _handler(status))


def _handler(status: int):
    async def handle(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=status)

    return handle

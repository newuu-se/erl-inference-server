"""HTTP endpoints. Each one validates input and delegates to SessionService."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Form, Request

from app.api.schemas import FinishResponse, PredictRequest, PredictResponse
from app.config import VERSION
from app.services.session import HISTORY_POINTS
from app.services.session_service import SessionService

router = APIRouter()


def get_service(request: Request) -> SessionService:
    return request.app.state.service


Service = Annotated[SessionService, Depends(get_service)]


@router.get("/health")
def health(service: Service) -> dict:
    ids = service.session_ids()
    return {
        "status": "ok",
        "version": VERSION,
        "sessions": len(ids),
        "session_ids": ids,
        "session_id": ids[0] if len(ids) == 1 else None,
    }


@router.post("/session")
def start_session(
    service: Service,
    trip: Literal["forward", "return"] = Form("forward", description="Which policy checkpoint to use"),
    deadline_s: int | None = Form(
        None, description="Trip deadline in s; default from the checkpoint's run_config.json"
    ),
    label: str = Form("", max_length=60, description="Name shown on the dashboard, e.g. the train number"),
) -> dict:
    """Start a new session: its own normalizer and its own two simulators.
    Other running sessions are left alone; pass the returned session_id to /predict."""
    s = service.start(trip, deadline_s, label)
    return {
        **s.info(),
        "route": s.geo.geometry(s.normalizer.route),
        "rl_sim_state": s.rl_sim.state,
        "driver_sim_state": s.driver_sim.state,
    }


@router.get("/session")
def get_session(service: Service, session_id: str | None = None) -> dict:
    return service.get(session_id).info()


@router.get("/session/route")
def session_route(service: Service, session_id: str | None = None) -> dict:
    s = service.get(session_id)
    return s.geo.geometry(s.normalizer.route)


@router.delete("/session")
def stop_session(service: Service, session_id: str | None = None) -> dict:
    return {"stopped": service.stop(session_id)}


@router.post("/session/finish", response_model=FinishResponse)
def finish(service: Service, session_id: str | None = None) -> FinishResponse:
    """After the real train has arrived: run the RL simulator to the end of the route.

    From here the policy drives on its own simulator's state (speed, position,
    acceleration, energy, notch), one decision per simulated second with the same
    floor rule, as in training. Stops on arrival or at 2 x deadline.
    The driver simulator is left as it is."""
    return FinishResponse(**service.finish(session_id))


@router.get("/sessions")
def list_sessions(service: Service, points: int = HISTORY_POINTS) -> list[dict]:
    """Every running session, oldest first: the latest real and recommended speed,
    position, energy of both simulators and the energy history (downsampled to
    about `points` points per simulator)."""
    return service.summaries(points)


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, service: Service) -> PredictResponse:
    return PredictResponse(**service.predict(**payload.model_dump()))


@router.get("/predictions")
def list_predictions(service: Service, session_id: str | None = None, limit: int = 100) -> list[dict]:
    """Logged /predict calls, newest first (default: the only running session).
    Works for stopped sessions too, given their id."""
    return service.predictions(session_id, limit)

"""UzRail driver advisory API: energy-saving target speeds from the trained RL policy.

Layers, each depending only on the ones below it:
  api/             HTTP endpoints, request/response schemas, error mapping
  services/        session use cases (start, predict, finish, stop)
  domain/          route, observation normalizer, GPS track, control rules (no I/O)
  infrastructure/  NeTrainSim processes, SQLite, policy checkpoints, route files
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.errors import register_error_handlers
from app.api.routes import router
from app.config import TRIPS, VERSION, Settings
from app.infrastructure.database import Database
from app.infrastructure.policy import PolicyStore
from app.infrastructure.route_files import RouteFiles
from app.services.session_service import SessionService


def create_app(settings: Settings | None = None, policies: PolicyStore | None = None) -> FastAPI:
    """The FastAPI app. Tests pass their own settings and policy store."""
    settings = settings or Settings.from_env()
    policies = policies or PolicyStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not settings.simulator_bin.is_file():
            raise RuntimeError(f"NeTrainSim binary not found: {settings.simulator_bin} (set NETRAINSIM_BIN)")
        db = Database(settings.database_path)
        policies.get(settings.checkpoints["forward"])  # load the common one up front
        route_files = RouteFiles(settings.route_dir, settings.geo_file)
        routes = {trip: route_files.load(trip) for trip in TRIPS}
        service = SessionService(settings, db, policies, route_files, routes)
        service.start_reaper()
        app.state.service = service
        yield
        service.shutdown()
        db.close()

    app = FastAPI(
        title="UzRail Driver Advisory API",
        description="Train-control policy inference with two NeTrainSim shadow simulations.",
        version=VERSION,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(router)
    return app


app = create_app()

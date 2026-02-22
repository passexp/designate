"""FastAPI application for the designate runner."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from designate.config import load_config
from designate.db import DatabaseBackend, SQLiteBackend
from designate.storage import FilesystemStorage
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from runner.config import RuntimeConfig
from runner.metrics import Metrics
from runner.middleware import RequestLoggingMiddleware
from runner.orchestration import AsyncOrchestrator

logger = logging.getLogger(__name__)

# ── Request / Response schemas ─────────────────────────────────────


class SubmitCovariatesRequest(BaseModel):
    participant_id: str
    covariates: dict[str, Any]


class TreatmentResponse(BaseModel):
    participant_id: str
    treatment: str
    model_version: str | None


class SubmitResponseRequest(BaseModel):
    participant_id: str
    response: Any
    response_time: datetime | None = None


class TrainResponse(BaseModel):
    version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str | None
    database: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Construct services from config and start the orchestrator."""
    runtime = RuntimeConfig.from_env()
    logging.basicConfig(level=runtime.log_level)

    experiment = load_config(runtime.config_path)
    db: DatabaseBackend
    url = runtime.database_url
    if url.startswith("postgresql://") or url.startswith("postgres://"):
        from designate.db import PostgresBackend

        db = PostgresBackend(url)
    else:
        db = SQLiteBackend(url.removeprefix("sqlite:///"))
    storage = FilesystemStorage(runtime.storage_path)

    orch = AsyncOrchestrator(runtime, experiment, db, storage)

    # Seed an initial model if none exist
    if storage.get_latest_version() is None:
        from designate.models import get_model_class
        from designate.models.serialization import serialize_model

        model_cls = get_model_class(experiment.model.type)
        model = model_cls(**experiment.model.hyperparameters)
        storage.save_model("v00000000T000000", serialize_model(model))
        logger.info("Seeded initial model v00000000T000000")

    await orch.start()

    app.state.orchestrator = orch
    app.state.db = db
    app.state.metrics = Metrics()

    yield

    await orch.stop()
    db.close()
    app.state.orchestrator = None
    app.state.db = None


app = FastAPI(
    title="Designate Runner",
    description="Adaptive experimental design API",
    lifespan=lifespan,
)
app.add_middleware(RequestLoggingMiddleware)  # type: ignore[arg-type]  # BaseHTTPMiddleware subclass


# ── State accessors ───────────────────────────────────────────────


def _get_orchestrator(request: Request) -> AsyncOrchestrator:
    orch = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return orch


def _get_db(request: Request) -> DatabaseBackend:
    db = getattr(request.app.state, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return db


def _get_metrics(request: Request) -> Metrics:
    return getattr(request.app.state, "metrics", Metrics())


# ── Endpoints ──────────────────────────────────────────────────────


@app.post("/submit-covariates", response_model=TreatmentResponse)
async def submit_covariates(request: SubmitCovariatesRequest, raw: Request) -> TreatmentResponse:
    """Submit participant covariates and receive a treatment assignment."""
    orch = _get_orchestrator(raw)
    metrics = _get_metrics(raw)
    try:
        with metrics.time_assignment():
            treatment = await orch.submit_and_assign(request.participant_id, request.covariates)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    metrics.set_model_version(orch.model_version)
    return TreatmentResponse(
        participant_id=request.participant_id,
        treatment=treatment,
        model_version=orch.model_version,
    )


@app.get("/get-treatment/{participant_id}", response_model=TreatmentResponse)
async def get_treatment(participant_id: str, request: Request) -> TreatmentResponse:
    """Look up the assigned treatment for a participant."""
    db = _get_db(request)
    row = db.get_participant(participant_id, ["treatment", "model_version"])
    if row is None:
        raise HTTPException(status_code=404, detail=f"Participant {participant_id!r} not found")
    return TreatmentResponse(
        participant_id=participant_id,
        treatment=row["treatment"],
        model_version=row.get("model_version"),
    )


@app.post("/submit-response", status_code=204)
async def submit_response(request: SubmitResponseRequest, raw: Request) -> None:
    """Record a participant's outcome response."""
    db = _get_db(raw)
    metrics = _get_metrics(raw)
    row = db.get_participant(request.participant_id, ["participant_id"])
    if row is None:
        raise HTTPException(
            status_code=404, detail=f"Participant {request.participant_id!r} not found"
        )
    response_time = request.response_time or datetime.now(UTC)
    db.upsert_participant(
        request.participant_id,
        {"response": json.dumps(request.response), "response_time": response_time.isoformat()},
    )
    metrics.record_response()


@app.post("/train", response_model=TrainResponse)
async def train(request: Request) -> TrainResponse:
    """Manually trigger a full model retrain."""
    orch = _get_orchestrator(request)
    metrics = _get_metrics(request)
    try:
        with metrics.time_training():
            version = await orch.manual_train()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    metrics.set_model_version(version)
    return TrainResponse(version=version)


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Health check endpoint."""
    db = _get_db(request)
    orch = getattr(request.app.state, "orchestrator", None)
    db_ok = db.health_check()
    model_version = orch.model_version if orch else None
    if not db_ok:
        raise HTTPException(
            status_code=503,
            detail=HealthResponse(
                status="degraded", model_version=model_version, database=False
            ).model_dump(),
        )
    return HealthResponse(status="healthy", model_version=model_version, database=True)


@app.get("/schema")
async def schema(request: Request) -> dict[str, Any]:
    """Return the experiment configuration schema."""
    orch = _get_orchestrator(request)
    return orch._experiment.model_dump()


@app.get("/metrics")
async def metrics(request: Request) -> dict[str, Any]:
    """Return runner metrics snapshot."""
    m = _get_metrics(request)
    return m.snapshot()

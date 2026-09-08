"""FastAPI application for the designate runner."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, Literal

from designate.config import load_config
from designate.db import DatabaseBackend, connect_db
from designate.services.assignment import AssignmentConflictError
from designate.storage import FilesystemStorage
from designate.types import DiscreteAssignment
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from runner.config import RuntimeConfig, cors_allowed_origins_from_env
from runner.metrics import Metrics
from runner.middleware import RequestLoggingMiddleware
from runner.orchestration import AsyncOrchestrator, ResponseConflictError

logger = logging.getLogger(__name__)

# ── Request / Response schemas ─────────────────────────────────────


class SubmitCovariatesRequest(BaseModel):
    participant_id: str
    covariates: dict[str, Any]


class FallbackAssignmentInput(BaseModel):
    method: Literal["browser_uniform_fallback"]
    treatment: str


class TreatmentResponse(BaseModel):
    participant_id: str
    treatment: str
    model_version: str | None


class SubmitResponseRequest(BaseModel):
    participant_id: str
    response: Any
    response_time: datetime | None = None
    fallback_assignment: FallbackAssignmentInput | None = None


class ObservationInput(BaseModel):
    observation_id: str
    response: Any


class SubmitObservationsRequest(BaseModel):
    participant_id: str
    observations: list[ObservationInput]
    fallback_assignment: FallbackAssignmentInput | None = None


class ObservationReceipt(BaseModel):
    participant_id: str
    created: int
    updated: int
    unchanged: int


class TrainResponse(BaseModel):
    version: str


class AcceptedResponse(BaseModel):
    participant_id: str
    status: str = "accepted"


class HealthResponse(BaseModel):
    status: str
    model_version: str | None
    database: bool


# ── Pending assignment coordination ──────────────────────────────


class PendingAssignments:
    """Track in-flight background assignments via asyncio.Event objects."""

    def __init__(self) -> None:
        self._events: dict[str, asyncio.Event] = {}
        self._errors: dict[str, str] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    def register(self, participant_id: str) -> bool:
        """Register a pending assignment. Returns False if already registered."""
        if participant_id in self._events:
            return False
        self._events[participant_id] = asyncio.Event()
        return True

    def signal(self, participant_id: str, error: str | None = None) -> None:
        if error is not None:
            self._errors[participant_id] = error
        event = self._events.get(participant_id)
        if event is not None:
            event.set()

    async def wait(self, participant_id: str, timeout: float) -> str | None:
        """Wait for assignment to complete. Returns error string or None on success."""
        event = self._events.get(participant_id)
        if event is None:
            return None
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        finally:
            self._events.pop(participant_id, None)
        return self._errors.pop(participant_id, None)

    def add_task(self, task: asyncio.Task[None]) -> None:
        """Hold a strong reference to a background task to prevent GC on Python 3.12+."""
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def has(self, participant_id: str) -> bool:
        return participant_id in self._events


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Construct services from config and start the orchestrator."""
    runtime = RuntimeConfig.from_env()
    logging.basicConfig(level=runtime.log_level)

    experiment = load_config(runtime.config_path)
    url = runtime.database_url
    db: DatabaseBackend = connect_db(url)
    if url.startswith("dolt://"):
        from urllib.parse import urlparse

        if not urlparse(url.replace("dolt://", "postgresql://", 1)).password:
            logger.warning(
                "DoltgreSQL connection has no password. "
                "Set DOLT_PASSWORD in .env for production deployments."
            )
    storage = FilesystemStorage(runtime.storage_path)

    orch = AsyncOrchestrator(runtime, experiment, db, storage)

    # Seed an initial model if none exist
    if storage.get_latest_version() is None:
        from designate.experiment import _seed_initial_model

        _seed_initial_model(experiment, storage)

    await orch.start()

    app.state.orchestrator = orch
    app.state.db = db
    app.state.metrics = Metrics()
    app.state.pending = PendingAssignments()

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
cors_allowed_origins = cors_allowed_origins_from_env()
if cors_allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID"],
    )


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


def _get_pending(request: Request) -> PendingAssignments:
    pending = getattr(request.app.state, "pending", None)
    if pending is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return pending


# ── Endpoints ──────────────────────────────────────────────────────


@app.post("/submit-covariates", response_model=AcceptedResponse, status_code=202)
async def submit_covariates(request: SubmitCovariatesRequest, raw: Request) -> AcceptedResponse:
    """Submit participant covariates and kick off treatment assignment in the background."""
    orch = _get_orchestrator(raw)
    metrics = _get_metrics(raw)
    pending = _get_pending(raw)

    if not pending.register(request.participant_id):
        # Already in flight — don't spawn a duplicate background task.
        return AcceptedResponse(participant_id=request.participant_id, status="already_pending")

    task = asyncio.create_task(
        _background_assign(orch, metrics, pending, request.participant_id, request.covariates)
    )
    pending.add_task(task)
    return AcceptedResponse(participant_id=request.participant_id)


async def _background_assign(
    orch: AsyncOrchestrator,
    metrics: Metrics,
    pending: PendingAssignments,
    participant_id: str,
    covariates: dict[str, Any],
) -> None:
    """Run assignment in the background and signal completion."""
    try:
        with metrics.time_assignment():
            await orch.submit_and_assign(participant_id, covariates)
        metrics.set_model_version(orch.model_version)
        pending.signal(participant_id)
    except Exception as exc:
        logger.exception("Background assignment failed for %s", participant_id)
        pending.signal(participant_id, error=str(exc))


@app.get("/assign-treatment/{participant_id}", response_model=TreatmentResponse)
async def assign_treatment(
    participant_id: str,
    request: Request,
    timeout: float = Query(default=30.0, gt=0, le=300),
) -> TreatmentResponse:
    """Block until the participant's treatment assignment is ready, then return it."""
    db = _get_db(request)
    pending = _get_pending(request)

    # Already assigned — return immediately.
    row = db.get_participant(participant_id, ["treatment", "model_version"])
    if row is not None and row.get("treatment") is not None:
        return TreatmentResponse(
            participant_id=participant_id,
            treatment=row["treatment"],
            model_version=row.get("model_version"),
        )

    # Assignment is in flight — wait for it.
    if pending.has(participant_id):
        try:
            error = await pending.wait(participant_id, timeout=timeout)
        except TimeoutError as exc:
            raise HTTPException(status_code=408, detail="Assignment timed out") from exc
        if error is not None:
            raise HTTPException(status_code=503, detail=error)
        row = db.get_participant(participant_id, ["treatment", "model_version"])
        if row is not None and row.get("treatment") is not None:
            return TreatmentResponse(
                participant_id=participant_id,
                treatment=row["treatment"],
                model_version=row.get("model_version"),
            )

    # Race window: (1) initial DB check finds no row, (2) background task
    # completes and signals the event, (3) pending.has() returns False
    # because wait() already popped the event. Without this re-check,
    # we'd 404 despite the assignment existing in the DB.
    row = db.get_participant(participant_id, ["treatment", "model_version"])
    if row is not None and row.get("treatment") is not None:
        return TreatmentResponse(
            participant_id=participant_id,
            treatment=row["treatment"],
            model_version=row.get("model_version"),
        )

    raise HTTPException(status_code=404, detail=f"Participant {participant_id!r} not found")


@app.post("/assign", response_model=TreatmentResponse)
async def assign(request: SubmitCovariatesRequest, raw: Request) -> TreatmentResponse:
    """Submit covariates and return the treatment assignment synchronously."""
    orch = _get_orchestrator(raw)
    db = _get_db(raw)
    metrics = _get_metrics(raw)
    try:
        with metrics.time_assignment():
            result = await orch.submit_and_assign(request.participant_id, request.covariates)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    metrics.set_model_version(orch.model_version)
    treatment_str = result.label if isinstance(result, DiscreteAssignment) else str(result)
    row = db.get_participant(request.participant_id, ["model_version"])
    assignment_model_version = row.get("model_version") if row is not None else None
    return TreatmentResponse(
        participant_id=request.participant_id,
        treatment=treatment_str,
        model_version=assignment_model_version,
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
    orch = _get_orchestrator(raw)
    metrics = _get_metrics(raw)
    response_time = request.response_time or datetime.now(UTC)
    try:
        recorded = await orch.record_response(
            request.participant_id,
            request.response,
            response_time,
            fallback_treatment=(
                request.fallback_assignment.treatment
                if request.fallback_assignment is not None
                else None
            ),
        )
    except KeyError:
        raise HTTPException(
            status_code=404, detail=f"Participant {request.participant_id!r} not found"
        ) from None
    except ResponseConflictError:
        raise HTTPException(
            status_code=409,
            detail=f"Participant {request.participant_id!r} already has a different response",
        ) from None
    except AssignmentConflictError:
        raise HTTPException(
            status_code=409,
            detail=f"Participant {request.participant_id!r} has outcomes for another assignment",
        ) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid response: {exc}") from None
    if recorded:
        metrics.record_response()


@app.post("/submit-observations", response_model=ObservationReceipt)
async def submit_observations(
    request: SubmitObservationsRequest,
    raw: Request,
) -> ObservationReceipt:
    """Record one or more independently identified model observations."""
    orch = _get_orchestrator(raw)
    metrics = _get_metrics(raw)
    try:
        result = await orch.record_observations(
            request.participant_id,
            [
                (observation.observation_id, observation.response)
                for observation in request.observations
            ],
            datetime.now(UTC),
            fallback_treatment=(
                request.fallback_assignment.treatment
                if request.fallback_assignment is not None
                else None
            ),
        )
    except KeyError:
        raise HTTPException(
            status_code=404, detail=f"Participant {request.participant_id!r} not found"
        ) from None
    except AssignmentConflictError:
        raise HTTPException(
            status_code=409,
            detail=f"Participant {request.participant_id!r} has outcomes for another assignment",
        ) from None
    except (NotImplementedError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid observations: {exc}") from None
    metrics.record_observations(result.created + result.updated)
    return ObservationReceipt(
        participant_id=request.participant_id,
        created=result.created,
        updated=result.updated,
        unchanged=result.unchanged,
    )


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

"""FastAPI application for the designate runner.

Endpoints that only touch the database are plain ``def`` functions, which
FastAPI runs in its thread pool, so blocking I/O never stalls the event
loop.  Assignment and training run in the orchestrator's pool.

Errors: invalid covariates → 422, unknown participant → 404, a different
second response or a conflicting fallback assignment → 409, no model loaded
→ 503, assignment still running → 408.
"""

from __future__ import annotations

import importlib
import logging
from contextlib import asynccontextmanager
from typing import Any, Literal
from urllib.parse import urlparse

from designate.config import load_config
from designate.db import ResponseAlreadyRecordedError, connect_db
from designate.services.assignment import AssignmentConflictError
from designate.storage import FilesystemStorage
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from runner.config import RuntimeConfig, cors_allowed_origins_from_env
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


class FallbackAssignmentInput(BaseModel):
    """A batch the client drew itself because it could not get an assignment."""

    method: Literal["browser_uniform_fallback"]
    treatment: str


class SubmitResponseRequest(BaseModel):
    participant_id: str
    response: Any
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
    ready: bool


# ── App ────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Construct services from config and start the orchestrator."""
    runtime = RuntimeConfig.from_env()
    logging.basicConfig(level=runtime.log_level)

    for module in runtime.plugins:  # custom models register themselves on import
        importlib.import_module(module)
    experiment = load_config(runtime.config_path)
    url = runtime.database_url
    if url.startswith("dolt://") and not urlparse(url).password:
        logger.warning(
            "DoltgreSQL connection has no password. "
            "Set DOLT_PASSWORD in .env for production deployments."
        )
    db = connect_db(url)
    orch = AsyncOrchestrator(runtime, experiment, db, FilesystemStorage(runtime.storage_path))
    await orch.start()
    app.state.orchestrator = orch

    yield

    await orch.stop()
    db.close()
    app.state.orchestrator = None


app = FastAPI(
    title="Designate Runner",
    description="Adaptive experimental design API",
    lifespan=lifespan,
)
app.add_middleware(RequestLoggingMiddleware)  # type: ignore[arg-type]  # BaseHTTPMiddleware subclass
_cors_origins = cors_allowed_origins_from_env()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,  # type: ignore[arg-type]
        allow_origins=list(_cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID"],
    )


def _orchestrator(request: Request) -> AsyncOrchestrator:
    orch = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return orch


def _treatment(orch: AsyncOrchestrator, participant_id: str) -> TreatmentResponse:
    row = orch.get_treatment(participant_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Participant {participant_id!r} not assigned")
    return TreatmentResponse(
        participant_id=participant_id,
        treatment=row["treatment"],
        model_version=row["model_version"],
    )


def _assignment_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ValueError):
        return HTTPException(status_code=422, detail=str(exc))
    return HTTPException(status_code=503, detail=str(exc))


def _outcome_error(exc: Exception) -> HTTPException:
    """Map a response/observation submission error to its HTTP status."""
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=exc.args[0])
    if isinstance(exc, ResponseAlreadyRecordedError | AssignmentConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=422, detail=str(exc))
    return HTTPException(status_code=503, detail=str(exc))


def _fallback(request: SubmitResponseRequest | SubmitObservationsRequest) -> str | None:
    fallback = request.fallback_assignment
    return None if fallback is None else fallback.treatment


# ── Endpoints ──────────────────────────────────────────────────────


@app.post("/assign", response_model=TreatmentResponse)
async def assign(request: SubmitCovariatesRequest, raw: Request) -> TreatmentResponse:
    """Submit covariates and return the treatment assignment synchronously."""
    orch = _orchestrator(raw)
    try:
        result = await orch.submit_and_assign(request.participant_id, request.covariates)
    except (ValueError, RuntimeError) as exc:
        raise _assignment_error(exc) from exc
    # The version that made the stored assignment (an earlier one for a
    # participant assigned before, none for a fallback registration).
    row = await run_in_threadpool(orch.get_treatment, request.participant_id)
    return TreatmentResponse(
        participant_id=request.participant_id,
        treatment=result.to_label(),
        model_version=row["model_version"] if row is not None else orch.model_version,
    )


@app.post("/submit-covariates", response_model=AcceptedResponse, status_code=202)
async def submit_covariates(request: SubmitCovariatesRequest, raw: Request) -> AcceptedResponse:
    """Start assigning a participant in the background; fetch it with ``/assign-treatment``.

    Invalid covariates are rejected here (422) and nothing is started.
    """
    try:
        started = _orchestrator(raw).submit_in_background(
            request.participant_id, request.covariates
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    status = "accepted" if started else "already_pending"
    return AcceptedResponse(participant_id=request.participant_id, status=status)


@app.get("/assign-treatment/{participant_id}", response_model=TreatmentResponse)
async def assign_treatment(
    participant_id: str,
    request: Request,
    timeout: float = Query(default=30.0, gt=0, le=300),
) -> TreatmentResponse:
    """Wait for a background assignment (if one is running), then return the treatment."""
    orch = _orchestrator(request)
    try:
        await orch.wait_for_assignment(participant_id, timeout)
    except TimeoutError as exc:
        raise HTTPException(status_code=408, detail="Assignment still in progress") from exc
    except (ValueError, RuntimeError) as exc:
        raise _assignment_error(exc) from exc
    return await run_in_threadpool(_treatment, orch, participant_id)


@app.get("/get-treatment/{participant_id}", response_model=TreatmentResponse)
def get_treatment(participant_id: str, request: Request) -> TreatmentResponse:
    """Look up the assigned treatment for a participant."""
    return _treatment(_orchestrator(request), participant_id)


@app.post("/submit-response", status_code=204)
async def submit_response(request: SubmitResponseRequest, raw: Request) -> None:
    """Record a participant's response; the server stamps ``response_time``.

    Resubmitting the stored response is a no-op.  Returns 422 for an invalid
    response (null, or not valid for the model or the ``outcome`` config),
    404 for a participant without a treatment and 409 if a different
    response was already recorded.  For an observation-stream model the
    complete response is expanded into its observations, revising them.

    ``fallback_assignment`` first registers a batch the client drew
    uniformly because it could not get an assignment (pair-batch models).
    """
    orch = _orchestrator(raw)
    try:
        recorded = await orch.record_response(
            request.participant_id, request.response, _fallback(request)
        )
    except (KeyError, ValueError, RuntimeError) as exc:
        raise _outcome_error(exc) from exc
    if recorded:
        orch.metrics.record_response()


@app.post("/submit-observations", response_model=ObservationReceipt)
async def submit_observations(
    request: SubmitObservationsRequest, raw: Request
) -> ObservationReceipt:
    """Record independently keyed outcomes for an observation-stream model.

    The request is validated in full against the participant's stored
    treatment and then stored atomically.  Identical retries are no-ops; a
    changed value revises the stored one.  Returns 422 if the model takes no
    observations or any observation is invalid, 404 for a participant
    without a treatment and 409 for a conflicting ``fallback_assignment``.
    """
    orch = _orchestrator(raw)
    try:
        result = await orch.record_observations(
            request.participant_id,
            [(o.observation_id, o.response) for o in request.observations],
            _fallback(request),
        )
    except (KeyError, ValueError, RuntimeError) as exc:
        raise _outcome_error(exc) from exc
    orch.metrics.record_observations(result.created + result.updated)
    return ObservationReceipt(
        participant_id=request.participant_id,
        created=result.created,
        updated=result.updated,
        unchanged=result.unchanged,
    )


@app.post("/train", response_model=TrainResponse)
async def train(request: Request) -> TrainResponse:
    """Rebuild the model from all data and switch to it."""
    try:
        version = await _orchestrator(request).manual_train()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TrainResponse(version=version)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Healthy only when the database answers and a model is loaded (503 otherwise)."""
    orch = _orchestrator(request)
    db_ok = orch.db.health_check()
    ready = orch.model_version is not None
    body = HealthResponse(
        status="healthy" if db_ok and ready else "degraded",
        model_version=orch.model_version,
        database=db_ok,
        ready=ready,
    )
    if not (db_ok and ready):
        raise HTTPException(status_code=503, detail=body.model_dump())
    return body


@app.get("/schema")
def schema(request: Request) -> dict[str, Any]:
    """Return the experiment configuration."""
    return _orchestrator(request).experiment_config.model_dump(mode="json")


@app.get("/metrics")
def metrics(request: Request) -> dict[str, Any]:
    """Return runner metrics."""
    return _orchestrator(request).metrics.snapshot()

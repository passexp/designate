"""FastAPI application for the designate runner.

Endpoints that only touch the database are plain ``def`` functions, which
FastAPI runs in its thread pool, so blocking I/O never stalls the event
loop.  Assignment and training run in the orchestrator's pool.

Every error is ``{"detail": ..., "code": ...}`` with a stable
:class:`runner.errors.ErrorCode`; each route declares the codes it returns,
so the OpenAPI schema (``/openapi.json``) is the contract.  Missing or
invalid API key (only when ``RUNNER_API_KEYS_FILE`` is set) → 401, invalid input →
422, unknown participant → 404, a different second response or a conflicting
fallback assignment → 409, no model loaded → 503, assignment still running
→ 408.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
from contextlib import asynccontextmanager
from typing import Any, Literal, Self
from urllib.parse import urlparse

from designate.config import load_config
from designate.db import ResponseAlreadyRecordedError, connect_db
from designate.models.bt_set_disagreement import BTBatchAssignment, encode_batch_assignment
from designate.services.assignment import (
    AssignmentConflictError,
    InvalidFallbackError,
    UnsupportedSubmissionError,
)
from designate.storage import FilesystemStorage
from fastapi import FastAPI, Query, Request, Security
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from runner.auth import API_KEY_HEADER, read_api_keys, reload_api_keys, require_api_key
from runner.config import RuntimeConfig, cors_allowed_origins_from_env
from runner.errors import ApiError, ErrorCode, error_responses, install_error_handlers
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


class PairBatch(BaseModel):
    """One participant's batch of pairs, with its aligned assignment probabilities."""

    model_config = ConfigDict(extra="forbid")

    # "schema" is taken by ``BaseModel``; the wire name is the alias.
    schema_: Literal["designate.bt_set_disagreement.batch.v1"] = Field(alias="schema")
    pair_ids: list[str] = Field(min_length=1)
    nominal_probabilities: list[float]
    conditional_probabilities: list[float]

    @model_validator(mode="after")
    def _well_formed(self) -> Self:
        self.encode()
        return self

    def encode(self) -> str:
        """The batch as the canonical stored treatment.

        Raises:
            ValueError: If the vectors are not aligned or hold invalid values.
        """
        return encode_batch_assignment(
            BTBatchAssignment(
                pair_ids=tuple(self.pair_ids),
                nominal_probabilities=tuple(self.nominal_probabilities),
                conditional_probabilities=tuple(self.conditional_probabilities),
            )
        )


class FallbackAssignmentInput(BaseModel):
    """A batch the client drew itself because it could not get an assignment."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["browser_uniform_fallback"]
    treatment: PairBatch


class SubmitResponseRequest(BaseModel):
    participant_id: str
    response: Any


class ObservationInput(BaseModel):
    observation_id: str = Field(min_length=1)
    response: Any


class SubmitObservationsRequest(BaseModel):
    participant_id: str
    observations: list[ObservationInput] = Field(min_length=1)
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

    reload_task: asyncio.Task[None] | None = None
    if runtime.api_keys_file is not None:
        app.state.api_keys = read_api_keys(runtime.api_keys_file)  # an invalid file stops startup
        logger.info(
            "API-key authentication enabled: %d key(s) from %s, re-read every %ss",
            len(app.state.api_keys),
            runtime.api_keys_file,
            runtime.secrets_reload_interval,
        )
        reload_task = asyncio.create_task(
            reload_api_keys(app.state, runtime.api_keys_file, runtime.secrets_reload_interval),
            name="secrets-reload",
        )
    else:
        app.state.api_keys = frozenset()
        logger.warning(
            "API-key authentication is off: every endpoint is open to anyone who can "
            "reach the runner. Set RUNNER_API_KEYS_FILE to require an X-API-Key header."
        )

    try:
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
    finally:  # also when startup or shutdown fails
        if reload_task is not None:
            reload_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reload_task


app = FastAPI(
    title="Designate Runner",
    description="Adaptive experimental design API",
    lifespan=lifespan,
)
app.state.api_keys = frozenset()  # set by the lifespan from RUNNER_API_KEYS_FILE
install_error_handlers(app)
app.add_middleware(RequestLoggingMiddleware)  # type: ignore[arg-type]  # BaseHTTPMiddleware subclass
_cors_origins = cors_allowed_origins_from_env()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,  # type: ignore[arg-type]
        allow_origins=list(_cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", API_KEY_HEADER],
        expose_headers=["X-Request-ID"],
    )


#: Added to every route except ``/health``; a no-op unless RUNNER_API_KEYS_FILE is set.
_AUTH = [Security(require_api_key)]


def _orchestrator(request: Request) -> AsyncOrchestrator:
    orch = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        raise ApiError(ErrorCode.SERVICE_UNAVAILABLE, "Service not initialized")
    return orch


def _treatment(orch: AsyncOrchestrator, participant_id: str) -> TreatmentResponse:
    row = orch.get_treatment(participant_id)
    if row is None:
        raise ApiError(
            ErrorCode.PARTICIPANT_NOT_ASSIGNED, f"Participant {participant_id!r} not assigned"
        )
    return TreatmentResponse(
        participant_id=participant_id,
        treatment=row["treatment"],
        model_version=row["model_version"],
    )


def _assignment_error(exc: Exception) -> ApiError:
    if isinstance(exc, ValueError):
        return ApiError(ErrorCode.INVALID_COVARIATES, str(exc))
    return ApiError(ErrorCode.SERVICE_UNAVAILABLE, str(exc))


def _submission_error(exc: Exception, invalid: ErrorCode) -> ApiError:
    """Map a response/observation submission error to its code.

    *invalid* is the code of a value the model (or the ``outcome`` config)
    rejects.  The specific errors are all ``ValueError`` subclasses, so they
    are matched first.
    """
    match exc:
        case KeyError():
            return ApiError(ErrorCode.PARTICIPANT_NOT_ASSIGNED, exc.args[0])
        case ResponseAlreadyRecordedError():
            return ApiError(ErrorCode.RESPONSE_CONFLICT, str(exc))
        case AssignmentConflictError():
            return ApiError(ErrorCode.FALLBACK_CONFLICT, str(exc))
        case UnsupportedSubmissionError():
            return ApiError(ErrorCode.UNSUPPORTED_FOR_MODEL, str(exc))
        case InvalidFallbackError():
            return ApiError(ErrorCode.INVALID_FALLBACK, str(exc))
        case ValueError():
            return ApiError(invalid, str(exc))
    return ApiError(ErrorCode.SERVICE_UNAVAILABLE, str(exc))


# ── Endpoints ──────────────────────────────────────────────────────


@app.post(
    "/assign",
    response_model=TreatmentResponse,
    responses=error_responses(
        ErrorCode.UNAUTHORIZED,
        ErrorCode.INVALID_REQUEST,
        ErrorCode.INVALID_COVARIATES,
        ErrorCode.SERVICE_UNAVAILABLE,
    ),
    dependencies=_AUTH,
)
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


@app.post(
    "/submit-covariates",
    response_model=AcceptedResponse,
    status_code=202,
    responses=error_responses(
        ErrorCode.UNAUTHORIZED,
        ErrorCode.INVALID_REQUEST,
        ErrorCode.INVALID_COVARIATES,
        ErrorCode.SERVICE_UNAVAILABLE,
    ),
    dependencies=_AUTH,
)
async def submit_covariates(request: SubmitCovariatesRequest, raw: Request) -> AcceptedResponse:
    """Start assigning a participant in the background; fetch it with ``/assign-treatment``.

    Invalid covariates are rejected here (422) and nothing is started.
    """
    try:
        started = _orchestrator(raw).submit_in_background(
            request.participant_id, request.covariates
        )
    except ValueError as exc:
        raise ApiError(ErrorCode.INVALID_COVARIATES, str(exc)) from exc
    status = "accepted" if started else "already_pending"
    return AcceptedResponse(participant_id=request.participant_id, status=status)


@app.get(
    "/assign-treatment/{participant_id}",
    response_model=TreatmentResponse,
    responses=error_responses(
        ErrorCode.UNAUTHORIZED,
        ErrorCode.INVALID_REQUEST,
        ErrorCode.INVALID_COVARIATES,
        ErrorCode.PARTICIPANT_NOT_ASSIGNED,
        ErrorCode.ASSIGNMENT_PENDING,
        ErrorCode.SERVICE_UNAVAILABLE,
    ),
    dependencies=_AUTH,
)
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
        raise ApiError(ErrorCode.ASSIGNMENT_PENDING, "Assignment still in progress") from exc
    except (ValueError, RuntimeError) as exc:
        raise _assignment_error(exc) from exc
    return await run_in_threadpool(_treatment, orch, participant_id)


@app.get(
    "/get-treatment/{participant_id}",
    response_model=TreatmentResponse,
    responses=error_responses(
        ErrorCode.UNAUTHORIZED,
        ErrorCode.INVALID_REQUEST,
        ErrorCode.PARTICIPANT_NOT_ASSIGNED,
        ErrorCode.SERVICE_UNAVAILABLE,
    ),
    dependencies=_AUTH,
)
def get_treatment(participant_id: str, request: Request) -> TreatmentResponse:
    """Look up the assigned treatment for a participant."""
    return _treatment(_orchestrator(request), participant_id)


@app.post(
    "/submit-response",
    status_code=204,
    responses=error_responses(
        ErrorCode.UNAUTHORIZED,
        ErrorCode.INVALID_REQUEST,
        ErrorCode.INVALID_RESPONSE,
        ErrorCode.UNSUPPORTED_FOR_MODEL,
        ErrorCode.PARTICIPANT_NOT_ASSIGNED,
        ErrorCode.RESPONSE_CONFLICT,
        ErrorCode.SERVICE_UNAVAILABLE,
    ),
    dependencies=_AUTH,
)
async def submit_response(request: SubmitResponseRequest, raw: Request) -> None:
    """Record a participant's response, once; the server stamps ``response_time``.

    Resubmitting the stored response is a no-op; a different one is a
    conflict (409) and the first is kept.  Returns 422 for an invalid
    response (null, or not valid for the model or the ``outcome`` config)
    and 404 for a participant without a treatment.

    An observation-stream model takes no participant-level response (422
    ``unsupported_for_model``); its outcomes go to ``/submit-observations``.
    """
    orch = _orchestrator(raw)
    try:
        recorded = await orch.record_response(request.participant_id, request.response)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise _submission_error(exc, ErrorCode.INVALID_RESPONSE) from exc
    if recorded:
        orch.metrics.record_response()


@app.post(
    "/submit-observations",
    response_model=ObservationReceipt,
    responses=error_responses(
        ErrorCode.UNAUTHORIZED,
        ErrorCode.INVALID_REQUEST,
        ErrorCode.INVALID_OBSERVATION,
        ErrorCode.INVALID_FALLBACK,
        ErrorCode.UNSUPPORTED_FOR_MODEL,
        ErrorCode.PARTICIPANT_NOT_ASSIGNED,
        ErrorCode.FALLBACK_CONFLICT,
        ErrorCode.SERVICE_UNAVAILABLE,
    ),
    dependencies=_AUTH,
)
async def submit_observations(
    request: SubmitObservationsRequest, raw: Request
) -> ObservationReceipt:
    """Record independently keyed outcomes for an observation-stream model.

    The request is validated in full against the participant's stored
    treatment and then stored atomically.  Identical retries are no-ops; a
    changed value revises the stored one.  Returns 422 if the model takes no
    observations or any observation is invalid, and 404 for a participant
    without a treatment.

    ``fallback_assignment`` first registers a batch the client drew
    uniformly because it could not get an assignment (pair-batch models);
    409 if it conflicts with the stored assignment.
    """
    orch = _orchestrator(raw)
    fallback = request.fallback_assignment
    try:
        result = await orch.record_observations(
            request.participant_id,
            [(o.observation_id, o.response) for o in request.observations],
            None if fallback is None else fallback.treatment.encode(),
        )
    except (KeyError, ValueError, RuntimeError) as exc:
        raise _submission_error(exc, ErrorCode.INVALID_OBSERVATION) from exc
    orch.metrics.record_observations(result.created + result.updated)
    return ObservationReceipt(
        participant_id=request.participant_id,
        created=result.created,
        updated=result.updated,
        unchanged=result.unchanged,
    )


@app.post(
    "/train",
    response_model=TrainResponse,
    responses=error_responses(
        ErrorCode.UNAUTHORIZED, ErrorCode.TRAINING_FAILED, ErrorCode.SERVICE_UNAVAILABLE
    ),
    dependencies=_AUTH,
)
async def train(request: Request) -> TrainResponse:
    """Rebuild the model from all data and switch to it."""
    try:
        version = await _orchestrator(request).manual_train()
    except RuntimeError as exc:
        raise ApiError(ErrorCode.TRAINING_FAILED, str(exc)) from exc
    return TrainResponse(version=version)


@app.get(
    "/health",
    response_model=HealthResponse,
    responses=error_responses(ErrorCode.SERVICE_UNAVAILABLE),
)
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
        raise ApiError(ErrorCode.SERVICE_UNAVAILABLE, body.model_dump())
    return body


@app.get(
    "/schema",
    responses=error_responses(ErrorCode.UNAUTHORIZED, ErrorCode.SERVICE_UNAVAILABLE),
    dependencies=_AUTH,
)
def schema(request: Request) -> dict[str, Any]:
    """Return the experiment configuration."""
    return _orchestrator(request).experiment_config.model_dump(mode="json")


@app.get(
    "/metrics",
    responses=error_responses(ErrorCode.UNAUTHORIZED, ErrorCode.SERVICE_UNAVAILABLE),
    dependencies=_AUTH,
)
def metrics(request: Request) -> dict[str, Any]:
    """Return runner metrics."""
    return _orchestrator(request).metrics.snapshot()

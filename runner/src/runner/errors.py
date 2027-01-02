"""The runner's error contract: one body shape and a stable code per failure.

Every error the API returns on purpose is ``{"detail": ..., "code": ...}``.
``detail`` is for people and may change; ``code`` is an :class:`ErrorCode`
that clients can branch on.  Each code has exactly one HTTP status
(:data:`STATUS`), and every route declares the codes it can return
(:func:`error_responses`), so the OpenAPI schema is the contract.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel


class ErrorCode(StrEnum):
    """Machine-readable reason for an error response."""

    UNAUTHORIZED = "unauthorized"
    """API keys are configured and the request has no valid ``X-API-Key`` header."""
    INVALID_REQUEST = "invalid_request"
    """The request does not match the endpoint's schema (``detail`` lists the fields)."""
    INVALID_FEATURES = "invalid_features"
    """The raw features fail validation against the experiment's ``raw_features`` schema."""
    INVALID_RESPONSE = "invalid_response"
    INVALID_OBSERVATION = "invalid_observation"
    INVALID_FALLBACK = "invalid_fallback"
    """A fallback assignment is not a valid uniform draw for the model."""
    UNSUPPORTED_FOR_MODEL = "unsupported_for_model"
    """The experiment's model does not take this kind of submission."""
    PARTICIPANT_NOT_ASSIGNED = "participant_not_assigned"
    RESPONSE_CONFLICT = "response_conflict"
    """A different response is already recorded; the first one is kept."""
    FALLBACK_CONFLICT = "fallback_conflict"
    """A fallback assignment conflicts with the participant's stored assignment."""
    ASSIGNMENT_PENDING = "assignment_pending"
    TRAINING_FAILED = "training_failed"
    SERVICE_UNAVAILABLE = "service_unavailable"


#: The one HTTP status of each code.
STATUS: dict[ErrorCode, int] = {
    ErrorCode.UNAUTHORIZED: 401,
    ErrorCode.INVALID_REQUEST: 422,
    ErrorCode.INVALID_FEATURES: 422,
    ErrorCode.INVALID_RESPONSE: 422,
    ErrorCode.INVALID_OBSERVATION: 422,
    ErrorCode.INVALID_FALLBACK: 422,
    ErrorCode.UNSUPPORTED_FOR_MODEL: 422,
    ErrorCode.PARTICIPANT_NOT_ASSIGNED: 404,
    ErrorCode.RESPONSE_CONFLICT: 409,
    ErrorCode.FALLBACK_CONFLICT: 409,
    ErrorCode.ASSIGNMENT_PENDING: 408,
    ErrorCode.TRAINING_FAILED: 400,
    ErrorCode.SERVICE_UNAVAILABLE: 503,
}


class ErrorResponse(BaseModel):
    """Body of every error response."""

    detail: Any
    code: ErrorCode


class ApiError(HTTPException):
    """An error with a stable :class:`ErrorCode`; the status follows from the code."""

    def __init__(self, code: ErrorCode, detail: Any, headers: dict[str, str] | None = None) -> None:
        super().__init__(status_code=STATUS[code], detail=detail, headers=headers)
        self.code = code


def error_responses(*codes: ErrorCode) -> dict[int | str, dict[str, Any]]:
    """The ``responses=`` declaration of a route that can return *codes*."""
    by_status: dict[int, list[str]] = {}
    for code in codes:
        by_status.setdefault(STATUS[code], []).append(f"`{code.value}`")
    return {
        status: {"model": ErrorResponse, "description": "Error code: " + ", ".join(names)}
        for status, names in sorted(by_status.items())
    }


def install_error_handlers(app: FastAPI) -> None:
    """Render :class:`ApiError` and request-validation errors as :class:`ErrorResponse`."""

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": jsonable_encoder(exc.detail), "code": exc.code.value},
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=STATUS[ErrorCode.INVALID_REQUEST],
            content={
                "detail": jsonable_encoder(exc.errors()),
                "code": ErrorCode.INVALID_REQUEST.value,
            },
        )

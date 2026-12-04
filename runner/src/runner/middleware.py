"""Request logging middleware with correlation IDs."""

from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("runner.requests")

REQUEST_ID_HEADER = "X-Request-ID"


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware that assigns a request ID and logs request/response details.

    Generates a unique request ID for each incoming request (or accepts one from
    the ``X-Request-ID`` header), attaches it to ``request.state.request_id``,
    logs method/path/status/duration (and the API key's fingerprint, when one
    was checked), and echoes the ID back in the response.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex[:16]
        request.state.request_id = request_id

        start = time.perf_counter()
        logger.info(
            "%s %s started  request_id=%s",
            request.method,
            request.url.path,
            request_id,
        )

        response = await call_next(request)

        duration_ms = (time.perf_counter() - start) * 1000
        # Set by runner.auth.require_api_key: a fingerprint, never the key.
        api_key_id = getattr(request.state, "api_key_id", "-")
        logger.info(
            "%s %s completed  status=%d duration_ms=%.1f request_id=%s api_key=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
            api_key_id,
        )

        response.headers[REQUEST_ID_HEADER] = request_id
        return response

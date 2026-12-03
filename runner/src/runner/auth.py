"""Optional API-key authentication.

When ``RUNNER_API_KEYS`` is set, every endpoint except ``GET /health`` needs
an ``X-API-Key`` header matching one of the keys; otherwise it returns 401
with code ``unauthorized``.  Any valid key unlocks every endpoint: there are
no roles.  With no keys configured, authentication is off.
"""

from __future__ import annotations

import hmac

from fastapi import Request, Security
from fastapi.security import APIKeyHeader

from runner.errors import ApiError, ErrorCode

API_KEY_HEADER = "X-API-Key"

_api_key_header = APIKeyHeader(
    name=API_KEY_HEADER,
    auto_error=False,
    description="Required when the runner is started with RUNNER_API_KEYS.",
)


def require_api_key(request: Request, api_key: str | None = Security(_api_key_header)) -> None:
    """Reject the request unless auth is off or *api_key* is a configured key."""
    keys: frozenset[str] = getattr(request.app.state, "api_keys", frozenset())
    if not keys:
        return
    supplied = (api_key or "").encode()
    # Compare against every key, without stopping early, so timing does not
    # reveal which key (if any) nearly matched.
    valid = False
    for key in keys:
        valid |= hmac.compare_digest(supplied, key.encode())
    if not valid:
        raise ApiError(
            ErrorCode.UNAUTHORIZED,
            "Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

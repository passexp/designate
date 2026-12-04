"""Optional API-key authentication.

When the runner is started with ``RUNNER_API_KEYS_FILE``, every endpoint
except ``GET /health`` needs an ``X-API-Key`` header matching one of the keys
in that file; otherwise it returns 401 with code ``unauthorized``.  Any valid
key unlocks every endpoint: there are no roles.  Without the file,
authentication is off.

The file is re-read in the background every ``SECRETS_RELOAD_INTERVAL``
seconds, so keys can be added and removed (rotated) without a restart.
Requests only compare against the keys held in memory; they never read the
file.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
from pathlib import Path

from fastapi import Request, Security
from fastapi.security import APIKeyHeader
from starlette.datastructures import State

from runner.errors import ApiError, ErrorCode

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"
MIN_API_KEY_LENGTH = 16

_api_key_header = APIKeyHeader(
    name=API_KEY_HEADER,
    auto_error=False,
    description="Required when the runner is started with RUNNER_API_KEYS_FILE.",
)


def read_api_keys(path: Path) -> frozenset[str]:
    """The keys in *path*: one per line, blank lines and surrounding whitespace ignored.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If it holds no keys or a key shorter than 16 characters.
    """
    keys = frozenset(line.strip() for line in path.read_text().splitlines() if line.strip())
    if not keys:
        msg = f"API key file {path} contains no keys"
        raise ValueError(msg)
    if any(len(key) < MIN_API_KEY_LENGTH for key in keys):
        msg = f"Every key in {path} must be at least {MIN_API_KEY_LENGTH} characters"
        raise ValueError(msg)
    return keys


def fingerprint(key: str) -> str:
    """A short, non-secret identifier of *key* for logs (SHA-256 prefix)."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


async def refresh_api_keys(state: State, path: Path) -> None:
    """Re-read *path* and swap its keys into ``state.api_keys`` (the app's state).

    An unreadable or invalid file (missing mid-save, empty, a short key)
    keeps the current keys and logs an error: it must neither turn
    authentication off nor lock every client out.
    """
    try:
        keys = await asyncio.to_thread(read_api_keys, path)
    except (OSError, ValueError) as exc:
        logger.error("Keeping the current API keys; could not reload them: %s", exc)
        return
    current: frozenset[str] = state.api_keys
    if keys != current:
        state.api_keys = keys
        logger.info(
            "API keys reloaded from %s: added %s, removed %s",
            path,
            sorted(fingerprint(k) for k in keys - current),
            sorted(fingerprint(k) for k in current - keys),
        )


async def reload_api_keys(state: State, path: Path, interval: float) -> None:
    """Refresh ``state.api_keys`` from *path* every *interval* seconds, until cancelled.

    An unexpected error is logged and the loop carries on, so revocations
    keep applying.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            await refresh_api_keys(state, path)
        except Exception:
            logger.exception("Keeping the current API keys; reloading them failed")


async def require_api_key(
    request: Request, api_key: str | None = Security(_api_key_header)
) -> None:
    """Reject the request unless auth is off or *api_key* is a configured key.

    ``async`` because it does no I/O: a plain ``def`` dependency would make
    every request wait for a thread in the pool the blocking endpoints share.

    On success the key's fingerprint is put on ``request.state.api_key_id``
    for the request log.
    """
    keys: frozenset[str] = getattr(request.app.state, "api_keys", frozenset())
    if not keys:
        return
    supplied = (api_key or "").encode()
    # Compare against every key, without stopping early, so timing does not
    # reveal which key (if any) nearly matched.
    matched: str | None = None
    for key in keys:
        if hmac.compare_digest(supplied, key.encode()):
            matched = key
    if matched is None:
        raise ApiError(
            ErrorCode.UNAUTHORIZED,
            "Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    request.state.api_key_id = fingerprint(matched)

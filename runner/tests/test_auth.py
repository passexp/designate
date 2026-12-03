"""Optional API-key authentication (``RUNNER_API_KEYS`` / ``X-API-Key``)."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import pytest
from conftest import running_app
from fastapi.routing import APIRoute
from runner.auth import require_api_key
from runner.config import api_keys_from_env
from runner.main import app

KEY_A = "a" * 32
KEY_B = "b" * 32
UNPROTECTED = {"/health"}


@contextmanager
def api_keys(*keys: str) -> Generator[None]:
    original = app.state.api_keys
    app.state.api_keys = frozenset(keys)
    try:
        yield
    finally:
        app.state.api_keys = original


def _protected_routes() -> list[tuple[str, str]]:
    return sorted(
        (method, route.path.replace("{participant_id}", "p1"))
        for route in app.routes
        if isinstance(route, APIRoute) and route.path not in UNPROTECTED
        for method in route.methods or ()
    )


# ── RUNNER_API_KEYS parsing ────────────────────────────────────────


def test_api_keys_ignore_whitespace_and_empty_entries():
    env = {"RUNNER_API_KEYS": f" {KEY_A} , ,{KEY_B},"}
    assert api_keys_from_env(env) == frozenset({KEY_A, KEY_B})


def test_no_api_keys_means_auth_is_off():
    assert api_keys_from_env({}) == frozenset()
    assert api_keys_from_env({"RUNNER_API_KEYS": " , "}) == frozenset()


def test_short_api_key_is_rejected():
    with pytest.raises(ValueError, match="at least 16"):
        api_keys_from_env({"RUNNER_API_KEYS": f"{KEY_A},short"})


# ── Enforcement ────────────────────────────────────────────────────


def test_every_route_but_health_is_protected():
    """A new route must opt out of auth explicitly, by joining UNPROTECTED."""
    for route in app.routes:
        if isinstance(route, APIRoute):
            protected = any(d.call is require_api_key for d in route.dependant.dependencies)
            assert protected == (route.path not in UNPROTECTED), route.path


def test_without_keys_no_header_is_needed(tmp_path):
    with api_keys(), running_app(tmp_path) as (client, *_):
        assert client.get("/schema").status_code == 200


@pytest.mark.parametrize(("method", "path"), _protected_routes())
@pytest.mark.parametrize("header", [None, "wrong-key-wrong-key", ""])
def test_missing_or_wrong_key_is_unauthorized(tmp_path, method, path, header):
    headers = {} if header is None else {"X-API-Key": header}
    with api_keys(KEY_A), running_app(tmp_path) as (client, *_):
        response = client.request(method, path, headers=headers, json={})
    assert response.status_code == 401
    assert response.json() == {"detail": "Missing or invalid API key", "code": "unauthorized"}
    assert response.headers["WWW-Authenticate"] == "ApiKey"


@pytest.mark.parametrize("key", [KEY_A, KEY_B])
def test_any_configured_key_is_accepted(tmp_path, key):
    with api_keys(KEY_A, KEY_B), running_app(tmp_path) as (client, *_):
        assert client.get("/schema", headers={"X-API-Key": key}).status_code == 200
        assert client.get("/metrics", headers={"X-API-Key": key}).status_code == 200
        response = client.post(
            "/assign",
            headers={"X-API-Key": key},
            json={"participant_id": "p1", "covariates": {"age": 30}},
        )
        assert response.status_code == 200


def test_health_and_openapi_need_no_key(tmp_path):
    with api_keys(KEY_A), running_app(tmp_path) as (client, *_):
        assert client.get("/health").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/docs").status_code == 200

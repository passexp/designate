"""Optional API-key authentication (``RUNNER_API_KEYS_FILE`` / ``X-API-Key``)."""

from __future__ import annotations

import asyncio
import inspect
import logging
import textwrap
import time
from collections.abc import Generator
from contextlib import contextmanager

import pytest
from conftest import running_app
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from runner.auth import (
    fingerprint,
    read_api_keys,
    refresh_api_keys,
    reload_api_keys,
    require_api_key,
)
from runner.config import RuntimeConfig
from runner.main import app
from starlette.datastructures import State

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


def _state(*keys: str) -> State:
    return State({"api_keys": frozenset(keys)})


# ── The key file ───────────────────────────────────────────────────


def test_key_file_is_one_key_per_line(tmp_path):
    path = tmp_path / "api_keys"
    path.write_text(f"  {KEY_A}  \n\n{KEY_B}\n")
    assert read_api_keys(path) == frozenset({KEY_A, KEY_B})


@pytest.mark.parametrize(
    ("content", "match"), [("", "no keys"), ("\n  \n", "no keys"), (f"{KEY_A}\nshort\n", "16")]
)
def test_invalid_key_file_is_rejected(tmp_path, content, match):
    path = tmp_path / "api_keys"
    path.write_text(content)
    with pytest.raises(ValueError, match=match):
        read_api_keys(path)


def test_missing_key_file_is_rejected(tmp_path):
    with pytest.raises(OSError):
        read_api_keys(tmp_path / "missing")


def test_runtime_config_reads_key_file_and_reload_interval():
    config = RuntimeConfig.from_env(
        {
            "DESIGNATE_CONFIG": "exp.yaml",
            "RUNNER_API_KEYS_FILE": "/run/secrets/designate/api_keys",
            "SECRETS_RELOAD_INTERVAL": "2.5",
        }
    )
    assert str(config.api_keys_file) == "/run/secrets/designate/api_keys"
    assert config.secrets_reload_interval == 2.5
    defaults = RuntimeConfig.from_env({"DESIGNATE_CONFIG": "exp.yaml"})
    assert defaults.api_keys_file is None
    assert defaults.secrets_reload_interval == 900.0


@pytest.mark.parametrize("interval", ["0", "-1"])
def test_reload_interval_must_be_positive(interval):
    with pytest.raises(ValueError, match="SECRETS_RELOAD_INTERVAL must be positive"):
        RuntimeConfig.from_env(
            {"DESIGNATE_CONFIG": "exp.yaml", "SECRETS_RELOAD_INTERVAL": interval}
        )


@pytest.mark.parametrize("value", ["", "  "])
def test_blank_key_file_variable_is_rejected_not_auth_off(value):
    """A templating slip must not silently open the API."""
    with pytest.raises(ValueError, match="RUNNER_API_KEYS_FILE is set but empty"):
        RuntimeConfig.from_env({"DESIGNATE_CONFIG": "exp.yaml", "RUNNER_API_KEYS_FILE": value})


# ── Reloading ──────────────────────────────────────────────────────


def test_refresh_swaps_in_changed_keys_and_logs_fingerprints(tmp_path, caplog):
    path = tmp_path / "api_keys"
    path.write_text(f"{KEY_A}\n{KEY_B}\n")
    state = _state(KEY_A)
    with caplog.at_level(logging.INFO, logger="runner.auth"):
        asyncio.run(refresh_api_keys(state, path))
    assert state.api_keys == frozenset({KEY_A, KEY_B})
    assert fingerprint(KEY_B) in caplog.text
    assert KEY_B not in caplog.text


@pytest.mark.parametrize("content", [None, "", f"{KEY_B}\nshort\n"])
def test_invalid_file_on_reload_keeps_current_keys(tmp_path, caplog, content):
    """A bad reload must neither turn auth off nor lock every client out."""
    path = tmp_path / "api_keys"
    if content is not None:
        path.write_text(content)
    state = _state(KEY_A)
    with caplog.at_level(logging.ERROR, logger="runner.auth"):
        asyncio.run(refresh_api_keys(state, path))
    assert state.api_keys == frozenset({KEY_A})
    assert "Keeping the current API keys" in caplog.text


def test_reload_loop_picks_up_a_rotation(tmp_path):
    path = tmp_path / "api_keys"
    state = _state(KEY_A)

    async def rotate() -> frozenset[str]:
        task = asyncio.create_task(reload_api_keys(state, path, 0.01))
        path.write_text(f"{KEY_B}\n")
        for _ in range(200):
            await asyncio.sleep(0.01)
            if state.api_keys != frozenset({KEY_A}):
                break
        task.cancel()
        return state.api_keys

    assert asyncio.run(rotate()) == frozenset({KEY_B})


def test_reload_loop_survives_an_unexpected_error(tmp_path, monkeypatch, caplog):
    """Otherwise revocations would silently stop applying until a restart."""
    import runner.auth

    path = tmp_path / "api_keys"
    path.write_text(f"{KEY_B}\n")
    state = _state(KEY_A)
    real_refresh = runner.auth.refresh_api_keys
    calls = 0

    async def flaky_refresh(state: State, path):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("boom")
        await real_refresh(state, path)

    monkeypatch.setattr(runner.auth, "refresh_api_keys", flaky_refresh)

    async def run() -> frozenset[str]:
        task = asyncio.create_task(reload_api_keys(state, path, 0.01))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if state.api_keys != frozenset({KEY_A}):
                break
        task.cancel()
        return state.api_keys

    with caplog.at_level(logging.ERROR, logger="runner.auth"):
        assert asyncio.run(run()) == frozenset({KEY_B})
    assert "reloading them failed" in caplog.text


def test_failed_startup_cancels_the_reload_task(tmp_path, monkeypatch):
    """The reload task must not outlive a lifespan whose startup failed."""
    from runner.main import lifespan

    keys = tmp_path / "api_keys"
    keys.write_text(f"{KEY_A}\n")
    monkeypatch.setenv("DESIGNATE_CONFIG", str(tmp_path / "missing.yaml"))
    monkeypatch.setenv("RUNNER_API_KEYS_FILE", str(keys))

    async def start_and_fail() -> list[asyncio.Task]:
        with pytest.raises(FileNotFoundError):
            async with lifespan(app):
                pass
        # Checked before asyncio.run tears the loop down and cancels leftovers.
        return [t for t in asyncio.all_tasks() if t.get_name() == "secrets-reload"]

    try:
        assert asyncio.run(start_and_fail()) == []
    finally:
        app.state.api_keys = frozenset()


def test_real_lifespan_loads_and_reloads_the_key_file(tmp_path, monkeypatch):
    (tmp_path / "experiment.yaml").write_text(
        textwrap.dedent(
            """
            experiment: {name: auth}
            raw_features: {age: {type: numeric}}
            treatments: {labels: [A, B]}
            model: {type: fixed_probability}
            """
        )
    )
    keys = tmp_path / "secrets" / "api_keys"
    keys.parent.mkdir()
    keys.write_text(f"{KEY_A}\n")
    monkeypatch.setenv("DESIGNATE_CONFIG", str(tmp_path / "experiment.yaml"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'designate.db'}")
    monkeypatch.setenv("STORAGE_PATH", str(tmp_path / "models"))
    monkeypatch.setenv("RUNNER_API_KEYS_FILE", str(keys))
    monkeypatch.setenv("SECRETS_RELOAD_INTERVAL", "0.05")

    try:
        with TestClient(app) as client:
            assert client.get("/schema").status_code == 401
            assert client.get("/schema", headers={"X-API-Key": KEY_A}).status_code == 200

            keys.write_text(f"{KEY_B}\n")
            for _ in range(100):
                if client.get("/schema", headers={"X-API-Key": KEY_B}).status_code == 200:
                    break
                time.sleep(0.05)  # the app's event loop runs in the client's thread
            assert client.get("/schema", headers={"X-API-Key": KEY_B}).status_code == 200
            assert client.get("/schema", headers={"X-API-Key": KEY_A}).status_code == 401
    finally:
        app.state.api_keys = frozenset()


def test_real_lifespan_refuses_an_invalid_key_file(tmp_path, monkeypatch):
    (tmp_path / "experiment.yaml").write_text(
        "experiment: {name: auth}\nraw_features: {age: {type: numeric}}\n"
        "treatments: {labels: [A, B]}\nmodel: {type: fixed_probability}\n"
    )
    (tmp_path / "api_keys").write_text("short\n")
    monkeypatch.setenv("DESIGNATE_CONFIG", str(tmp_path / "experiment.yaml"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'designate.db'}")
    monkeypatch.setenv("RUNNER_API_KEYS_FILE", str(tmp_path / "api_keys"))
    with pytest.raises(ValueError, match="16"), TestClient(app):
        pass


# ── Enforcement ────────────────────────────────────────────────────


def test_key_check_runs_on_the_event_loop():
    """A sync dependency would queue every request for the shared thread pool."""
    assert inspect.iscoroutinefunction(require_api_key)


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
            json={"participant_id": "p1", "features": {"age": 30}},
        )
        assert response.status_code == 200


def test_request_log_names_the_key_by_fingerprint(tmp_path, caplog):
    with (
        api_keys(KEY_A, KEY_B),
        running_app(tmp_path) as (client, *_),
        caplog.at_level(logging.INFO, logger="runner.requests"),
    ):
        client.get("/schema", headers={"X-API-Key": KEY_B})
    completed = [m for m in caplog.messages if "GET /schema completed" in m]
    assert completed
    assert f"api_key={fingerprint(KEY_B)}" in completed[0]
    assert KEY_B not in caplog.text


def test_health_and_openapi_need_no_key(tmp_path):
    with api_keys(KEY_A), running_app(tmp_path) as (client, *_):
        assert client.get("/health").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/docs").status_code == 200

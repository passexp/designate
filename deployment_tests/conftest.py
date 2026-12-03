"""Docker integration test fixtures.

Manages container lifecycle via docker compose. All tests in this module
are auto-skipped when Docker is not available.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Generator
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

COMPOSE_FILE = Path(__file__).parent / "docker-compose.test.yml"
BASE_URL = "http://localhost:18000"
JUPYTER_BASE_URL = "http://localhost:18888"
JUPYTER_TOKEN = "test-token"
RUNNER_API_KEY = "test-runner-api-key-0123456789"  # RUNNER_API_KEYS in docker-compose.test.yml


def _docker_env() -> dict[str, str]:
    """Return environment for Docker commands.

    Negotiates the Docker API version so that a newer ``docker compose``
    CLI (e.g. v5+, API 1.52) can talk to an older daemon (e.g. API 1.41).
    """
    env = {**os.environ}
    if "DOCKER_API_VERSION" not in env:
        try:
            result = subprocess.run(
                ["docker", "version", "--format", "{{.Server.APIVersion}}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                env["DOCKER_API_VERSION"] = result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return env


def _docker_available() -> bool:
    """Return True if the Docker daemon is reachable."""
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=10,
            env=_docker_env(),
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(
    not _docker_available(),
    reason="Docker not available",
)


def _compose(*args: str, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Run a docker compose command against the test compose file."""
    cmd = ["docker", "compose", "-f", str(COMPOSE_FILE), *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=_docker_env())


def _wait_for_healthy(timeout: int = 90) -> None:
    """Poll the runner health endpoint until it returns 200 or timeout."""
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{BASE_URL}/health", timeout=5)
            if resp.status_code == 200:
                return
        except httpx.TransportError as exc:
            last_error = exc
        time.sleep(2)
    raise TimeoutError(f"Runner did not become healthy within {timeout}s. Last error: {last_error}")


def _wait_for_jupyter_healthy(timeout: int = 90) -> None:
    """Poll the JupyterLab API endpoint until it returns 200 or timeout."""
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    headers = {"Authorization": f"token {JUPYTER_TOKEN}"}
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{JUPYTER_BASE_URL}/api", headers=headers, timeout=5)
            if resp.status_code == 200:
                return
        except httpx.TransportError as exc:
            last_error = exc
        time.sleep(2)
    raise TimeoutError(
        f"JupyterLab did not become healthy within {timeout}s. Last error: {last_error}"
    )


@pytest.fixture(scope="session")
def docker_services():
    """Start containers, wait for health, yield base URL, then tear down."""
    # Build with a generous timeout (image pulls + compilation can be slow)
    build = _compose("build", timeout=600)
    if build.returncode != 0:
        raise RuntimeError(f"docker compose build failed:\n{build.stderr}")

    up = _compose("up", "-d")
    if up.returncode != 0:
        _compose("down", "-v", "--remove-orphans")
        raise RuntimeError(f"docker compose up failed:\n{up.stderr}")

    try:
        _wait_for_healthy()
    except TimeoutError:
        logs = _compose("logs", "--tail=100")
        _compose("down", "-v", "--remove-orphans")
        raise RuntimeError(f"Runner never became healthy. Logs:\n{logs.stdout}") from None

    try:
        _wait_for_jupyter_healthy()
    except TimeoutError:
        logs = _compose("logs", "jupyter", "--tail=100")
        _compose("down", "-v", "--remove-orphans")
        raise RuntimeError(f"JupyterLab never became healthy. Logs:\n{logs.stdout}") from None

    yield BASE_URL

    _compose("down", "-v", "--remove-orphans")


@pytest.fixture()
def client(docker_services: str) -> Generator[httpx.Client]:
    """Return an httpx client pointed at the running service, sending its API key."""
    headers = {"X-API-Key": RUNNER_API_KEY}
    with httpx.Client(base_url=docker_services, timeout=35, headers=headers) as c:
        yield c


@pytest.fixture()
def jupyter_client(docker_services: str) -> Generator[httpx.Client]:
    """Return an httpx client pointed at the JupyterLab service."""
    headers = {"Authorization": f"token {JUPYTER_TOKEN}"}
    with httpx.Client(base_url=JUPYTER_BASE_URL, timeout=35, headers=headers) as c:
        yield c


def exec_in_jupyter(*cmd: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    """Run a command inside the jupyter container via docker compose exec."""
    return _compose("exec", "-T", "jupyter", *cmd, timeout=timeout)


def make_participant_id(prefix: str = "test") -> str:
    """Generate a unique participant ID for test isolation."""
    return f"{prefix}-{uuid4().hex[:8]}"

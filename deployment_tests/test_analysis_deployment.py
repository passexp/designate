"""Deployment tests for the analysis (JupyterLab) container.

Verifies that the analysis package is set up correctly: the Docker image
builds, JupyterLab serves, core packages are importable, and the data
utilities connect to the shared postgres database and model storage.

These tests are auto-skipped when Docker is not available.
"""

from __future__ import annotations

import httpx
from conftest import exec_in_jupyter, make_participant_id

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DB_URL = "dolt://postgres:password@doltgresql:5432/designate_test"
STORAGE_PATH = "/data/model_storage"


def _run_python(script: str) -> str:
    """Execute a Python snippet inside the jupyter container and return stdout.

    Raises ``AssertionError`` if the command exits with a non-zero code.
    """
    result = exec_in_jupyter("python", "-c", script)
    assert result.returncode == 0, f"python -c failed (rc={result.returncode}):\n{result.stderr}"
    return result.stdout.strip()


def _assign_participant(
    client: httpx.Client,
    participant_id: str | None = None,
    age: float = 30.0,
    score: float = 50.0,
) -> httpx.Response:
    """POST /assign via the runner API."""
    pid = participant_id or make_participant_id()
    return client.post(
        "/assign",
        json={
            "participant_id": pid,
            "covariates": {"age": age, "score": score},
        },
    )


def _submit_response(
    client: httpx.Client,
    participant_id: str,
    response: float = 1.0,
) -> httpx.Response:
    """POST /submit-response via the runner API."""
    return client.post(
        "/submit-response",
        json={"participant_id": participant_id, "response": response},
    )


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------


class TestAnalysisContainerHealth:
    """JupyterLab container is running and serving."""

    def test_jupyter_api_reachable(self, jupyter_client: httpx.Client) -> None:
        resp = jupyter_client.get("/api")
        assert resp.status_code == 200
        assert "version" in resp.json()

    def test_jupyter_lab_page(self, jupyter_client: httpx.Client) -> None:
        resp = jupyter_client.get("/lab")
        assert resp.status_code == 200


class TestAnalysisPackageImports:
    """Core packages are importable inside the container."""

    def test_core_imports(self, docker_services: str) -> None:
        _run_python("import analysis; import designate; import onorm; import pandas; import numpy")

    def test_data_module_imports(self, docker_services: str) -> None:
        _run_python(
            "from analysis.data import ("
            "connect_db, connect_storage, load_participants, "
            "load_model, load_preprocessor, list_versions)"
        )


class TestAnalysisDataConnectivity:
    """analysis.data utilities connect to postgres and model storage."""

    def test_connect_db(self, docker_services: str) -> None:
        _run_python(
            "from analysis.data import connect_db; "
            f"db = connect_db('{DB_URL}'); "
            "assert db is not None"
        )

    def test_connect_storage(self, docker_services: str) -> None:
        _run_python(
            "from analysis.data import connect_storage; "
            f"s = connect_storage('{STORAGE_PATH}'); "
            "assert s is not None"
        )

    def test_load_participants_empty(self, docker_services: str) -> None:
        """load_participants returns a ParticipantData even with no data."""
        output = _run_python(
            "from analysis.data import connect_db, load_participants; "
            f"db = connect_db('{DB_URL}'); "
            "p = load_participants(db); "
            "print(type(p).__name__)"
        )
        assert output == "ParticipantData"

    def test_load_participants_after_assignment(self, client: httpx.Client) -> None:
        """load_participants includes participants assigned via the runner."""
        pid = make_participant_id("analysis")
        resp = _assign_participant(client, pid)
        assert resp.status_code == 200

        output = _run_python(
            "from analysis.data import connect_db, load_participants; "
            f"db = connect_db('{DB_URL}'); "
            "p = load_participants(db); "
            "print(len(p))"
        )
        assert int(output) >= 1

    def test_list_versions(self, docker_services: str) -> None:
        """list_versions reads the model versions recorded in the database."""
        output = _run_python(
            "from analysis.data import connect_db, list_versions; "
            f"db = connect_db('{DB_URL}'); "
            "versions = list_versions(db); "
            "print(type(versions).__name__)"
        )
        assert output == "list"


class TestAnalysisModelAccess:
    """analysis.data can load models and normalizers from shared storage."""

    def test_load_model_after_training(self, client: httpx.Client) -> None:
        """After training via the runner, analysis can deserialize the model."""
        # Generate training data via runner
        for i in range(5):
            pid = make_participant_id("analysis-train")
            _assign_participant(client, pid, age=20 + i * 5, score=40 + i * 10)
            _submit_response(client, pid, response=float(i % 2))

        train_resp = client.post("/train")
        assert train_resp.status_code == 200

        output = _run_python(
            "from analysis.data import connect_db, connect_storage, load_model; "
            f"db = connect_db('{DB_URL}'); s = connect_storage('{STORAGE_PATH}'); "
            "model = load_model(db, s); "
            "print(type(model).__name__)"
        )
        # Should be a concrete model class (e.g. FixedProbabilityModel)
        assert output != ""
        assert "Error" not in output

    def test_load_preprocessor_after_training(self, client: httpx.Client) -> None:
        """After training, analysis can restore the preprocessor state."""
        # Ensure at least one training run exists
        for i in range(5):
            pid = make_participant_id("analysis-norm")
            _assign_participant(client, pid, age=25 + i, score=55 + i)
            _submit_response(client, pid, response=float(i % 2))

        client.post("/train")

        output = _run_python(
            "from analysis.data import connect_db, load_preprocessor; "
            "from designate.config import load_config; "
            f"db = connect_db('{DB_URL}'); "
            "pre = load_preprocessor(load_config('/app/config/experiment.yaml'), db); "
            "print(type(pre).__name__)"
        )
        assert output != ""
        assert "Error" not in output

    def test_list_versions_after_training(self, client: httpx.Client) -> None:
        """After training, list_versions returns at least one version."""
        # Ensure at least one training run exists
        for i in range(5):
            pid = make_participant_id("analysis-ver")
            _assign_participant(client, pid, age=22 + i, score=45 + i)
            _submit_response(client, pid, response=float(i % 2))

        client.post("/train")

        output = _run_python(
            "from analysis.data import connect_db, list_versions; "
            f"db = connect_db('{DB_URL}'); "
            "versions = list_versions(db); "
            "print(len(versions))"
        )
        assert int(output) >= 1

"""Tests for RuntimeConfig and the real app lifespan."""

from __future__ import annotations

import sys
import textwrap

import pytest
from fastapi.testclient import TestClient
from runner.config import RuntimeConfig


def test_from_env_defaults_and_plugins():
    config = RuntimeConfig.from_env(
        {"DESIGNATE_CONFIG": "exp.yaml", "DESIGNATE_PLUGINS": " my.models , other "}
    )
    assert config.plugins == ("my.models", "other")
    assert config.max_workers == 4


def test_max_workers_below_four_is_rejected():
    with pytest.raises(ValueError, match="MAX_WORKERS must be at least 4"):
        RuntimeConfig.from_env({"DESIGNATE_CONFIG": "exp.yaml", "MAX_WORKERS": "2"})


def test_plugins_register_custom_models_before_the_config_loads(tmp_path, monkeypatch):
    """Regression: a custom model needed a wrapper module around runner.main:app."""
    (tmp_path / "plugin_models.py").write_text(
        textwrap.dedent(
            """
            from designate.models import FixedProbabilityModel, register_model

            class PluginFixed(FixedProbabilityModel):
                pass

            register_model("plugin_fixed", PluginFixed)
            """
        )
    )
    (tmp_path / "experiment.yaml").write_text(
        textwrap.dedent(
            """
            experiment: {name: plugin}
            covariates: {age: {type: numeric}}
            treatments: {labels: [A, B]}
            model: {type: plugin_fixed}
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("DESIGNATE_CONFIG", str(tmp_path / "experiment.yaml"))
    monkeypatch.setenv("DESIGNATE_PLUGINS", "plugin_models")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'designate.db'}")
    monkeypatch.setenv("STORAGE_PATH", str(tmp_path / "models"))

    from runner.main import app

    with TestClient(app) as client:
        assert client.get("/health").json()["ready"] is True
        resp = client.post("/assign", json={"participant_id": "p1", "covariates": {"age": 3}})
        assert resp.status_code == 200
    sys.modules.pop("plugin_models", None)

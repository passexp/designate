"""Tests for request logging middleware."""

from __future__ import annotations

import logging

import pytest
from conftest import make_config, running_app
from runner.middleware import REQUEST_ID_HEADER

CONFIG = make_config()


class TestRequestLoggingMiddleware:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        with running_app(tmp_path, CONFIG) as (self.client, self.orch, self.db, self.storage):
            self.app = self.client.app
            yield

    def test_response_includes_request_id(self):
        resp = self.client.get("/health")
        assert REQUEST_ID_HEADER in resp.headers
        assert len(resp.headers[REQUEST_ID_HEADER]) > 0

    def test_echoes_client_request_id(self):
        custom_id = "my-trace-abc123"
        resp = self.client.get("/health", headers={REQUEST_ID_HEADER: custom_id})
        assert resp.headers[REQUEST_ID_HEADER] == custom_id

    def test_generates_unique_ids(self):
        ids = {self.client.get("/health").headers[REQUEST_ID_HEADER] for _ in range(5)}
        assert len(ids) == 5

    def test_logs_request(self, caplog):
        with caplog.at_level(logging.INFO, logger="runner.requests"):
            resp = self.client.get("/health")
        request_id = resp.headers[REQUEST_ID_HEADER]
        messages = [r.message for r in caplog.records if "runner.requests" in r.name]
        assert any("GET /health started" in m and request_id in m for m in messages)
        assert any(
            "GET /health completed" in m and "status=200" in m and request_id in m for m in messages
        )

    def test_logs_duration(self, caplog):
        with caplog.at_level(logging.INFO, logger="runner.requests"):
            self.client.get("/health")
        messages = [r.message for r in caplog.records if "runner.requests" in r.name]
        assert any("duration_ms=" in m for m in messages)

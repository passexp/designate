"""Tests for analysis.environ — session_info() environment reporting."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

from analysis.environ import SessionInfo, session_info


class TestSessionInfoNoDb:
    def test_returns_session_info(self):
        info = session_info()
        assert isinstance(info, SessionInfo)

    def test_python_version_populated(self):
        info = session_info()
        assert sys.version in info.python

    def test_platform_populated(self):
        info = session_info()
        assert info.platform  # non-empty

    def test_packages_includes_installed(self):
        info = session_info()
        # numpy and pandas are required deps of the analysis package
        assert "numpy" in info.packages
        assert "pandas" in info.packages

    def test_db_backend_is_none_without_db(self):
        info = session_info()
        assert info.db_backend is None
        assert info.db_server == {}

    def test_str_includes_python(self):
        info = session_info()
        text = str(info)
        assert "Python" in text
        assert "Packages:" in text

    def test_to_dict_roundtrip(self):
        info = session_info()
        d = info.to_dict()
        assert d["python"] == info.python
        assert isinstance(d["packages"], dict)
        assert d["db_backend"] is None


class TestSessionInfoWithDb:
    def test_reports_backend_class_name(self):
        mock_db = MagicMock()
        mock_db.__class__.__name__ = "SQLiteBackend"
        del mock_db.server_version  # no server_version method

        info = session_info(mock_db)
        assert info.db_backend == "SQLiteBackend"

    def test_calls_server_version_when_available(self):
        mock_db = MagicMock()
        mock_db.__class__.__name__ = "DoltBackend"
        mock_db.server_version.return_value = {"dolt": "1.35.6", "postgres": "15.0"}

        info = session_info(mock_db)
        assert info.db_server == {"dolt": "1.35.6", "postgres": "15.0"}

    def test_handles_server_version_error(self):
        mock_db = MagicMock()
        mock_db.__class__.__name__ = "DoltBackend"
        mock_db.server_version.side_effect = RuntimeError("connection lost")

        info = session_info(mock_db)
        assert "error" in info.db_server

    def test_str_includes_db_info(self):
        mock_db = MagicMock()
        mock_db.__class__.__name__ = "DoltBackend"
        mock_db.server_version.return_value = {"dolt": "1.35.6", "postgres": "15.0"}

        text = str(session_info(mock_db))
        assert "DoltBackend" in text
        assert "1.35.6" in text


class TestSessionInfoPsycopgImpl:
    def test_reports_psycopg_impl(self, monkeypatch):
        monkeypatch.setenv("PSYCOPG_IMPL", "python")
        info = session_info()
        assert info.psycopg_impl == "python"

    def test_none_when_unset(self, monkeypatch):
        monkeypatch.delenv("PSYCOPG_IMPL", raising=False)
        info = session_info()
        assert info.psycopg_impl is None

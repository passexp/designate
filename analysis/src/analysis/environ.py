"""Environment reporting for reproducibility — analogous to R's ``sessionInfo()``.

Collects Python version, package versions, database backend info, and OS
details into a single snapshot.  Useful for logging at the top of analysis
notebooks or attaching to reports.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
from dataclasses import dataclass, field
from typing import Any

from designate.db.base import DatabaseBackend

__all__ = ["SessionInfo", "session_info"]

# Packages to always report, in display order.
_CORE_PACKAGES = [
    "designate-core",
    "onorm",
    "designate-analysis",
    "numpy",
    "scipy",
    "pandas",
    "psycopg",
    "psycopg-binary",
]

_OPTIONAL_PACKAGES = [
    "matplotlib",
    "seaborn",
    "jupyterlab",
    "fastapi",
    "uvicorn",
    "pyyaml",
    "joblib",
]


def _pkg_version(name: str) -> str | None:
    """Return installed version or ``None`` if not installed."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass
class SessionInfo:
    """Snapshot of the runtime environment."""

    python: str
    platform: str
    architecture: str
    os_version: str

    packages: dict[str, str]
    optional_packages: dict[str, str]

    db_backend: str | None = None
    db_server: dict[str, str] = field(default_factory=dict)

    psycopg_impl: str | None = None

    def __str__(self) -> str:
        lines: list[str] = []

        lines.append(f"Python {self.python}")
        lines.append(f"Platform: {self.platform} ({self.architecture})")
        lines.append(f"OS: {self.os_version}")
        lines.append("")

        lines.append("Packages:")
        for name, ver in self.packages.items():
            lines.append(f"  {name} {ver}")
        if self.optional_packages:
            lines.append("")
            lines.append("Optional packages:")
            for name, ver in self.optional_packages.items():
                lines.append(f"  {name} {ver}")
        lines.append("")

        if self.db_backend:
            lines.append(f"Database backend: {self.db_backend}")
            for key, val in self.db_server.items():
                lines.append(f"  {key}: {val}")
        if self.psycopg_impl:
            lines.append(f"psycopg implementation: {self.psycopg_impl}")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of all fields."""
        return {
            "python": self.python,
            "platform": self.platform,
            "architecture": self.architecture,
            "os_version": self.os_version,
            "packages": self.packages,
            "optional_packages": self.optional_packages,
            "db_backend": self.db_backend,
            "db_server": self.db_server,
            "psycopg_impl": self.psycopg_impl,
        }


def session_info(db: DatabaseBackend | None = None) -> SessionInfo:
    """Collect environment information for reproducibility.

    Args:
        db: Optional database backend.  If provided, queries the server
            for version information (e.g. DoltgreSQL version, Postgres
            wire-protocol version).

    Returns:
        A ``SessionInfo`` dataclass that prints as a human-readable summary
        and can be serialized via ``to_dict()``.

    Example::

        from analysis.data import connect_db
        from analysis.environ import session_info

        db = connect_db("dolt://postgres@doltgresql:5432/designate")
        info = session_info(db)
        print(info)
    """
    packages = {}
    for name in _CORE_PACKAGES:
        ver = _pkg_version(name)
        if ver is not None:
            packages[name] = ver

    optional = {}
    for name in _OPTIONAL_PACKAGES:
        ver = _pkg_version(name)
        if ver is not None:
            optional[name] = ver

    info = SessionInfo(
        python=sys.version,
        platform=platform.platform(),
        architecture=platform.machine(),
        os_version=platform.version(),
        packages=packages,
        optional_packages=optional,
        psycopg_impl=os.environ.get("PSYCOPG_IMPL"),
    )

    if db is not None:
        info.db_backend = type(db).__name__
        # DoltBackend exposes server_version(); other backends don't.
        server_version = getattr(db, "server_version", None)
        if callable(server_version):
            try:
                info.db_server = server_version()
            except Exception:
                info.db_server = {"error": "failed to query server version"}

    return info

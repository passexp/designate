"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


def cors_allowed_origins_from_env(
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return the exact browser origins allowed to call the runner.

    ``CORS_ALLOWED_ORIGINS`` is a comma-separated list. Empty entries and
    surrounding whitespace are ignored, while order is preserved.
    """
    source = os.environ if env is None else env
    return tuple(
        origin.strip()
        for origin in source.get("CORS_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    )


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime configuration for the designate runner.

    All values are loaded from environment variables.  Every setting except
    ``config_path`` has a sensible default.

    Attributes:
        config_path: Path to the experiment YAML/JSON config file.
        database_url: Database connection string.  Defaults to a local
            SQLite database.
        storage_path: Directory for model artifact storage.
        monitor_poll_interval: Seconds between monitor threshold checks.
        model_refresh_interval: Seconds between model reload checks.
        batch_size: Number of new responses that triggers a batch update.
            When ``None`` (env var not set), defers to the experiment config's
            ``monitoring`` section or built-in defaults.
        retrain_threshold: Number of new responses that triggers a full retrain.
            When ``None`` (env var not set), defers to the experiment config's
            ``monitoring`` section or built-in defaults.
        max_workers: Maximum number of thread pool workers for the async
            orchestrator.  Must be >= 4 to avoid background loops starving
            assignment requests.
        host: Bind address for the HTTP server.
        port: Bind port for the HTTP server.
        log_level: Python logging level name.
        cors_allowed_origins: Exact browser origins allowed to call the API.
            An empty tuple disables cross-origin access.
    """

    config_path: Path
    database_url: str = "sqlite:///designate.db"
    storage_path: str = "./model_storage"
    monitor_poll_interval: float = 30.0
    model_refresh_interval: float = 30.0
    batch_size: int | None = None
    retrain_threshold: int | None = None
    max_workers: int = 4
    host: str = "0.0.0.0"  # noqa: S104
    port: int = 8000
    log_level: str = "INFO"
    cors_allowed_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> RuntimeConfig:
        """Load configuration from environment variables.

        Args:
            env: Optional dict to read from instead of ``os.environ``.
                Useful for testing.

        Returns:
            A populated ``RuntimeConfig``.

        Raises:
            ValueError: If ``DESIGNATE_CONFIG`` is not set.
        """
        if env is None:
            env = dict(os.environ)

        config_path = env.get("DESIGNATE_CONFIG")
        if not config_path:
            msg = "DESIGNATE_CONFIG environment variable is required"
            raise ValueError(msg)

        return cls(
            config_path=Path(config_path),
            database_url=env.get("DATABASE_URL", cls.database_url),
            storage_path=env.get("STORAGE_PATH", cls.storage_path),
            monitor_poll_interval=float(
                env.get("MONITOR_POLL_INTERVAL", cls.monitor_poll_interval)
            ),
            model_refresh_interval=float(
                env.get("MODEL_REFRESH_INTERVAL", cls.model_refresh_interval)
            ),
            batch_size=int(env["BATCH_SIZE"]) if "BATCH_SIZE" in env else None,
            retrain_threshold=int(env["RETRAIN_THRESHOLD"]) if "RETRAIN_THRESHOLD" in env else None,
            max_workers=int(env.get("MAX_WORKERS", cls.max_workers)),
            host=env.get("HOST", cls.host),
            port=int(env.get("PORT", cls.port)),
            log_level=env.get("LOG_LEVEL", cls.log_level),
            cors_allowed_origins=cors_allowed_origins_from_env(env),
        )

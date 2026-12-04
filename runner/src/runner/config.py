"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_MIN_WORKERS = 4


def cors_allowed_origins_from_env(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Exact browser origins allowed to call the runner, from ``CORS_ALLOWED_ORIGINS``.

    A comma-separated list; empty entries and surrounding whitespace are
    ignored and order is preserved.  Read when the app is created, since
    middleware cannot be added once it is running.
    """
    source = os.environ if env is None else env
    return tuple(
        origin.strip()
        for origin in source.get("CORS_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    )


def _api_keys_file(env: Mapping[str, str]) -> Path | None:
    """``RUNNER_API_KEYS_FILE``; set but blank is an error, not "auth off"."""
    if "RUNNER_API_KEYS_FILE" not in env:
        return None
    value = env["RUNNER_API_KEYS_FILE"].strip()
    if not value:
        msg = "RUNNER_API_KEYS_FILE is set but empty; unset it to turn authentication off"
        raise ValueError(msg)
    return Path(value)


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime configuration for the designate runner.

    All values are loaded from environment variables.  Every setting except
    ``config_path`` has a default.  When the model updates is set in the
    experiment config (``updates:``), not in the environment.

    Attributes:
        config_path: Path to the experiment YAML/JSON config file.
        database_url: Database connection string.  Defaults to a local
            SQLite database.
        storage_path: Directory for model artifact storage.
        monitor_poll_interval: Seconds between monitor threshold checks.
        model_refresh_interval: Seconds between model reload checks.
        max_workers: Thread pool workers for the async orchestrator.  At
            least 4, so the background loops cannot starve assignment
            requests.
        log_level: Python logging level name.
        plugins: Modules imported before the experiment config is loaded,
            so custom models they register (``register_model``) can be
            named in ``model.type``.
        api_keys_file: File of API keys, one per line.  When set, every
            endpoint except ``GET /health`` needs one of them in the
            ``X-API-Key`` header; unset, authentication is off.
        secrets_reload_interval: Seconds between background re-reads of
            secret files (``api_keys_file``).  Defaults to 15 minutes.
    """

    config_path: Path
    database_url: str = "sqlite:///designate.db"
    storage_path: str = "./model_storage"
    monitor_poll_interval: float = 30.0
    model_refresh_interval: float = 30.0
    max_workers: int = 4
    log_level: str = "INFO"
    plugins: tuple[str, ...] = ()
    api_keys_file: Path | None = None
    secrets_reload_interval: float = 900.0

    def __post_init__(self) -> None:
        if self.max_workers < _MIN_WORKERS:
            msg = f"MAX_WORKERS must be at least {_MIN_WORKERS}, got {self.max_workers}"
            raise ValueError(msg)
        if self.secrets_reload_interval <= 0:
            msg = f"SECRETS_RELOAD_INTERVAL must be positive, got {self.secrets_reload_interval}"
            raise ValueError(msg)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> RuntimeConfig:
        """Load configuration from environment variables.

        Args:
            env: Optional dict to read from instead of ``os.environ``.
                Useful for testing.

        Returns:
            A populated ``RuntimeConfig``.

        Raises:
            ValueError: If ``DESIGNATE_CONFIG`` is not set, ``MAX_WORKERS``
                is below 4, ``SECRETS_RELOAD_INTERVAL`` is not positive or
                ``RUNNER_API_KEYS_FILE`` is set but empty.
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
            max_workers=int(env.get("MAX_WORKERS", cls.max_workers)),
            log_level=env.get("LOG_LEVEL", cls.log_level),
            plugins=tuple(
                m.strip() for m in env.get("DESIGNATE_PLUGINS", "").split(",") if m.strip()
            ),
            api_keys_file=_api_keys_file(env),
            secrets_reload_interval=float(
                env.get("SECRETS_RELOAD_INTERVAL", cls.secrets_reload_interval)
            ),
        )

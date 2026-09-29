"""Async orchestrator wrapping synchronous designate services."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend
from designate.services.assignment import AssignmentService
from designate.services.model_update import ModelUpdateService
from designate.services.monitor import MonitorAction, MonitorService
from designate.storage.base import StorageBackend
from designate.types import AssignmentResult

from runner.config import RuntimeConfig

logger = logging.getLogger(__name__)


class AsyncOrchestrator:
    """Async wrapper that coordinates assignment, monitoring, and model refresh.

    Runs two background loops:

    * **Monitor loop** — polls :meth:`MonitorService.check_thresholds` on
      ``monitor_poll_interval`` and triggers training when thresholds are met.
    * **Model refresh loop** — polls the database for new model versions on
      ``model_refresh_interval`` and reloads the assignment service when a
      newer version appears.

    Assignment is executed in a thread pool so the synchronous
    :class:`AssignmentService` does not block the event loop.
    """

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        experiment_config: ExperimentConfig,
        db: DatabaseBackend,
        storage: StorageBackend,
    ) -> None:
        self._runtime = runtime_config
        self._experiment = experiment_config
        self._db = db
        self._storage = storage

        self._assignment = AssignmentService(experiment_config, db, storage)
        self._monitor = MonitorService(experiment_config, db)
        self._updater = ModelUpdateService(experiment_config, db, storage)

        self._pool = ThreadPoolExecutor(max_workers=runtime_config.max_workers)
        self._monitor_task: asyncio.Task[None] | None = None
        self._refresh_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    # ── Lifecycle ──────────────────────────────────────────────────────

    async def start(self) -> None:
        """Record an initial model if none exists, load the latest, and start background loops."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._pool, self._updater.ensure_initial_model, self._assignment.preprocessor_state()
        )
        await loop.run_in_executor(self._pool, self._assignment.load_model)
        logger.info(
            "Loaded model version %s",
            self._assignment.model_version,
        )

        self._monitor_task = asyncio.create_task(self._monitor_loop(), name="orchestrator-monitor")
        self._refresh_task = asyncio.create_task(
            self._model_refresh_loop(), name="orchestrator-refresh"
        )
        logger.info("AsyncOrchestrator started")

    async def stop(self) -> None:
        """Cancel background loops and shut down the thread pool."""
        for task in (self._monitor_task, self._refresh_task):
            if task is not None:
                task.cancel()

        for task in (self._monitor_task, self._refresh_task):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        self._monitor_task = None
        self._refresh_task = None

        # Let in-flight assignments finish, then persist the preprocessor state.
        self._pool.shutdown(wait=True)
        try:
            self._assignment.save_preprocessor()
        except Exception:
            logger.warning("Failed to save preprocessor state on shutdown", exc_info=True)
        logger.info("AsyncOrchestrator stopped")

    # ── Public API ─────────────────────────────────────────────────────

    async def submit_and_assign(
        self, participant_id: str, covariates: dict[str, Any]
    ) -> AssignmentResult:
        """Run synchronous assignment in the thread pool.

        Args:
            participant_id: Unique participant identifier.
            covariates: Raw covariate dict.

        Returns:
            A typed assignment result.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._pool,
            self._assignment.assign,
            participant_id,
            covariates,
        )

    async def manual_train(self) -> str:
        """Run a full retrain and switch to the new version; returns it.

        Serialized with the monitor and refresh loops by an ``asyncio.Lock``.
        Assignments continue meanwhile: the preprocessor snapshot stored
        with the new version is taken when training starts, while the live
        preprocessor keeps learning in memory.
        """
        return await self._update(self._updater.train)

    async def _update(self, update: Callable[[str], str]) -> str:
        loop = asyncio.get_running_loop()
        async with self._lock:
            state = await loop.run_in_executor(self._pool, self._assignment.preprocessor_state)
            version = await loop.run_in_executor(self._pool, update, state)
            await loop.run_in_executor(self._pool, self._assignment.load_model, version)
        return version

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version."""
        return self._assignment.model_version

    # ── Background loops ───────────────────────────────────────────────

    async def _monitor_loop(self) -> None:
        """Periodically check thresholds and trigger training."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self._runtime.monitor_poll_interval)
            try:
                action = await loop.run_in_executor(self._pool, self._monitor.check_thresholds)
                if action == MonitorAction.NONE:
                    continue

                if action == MonitorAction.FULL_RETRAIN:
                    version = await self._update(self._updater.train)
                else:
                    version = await self._update(self._updater.incremental_update)
                logger.info("Monitor triggered %s; model is now %s", action.value, version)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in monitor loop")

    async def _model_refresh_loop(self) -> None:
        """Periodically check the database for newer model versions."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self._runtime.model_refresh_interval)
            try:
                latest = await loop.run_in_executor(self._pool, self._db.latest_version)
                if latest is not None and latest.version != self._assignment.model_version:
                    async with self._lock:
                        # Re-check under lock to avoid redundant reload.
                        if latest.version != self._assignment.model_version:
                            await loop.run_in_executor(
                                self._pool, self._assignment.load_model, latest.version
                            )
                            logger.info("Model refreshed to %s", latest.version)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in model refresh loop")

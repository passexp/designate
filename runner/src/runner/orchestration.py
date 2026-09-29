"""Async orchestrator wrapping synchronous designate services."""

from __future__ import annotations

import asyncio
import contextlib
import logging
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
    * **Model refresh loop** — polls storage for new model versions on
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
        self._monitor = MonitorService(
            experiment_config,
            db,
            batch_size=runtime_config.batch_size,
            retrain_threshold=runtime_config.retrain_threshold,
        )
        self._updater = ModelUpdateService(experiment_config, db, storage)

        self._pool = ThreadPoolExecutor(max_workers=runtime_config.max_workers)
        self._monitor_task: asyncio.Task[None] | None = None
        self._refresh_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    # ── Lifecycle ──────────────────────────────────────────────────────

    async def start(self) -> None:
        """Seed a model if storage is empty, load the latest, and start background loops."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._pool, self._updater.ensure_initial_model)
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

        # Persist normalizer state before shutdown
        try:
            self._assignment.save_preprocessor()
        except Exception:
            logger.warning("Failed to save normalizer on shutdown", exc_info=True)

        self._pool.shutdown(wait=False)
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
        """Run a full retrain under the orchestrator lock.

        The ``asyncio.Lock`` serializes training with other training and
        model-refresh operations, but does **not** block concurrent
        ``submit_and_assign`` calls.  This means assignments may mutate
        normalizer state between the pre-train checkpoint and the post-train
        load.  This is an intentional availability tradeoff: normalizer
        statistics are incremental (Welford-style), so losing a few updates
        during the brief training window is statistically negligible over
        the thousands of observations that accumulate over the experiment's
        lifetime.

        Returns the new model version string.
        """
        loop = asyncio.get_running_loop()
        async with self._lock:
            # Save normalizer state before training so it's checkpointed
            await loop.run_in_executor(self._pool, self._assignment.save_preprocessor)
            version = await loop.run_in_executor(self._pool, self._updater.train)
            # Carry normalizer forward to the new version so load_model finds it
            await loop.run_in_executor(self._pool, self._assignment.save_preprocessor, version)
            await loop.run_in_executor(self._pool, self._assignment.load_model, version)
            logger.info("Manual train completed, model updated to %s", version)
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

                async with self._lock:
                    # Checkpoint normalizer before training
                    await loop.run_in_executor(self._pool, self._assignment.save_preprocessor)
                    if action == MonitorAction.FULL_RETRAIN:
                        logger.info("Monitor triggered full retrain")
                        version = await loop.run_in_executor(self._pool, self._updater.train)
                    else:
                        logger.info("Monitor triggered batch update")
                        version = await loop.run_in_executor(self._pool, self._updater.batch_update)

                    # Carry normalizer forward to the new version
                    await loop.run_in_executor(
                        self._pool, self._assignment.save_preprocessor, version
                    )
                    await loop.run_in_executor(self._pool, self._assignment.load_model, version)
                    logger.info("Model updated to %s via monitor", version)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in monitor loop")

    async def _model_refresh_loop(self) -> None:
        """Periodically check storage for newer model versions."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self._runtime.model_refresh_interval)
            try:
                latest = await loop.run_in_executor(self._pool, self._storage.get_latest_version)
                if latest is not None and latest != self._assignment.model_version:
                    async with self._lock:
                        # Re-check under lock to avoid redundant reload.
                        if latest != self._assignment.model_version:
                            await loop.run_in_executor(
                                self._pool, self._assignment.load_model, latest
                            )
                            logger.info("Model refreshed to %s", latest)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in model refresh loop")

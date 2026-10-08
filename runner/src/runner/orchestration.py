"""Async orchestrator wrapping synchronous designate services."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import OrderedDict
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
from runner.metrics import Metrics

logger = logging.getLogger(__name__)

_MAX_FAILED = 1024


class AsyncOrchestrator:
    """Async wrapper that coordinates assignment, monitoring, and model refresh.

    Runs two background loops:

    * **Monitor loop** — polls :meth:`MonitorService.check_thresholds` on
      ``monitor_poll_interval`` and triggers training when thresholds are met.
    * **Model refresh loop** — polls the database for new model versions on
      ``model_refresh_interval`` and reloads the assignment service when a
      newer version appears.

    Assignment is executed in a thread pool so the synchronous
    :class:`AssignmentService` does not block the event loop.  Background
    assignments (``submit_in_background``) are tracked as tasks until they
    finish, so a participant is never assigned twice and a waiter that
    times out does not cancel the work.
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
        self._pending: dict[str, asyncio.Task[AssignmentResult]] = {}
        # Failed background assignments, kept until their first lookup (bounded).
        self._failed: OrderedDict[str, BaseException] = OrderedDict()
        self.metrics = Metrics()

    # ── Lifecycle ──────────────────────────────────────────────────────

    async def start(self) -> None:
        """Record an initial model if none exists, load the latest, and start background loops."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._pool, self._updater.ensure_initial_model, self._assignment.preprocessor_state()
        )
        await loop.run_in_executor(self._pool, self._assignment.load_model)
        self.metrics.set_model_version(self.model_version)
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
        await asyncio.gather(*self._pending.values(), return_exceptions=True)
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
        """Assign a treatment (in the thread pool) and return it.

        Raises:
            ValueError: If the covariates fail validation.
            RuntimeError: If no model is loaded.
        """
        pending = self._pending.get(participant_id)
        if pending is not None:
            return await asyncio.shield(pending)
        return await self._assign(participant_id, covariates)

    async def _assign(self, participant_id: str, covariates: dict[str, Any]) -> AssignmentResult:
        loop = asyncio.get_running_loop()
        with self.metrics.time_assignment():
            result = await loop.run_in_executor(
                self._pool, self._assignment.assign, participant_id, covariates
            )
        self._failed.pop(participant_id, None)
        self.metrics.set_model_version(self.model_version)
        return result

    def submit_in_background(self, participant_id: str, covariates: dict[str, Any]) -> bool:
        """Validate the covariates and start assigning *participant_id* without waiting.

        Returns ``False`` if an assignment for that participant is already
        in flight (no second one is started).

        Raises:
            ValueError: If the covariates fail validation (nothing is started).
        """
        if participant_id in self._pending:
            return False
        self._assignment.validate(covariates)
        self._failed.pop(participant_id, None)
        task = asyncio.create_task(self._assign(participant_id, covariates))
        self._pending[participant_id] = task

        def done(t: asyncio.Task[AssignmentResult]) -> None:
            self._pending.pop(participant_id, None)
            if t.cancelled() or t.exception() is None:
                return
            exc = t.exception()
            assert exc is not None
            logger.warning("Background assignment failed for %s: %s", participant_id, exc)
            self._failed[participant_id] = exc
            while len(self._failed) > _MAX_FAILED:
                self._failed.popitem(last=False)

        task.add_done_callback(done)
        return True

    async def wait_for_assignment(self, participant_id: str, timeout: float) -> None:
        """Wait (up to *timeout* seconds) for an in-flight assignment, if any.

        A background assignment that failed before this call raises its
        error (once; later lookups find no treatment).

        Raises:
            TimeoutError: If it is still running; it keeps running.
            Exception: The error the background assignment failed with.
        """
        task = self._pending.get(participant_id)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout)
            return
        failure = self._failed.pop(participant_id, None)
        if failure is not None:
            raise failure

    def get_treatment(self, participant_id: str) -> dict[str, Any] | None:
        """The stored treatment and model version, or ``None`` if not assigned."""
        row = self._db.get_participant(participant_id, ["treatment", "model_version"])
        return row if row is not None and row["treatment"] is not None else None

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
            with self.metrics.time_training():
                state = await loop.run_in_executor(self._pool, self._assignment.preprocessor_state)
                version = await loop.run_in_executor(self._pool, update, state)
                await loop.run_in_executor(self._pool, self._assignment.load_model, version)
        self.metrics.set_model_version(version)
        return version

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version."""
        return self._assignment.model_version

    def record_response(self, participant_id: str, response: Any) -> None:
        """Validate and store a response (blocking; call from a worker thread)."""
        self._assignment.record_response(participant_id, response)

    @property
    def experiment_config(self) -> ExperimentConfig:
        """The experiment configuration being run."""
        return self._experiment

    @property
    def db(self) -> DatabaseBackend:
        """The experiment database."""
        return self._db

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

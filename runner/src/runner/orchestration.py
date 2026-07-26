"""Async orchestrator wrapping synchronous designate services."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from designate.config.schema import ExperimentConfig, MonitoringUpdateMode
from designate.db.base import DatabaseBackend
from designate.services.assignment import AssignmentService
from designate.services.model_update import ModelUpdateService
from designate.services.monitor import MonitorAction, MonitorService
from designate.storage.base import StorageBackend
from designate.types import AssignmentResult

from runner.config import RuntimeConfig

logger = logging.getLogger(__name__)


class ResponseConflictError(ValueError):
    """Raised when a participant already has a different stored response."""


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
        self._response_barrier = (
            experiment_config.monitoring is not None
            and experiment_config.monitoring.update_mode == MonitoringUpdateMode.RESPONSE_BARRIER
        )

        self._pool = ThreadPoolExecutor(max_workers=runtime_config.max_workers)
        self._monitor_task: asyncio.Task[None] | None = None
        self._refresh_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    # ── Lifecycle ──────────────────────────────────────────────────────

    async def start(self) -> None:
        """Load the latest model and start background loops."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._pool, self._assignment.load_model)
        logger.info(
            "Loaded model version %s",
            self._assignment.model_version,
        )

        if self._response_barrier:
            # Recover a response that was committed immediately before a
            # process interruption prevented its threshold update.
            action = await loop.run_in_executor(self._pool, self._monitor.check_thresholds)
            if action != MonitorAction.NONE:
                async with self._lock:
                    await self._apply_update(action)
        else:
            self._monitor_task = asyncio.create_task(
                self._monitor_loop(), name="orchestrator-monitor"
            )
        self._refresh_task = asyncio.create_task(
            self._model_refresh_loop(), name="orchestrator-refresh"
        )
        logger.info(
            "AsyncOrchestrator started (update_mode=%s)",
            (
                MonitoringUpdateMode.RESPONSE_BARRIER
                if self._response_barrier
                else MonitoringUpdateMode.POLLING
            ),
        )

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
            self._assignment.save_normalizer()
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
        if self._response_barrier:
            # The barrier lock ensures that once a threshold response is
            # recorded, no subsequent assignment can use the prior model.
            async with self._lock:
                return await loop.run_in_executor(
                    self._pool,
                    self._assignment.assign,
                    participant_id,
                    covariates,
                )
        return await loop.run_in_executor(
            self._pool, self._assignment.assign, participant_id, covariates
        )

    async def record_response(
        self,
        participant_id: str,
        response: Any,
        response_time: datetime,
    ) -> bool:
        """Persist an outcome and apply a configured response barrier.

        In ``response_barrier`` mode, response persistence, threshold
        evaluation, model update, and model reload occur under the same lock
        used by assignment. The response that reaches a threshold therefore
        closes the old model version before any later assignment can begin.

        Raises:
            KeyError: If the participant has not been assigned.
            ResponseConflictError: If a different response is already stored.

        Returns:
            ``True`` for a newly recorded response and ``False`` for an
            idempotent retry of the same response.
        """
        loop = asyncio.get_running_loop()
        async with self._lock:
            recorded = await loop.run_in_executor(
                self._pool,
                self._record_response_sync,
                participant_id,
                response,
                response_time,
            )
            if self._response_barrier:
                # Check even after an idempotent retry: it may be recovering
                # from a process interruption after persistence but before
                # the corresponding model update.
                action = await loop.run_in_executor(self._pool, self._monitor.check_thresholds)
                if action != MonitorAction.NONE:
                    await self._apply_update(action)
            return recorded

    def _record_response_sync(
        self,
        participant_id: str,
        response: Any,
        response_time: datetime,
    ) -> bool:
        serialized = json.dumps(response, sort_keys=True, separators=(",", ":"))
        row = self._db.get_participant(
            participant_id,
            ["participant_id", "treatment", "response"],
        )
        if row is None:
            raise KeyError(participant_id)
        treatment = row.get("treatment")
        if treatment is None:
            raise KeyError(participant_id)
        self._assignment.validate_response(treatment, response)
        existing = row.get("response")
        if existing is not None:
            with contextlib.suppress(TypeError, json.JSONDecodeError):
                existing = json.dumps(
                    json.loads(existing),
                    sort_keys=True,
                    separators=(",", ":"),
                )
            if existing != serialized:
                raise ResponseConflictError(participant_id)
            return False
        self._db.upsert_participant(
            participant_id,
            {
                "response": serialized,
                "response_time": response_time.isoformat(),
            },
        )
        return True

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
            await loop.run_in_executor(self._pool, self._assignment.save_normalizer)
            version = await loop.run_in_executor(self._pool, self._updater.train)
            # Carry normalizer forward to the new version so load_model finds it
            await loop.run_in_executor(self._pool, self._assignment.save_normalizer, version)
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
                    await self._apply_update(action)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in monitor loop")

    async def _apply_update(self, action: MonitorAction) -> str:
        """Apply one monitor action while the caller holds ``self._lock``."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._pool, self._assignment.save_normalizer)
        if action == MonitorAction.FULL_RETRAIN:
            logger.info("Threshold triggered full retrain")
            version = await loop.run_in_executor(self._pool, self._updater.train)
        elif action == MonitorAction.BATCH_UPDATE:
            logger.info("Threshold triggered batch update")
            version = await loop.run_in_executor(self._pool, self._updater.batch_update)
        else:
            return self._assignment.model_version or ""

        await loop.run_in_executor(self._pool, self._assignment.save_normalizer, version)
        await loop.run_in_executor(self._pool, self._assignment.load_model, version)
        logger.info("Model updated to %s", version)
        return version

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

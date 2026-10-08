"""Synchronous service layer for experiment orchestration.

Thread-safety summary
---------------------
* :class:`AssignmentService` — **thread-safe**.  Internal ``threading.Lock``
  protects model/normalizer state and the read → assign → persist sequence.
* :class:`MonitorService` — **thread-safe** (stateless after construction).
* :class:`ModelUpdateService` — **not thread-safe**.  The caller (typically
  ``AsyncOrchestrator`` in the runner package) must serialize training calls.
"""

from designate.services.assignment import AssignmentService
from designate.services.model_update import ModelUpdateService, experiment_seed, fold, rebuild
from designate.services.monitor import MonitorAction, MonitorService

__all__ = [
    "AssignmentService",
    "ModelUpdateService",
    "MonitorAction",
    "MonitorService",
    "experiment_seed",
    "fold",
    "rebuild",
]

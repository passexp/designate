"""In-process metrics for the designate runner.

Tracks assignment latency, training duration, model version, active participants,
and queue depth. All counters and histograms are thread-safe via threading.Lock.

Metrics are exposed as a plain dict via ``snapshot()`` for the ``/metrics`` endpoint.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _Histogram:
    """Simple histogram that tracks count, sum, min, and max."""

    count: int = 0
    total: float = 0.0
    min: float = float("inf")
    max: float = float("-inf")

    def observe(self, value: float) -> None:
        self.count += 1
        self.total += value
        if value < self.min:
            self.min = value
        if value > self.max:
            self.max = value

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total": round(self.total, 6),
            "min": round(self.min, 6) if self.count > 0 else None,
            "max": round(self.max, 6) if self.count > 0 else None,
            "mean": round(self.total / self.count, 6) if self.count > 0 else None,
        }


@dataclass
class Metrics:
    """Thread-safe in-process metrics for the runner.

    Attributes:
        assignment_latency: Histogram of assignment durations (seconds).
        training_duration: Histogram of model training durations (seconds).
        assignments_total: Total number of assignments made.
        responses_total: Total number of responses recorded.
        observations_total: Total number of created or revised observations.
        training_runs_total: Total number of training runs.
        current_model_version: Currently loaded model version string.
        active_participants: Number of participants with assignments but no response.
    """

    assignment_latency: _Histogram = field(default_factory=_Histogram)
    training_duration: _Histogram = field(default_factory=_Histogram)
    assignments_total: int = 0
    responses_total: int = 0
    observations_total: int = 0
    training_runs_total: int = 0
    current_model_version: str | None = None
    active_participants: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_assignment(self, duration_s: float) -> None:
        """Record a completed assignment and its latency."""
        with self._lock:
            self.assignment_latency.observe(duration_s)
            self.assignments_total += 1

    def record_response(self) -> None:
        """Record a completed response submission."""
        with self._lock:
            self.responses_total += 1

    def record_observations(self, count: int) -> None:
        """Record independently created or revised observations."""
        with self._lock:
            self.observations_total += count

    def record_training(self, duration_s: float) -> None:
        """Record a completed training run and its duration."""
        with self._lock:
            self.training_duration.observe(duration_s)
            self.training_runs_total += 1

    def set_model_version(self, version: str | None) -> None:
        """Update the current model version."""
        with self._lock:
            self.current_model_version = version

    def set_active_participants(self, count: int) -> None:
        """Update the active participant count."""
        with self._lock:
            self.active_participants = count

    @contextmanager
    def time_assignment(self) -> Generator[None]:
        """Context manager to time and record an assignment."""
        start = time.monotonic()
        try:
            yield
        finally:
            self.record_assignment(time.monotonic() - start)

    @contextmanager
    def time_training(self) -> Generator[None]:
        """Context manager to time and record a training run."""
        start = time.monotonic()
        try:
            yield
        finally:
            self.record_training(time.monotonic() - start)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all metrics."""
        with self._lock:
            return {
                "assignments_total": self.assignments_total,
                "responses_total": self.responses_total,
                "observations_total": self.observations_total,
                "training_runs_total": self.training_runs_total,
                "current_model_version": self.current_model_version,
                "active_participants": self.active_participants,
                "assignment_latency": self.assignment_latency.to_dict(),
                "training_duration": self.training_duration.to_dict(),
            }

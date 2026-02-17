"""
Simple metrics collection for PASSEXP backend.

This module provides basic counters and timing for monitoring
without external dependencies.
"""

import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any


class SimpleMetrics:
    """Simple in-memory metrics collection."""

    def __init__(self):
        self.counters = Counter()
        self.timers = defaultdict(list)
        self.start_time = datetime.now(UTC)

    def increment(self, counter_name: str, value: int = 1):
        """Increment a counter."""
        self.counters[counter_name] += value

    def set(self, counter_name: str, value: float):
        """Set a counter to a specific value."""
        self.counters[counter_name] = value

    def record_time(self, timer_name: str, duration: float):
        """Record a timing measurement in seconds."""
        self.timers[timer_name].append(duration)

    @contextmanager
    def timer(self, timer_name: str):
        """Context manager for timing operations."""
        start_time = time.time()
        try:
            yield
        finally:
            duration = time.time() - start_time
            self.record_time(timer_name, duration)

    def get_stats(self) -> dict[str, Any]:
        """Get all metrics as a dictionary."""
        uptime = datetime.now(UTC) - self.start_time

        # Calculate timer statistics
        timer_stats = {}
        for name, times in self.timers.items():
            if times:
                timer_stats[name] = {
                    "count": len(times),
                    "avg": sum(times) / len(times),
                    "min": min(times),
                    "max": max(times),
                }

        return {
            "uptime_seconds": uptime.total_seconds(),
            "counters": dict(self.counters),
            "timers": timer_stats,
            "timestamp": datetime.now(UTC).isoformat(),
        }


# Global metrics instance
metrics = SimpleMetrics()

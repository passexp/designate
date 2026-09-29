"""Helpers shared by bounded-outcome models."""

from __future__ import annotations

from designate.types import Response


def rescale(response: Response, low: float, high: float) -> float:
    """Map *response* from ``[low, high]`` onto ``[0, 1]``, clipping outside values."""
    if high == low:
        return 0.5
    return min(1.0, max(0.0, (float(response) - low) / (high - low)))

"""Visualization utilities for Dolt time-travel analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import matplotlib.axes

__all__ = ["plot_state_timeline"]


def plot_state_timeline(
    timeline: pd.DataFrame,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    """Stacked area chart showing treatment distribution over Dolt commits.

    X-axis: commit timestamps (actual database state changes).
    Y-axis: participant counts per treatment group.
    Each commit is a discrete point — NOT interpolated from timestamps.

    Args:
        timeline: DataFrame from ``load_state_timeline()``, indexed by
            commit date with ``treatment_*`` columns.
        ax: Optional matplotlib Axes to plot on.  If ``None``, creates a
            new figure.

    Returns:
        The matplotlib Axes with the stacked area chart.
    """
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))

    # Find treatment columns (treatment_A, treatment_B, ...)
    treatment_cols = [c for c in timeline.columns if c.startswith("treatment_")]

    if not treatment_cols:
        ax.text(0.5, 0.5, "No treatment columns found", ha="center", va="center")
        return ax

    # Fill NaN with 0 (some commits may not have all treatments)
    plot_data = timeline[treatment_cols].fillna(0)

    ax.stackplot(
        range(len(plot_data)),
        *[plot_data[col].values for col in treatment_cols],
        labels=[col.replace("treatment_", "") for col in treatment_cols],
        alpha=0.8,
    )

    # X-axis: commit dates
    strftime = getattr(timeline.index, "strftime", None)
    labels = strftime("%m-%d %H:%M") if strftime is not None else [str(d) for d in timeline.index]

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

    ax.set_xlabel("Commit Time")
    ax.set_ylabel("Participant Count")
    ax.set_title("Database State Evolution (per Dolt commit)")
    ax.legend(title="Treatment", loc="upper left")

    return ax

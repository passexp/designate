"""Tests for analysis.plots — Dolt time-travel visualization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from analysis.plots import plot_state_timeline  # noqa: E402


class TestPlotStateTimeline:
    def test_plots_treatment_columns(self):
        df = pd.DataFrame(
            {
                "commit_hash": ["h1", "h2"],
                "treatment_A": [3, 5],
                "treatment_B": [2, 4],
                "n_participants": [5, 9],
            },
            index=pd.to_datetime(["2025-08-24", "2025-08-25"]),
        )
        df.index.name = "date"

        ax = plot_state_timeline(df)

        legend = ax.get_legend()
        assert legend is not None
        legend_labels = [t.get_text() for t in legend.get_texts()]
        assert "A" in legend_labels
        assert "B" in legend_labels

    def test_no_treatment_columns_shows_message(self):
        df = pd.DataFrame(
            {"commit_hash": ["h1"], "n_participants": [5]},
            index=pd.to_datetime(["2025-08-24"]),
        )
        df.index.name = "date"

        ax = plot_state_timeline(df)

        texts = [t.get_text() for t in ax.texts]
        assert any("No treatment columns" in t for t in texts)

    def test_nan_filling(self):
        df = pd.DataFrame(
            {
                "commit_hash": ["h1", "h2"],
                "treatment_A": [3, np.nan],
                "treatment_B": [np.nan, 4],
                "n_participants": [3, 4],
            },
            index=pd.to_datetime(["2025-08-24", "2025-08-25"]),
        )
        df.index.name = "date"

        # Should not raise
        ax = plot_state_timeline(df)
        assert ax is not None

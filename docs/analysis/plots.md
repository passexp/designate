# Plotting Utilities

The `analysis.plots` module provides visualization functions for Dolt time-travel
analysis. It requires the `plotting` extra:

```bash
pip install designate-analysis[plotting]
```

## `plot_state_timeline()`

Stacked area chart showing treatment distribution over Dolt commits.

```python
plot_state_timeline(
    timeline: pd.DataFrame,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes
```

**Args:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `timeline` | `pd.DataFrame` | DataFrame from `load_state_timeline()`, indexed by commit date with `treatment_*` columns |
| `ax` | `Axes \| None` | Optional matplotlib Axes to plot on. If `None`, creates a new figure |

**Returns:** The matplotlib Axes with the stacked area chart.

### Example

```python
from analysis.snapshots import load_state_timeline
from analysis.plots import plot_state_timeline

timeline = load_state_timeline(db, field="treatment", limit=20)
ax = plot_state_timeline(timeline)
```

Each point on the X-axis represents a Dolt commit — the **actual database state**
at that moment, not interpolated from participant timestamps. The Y-axis shows
participant counts per treatment group as stacked areas.

See [Time-Travel Snapshots](snapshots.md) for the full workflow.

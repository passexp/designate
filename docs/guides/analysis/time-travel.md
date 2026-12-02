# Time-Travel Snapshots

When using DoltgreSQL as your database backend, the analysis package can query
historical database states using Dolt's `AS OF` syntax. This enables debugging
and auditing based on the **actual state** of the database at each commit — not
imputed from participant timestamps.

## Why Time-Travel Matters

Standard analysis tools reconstruct experiment timelines from participant
timestamps: "these 50 participants were assigned before model version X, these
30 after." Timestamps alone do not show the exact database state at each
model boundary — which responses had arrived, which had been used by a version
(`trained_version`), and what each row held at that moment.

With a `dolt://` database, every new model version is followed by a Dolt commit
that captures the **exact database state** at that point.
When you query `participants AS OF <commit>`, you get precisely the rows that
existed when that commit was created — no interpolation, no guesswork.

## Setup

Connect to DoltgreSQL using a `dolt://` URL:

```python
import os
from analysis.data import connect_db

db = connect_db(os.environ["DATABASE_URL"])
```

## Point-in-Time Queries

Load the participants table as it existed at a specific commit:

```python
from analysis.snapshots import load_participants_at

# Load state at a specific commit hash
participants = load_participants_at(db, "abc123def456")

# Load state at a relative ref
participants = load_participants_at(db, "main~3")

# Include extra columns
participants = load_participants_at(
    db, "abc123", extra_columns=["processed_data", "model_version"]
)
```

This returns a standard `ParticipantData` instance — the same type used by
`load_participants()` and the replay engine. It reads the `participants` table only, so its
`observations` list is empty; the keyed outcomes of `bt_set_disagreement` and
`pairwise_rank_then_evaluate` are loaded by `load_participants()`.

## State Timeline

Build a DataFrame showing how the participants table evolved over Dolt commits:

```python
from analysis.snapshots import load_state_timeline

timeline = load_state_timeline(db, field="treatment", limit=20)
print(timeline)
```

Each row represents the actual database state at a specific commit:

| date | commit_hash | message | n_participants | treatment_A | treatment_B |
|------|-------------|---------|----------------|-------------|-------------|
| 2025-08-24 04:00 | abc123 | Model version v20250824T040000000000 (incremental) | 50 | 25 | 25 |
| 2025-08-24 05:00 | def456 | Model version v20250824T050000000000 (full) | 80 | 41 | 39 |

## Visualizing Evolution

Plot the state timeline as a stacked area chart with `plot_state_timeline` from
the `analysis.plots` module (requires the `plotting` extra:
`pip install designate-analysis[plotting]`):

```python
from analysis.snapshots import load_state_timeline
from analysis.plots import plot_state_timeline

timeline = load_state_timeline(db, field="treatment", limit=20)
ax = plot_state_timeline(timeline)
```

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

Each point on the X-axis represents a Dolt commit — the **actual database state**
at that moment, not interpolated from participant timestamps. The Y-axis shows
participant counts per treatment group as stacked areas.

## Version Diffs

Compare row-level changes between two commits:

```python
from analysis.snapshots import diff_between_versions

diff_df = diff_between_versions(db, "abc123", "def456")
print(diff_df)
```

The DataFrame contains Dolt's diff columns (`from_*`, `to_*`, `diff_type`)
showing exactly which participant records changed between commits. Pass
`table="model_versions"` to diff the version records instead.

## Commit History

Access the raw Dolt commit log:

```python
log = db.dolt_log(limit=10)
for entry in log:
    print(f"{entry['hash'][:8]}  {entry['date']}  {entry['message']}")
```

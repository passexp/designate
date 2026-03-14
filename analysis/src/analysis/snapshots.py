"""Dolt time-travel analysis utilities.

Leverages DoltgreSQL's ``AS OF`` syntax and versioning system tables to
query historical database snapshots.  This enables debugging and auditing
based on the **actual state** of the database at each commit — not
imputed from participant timestamps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
from designate.db.base import _validate_columns

from analysis.data import ParticipantData

if TYPE_CHECKING:
    from designate.db.dolt import DoltBackend


def load_participants_at(
    db: DoltBackend,
    ref: str,
    extra_columns: list[str] | None = None,
) -> ParticipantData:
    """Load the participants table as it existed at a specific Dolt ref.

    Uses Dolt's ``AS OF`` syntax to query historical snapshots.

    Args:
        db: A connected ``DoltBackend`` instance.
        ref: A Dolt ref — commit hash, branch name, tag, or relative
            ref like ``"main~3"``.
        extra_columns: Additional columns to include in the result
            (e.g. ``["processed_data", "assignment_probs"]``).

    Returns:
        A ``ParticipantData`` with the table state at the given ref.
    """
    base_columns = [
        "participant_id",
        "raw_data",
        "treatment",
        "response",
        "created_at",
        "response_time",
    ]
    columns = base_columns + list(extra_columns or [])
    _validate_columns(columns, context="load_participants_at columns")
    col_expr = ", ".join(columns)

    rows = db._conn.execute(
        f"SELECT {col_expr} FROM participants AS OF %s ORDER BY created_at",  # noqa: S608
        (ref,),
    ).fetchall()

    extra: dict[str, list[Any]] = {}
    for i, col in enumerate(extra_columns or []):
        extra[col] = [r[len(base_columns) + i] for r in rows]

    return ParticipantData(
        participant_id=[r[0] for r in rows],
        covariates=[r[1] for r in rows],
        treatments=[r[2] for r in rows],
        responses=[r[3] for r in rows],
        created_at=[r[4] for r in rows],
        response_time=[r[5] for r in rows],
        extra=extra,
    )


def load_state_timeline(
    db: DoltBackend,
    field: str = "treatment",
    limit: int = 50,
) -> pd.DataFrame:
    """Build a DataFrame showing how the participants table evolved over time.

    For each Dolt commit, queries the participants table ``AS OF`` that
    commit and computes per-value counts for the given field (typically
    ``treatment``).

    Each row represents the **actual database state** at a specific commit —
    not an interpolation from timestamps.

    Args:
        db: A connected ``DoltBackend`` instance.
        field: Column to aggregate (default ``"treatment"``).
        limit: Maximum number of commits to include.

    Returns:
        A DataFrame indexed by commit date with columns for commit_hash,
        message, total count, and per-value counts (e.g. ``treatment_A``,
        ``treatment_B``).
    """
    _validate_columns([field], context="load_state_timeline field")
    log = db.dolt_log(limit=limit)
    rows: list[dict[str, Any]] = []

    for entry in log:
        commit_hash = entry["hash"]
        summary: dict[str, Any] = {
            "commit_hash": commit_hash,
            "date": entry["date"],
            "message": entry["message"],
        }

        counts = db._conn.execute(
            f"SELECT {field}, COUNT(*) FROM participants AS OF %s GROUP BY {field}",  # noqa: S608
            (commit_hash,),
        ).fetchall()

        total = 0
        for value, count in counts:
            summary[f"{field}_{value}"] = count
            total += count
        summary["n_participants"] = total
        rows.append(summary)

    df = pd.DataFrame(rows)
    if "date" in df.columns:
        df = df.set_index("date").sort_index()
    return df


def diff_between_versions(
    db: DoltBackend,
    from_ref: str,
    to_ref: str,
    table: str = "participants",
) -> pd.DataFrame:
    """Return a DataFrame of row-level changes between two Dolt refs.

    Wraps ``db.dolt_diff()`` and returns the result as a pandas DataFrame
    for analysis and visualization.

    Args:
        db: A connected ``DoltBackend`` instance.
        from_ref: Starting ref (commit hash, branch, tag).
        to_ref: Ending ref.
        table: Table to diff (default ``"participants"``).

    Returns:
        A DataFrame with Dolt's diff columns (``from_*``, ``to_*``,
        ``diff_type``).
    """
    diffs = db.dolt_diff(from_ref, to_ref, table=table)
    return pd.DataFrame(diffs)

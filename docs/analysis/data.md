# Data Extraction

The `analysis.data` module provides data extraction utilities for connecting to
designate's database and storage backends, loading participant data, and
accessing model state.

## Connecting

### Database

`connect_db` creates a database backend from a connection URL. SQLite,
PostgreSQL, and DoltgreSQL (`dolt://`) URLs are supported.

```python
from analysis.data import connect_db

# DoltgreSQL (production with time-travel)
db = connect_db("dolt://designate:secret@localhost:5432/designate")

# PostgreSQL (typical when connecting to a running experiment)
db = connect_db("postgresql://designate:secret@localhost:5432/designate")

# SQLite (local files or in-memory)
db = connect_db("sqlite:///path/to/experiment.db")
```

Returns a `DatabaseBackend` instance.

### Storage

`connect_storage` creates a filesystem storage backend for model artifacts.

```python
from analysis.data import connect_storage

storage = connect_storage("/data/model_storage")
```

Returns a `FilesystemStorage` instance.

## Loading Participants

`load_participants` queries the participant table and returns a `ParticipantData`
instance sorted by assignment time (`created_at`). This is the primary entry
point for feeding data to the replay engine.

```python
from analysis.data import load_participants

participants = load_participants(db)
len(participants)  # number of participants
```

### `ParticipantData`

A structured dataclass carrying covariates, outcomes, and timestamps:

| Field | Type | Description |
|-------|------|-------------|
| `participant_id` | `list[str]` | Unique participant identifiers |
| `covariates` | `list[dict[str, Any]]` | Raw covariate dicts |
| `treatments` | `list[str \| None]` | Assigned treatment labels |
| `responses` | `list[Any]` | Outcomes (`None` if not yet observed) |
| `created_at` | `list[str \| None]` | Assignment timestamps (ISO 8601 UTC) |
| `response_time` | `list[str \| None]` | Outcome timestamps (ISO 8601 UTC) |
| `extra` | `dict[str, list[Any]]` | Additional columns requested via `extra_columns` |

For ad-hoc pandas analysis:

```python
df = participants.to_dataframe()
df[df.treatment == "A"].describe()
```

For manual construction (simulations, testing):

```python
from analysis.data import ParticipantData

participants = ParticipantData.from_covariates(
    covariates=[{"age": 32}, {"age": 45}],
    responses=[1.0, 0.0],
)
```

### Extra Columns

For analysis needing additional database columns (`processed_data`,
`assignment_probs`, `model_version`), pass `extra_columns`:

```python
participants = load_participants(db, extra_columns=["processed_data", "assignment_probs"])

# Access via the extra dict
participants.extra["processed_data"]  # list of processed covariate dicts

# Or convert to DataFrame (extra columns are included automatically)
df = participants.to_dataframe()
df["assignment_probs"]
```

## Loading Model State

### Specific or Latest Version

`load_model` deserializes a model snapshot from storage.

```python
from analysis.data import load_model

# Latest version
model = load_model(storage)

# Specific version
model = load_model(storage, version="v20260215T120000")
```

Returns a `BaseModel` instance with the full internal state restored.

### Listing Versions

`list_versions` returns all available version strings in chronological order.

```python
from analysis.data import list_versions

versions = list_versions(storage)
# ["v20260215T120000", "v20260216T080000", ...]
```

## Loading Normalizer State

`load_normalizer` deserializes normalizer state from storage.

```python
from analysis.data import load_normalizer

normalizer = load_normalizer(storage)
```

The return type depends on how normalization was configured for the experiment:

- **Pipeline** — returned when the experiment uses a shared normalizer pipeline
  across all covariates.
- **dict[str, Normalizer]** — returned when the experiment uses per-covariate
  normalizers. Keys are covariate names.

Pass `version` to load a specific snapshot:

```python
normalizer = load_normalizer(storage, version="v20260215T120000")
```

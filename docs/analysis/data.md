# Data Extraction

The `analysis.data` module provides thin wrappers around designate's database
and storage backends, returning pandas DataFrames for interactive analysis.

## Connecting

### Database

`connect_db` creates a database backend from a connection URL. SQLite and
PostgreSQL URLs are supported.

```python
from analysis.data import connect_db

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

`load_participants` queries the participant table and returns a pandas DataFrame.

```python
from analysis.data import load_participants

df = load_participants(db)
```

Default columns:

| Column | Description |
|--------|-------------|
| `participant_id` | Unique participant identifier |
| `raw_data` | Original covariate dict as submitted |
| `processed_data` | Covariates after preprocessing |
| `treatment` | Assigned treatment label |
| `assignment_probs` | Treatment probabilities at time of assignment |
| `model_version` | Model version used for assignment |
| `response` | Recorded outcome (if any) |
| `created_at` | Assignment timestamp (UTC) |
| `response_time` | Outcome submission timestamp (UTC) |

Pass `columns` to select a subset:

```python
df = load_participants(db, columns=["participant_id", "treatment", "response"])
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

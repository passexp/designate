# Storage Backends

Storage backends persist **model artifacts** (serialized model blobs) and **normalizer state** (JSON pipelines). They are separate from the [database](database.md), which handles participant records and checkpoints.

Source files:

- `designate/src/designate/storage/base.py` — `StorageBackend` abstract base class
- `designate/src/designate/storage/filesystem.py` — `FilesystemStorage`
- `designate/src/designate/storage/memory.py` — `MemoryStorage`
- `designate/src/designate/models/serialization.py` — envelope format

## StorageBackend Interface

All storage backends implement six methods:

```python
class StorageBackend(ABC):
    def save_model(self, version: str, data: bytes) -> None: ...
    def load_model(self, version: str) -> bytes: ...
    def save_normalizer(self, version: str, data: bytes) -> None: ...
    def load_normalizer(self, version: str) -> bytes: ...
    def get_latest_version(self) -> str | None: ...
    def list_versions(self) -> list[str]: ...
```

| Method | Purpose |
|--------|---------|
| `save_model` | Store serialized model bytes under a version key |
| `load_model` | Retrieve model bytes by version (raises `KeyError` if missing) |
| `save_normalizer` | Store normalizer JSON bytes alongside a model version |
| `load_normalizer` | Retrieve normalizer bytes by version (raises `KeyError` if missing) |
| `get_latest_version` | Return the most recent version string, or `None` if empty |
| `list_versions` | Return all versions sorted oldest to newest |

Models and normalizers are paired by version — when `AssignmentService` loads a model, it also loads the normalizer for the same version.

## Version Format

Versions follow the pattern `vYYYYMMDDTHHMMSSμμμμμμ` (e.g., `v20250824T044752123456`). This format is chosen so that **lexicographic sort equals chronological order**, which simplifies `list_versions` and `get_latest_version` implementations.

`ModelUpdateService` generates versions from the current UTC time:

```python
version_time = datetime.now(UTC)
version = f"v{version_time.strftime('%Y%m%dT%H%M%S%f')}"
```

## Built-in Backends

### FilesystemStorage

```python
FilesystemStorage(root_dir: str | Path)
```

Stores artifacts as files in versioned subdirectories:

```
root_dir/
├── v20250824T044752123456/
│   ├── model.bin          # Serialized model envelope (JSON bytes)
│   └── normalizer.json    # Normalizer pipeline state
└── v20250825T120000654321/
    ├── model.bin
    └── normalizer.json
```

- Creates the root directory on init (`mkdir -p` semantics).
- `list_versions` scans subdirectories, filters for those containing `model.bin`, and sorts lexicographically.
- No locking — assumes a single writer (the orchestrator holds an `asyncio.Lock`).

### MemoryStorage

In-memory dict-based storage for testing, notebooks, and scripts. Data does not survive process restart.

- `_store: dict[str, bytes]` for models
- `_normalizers: dict[str, bytes]` for normalizers
- `_order: list[str]` maintains insertion order for `list_versions`

## Serialization Envelope

Model artifacts are wrapped in a JSON envelope before being passed to `save_model`. The envelope allows inspecting model metadata without full deserialization.

```json
{
  "format_version": "1.0",
  "format": "json",
  "class": "ThompsonSamplingModel",
  "payload": { ... }
}
```

| Field | Description |
|-------|-------------|
| `format_version` | Envelope schema version (currently `"1.0"`) |
| `format` | Payload encoding: `"json"` (inline dict) or `"joblib"` (base64 binary) |
| `class` | Model class name, used to dispatch to the correct `from_dict` |
| `payload` | The model's serialized state (from `to_dict()`) |

Key functions in `designate.models.serialization`:

- `serialize_model(model) → bytes` — wraps `model.to_dict()` in an envelope
- `deserialize_model(data) → BaseModel` — unwraps and dispatches to `model_from_dict`
- `peek_envelope(data) → dict` — reads `format_version`, `format`, and `class` without deserializing the payload

## Normalizer Persistence

Normalizer state is stored as JSON bytes alongside each model version. The format depends on the normalization mode:

**Pipeline mode** (all covariates share one normalization method):

```json
{
  "class": "Pipeline",
  "normalizers": [
    {"class": "Winsorizer", "n": 150, ...},
    {"class": "StandardScaler", "n": 150, ...}
  ]
}
```

**Per-covariate mode** (different methods per covariate):

```json
{
  "normalizers": {
    "age": {"class": "StandardScaler", "n": 150, ...},
    "income": {"class": "MinMaxScaler", "n": 150, ...}
  }
}
```

`AssignmentService` distinguishes the two formats by checking for a top-level `"normalizers"` key that maps to a dict (per-covariate) vs. a list (pipeline).

## Implementing a New Backend

To add a storage backend (e.g., S3, GCS, Redis):

1. Create a new module in `designate/src/designate/storage/`.
2. Subclass `StorageBackend` and implement all six abstract methods.
3. Ensure `list_versions` returns versions in chronological order.
4. Raise `KeyError` from `load_model` and `load_normalizer` when a version doesn't exist.
5. Export the class from `designate/src/designate/storage/__init__.py`.

Example skeleton:

```python
from designate.storage.base import StorageBackend

class S3Storage(StorageBackend):
    def __init__(self, bucket: str, prefix: str = "models/") -> None:
        self._bucket = bucket
        self._prefix = prefix

    def save_model(self, version: str, data: bytes) -> None:
        key = f"{self._prefix}{version}/model.bin"
        ...  # upload to S3

    def load_model(self, version: str) -> bytes:
        key = f"{self._prefix}{version}/model.bin"
        ...  # download from S3, raise KeyError if not found

    def get_latest_version(self) -> str | None:
        versions = self.list_versions()
        return versions[-1] if versions else None

    def list_versions(self) -> list[str]:
        ...  # list S3 prefixes, filter, sort lexicographically

    def save_normalizer(self, version: str, data: bytes) -> None:
        key = f"{self._prefix}{version}/normalizer.json"
        ...  # upload to S3

    def load_normalizer(self, version: str) -> bytes:
        key = f"{self._prefix}{version}/normalizer.json"
        ...  # download from S3, raise KeyError if not found
```

# designate-core

Core library for adaptive experimental design. Provides models, services, storage backends, and configuration loading.

## Key Imports

```python
from designate.models import BaseModel, FixedProbabilityModel, DoubleThompsonSamplingModel
from designate.models import EpsGreedyMixin, BootstrapTSMixin, JoblibMixin
from designate.services import AssignmentService, MonitorService, ModelUpdateService
from designate.storage import StorageBackend, FilesystemStorage, MemoryStorage
from designate.db import DatabaseBackend, SQLiteBackend, PostgresBackend
from designate.config import load_config, ExperimentConfig
```

## Key Paths

- `src/designate/models/` — pluggable model system (fixed probability, Thompson sampling, dueling bandits, Balancing Walk Design, Tsallis-INF) with composable mixins (EpsGreedyMixin, BootstrapTSMixin, JoblibMixin)
- `src/designate/services/` — assignment, monitoring, model update orchestration
- `src/designate/storage/` — filesystem and in-memory model artifact backends
- `src/designate/db/` — SQLite and PostgreSQL participant/checkpoint storage
- `src/designate/config/` — experiment schema, YAML/JSON config loading
- `src/designate/qualtrics_snippet.py` — build Qualtrics `POST /assign` JSON (piped text) + JS `fetch` sketch from `experiment.yaml` (CLI: `designate-qualtrics-snippet` or `python -m designate.qualtrics_snippet`)
- `tests/` — comprehensive test suite

## Design Notes

- Balancing Walk Design (BWD) is implemented natively in this package (`designate.models.bwd_model`), not as an external dependency

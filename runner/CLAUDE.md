# designate-runner

FastAPI deployment app that wires designate-core and onorm into a web service.

## Key Imports

```python
from runner.main import app
from runner.config import Settings
from runner.orchestration import Orchestrator
from runner.metrics import MetricsCollector
```

## Key Paths

- `src/runner/` — app entry point, config, metrics, middleware, and orchestration
- `tests/` — test suite

# Designate

Designate is an online experimental design platform. It orchestrates real-time participant assignment, covariate normalization, and adaptive treatment balancing.

## How It Works

```
Participant covariates → onorm (normalize) → designate-core (assign treatment + persist)
```

1. Covariates arrive via the runner API or directly through the Python library
2. **onorm** normalizes them incrementally (constant memory)
3. **designate-core** assigns treatment using its built-in models (fixed probability, Thompson sampling, BWD, etc.) while maintaining covariate balance
4. **designate-core** persists results and manages model lifecycle

## Get Started

=== "Python Library"

    Run experiments directly in Python — no server needed.

    ```bash
    pip install designate-core
    ```

    ```python
    from designate import Experiment, Numeric, DiscreteTreatments

    exp = Experiment(
        treatments=DiscreteTreatments(labels=("control", "treatment")),
        covariates={"age": Numeric(min=18, max=80), "income": Numeric()},
    )

    result = exp.assign("user-001", {"age": 32, "income": 50_000})
    print(result.label)  # "control" or "treatment"
    ```

    [Python Quick Start →](quick-start/python.md)

=== "Web Service (Runner)"

    Deploy as a FastAPI web service with automatic model management.

    ```bash
    export DESIGNATE_CONFIG=experiment.yaml
    uv run uvicorn runner.src.runner.main:app --host 0.0.0.0 --port 8000
    ```

    ```bash
    curl -X POST http://localhost:8000/submit-covariates \
      -d '{"participant_id": "user-001", "covariates": {"age": 32}}'
    ```

    [Runner Quick Start →](quick-start/runner.md)

## Quick Links

- [Examples](examples/experiment-api.ipynb) — Interactive notebook walkthroughs
- [Choosing a Model](design/models/index.md) — Compare assignment models
- [Experiment Configuration](configure/experiments.md) — Annotated config examples
- [Deployment](operate/deployment.md) — Docker, PostgreSQL, production setup
- [Architecture](design/architecture.md) — System design and data flow
- [GitHub](https://github.com/passexp/designate)

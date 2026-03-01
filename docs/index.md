---
hide:
  - navigation
---

# Designate

Designate handles treatment assignment for experiments. Covariates are normalized on the fly, groups stay balanced, and models adapt as outcomes arrive. Model retraining, versioning, and normalization happen automatically — you define the experiment and Designate runs it.

```python
from designate import Experiment, Numeric, DiscreteTreatments

exp = Experiment(
    treatments=DiscreteTreatments(labels=("control", "treatment")),
    covariates={"age": Numeric(min=18, max=80), "income": Numeric()},
)

result = exp.assign("user-001", {"age": 32, "income": 50_000})
print(result.label)  # "control" or "treatment"
```

That call normalized the covariates, chose a treatment, and recorded the assignment — no batch step, no manual bookkeeping.

<div class="grid cards" markdown>

-   :material-puzzle:{ .lg .middle } __Pluggable models__

    ---

    Fixed probability for standard A/B tests. Thompson sampling for adaptive allocation. Dueling bandits for pairwise comparisons. Balancing Walk Design for covariate-balanced trials.

    [:octicons-arrow-right-24: Choosing a model](design/models/index.md)

-   :material-chart-bell-curve-cumulative:{ .lg .middle } __Online normalization__

    ---

    Covariates are normalized incrementally with constant memory (Welford's algorithm, TDigest quantiles, streaming min-max). No historical data stored.

    [:octicons-arrow-right-24: Normalization](design/normalization.md)

-   :material-package-variant:{ .lg .middle } __Library or service__

    ---

    `pip install designate-core` for direct Python use, or deploy the included FastAPI runner as a web service.

-   :material-database-sync:{ .lg .middle } __Persistent lifecycle__

    ---

    Models checkpoint, retrain on new outcomes, and version themselves. Storage backends include filesystem, SQLite, and PostgreSQL.

    [:octicons-arrow-right-24: Architecture](design/architecture.md)

</div>

## Get Started

=== "Python Library"

    ```bash
    pip install designate-core
    ```

    [Python Quick Start →](quick-start/python.md)

=== "Web Service"

    ```bash
    export DESIGNATE_CONFIG=experiment.yaml
    uv run uvicorn runner.main:app --host 0.0.0.0 --port 8000
    ```

    [Runner Quick Start →](quick-start/runner.md)

## Quick Links

- [Examples](examples/experiment-api.ipynb) — Interactive notebook walkthroughs
- [Choosing a Model](design/models/index.md) — Compare assignment models
- [Experiment Configuration](configure/experiments.md) — Annotated config examples
- [Deployment](operate/deployment.md) — Docker, PostgreSQL, production setup
- [Architecture](design/architecture.md) — System design and data flow
- [GitHub](https://github.com/passexp/designate)

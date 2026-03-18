---
hide:
  - navigation
---

# Designate

Designate handles adaptive treatment assignment and covariate normalization for online experiments. Doing this well requires solving problems across statistics, machine learning, engineering, and infrastructure — Designate handles that complexity so that you can plug it in wherever you run experiments.

Behind the API is a full pipeline — streaming normalization, covariate balancing, model retraining, and versioned storage — but you interact with a single call. Advanced users can configure every layer; everyone else gets an effective design out of the box.

=== "Python"

    ```python
    from designate import Experiment, Numeric, DiscreteTreatments

    exp = Experiment(
        treatments=DiscreteTreatments(labels=("control", "treatment")),
        covariates={"age": Numeric(min=18, max=80), "income": Numeric()},
    )

    result = exp.assign("user-001", {"age": 32, "income": 50_000})
    print(result.label)  # "control" or "treatment"
    ```

=== "Web Service"

    ```bash
    # Assign a treatment
    curl -X POST http://localhost:8000/assign \
      -H "Content-Type: application/json" \
      -d '{"participant_id": "user-001", "covariates": {"age": 32, "income": 50000}}'
    # → {"participant_id": "user-001", "treatment": "control", "model_version": "v20260217T120000"}

    # Submit an outcome
    curl -X POST http://localhost:8000/submit-response \
      -H "Content-Type: application/json" \
      -d '{"participant_id": "user-001", "response": 73.5}'
    ```

That call normalized the covariates, chose a treatment, and recorded the assignment — no batch step, no manual bookkeeping.

<div class="grid cards" markdown>

-   :material-shuffle-variant:{ .lg .middle } __Adaptive treatment assignment__

    ---

    Choose from fixed-probability A/B tests, multi-arm bandits, pairwise comparisons, or covariate-balanced designs. Swap models without changing your integration.

    [:octicons-arrow-right-24: Choosing a model](design/models/index.md)

-   :material-chart-bell-curve-cumulative:{ .lg .middle } __Automatic normalization__

    ---

    Covariates are normalized incrementally as participants arrive. No batch preprocessing, no historical data stored — just constant-memory streaming statistics.

    [:octicons-arrow-right-24: Normalization](design/normalization.md)

-   :material-sync-circle:{ .lg .middle } __Self-managing lifecycle__

    ---

    Models retrain automatically when outcomes arrive, checkpoint their state, and hot-swap into the live experiment — no manual intervention or downtime.

    [:octicons-arrow-right-24: Architecture](design/architecture.md)

-   :material-clock-check-outline:{ .lg .middle } __Timestamp-based reproducibility__

    ---

    Every assignment is versioned. UTC timestamps partition training data at version boundaries, so you can trace exactly which model produced each decision.

    [:octicons-arrow-right-24: Replay engine](analysis/replay.md)

-   :material-package-variant:{ .lg .middle } __Library or API__

    ---

    `pip install designate-core` for direct Python use, or run the included FastAPI service for HTTP-based assignment. Same experiment config, same behavior.

    [:octicons-arrow-right-24: Quick start](quick-start/python.md)

-   :material-rocket-launch:{ .lg .middle } __Production-ready deployment__

    ---

    One config file, one `docker compose up`. Deploy to any cloud provider with PostgreSQL and health monitoring out of the box.

    [:octicons-arrow-right-24: Deployment](operate/deployment.md)

-   :material-chart-box-outline:{ .lg .middle } __Post-hoc analysis__

    ---

    Load participant data, replay treatment assignments with shuffled orderings, and estimate marginal probabilities. Time-travel through experiment history with DoltgreSQL.

    [:octicons-arrow-right-24: Analysis](analysis/index.md)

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

- [End-to-End Experiment](examples/end-to-end.ipynb) — Complete experiment lifecycle from design to analysis
- [Examples](examples/experiment-api.ipynb) — Interactive notebook walkthroughs
- [Choosing a Model](design/models/index.md) — Compare assignment models
- [Experiment Configuration](configure/experiments.md) — Annotated config examples
- [Deployment](operate/deployment.md) — Docker, PostgreSQL, production setup
- [Analysis](analysis/index.md) — Post-hoc analysis, replay engine, and time-travel snapshots
- [Architecture](design/architecture.md) — System design and data flow
- [GitHub](https://github.com/passexp/designate)

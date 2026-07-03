---
hide:
  - navigation
---

# Designate

Designate handles adaptive treatment assignment and covariate normalization for online experiments. Behind one call sits a full pipeline — streaming normalization, covariate balancing, model retraining, and versioned storage — with an effective design out of the box and every layer configurable when you need it.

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

```bash
pip install designate-core
```

**[Get started in five minutes →](getting-started.md)**

## Where to Go

<div class="grid cards" markdown>

-   :material-play-circle-outline:{ .lg .middle } __Run an experiment__

    ---

    Install, define an experiment, assign your first participants — as a Python library or a web service.

    [:octicons-arrow-right-24: Get Started](getting-started.md)

-   :material-notebook-outline:{ .lg .middle } __See working examples__

    ---

    Runnable notebooks for every experiment type — balanced groups, contextual bandits, drifting outcomes — executed live at build time.

    [:octicons-arrow-right-24: Examples](examples/index.md)

-   :material-rocket-launch:{ .lg .middle } __Deploy to production__

    ---

    One config file, one `docker compose up`. PostgreSQL, health monitoring, and automatic model retraining included.

    [:octicons-arrow-right-24: Deployment](guides/deployment.md)

-   :material-chart-box-outline:{ .lg .middle } __Analyze results__

    ---

    Load participant data, replay assignments to get order-independent probabilities, and time-travel through experiment history.

    [:octicons-arrow-right-24: Analysis](guides/analysis/index.md)

</div>

Looking for something specific? [Choosing a model](guides/models/index.md) · [Config schema](reference/config-schema.md) · [REST API](reference/rest-api.md) · [Extending designate](development/custom-models.md) · [Contributing](development/contributing.md)

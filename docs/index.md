---
hide:
  - navigation
---

# Designate

Designate assigns treatments in online experiments. Covariates are transformed and normalized as participants arrive, assignment adapts as outcomes come in, and every model version is stored so you can reconstruct what happened and when. The defaults produce a reasonable design; every layer can be configured when they don't fit.

!!! info "Beta"
    Designate works end-to-end and is running real experiments, but this release is for early adopters. The Python library needs nothing beyond Python. Deploying the web service means provisioning a server, running Docker, and administering PostgreSQL yourself. This will get easier over time; right now it rewards people who already know their way around a deployment.

=== "Python"

    ```python
    from designate import Experiment, Numeric, DiscreteTreatments

    exp = Experiment(
        treatments=DiscreteTreatments(labels=["control", "treatment"]),
        covariates={"age": Numeric(min=18, max=80), "income": Numeric()},
    )

    result = exp.assign("user-001", {"age": 32, "income": 50_000})
    print(result.to_label())  # "control" or "treatment"
    ```

=== "Web Service"

    ```bash
    # Assign a treatment
    curl -X POST http://localhost:8000/assign \
      -H "Content-Type: application/json" \
      -d '{"participant_id": "user-001", "covariates": {"age": 32, "income": 50000}}'
    # → {"participant_id": "user-001", "treatment": "control", "model_version": "v20260217T120000123456"}

    # Submit an outcome (the server records the time)
    curl -X POST http://localhost:8000/submit-response \
      -H "Content-Type: application/json" \
      -d '{"participant_id": "user-001", "response": 73.5}'
    ```

That one call validated the covariates, updated the feature graph's running statistics, drew a treatment, and persisted the result. There is no separate batch step.

```bash
pip install designate-core
```

**[Get started →](getting-started.md)**

## Documentation

<div class="grid cards" markdown>

-   :material-play-circle-outline:{ .lg .middle } __Run an experiment__

    ---

    Install and assign your first participants, in Python or over HTTP.

    [:octicons-arrow-right-24: Get Started](getting-started.md)

-   :material-notebook-outline:{ .lg .middle } __Examples__

    ---

    A notebook for each experiment type, executed against the current release when this site is built.

    [:octicons-arrow-right-24: Examples](examples/index.md)

-   :material-rocket-launch:{ .lg .middle } __Deploy to production__

    ---

    Docker Compose, PostgreSQL, readiness checks, automatic model updates. The guide covers provisioning, DNS, and TLS, and assumes you have deployed something before.

    [:octicons-arrow-right-24: Deployment](guides/deployment.md)

-   :material-chart-box-outline:{ .lg .middle } __Analyze results__

    ---

    Load participant data, estimate marginal assignment probabilities by replay, and query historical database states.

    [:octicons-arrow-right-24: Analysis](guides/analysis/index.md)

</div>

[Choosing a model](guides/models/index.md) · [Config schema](reference/config-schema.md) · [REST API](reference/rest-api.md) · [Custom models](development/custom-models.md) · [Contributing](development/contributing.md)

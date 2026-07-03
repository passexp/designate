# Get Started

Designate runs in two ways: as a **Python library** (everything in-process, no server) or as a **web service** (the FastAPI runner, driven over HTTP). Pick the tab that matches how you want to use it — the experiment behaves identically either way.

!!! info "What to expect"
    Designate is in beta. The Python-library path below needs nothing but Python. The web-service path assumes you're comfortable running services from a terminal, and [production deployment](guides/deployment.md) assumes Docker and server administration experience.

## Install

=== "Python library"

    ```bash
    pip install designate-core
    ```

    This installs `designate-core` along with its dependency `onorm`.

=== "Web service"

    Clone the repository and install dependencies:

    ```bash
    git clone https://github.com/passexp/designate.git
    cd designate
    uv sync
    ```

## Run Your First Experiment

=== "Python library"

    ### Define an experiment

    ```python
    from designate import (
        Experiment,
        Numeric,
        Categorical,
        DiscreteTreatments,
        ThompsonSampling,
        BinaryOutcome,
    )

    exp = Experiment(
        treatments=DiscreteTreatments(labels=("control", "treatment")),
        covariates={
            "age": Numeric(min=18, max=80),
            "income": Numeric(),
            "country": Categorical(values=("us", "uk", "de")),
        },
        name="my-first-experiment",
        model=ThompsonSampling(prior_alpha=1.0, prior_beta=1.0),
        outcome=BinaryOutcome(),
        seed=42,
    )
    ```

    Sensible defaults are built in — `ThompsonSampling()` and `BinaryOutcome()` are the defaults if omitted. In-memory SQLite and in-memory storage are used automatically.

    ### Assign a treatment

    ```python
    result = exp.assign("user-001", {"age": 32, "income": 50_000, "country": "us"})
    print(result.label)  # "control" or "treatment"
    ```

    The `assign` method validates covariates, normalizes them incrementally, computes treatment probabilities from the current model, samples a treatment, and persists the result.

    ### Record an outcome

    ```python
    exp.submit_outcome("user-001", 1)  # 1 = success, 0 = failure
    ```

    ### Retrain the model

    After collecting outcomes, retrain to update the model's posteriors:

    ```python
    version = exp.train()
    print(f"New model version: {version}")
    ```

    The model shifts assignment probabilities toward better-performing treatments. Assign more participants to see the adaptation in action:

    ```python
    result = exp.assign("user-002", {"age": 45, "income": 60_000, "country": "uk"})
    ```

    ### Look up a treatment

    ```python
    treatment = exp.get_treatment("user-001")
    print(treatment.label)
    ```

    ### Inspect probabilities

    Preview what the model would assign without creating a participant record:

    ```python
    probs = exp.predict({"age": 55, "income": 70_000, "country": "de"})
    print(probs)  # {"control": 0.48, "treatment": 0.52}
    ```

    Check how many participants have been assigned:

    ```python
    print(exp.n_participants)
    ```

=== "Web service"

    ### Create an experiment config

    Create a file called `experiment.yaml`:

    ```yaml
    experiment:
      name: "my-first-experiment"
      description: "A simple A/B test"

    covariates:
      age:
        type: numeric
        required: true
        validation:
          min: 18
          max: 100
        normalization:
          method: standard
      country:
        type: categorical
        validation:
          allowed_values: ["us", "uk", "de", "fr"]

    treatments:
      labels: ["control", "treatment"]

    outcome:
      type: continuous
      min: 0
      max: 100

    model:
      type: fixed_probability
    ```

    This configures:

    - **Two covariates**: `age` (numeric, z-score normalized) and `country` (categorical)
    - **Two treatment arms**: `control` and `treatment` with equal probability
    - **Continuous outcome** on a 0–100 scale

    ### Run the API server

    Set the config path and start the server:

    ```bash
    export DESIGNATE_CONFIG=experiment.yaml
    uv run uvicorn runner.main:app --host 0.0.0.0 --port 8000
    ```

    The server starts with a local SQLite database (`designate.db`) and filesystem model storage (`./model_storage/`). Both are created automatically.

    ### Assign a treatment

    Submit covariates and get a treatment assignment in a single call:

    ```bash
    curl -X POST http://localhost:8000/assign \
      -H "Content-Type: application/json" \
      -d '{
        "participant_id": "user-001",
        "covariates": {"age": 32, "country": "us"}
      }'
    ```

    Response:

    ```json
    {
      "participant_id": "user-001",
      "treatment": "control",
      "model_version": "v00000000T000000"
    }
    ```

    ### Look up a treatment

    Retrieve a participant's assigned treatment at any time:

    ```bash
    curl http://localhost:8000/get-treatment/user-001
    ```

    ??? note "Async alternative: submit-covariates + assign-treatment"
        For high-throughput scenarios where you want to decouple submission from assignment, use the async two-step pattern:

        **Step 1:** Submit covariates (returns immediately with `202 Accepted`):

        ```bash
        curl -X POST http://localhost:8000/submit-covariates \
          -H "Content-Type: application/json" \
          -d '{
            "participant_id": "user-002",
            "covariates": {"age": 45, "country": "uk"}
          }'
        ```

        **Step 2:** Poll for the assignment result:

        ```bash
        curl http://localhost:8000/assign-treatment/user-002
        ```

        This is useful when assignment is expensive or you want to batch-process requests. See the [REST API reference](reference/rest-api.md) for details.

    ### Record a response

    After the participant completes the experiment, submit their outcome:

    ```bash
    curl -X POST http://localhost:8000/submit-response \
      -H "Content-Type: application/json" \
      -d '{
        "participant_id": "user-001",
        "response": 73.5
      }'
    ```

    Returns `204 No Content` on success.

## Next Steps

You've assigned a treatment and recorded an outcome. From here:

- [End-to-End Experiment](examples/end-to-end.ipynb) — Walk through the full lifecycle: assign, collect outcomes, retrain, analyze, and draw conclusions
- [Examples](examples/index.md) — Runnable notebooks organized by task
- [Choosing a Model](guides/models/index.md) — Compare all six assignment models
- [Configuring Experiments](guides/configuration.md) — Annotated config examples for different experiment types
- [Deployment](guides/deployment.md) — Docker, PostgreSQL, and production setup
- [REST API Reference](reference/rest-api.md) — Full endpoint documentation

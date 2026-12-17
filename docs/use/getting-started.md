# Get Started

Designate runs in two ways: as a **Python library** (everything in-process, no server) or as a **web service** (the FastAPI runner, driven over HTTP). The experiment behaves the same either way; pick whichever fits.

!!! info "What to expect"
    Designate is in beta. The library path below needs nothing but Python. The web-service path assumes you are comfortable running services from a terminal, and [production deployment](deployment.md) assumes Docker and server administration experience.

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
    uv sync --all-packages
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
        treatments=DiscreteTreatments(labels=["control", "treatment"]),
        raw_features={
            "age": Numeric(min=18, max=80),
            "income": Numeric(),
            "country": Categorical(values=["us", "uk", "de"]),
        },
        name="my-first-experiment",
        model=ThompsonSampling(prior_alpha=1.0, prior_beta=1.0),
        outcome=BinaryOutcome(),
        seed=42,
    )
    ```

    `ThompsonSampling()` is the default model; `outcome=BinaryOutcome()` makes every submitted outcome be checked as 0/1 (omit it to accept any finite number). In-memory SQLite and in-memory storage are used automatically. Raw features reach the model unnormalized unless you pass a feature graph with `transforms=` and `output=` (see [Feature Graphs](../understand/feature-graph.md)); Thompson Sampling ignores features, so it needs none.

    ### Assign a treatment

    ```python
    result = exp.assign("user-001", {"age": 32, "income": 50_000, "country": "us"})
    print(result.to_label())  # "control" or "treatment"
    ```

    The `assign` method validates the raw features, runs them through the feature graph (updating its running statistics), computes treatment probabilities from the current model, samples a treatment, and persists the result.

    ### Record an outcome

    ```python
    exp.submit_outcome("user-001", 1)  # 1 = success, 0 = failure
    ```

    Each participant takes one outcome. Submitting a second raises `ResponseAlreadyRecordedError`, and submitting for a participant who was never assigned raises `KeyError`.

    ### Retrain the model

    After collecting outcomes, rebuild the model from them:

    ```python
    version = exp.train()
    print(f"New model version: {version}")
    ```

    The new version shifts assignment probabilities toward better-performing treatments, and later assignments use it:

    ```python
    result = exp.assign("user-002", {"age": 45, "income": 60_000, "country": "uk"})
    ```

    ### Look up a treatment

    ```python
    treatment = exp.get_treatment("user-001")
    print(treatment.to_label())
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

    raw_features:
      age:
        type: numeric
        min: 18
        max: 100
      country:
        type: categorical
        values: ["us", "uk", "de", "fr"]

    transforms:
      age_z:
        inputs: [age]
        steps: [standard]
      country_oh:
        inputs: [country]
        steps: [onehot]

    output: [age_z, country_oh]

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

    - **Two raw features**: `age` (numeric, required, between 18 and 100) and `country` (one of four
      values). Both are required because neither has a `default`.
    - **A feature graph**: `age` is z-scored online and `country` is one-hot encoded. See
      [Feature Graphs](../understand/feature-graph.md).
    - **Two treatment arms**: `control` and `treatment`, with equal probability. The model reads its
      arms from `treatments.labels`.
    - **Continuous outcome** on a 0–100 scale

    ### Run the API server

    Set the config path and start the server:

    ```bash
    export DESIGNATE_CONFIG=experiment.yaml
    uv run uvicorn runner.main:app --host 0.0.0.0 --port 8000
    ```

    The server starts with a local SQLite database (`designate.db` in the working directory) and filesystem model storage (`./model_storage/`). Both are created automatically, and on first start the server records an initial model version. Check that it is ready to assign:

    ```bash
    curl http://localhost:8000/health
    # {"status": "healthy", "model_version": "v20260217T120000123456", "database": true, "ready": true}
    ```

    `/health` returns `503` until the database answers and a model is loaded.

    ### Assign a treatment

    Submit raw features and get a treatment assignment in a single call:

    ```bash
    curl -X POST http://localhost:8000/assign \
      -H "Content-Type: application/json" \
      -d '{
        "participant_id": "user-001",
        "features": {"age": 32, "country": "us"}
      }'
    ```

    Response:

    ```json
    {
      "participant_id": "user-001",
      "treatment": "control",
      "model_version": "v20260217T120000123456"
    }
    ```

    ### Look up a treatment

    Retrieve a participant's assigned treatment at any time:

    ```bash
    curl http://localhost:8000/get-treatment/user-001
    ```

    ??? note "Async alternative: submit-features + assign-treatment"
        For high-throughput scenarios where you want to decouple submission from assignment, use the async two-step pattern:

        **Step 1:** Submit raw features. The request returns `202 Accepted` immediately; its `status` is `"already_pending"` instead of `"accepted"` if an assignment for that participant is already running:

        ```bash
        curl -X POST http://localhost:8000/submit-features \
          -H "Content-Type: application/json" \
          -d '{
            "participant_id": "user-002",
            "features": {"age": 45, "country": "uk"}
          }'
        ```

        **Step 2:** Fetch the assignment result. The request waits up to `timeout` seconds (default 30) for a running assignment and returns `408` if it is still running; the assignment keeps running, so poll again:

        ```bash
        curl http://localhost:8000/assign-treatment/user-002
        ```

        This is useful when assignment is expensive. See the [REST API reference](../reference/rest-api.md) for details.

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

    Returns `204 No Content` on success. The server records the response time itself. A second
    response for the same participant returns `409 Conflict`, and a participant who was never
    assigned returns `404`.

## Next Steps

- [End-to-End Experiment](examples/end-to-end.ipynb) — the full lifecycle: assign, collect outcomes, retrain, analyze
- [Examples](examples/index.md) — runnable notebooks organized by task
- [Choose a Model](models/index.md) — compare the eight assignment models
- [Configuring Experiments](configuration.md) — annotated config examples
- [Deployment](deployment.md) — Docker, PostgreSQL, and production setup
- [REST API Reference](../reference/rest-api.md) — full endpoint documentation

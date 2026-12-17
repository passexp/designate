---
template: home.html
hide:
  - navigation
  - toc
---

Designate assigns treatments in online experiments. Participant features are transformed and normalized as participants arrive, assignment adapts as outcomes come in, and every model version is stored so you can reconstruct what happened and when.
{ .dg-lede }

Our aim is to make these complicated methodological choices simple, so you get a reasonable design
without too much work, while still giving you sophisticated options when the defaults don't fit.
Designate is in beta and aimed at early adopters: [talk to us on Discord](https://discord.gg/jYH2EBMc5U)
if you want to use it.

=== "Python"

    ```python
    from designate import Experiment, Numeric, DiscreteTreatments

    exp = Experiment(
        treatments=DiscreteTreatments(labels=["control", "treatment"]),
        raw_features={"age": Numeric(min=18, max=80), "income": Numeric()},
    )

    result = exp.assign("user-001", {"age": 32, "income": 50_000})
    print(result.to_label())  # "control" or "treatment"
    ```

=== "Web Service"

    ```bash
    # Assign a treatment
    curl -X POST http://localhost:8000/assign \
      -H "Content-Type: application/json" \
      -d '{"participant_id": "user-001", "features": {"age": 32, "income": 50000}}'
    # → {"participant_id": "user-001", "treatment": "control", "model_version": "v20260217T120000123456"}

    # Submit an outcome (the server records the time)
    curl -X POST http://localhost:8000/submit-response \
      -H "Content-Type: application/json" \
      -d '{"participant_id": "user-001", "response": 73.5}'
    ```

The API is deliberately simple. For a deep dive into the architecture underneath it, see
[How Designate Works](understand/index.md).
{ .dg-aside }

<div class="dg-columns" markdown>

<div markdown>

## Understand

<div class="dg-list" markdown>

- [__How Designate works__](understand/index.md)<br>The components, the abstractions, and how a participant flows through them.
- [__Assignment models__](understand/models/index.md)<br>How each kind of model learns, and what it means for inference.
- [__Reproducibility__](understand/reproducibility.md)<br>Model versions, logged propensities and exact replay.

</div>

</div>

<div markdown>

## Use

<div class="dg-list" markdown>

- [__Your first experiment__](use/getting-started.md)<br>Install and assign your first participants, in Python or over HTTP.
- [__End-to-end example__](use/examples/end-to-end.ipynb)<br>A full experiment in one notebook, executed against this release.
- [__All examples__](use/examples/index.md)<br>A notebook for each experiment type.

</div>

</div>

</div>

## What do you want to do?

<div class="dg-list dg-tasks" markdown>

- [__Choose a normalization__](use/choose-normalization.md)<br>Which feature-graph steps suit your raw features.
- [__Choose a model__](use/models/index.md)<br>Fixed probabilities, covariate balance, bandits or pairwise ranking.
- [__Configure an experiment__](use/configuration.md)<br>Raw features, treatments, outcome and update schedule in one YAML file.
- [__Deploy the web service__](use/deployment.md)<br>Docker Compose, PostgreSQL, readiness checks, automatic model updates.
- [__Analyze the data__](use/analysis/index.md)<br>Load participant data, use logged propensities, replay the design.
- [__Write a custom model__](development/custom-models.md)<br>Implement the model contract and register it for your configs.

</div>

---
template: home.html
hide:
  - navigation
  - toc
---

Designate assigns treatments in online experiments. Covariates are transformed and normalized as participants arrive, assignment adapts as outcomes come in, and every model version is stored so you can reconstruct what happened and when.
{ .dg-lede }

The defaults produce a reasonable design; every layer can be configured when they don't fit.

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
{ .dg-aside }

<div class="dg-columns" markdown>

<div markdown>

## Learn

<div class="dg-list" markdown>

- [__Your first experiment__](use/getting-started.md)<br>Install and assign your first participants, in Python or over HTTP.
- [__End-to-end example__](use/examples/end-to-end.ipynb)<br>A full experiment in one notebook, executed against this release.
- [__All examples__](use/examples/index.md)<br>A notebook for each experiment type.

</div>

</div>

<div markdown>

## Guides

<div class="dg-list" markdown>

- [__Deploy the web service__](use/deployment.md)<br>Docker Compose, PostgreSQL, readiness checks, automatic model updates.
- [__Analyze results__](use/analysis/index.md)<br>Load participant data, replay assignment probabilities, query past states.
- [__Configure an experiment__](use/configuration.md)<br>Covariates, feature graphs and the config schema.

</div>

</div>

</div>

## Assignment models

<div class="dg-models" markdown>

| Model | Best for |
|---|---|
| [Fixed Probability](understand/models/fixed-probability.md) | Standard A/B tests with straightforward inference. |
| [Balancing Walk Design](understand/models/bwd.md) | Covariate balance and better precision than pure randomization. |
| [Thompson Sampling](understand/models/thompson-sampling.md) | Shift assignment toward better-performing arms as outcomes arrive. |
| [Linear Thompson Sampling](understand/models/linear-thompson-sampling.md) | Personalised treatment from participant covariates. |
| [Tsallis-INF](understand/models/tsallis-inf.md) | Non-stationary or adversarial environments. |
| [Double Thompson Sampling](understand/models/double-thompson-sampling.md) | Pairwise preferences between arms. |
| [BT Set-Disagreement](understand/models/bt-set-disagreement.md) | Ranking many items from batches of pairwise comparisons. |
| [Pairwise Rank Then Evaluate](understand/models/pairwise-rank-then-evaluate.md) | Adaptive selection of a top set, then a balanced evaluation. |

</div>

[How to choose a model →](understand/models/index.md){ .dg-more }

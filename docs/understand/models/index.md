# Assignment Models

An assignment model turns a participant's feature vector into a treatment. Designate includes eight; [Choose a Model](../../use/choose-model.md) helps you pick one. This page covers what they have in common: how each kind is updated, what estimators remain valid, and the assumptions they share.

## Model Types

| Model | Base class | Mutates in |
| ------- | ----------- | ----------- |
| [Fixed Probability](fixed-probability.md) | `StaticModel` | — |
| [Thompson Sampling](thompson-sampling.md) | `IncrementalModel` | `partial_fit` |
| [Double Thompson Sampling](double-thompson-sampling.md) | `IncrementalModel` | `partial_fit` |
| [BT Set-Disagreement](bt-set-disagreement.md) | `ObservationStreamModel` | `train` (rebuilt) |
| [Pairwise Rank Then Evaluate](pairwise-rank-then-evaluate.md) | `ObservationStreamModel` | `train` (rebuilt), then frozen |
| [Balancing Walk Design](bwd.md) | `AssignmentTimeModel` | `assign_treatment` |
| [Linear Thompson Sampling](linear-thompson-sampling.md) | `IncrementalModel` | `partial_fit` |
| [Tsallis-INF](tsallis-inf.md) | `IncrementalModel` | `partial_fit` |

The base class fixes how a model is rebuilt. A full retrain replays every assigned participant for an
`AssignmentTimeModel` and every responded participant for an outcome model, both in assignment
order; an incremental update folds the responses no version has used yet into an
`IncrementalModel`. An `ObservationStreamModel` learns from independently keyed observations (one
per comparison in a batch) and is always rebuilt from the latest stored ones. A `StaticModel` never
changes.

!!! note "Mutation semantics"
    `compute_treatment_probs` is a **pure query**: it may advance the random generator for Monte
    Carlo estimates, but it never changes learned state. State changes happen only through the
    method listed in the "Mutates in" column, so you can call `compute_treatment_probs` for
    monitoring or inspection. See [Custom Models](../../development/custom-models.md) for the full
    contract.

## Inference Considerations

The choice of assignment model affects what estimators are valid for treatment effect estimation.

**Fixed Probability and BWD** do not adapt to outcomes. Standard estimators (difference-in-means, OLS with covariate adjustment) are unbiased. BWD's covariate balance additionally improves precision compared to pure randomization.

**Outcome-adaptive models** (Thompson Sampling, Double Thompson Sampling, Linear Thompson Sampling,
Tsallis-INF, BT Set-Disagreement and the selection stage of Pairwise Rank Then Evaluate) create
dependence between assignment and potential outcomes. Naive difference-in-means estimates are biased
under adaptive assignment. Valid inference requires inverse probability weighted (IPW) or augmented
IPW (AIPW) estimators built on the **factual** assignment probabilities — the probability vector in
force when each participant was actually assigned, which Designate logs alongside every assignment.

The [replay engine](../../use/analysis/data-and-replay.md) is a *simulation* tool, not a source of
propensities for IPW. It re-runs assignment under new draws and pairs counterfactual treatments with
factual responses, which is not a valid basis for effect estimation. Use the logged propensities
instead.

For constructing valid estimators under adaptive designs, see [Hadad et al. (2021)](https://doi.org/10.1214/21-AOS2060), "Confidence Intervals for Policy Evaluation in Adaptive Experiments," and [Zhan et al. (2021)](https://arxiv.org/abs/2106.02029).

## Assumptions

All models in Designate assume **no interference between participants** — one participant's treatment assignment does not affect another participant's outcome. This is the stable unit treatment value assumption (SUTVA). It can be violated in marketplace experiments (price changes affect all buyers), social networks (treated users influence their connections), and shared-resource settings. If interference is a concern, consider cluster-randomized designs or interference-robust estimators, which are outside Designate's current scope.

## Model Interface

Every model subclasses one of `StaticModel`, `AssignmentTimeModel` or `OutcomeModel` (usually its
subclass `IncrementalModel`) and declares its hyperparameters as a nested pydantic `Params` class.
Models are constructed as `Model(treatment_labels, *, seed=None, **params)`, plus `D=` for models
that use covariates, and are updated with `designate.types.Observation` records:

```python
import numpy as np
from designate.models import ThompsonSamplingModel
from designate.types import Observation

model = ThompsonSamplingModel(["control", "treatment"], seed=0, prior_alpha=1.0)
probs = model.compute_treatment_probs(np.empty(0))   # pure query
result = model.assign_treatment(np.empty(0))         # DiscreteAssignment(label=...)
model.partial_fit(Observation(np.empty(0), result.to_label(), response=1))
restored = type(model).from_dict(model.to_dict())    # JSON-compatible state
```

Experiment configs and the `Experiment` API build models through `build_model(config)`, which
supplies the labels, `D` and the seed. `register_model("name", MyModelClass)` makes a custom model
selectable as `model.type: name` in any config validated after the call, in the same process. See
[Custom Models](../../development/custom-models.md).

**Need a model not listed here?** Designate's [mixin system](../../development/custom-models.md) lets you build custom models by composing serialization and exploration policy. For example, you can wrap an sklearn random forest with epsilon-greedy exploration in under 50 lines of code, or use `BootstrapTSMixin` to add Bootstrap Thompson Sampling ([Eckles & Kaptein, 2014](https://arxiv.org/abs/1410.4009)) to any model via Gamma(1,1) online reweighting.


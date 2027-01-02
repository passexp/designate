# Assignment Models

An assignment model is the experimental design. Given a participant's output features (the vector
the [feature graph](../feature-graph.md) produces), it computes a probability for each treatment
and draws one. The probabilities are logged with the assignment, so every treatment can later be
traced to the exact distribution it was drawn from.

Computing probabilities is a **pure query**: it never changes what the model has learned, so
monitoring code can call it freely. A model's state changes only when it learns, and how it learns
is what separates one class of model from another. This page describes those classes; to pick a
model for an experiment, see [Choose a Model](../../use/models/index.md), which also has a page for
each model.

## What a Model Learns From

Every model belongs to exactly one of four classes, according to what it learns from. The class
also fixes how an [update](../model-versions.md) rebuilds it.

**Static models** never learn. Their probabilities are fixed by the config, and an update leaves
them unchanged. [Fixed Probability](../../use/models/fixed-probability.md) is the static model: a
classical randomized experiment.

**Assignment-time models** learn from assignments as they are made, not from outcomes. Each
assignment updates the model immediately, so the next participant's probabilities depend on who
came before. [Balancing Walk Design](../../use/models/bwd.md) works this way: it steers each
assignment to keep the treatment groups balanced on the output features. A full retrain replays
every assigned participant in assignment order. Because assignment-time state moves with every
assignment, a loaded version first catches up on the assignments recorded after it was built.

**Outcome-adaptive models** learn from responses. An incremental update folds in exactly the
responses no version has learned from yet; a full retrain starts again from the prior and learns
from every response in assignment order. [Thompson Sampling](../../use/models/thompson-sampling.md),
[Double Thompson Sampling](../../use/models/double-thompson-sampling.md),
[Linear Thompson Sampling](../../use/models/linear-thompson-sampling.md) and
[Tsallis-INF](../../use/models/tsallis-inf.md) are outcome-adaptive. They shift probability toward
treatments that are doing well.

**Observation-stream models** learn from independently keyed observations rather than one response
per participant: each participant sees a batch of comparisons, and the outcome of each comparison
can be submitted on its own. These models are always rebuilt from the latest stored observations.
[BT Set-Disagreement](../../use/models/bt-set-disagreement.md) and
[Pairwise Rank Then Evaluate](../../use/models/pairwise-rank-then-evaluate.md) are observation-stream
models; the second adapts during a selection stage and then freezes for a balanced evaluation.

## Whether a Model Uses Output Features

The second distinction is whether a model looks at the participant at all.

**Feature models** use the output features. [BWD](../../use/models/bwd.md) balances them;
[Linear Thompson Sampling](../../use/models/linear-thompson-sampling.md) learns how each treatment's
reward depends on them, so it can personalize assignment. A feature model needs the dimension of
the output features, `D`, which Designate derives from the feature graph; it is never written in
the config. Because these models compare features directly, their scale matters: see
[Choose a Normalization](../../use/choose-normalization.md).

**Context-free models** ignore the output features: every participant assigned by the same model
version gets the same probabilities. Thompson Sampling, Double Thompson Sampling and Tsallis-INF
compute their probability vector once, when the version is built, and store it with the version.
Fixed Probability and the observation-stream models also ignore the features, so for all of these
models the feature graph only shapes what is recorded, not what is assigned.

## What Is Assigned

Most models assign one treatment, an **arm**, per participant, and take a numeric response such as
a conversion or a score. Two kinds of design compare treatments instead:

- **Dueling designs** assign a pair of arms and take the preferred arm (or `"tie"`) as the response.
  Double Thompson Sampling is the dueling model.
- **Pair-batch designs** assign a batch of comparison pairs and take one outcome per pair, keyed by
  the pair. The observation-stream models are the pair-batch models.

## The Built-in Models

| Model | Learns from | Uses output features | Assigns |
|-------|-------------|:--------------------:|---------|
| [Fixed Probability](../../use/models/fixed-probability.md) | Nothing (static) | No | An arm |
| [Balancing Walk Design](../../use/models/bwd.md) | Assignments | Yes | An arm |
| [Thompson Sampling](../../use/models/thompson-sampling.md) | Responses | No | An arm |
| [Linear Thompson Sampling](../../use/models/linear-thompson-sampling.md) | Responses | Yes | An arm |
| [Tsallis-INF](../../use/models/tsallis-inf.md) | Responses | No | An arm |
| [Double Thompson Sampling](../../use/models/double-thompson-sampling.md) | Responses | No | A pair of arms |
| [BT Set-Disagreement](../../use/models/bt-set-disagreement.md) | Keyed observations | No | A batch of pairs |
| [Pairwise Rank Then Evaluate](../../use/models/pairwise-rank-then-evaluate.md) | Keyed observations, then frozen | No | A batch of pairs |

## Inference Considerations

The choice of assignment model affects which estimators are valid for treatment effect estimation.

**Fixed Probability and BWD** do not adapt to outcomes. Standard estimators (difference-in-means,
OLS with covariate adjustment) are unbiased. BWD's covariate balance additionally improves precision
compared to pure randomization.

**Outcome-adaptive models** (Thompson Sampling, Double Thompson Sampling, Linear Thompson Sampling,
Tsallis-INF, BT Set-Disagreement and the selection stage of Pairwise Rank Then Evaluate) create
dependence between assignment and potential outcomes. Naive difference-in-means estimates are biased
under adaptive assignment. Valid inference requires inverse probability weighted (IPW) or augmented
IPW (AIPW) estimators built on the **factual** assignment probabilities: the probability vector in
force when each participant was actually assigned, which Designate logs alongside every assignment.

The [replay engine](../../use/analysis/data-and-replay.md) is a *simulation* tool, not a source of
propensities for IPW. It re-runs assignment under new draws and pairs counterfactual treatments with
factual responses, which is not a valid basis for effect estimation. Use the logged propensities
instead.

For constructing valid estimators under adaptive designs, see
[Hadad et al. (2021)](https://doi.org/10.1214/21-AOS2060), "Confidence Intervals for Policy
Evaluation in Adaptive Experiments," and [Zhan et al. (2021)](https://arxiv.org/abs/2106.02029).

## Assumptions

All models in Designate assume **no interference between participants**: one participant's
treatment assignment does not affect another participant's outcome. This is the stable unit
treatment value assumption (SUTVA). It can be violated in marketplace experiments (price changes
affect all buyers), social networks (treated users influence their connections), and shared-resource
settings. If interference is a concern, consider cluster-randomized designs or interference-robust
estimators, which are outside Designate's current scope.

## Writing Your Own

Each class above is a base class in `designate.models` (`StaticModel`, `AssignmentTimeModel`,
`OutcomeModel` or its incremental subclass `IncrementalModel`, and `ObservationStreamModel`), and `FeatureModel` and `ContextFreeModel` add the
second distinction. A custom model subclasses one of them, declares its hyperparameters, and becomes
selectable as `model.type` in any config once registered. [Custom Models](../../development/custom-models.md)
describes the contract, including mixins that add epsilon-greedy exploration or Bootstrap Thompson
Sampling ([Eckles & Kaptein, 2014](https://arxiv.org/abs/1410.4009)) to any model.

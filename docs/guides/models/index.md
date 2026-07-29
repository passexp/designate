# Choosing a Model

Designate includes assignment models for ordinary, contextual, and pairwise
experiments. Use this guide to pick the right one for your experiment.

## Comparison

| Model | Updates at | Mutates in | Adapts to outcomes? | Uses covariates? | Best for |
|-------|-----------|-----------|:-------------------:|:----------------:|----------|
| [Fixed Probability](fixed-probability.md) | Never | — | No | No | Standard A/B tests, straightforward inference |
| [Thompson Sampling](thompson-sampling.md) | Outcome time | `partial_fit` | Yes | No | Minimizing regret, quickly finding the best arm |
| [Double Thompson Sampling](double-thompson-sampling.md) | Outcome time | `partial_fit` | Yes | No | Pairwise comparisons, relative preferences |
| [BT Set-Disagreement](bt-set-disagreement.md) | Outcome time | observation replay | Yes | No | Batched pairwise ranking and top-set learning |
| [Pairwise Rank Then Evaluate](pairwise-rank-then-evaluate.md) | Outcome time, then frozen | observation replay | Selection only | No | Adaptive selection followed by balanced held-out evaluation |
| [Balancing Walk Design](bwd.md) | Assignment time | `assign_treatment` | No | Yes | Covariate balance and improved precision (clinical trials) |
| [Linear Thompson Sampling](linear-thompson-sampling.md) | Outcome time | `partial_fit` | Yes | Yes | Personalised treatment based on participant covariates |
| [Tsallis-INF](tsallis-inf.md) | Outcome time | `partial_fit` | Yes | No | Non-stationary or adversarial environments |

!!! note "Mutation semantics"
    `compute_treatment_probs` is always a **pure query** — it never mutates model state. State changes happen exclusively through the method listed in the "Mutates in" column. This means you can safely call `compute_treatment_probs` for monitoring or inspection without side effects. See [Mutation Contracts](../../development/custom-models.md#mutation-contracts) for details.

## How to Choose

**"I want a simple, well-understood design with straightforward inference."**
Use [Fixed Probability](fixed-probability.md). Every participant is assigned independently with fixed probabilities. Standard estimators (difference-in-means, OLS) are unbiased without adjustment. For higher precision, consider [BWD](bwd.md), which improves power through covariate balance.

**"I want to minimize participant exposure to worse treatments."**
Use [Thompson Sampling](thompson-sampling.md). The model shifts probability toward better-performing arms as outcomes arrive. Good when reducing assignment to inferior treatments matters more than simplicity of inference (see [inference considerations](#inference-considerations) below).

**"I'm comparing alternatives through pairwise preferences."**
Use [Double Thompson Sampling](double-thompson-sampling.md). Best when the outcome is naturally a comparison (A vs B) rather than an absolute score.

For batched pairwise comparisons aimed at learning a top set, use
[BT Set-Disagreement](bt-set-disagreement.md). When the design must freeze a
ranking and switch to balanced non-adaptive evaluation, use
[Pairwise Rank Then Evaluate](pairwise-rank-then-evaluate.md).

**"I need balanced groups and better precision for treatment effect estimation."**
Use [Balancing Walk Design](bwd.md). BWD actively maintains multivariate covariate balance, which improves the precision of treatment effect estimates compared to pure randomization — important when covariates vary in scale and you need comparable groups (e.g., clinical trials).

**"I want personalised treatment — different participants should get different arms."**
Use [Linear Thompson Sampling](linear-thompson-sampling.md). The model learns a linear reward function per arm from participant covariates, so it can assign different treatments to different covariate profiles while still exploring.

**"The reward distribution might change over time, or I want worst-case guarantees."**
Use [Tsallis-INF](tsallis-inf.md). It achieves optimal regret in both stochastic and adversarial settings. Good when external factors (competitors, seasonality, user behavior shifts) may alter outcomes mid-experiment.

## Inference Considerations

The choice of assignment model affects what estimators are valid for treatment effect estimation.

**Fixed Probability and BWD** do not adapt to outcomes. Standard estimators (difference-in-means, OLS with covariate adjustment) are unbiased. BWD's covariate balance additionally improves precision compared to pure randomization.

**Outcome-adaptive models** (Thompson Sampling, Double Thompson Sampling, Linear Thompson Sampling, Tsallis-INF) create dependence between assignment and potential outcomes. Naive difference-in-means estimates are biased under adaptive assignment. Valid inference requires inverse probability weighted (IPW) or augmented IPW (AIPW) estimators that account for the adaptive assignment mechanism. Designate provides the necessary assignment probability data via the [replay engine](../analysis/data-and-replay.md), which estimates marginal treatment probabilities by Monte Carlo simulation over arrival orderings.

For constructing valid estimators under adaptive designs, see [Hadad et al. (2021)](https://doi.org/10.1214/21-AOS2060), "Confidence Intervals for Policy Evaluation in Adaptive Experiments," and [Zhan et al. (2021)](https://arxiv.org/abs/2106.02029).

## Assumptions

All models in Designate assume **no interference between participants** — one participant's treatment assignment does not affect another participant's outcome. This is the stable unit treatment value assumption (SUTVA). It can be violated in marketplace experiments (price changes affect all buyers), social networks (treated users influence their connections), and shared-resource settings. If interference is a concern, consider cluster-randomized designs or interference-robust estimators, which are outside Designate's current scope.

## Model Interface

All models implement the `BaseModel` interface:

```python
class BaseModel(ABC):
    def train(self, covariates, treatments, responses=None, **kw): ...
    def compute_treatment_probs(self, processed_covariates) -> dict[str, float]: ...
    def assign_treatment_at(self, covariates, assignment_index): ...
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, data) -> BaseModel: ...
```

Custom models can be registered via `register_model(ModelType("name"), MyModelClass)`.

**Need a model not listed here?** Designate's [mixin system](../../development/custom-models.md) lets you build custom models by composing serialization and exploration policy. For example, you can wrap an sklearn random forest with epsilon-greedy exploration in under 50 lines of code, or use `BootstrapTSMixin` to add Bootstrap Thompson Sampling ([Eckles & Kaptein, 2014](https://arxiv.org/abs/1410.4009)) to any model via Gamma(1,1) online reweighting.

## Next Steps

Once you've chosen a model:

- [End-to-End Experiment](../../examples/end-to-end.ipynb) — Walk through a complete experiment lifecycle from design to analysis
- [Experiment Configuration](../configuration.md) — See annotated YAML config examples for each model type
- [Normalization](../normalization.md) — Configure covariate preprocessing (especially important for BWD and Linear TS)
- [Replay Engine](../analysis/data-and-replay.md) — Understand how to compute valid treatment effect estimates for adaptive models

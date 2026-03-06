# Choosing a Model

Designate includes five assignment models. Use this guide to pick the right one for your experiment.

## Comparison

| Model | Updates at | Adapts to outcomes? | Uses covariates? | Best for |
|-------|-----------|:-------------------:|:----------------:|----------|
| [Fixed Probability](fixed-probability.md) | Never | No | No | Standard A/B tests, unbiased treatment effect estimation |
| [Thompson Sampling](thompson-sampling.md) | Outcome time | Yes | No | Minimizing regret, quickly finding the best arm |
| [Double Thompson Sampling](double-thompson-sampling.md) | Outcome time | Yes | No | Pairwise comparisons, relative preferences |
| [Balancing Walk Design](bwd.md) | Assignment time | No | Yes | Covariate balance across arms (clinical trials) |
| [Linear Thompson Sampling](linear-thompson-sampling.md) | Outcome time | Yes | Yes | Personalised treatment based on participant covariates |

## How to Choose

**"I want a clean, unbiased estimate of the treatment effect."**
Use [Fixed Probability](fixed-probability.md). Every participant is assigned with equal (or specified) probabilities. No adaptation means maximum statistical power for estimating effects.

**"I want to minimize participant exposure to worse treatments."**
Use [Thompson Sampling](thompson-sampling.md). The model shifts probability toward better-performing arms as outcomes arrive. Good when ethical considerations favor reducing assignment to inferior treatments.

**"I'm comparing alternatives through pairwise preferences."**
Use [Double Thompson Sampling](double-thompson-sampling.md). Best when the outcome is naturally a comparison (A vs B) rather than an absolute score.

**"I need balanced covariate distributions across arms."**
Use [Balancing Walk Design](bwd.md). BWD actively maintains multivariate covariate balance — important when covariates vary in scale and you need comparable groups (e.g., clinical trials).

**"I want personalised treatment — different participants should get different arms."**
Use [Linear Thompson Sampling](linear-thompson-sampling.md). The model learns a linear reward function per arm from participant covariates, so it can assign different treatments to different covariate profiles while still exploring.

## Model Interface

All models implement the `BaseModel` interface:

```python
class BaseModel(ABC):
    def train(self, covariates, treatments, responses=None, **kw): ...
    def compute_treatment_probs(self, processed_covariates) -> dict[str, float]: ...
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, data) -> BaseModel: ...
```

Custom models can be registered via `register_model(ModelType("name"), MyModelClass)`.

**Need a model not listed here?** Designate's [mixin system](../../develop/custom-models.md) lets you build custom models by composing serialization and exploration policy. For example, you can wrap an sklearn random forest with epsilon-greedy exploration in under 50 lines of code, or use `BootstrapTSMixin` to add Bootstrap Thompson Sampling ([Eckles & Kaptein, 2014](https://arxiv.org/abs/1410.4009)) to any model via Gamma(1,1) online reweighting.

# Choose a Model

Designate includes eight assignment models. Use this page to pick one; [Assignment Models](../understand/models/index.md) explains how they are built, updated and what they assume.

## Comparison

| Model | Adapts to outcomes? | Uses covariates? | Best for |
| ------- | :-------------------: | :----------------: | ---------- |
| [Fixed Probability](../understand/models/fixed-probability.md) | No | No | Standard A/B tests, straightforward inference |
| [Thompson Sampling](../understand/models/thompson-sampling.md) | Yes | No | Minimizing regret, quickly finding the best arm |
| [Double Thompson Sampling](../understand/models/double-thompson-sampling.md) | Yes | No | Pairwise preferences between arms |
| [BT Set-Disagreement](../understand/models/bt-set-disagreement.md) | Yes | No | Ranking many items from batches of pairwise comparisons |
| [Pairwise Rank Then Evaluate](../understand/models/pairwise-rank-then-evaluate.md) | Selection stage only | No | Adaptive selection of a top set, then a balanced held-out evaluation |
| [Balancing Walk Design](../understand/models/bwd.md) | No | Yes | Covariate balance and improved precision (clinical trials) |
| [Linear Thompson Sampling](../understand/models/linear-thompson-sampling.md) | Yes | Yes | Personalised treatment based on participant covariates |
| [Tsallis-INF](../understand/models/tsallis-inf.md) | Yes | No | Non-stationary or adversarial environments |

## How to Choose

**"I want a simple, well-understood design with straightforward inference."**
Use [Fixed Probability](../understand/models/fixed-probability.md). Every participant is assigned independently with fixed probabilities. Standard estimators (difference-in-means, OLS) are unbiased without adjustment. For higher precision, consider [BWD](../understand/models/bwd.md), which improves power through covariate balance.

**"I want to minimize participant exposure to worse treatments."**
Use [Thompson Sampling](../understand/models/thompson-sampling.md). The model shifts probability toward better-performing arms as outcomes arrive. Good when reducing assignment to inferior treatments matters more than simplicity of inference (see [inference considerations](../understand/models/index.md#inference-considerations) below).

**"Participants compare two alternatives side by side."**
Use [Double Thompson Sampling](../understand/models/double-thompson-sampling.md). Each assignment is a pair of arms, and
the response is the label of the preferred arm or `"tie"`. The model searches for the arm that beats
the others in head-to-head comparisons.

**"Participants judge a batch of comparisons, and I want to rank many items."**
Use [BT Set-Disagreement](../understand/models/bt-set-disagreement.md). Each participant gets several pairs at once and
outcomes can arrive one comparison at a time. When the ranking must be frozen and the top set then
evaluated on a balanced, non-adaptive schedule, use
[Pairwise Rank Then Evaluate](../understand/models/pairwise-rank-then-evaluate.md).

**"I need balanced groups and better precision for treatment effect estimation."**
Use [Balancing Walk Design](../understand/models/bwd.md). BWD actively maintains multivariate covariate balance, which improves the precision of treatment effect estimates compared to pure randomization — important when covariates vary in scale and you need comparable groups (e.g., clinical trials).

**"I want personalised treatment — different participants should get different arms."**
Use [Linear Thompson Sampling](../understand/models/linear-thompson-sampling.md). The model learns a linear reward function per arm from participant covariates, so it can assign different treatments to different covariate profiles while still exploring.

**"The reward distribution might change over time, or I want worst-case guarantees."**
Use [Tsallis-INF](../understand/models/tsallis-inf.md). It achieves optimal regret in both stochastic and adversarial settings. Good when external factors (competitors, seasonality, user behavior shifts) may alter outcomes mid-experiment.

## Next Steps

Once you've chosen a model:

- [End-to-End Experiment](examples/end-to-end.ipynb) — Walk through a complete experiment lifecycle from design to analysis
- [Experiment Configuration](configuration.md) — See annotated YAML config examples for each model type
- [Choose a Normalization](choose-normalization.md) — Configure covariate preprocessing (especially important for BWD and Linear TS)
- [Data Extraction & Replay](analysis/data-and-replay.md) — Logged propensities, and what replay is and is not for

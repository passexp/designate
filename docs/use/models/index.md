# Choose a Model

Designate includes eight assignment models. Use this page to pick one, then follow its link for the model's own page; [Assignment Models](../../understand/models/index.md) explains what the model classes learn from, how they are updated and what they assume.

## Comparison

| Model | Adapts to outcomes? | Uses features? | Best for |
| ------- | :-------------------: | :--------------: | ---------- |
| [Fixed Probability](fixed-probability.md) | No | No | Standard A/B tests, straightforward inference |
| [Thompson Sampling](thompson-sampling.md) | Yes | No | Minimizing regret, quickly finding the best arm |
| [Double Thompson Sampling](double-thompson-sampling.md) | Yes | No | Pairwise preferences between arms |
| [BT Set-Disagreement](bt-set-disagreement.md) | Yes | No | Ranking many items from batches of pairwise comparisons |
| [Pairwise Rank Then Evaluate](pairwise-rank-then-evaluate.md) | Selection stage only | No | Adaptive selection of a top set, then a balanced held-out evaluation |
| [Balancing Walk Design](bwd.md) | No | Yes | Covariate balance and improved precision (clinical trials) |
| [Linear Thompson Sampling](linear-thompson-sampling.md) | Yes | Yes | Personalised treatment based on participant features |
| [Tsallis-INF](tsallis-inf.md) | Yes | No | Non-stationary or adversarial environments |

## How to Choose

**"I want a simple, well-understood design with straightforward inference."**
Use [Fixed Probability](fixed-probability.md). Every participant is assigned independently with fixed probabilities. Standard estimators (difference-in-means, OLS) are unbiased without adjustment. For higher precision, consider [BWD](bwd.md), which improves power through covariate balance.

**"I want to minimize participant exposure to worse treatments."**
Use [Thompson Sampling](thompson-sampling.md). The model shifts probability toward better-performing arms as outcomes arrive. Good when reducing assignment to inferior treatments matters more than simplicity of inference (see [inference considerations](../../understand/models/index.md#inference-considerations)).

**"Participants compare two alternatives side by side."**
Use [Double Thompson Sampling](double-thompson-sampling.md). Each assignment is a pair of arms, and
the response is the label of the preferred arm or `"tie"`. The model searches for the arm that beats
the others in head-to-head comparisons.

**"Participants judge a batch of comparisons, and I want to rank many items."**
Use [BT Set-Disagreement](bt-set-disagreement.md). Each participant gets several pairs at once and
outcomes can arrive one comparison at a time. When the ranking must be frozen and the top set then
evaluated on a balanced, non-adaptive schedule, use
[Pairwise Rank Then Evaluate](pairwise-rank-then-evaluate.md).

**"I need balanced groups and better precision for treatment effect estimation."**
Use [Balancing Walk Design](bwd.md). BWD actively maintains multivariate covariate balance, which improves the precision of treatment effect estimates compared to pure randomization — important when raw features vary in scale and you need comparable groups (e.g., clinical trials).

**"I want personalised treatment — different participants should get different arms."**
Use [Linear Thompson Sampling](linear-thompson-sampling.md). The model learns a linear reward function per arm from the output features, so it can assign different treatments to different participant profiles while still exploring.

**"The reward distribution might change over time, or I want worst-case guarantees."**
Use [Tsallis-INF](tsallis-inf.md). It achieves optimal regret in both stochastic and adversarial settings. Good when external factors (competitors, seasonality, user behavior shifts) may alter outcomes mid-experiment.

## Next Steps

Once you've chosen a model:

- [End-to-End Experiment](../examples/end-to-end.ipynb) — Walk through a complete experiment lifecycle from design to analysis
- [Experiment Configuration](../configuration.md) — See annotated YAML config examples for each model type
- [Choose a Normalization](../choose-normalization.md) — Configure feature preprocessing (especially important for BWD and Linear TS)
- [Data Extraction & Replay](../analysis/data-and-replay.md) — Logged propensities, and what replay is and is not for

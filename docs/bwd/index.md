# Balancing Walk Design (BWD)

Covariate-adaptive online treatment assignment based on [Arbour et al. (ICML 2022)](https://proceedings.mlr.press/v162/arbour22a.html). Implemented natively in designate-core as `BWDModel`.

## Overview

BWD maintains covariate balance across treatment arms by adjusting assignment probabilities based on the running imbalance vector. It supports both binary (k=2) and multi-treatment (k>2) experiments.

## Usage

BWD is used as a model type in your experiment config:

```yaml
model:
  type: bwd

balancer:
  type: bwd
  params:
    delta: 0.05
    q: 0.5
```

Or programmatically:

```python
from designate.models.bwd_model import BWDModel

model = BWDModel(
    treatment_labels=["control", "treatment"],
    D=5,           # covariate dimension
    delta=0.05,    # imbalance tolerance
    q=0.5,         # target assignment probability
    phi=1.0,       # balance-randomization tradeoff (1=full balance)
)

treatment = model.assign_treatment({"age": 0.3, "income": -0.5, ...})
```

## How It Works

The core probability formula is:

$$p = q \cdot (1 - \phi \cdot x \cdot w / \alpha)$$

where $q$ is the target marginal probability, $\phi$ controls the balance–randomization trade-off, $w$ is the running imbalance vector, and $\alpha$ is a normalizing constant.

## Multi-Treatment

For k > 2 treatments, BWDModel uses a binary tree of walkers. Each internal node balances between the treatment groups on its left and right subtrees. Configure with a list of target probabilities:

```yaml
model:
  type: bwd

balancer:
  type: multi_bwd
```

See [Experiment Configs](../experiment-configs.md) for complete examples.

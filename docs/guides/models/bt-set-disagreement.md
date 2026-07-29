# BT Set-Disagreement

`bt_set_disagreement` assigns a vector of distinct unordered comparison pairs
to each participant. It learns a ridge Bradley--Terry model from independently
keyed binary pair outcomes and concentrates later comparisons where posterior
rankings disagree.

```yaml
model:
  type: bt_set_disagreement
  hyperparameters:
    item_labels: [A, B, C, D]
    batch_size: 3
    n_mc: 250
    ridge_lambda: 0.3
    exploration_floor: 0.30
    initial_uniform_tasks: 300
    seed: 42
```

Each stored treatment is one JSON vector containing distinct canonical pair
IDs and aligned nominal and conditional probabilities. A complete response is
an aligned binary vector; progressive responses may be stored individually
under the assigned pair ID. `1` means the first item in canonical pair order
won and `0` means the second won.

Use `monitoring.update_mode: response_barrier` when a task reaching an update
threshold must close the prior assignment distribution before another
participant can be assigned.

# Pairwise Rank Then Evaluate

`pairwise_rank_then_evaluate` runs a pairwise study in two stages: an adaptive selection stage, then
a non-adaptive evaluation stage on a frozen ranking.

During selection it is [BT Set-Disagreement](bt-set-disagreement.md). Once
`transition_after_observations` pair outcomes exist, it fits a separate ridge Bradley--Terry model
to exactly that many (the first ones recorded) and freezes the ranking into a selected set (the top
`selected_count` items) and a challenger set (the next `challenger_count`). Each later participant
gets:

- every pair within the selected set; and
- one perfect matching between the selected items and the challengers.

Successive participants rotate through balanced matching blocks: a block of `selected_count`
participants covers every selected--challenger pair exactly once. A participant's position in the
schedule is their index among the participants assigned by the frozen model version, derived from
the stored assignments, so retries and restarts do not reset it.

```yaml
treatments:
  labels: [A, B, C, D, E, F, G, H, I, J]

model:
  type: pairwise_rank_then_evaluate
  seed: 42
  hyperparameters:
    batch_size: 15
    n_mc: 250
    selection_ridge_lambda: 0.3
    exploration_floor: 0.30
    initial_uniform_tasks: 300
    transition_after_observations: 1425
    ranking_ridge_lambda: 1.0
    selected_count: 5
    challenger_count: 5

updates:
  incremental_every: 300
  retrain_every: 3000
  final_update_at: 1425
  mode: response_barrier
```

`challenger_count` must equal `selected_count`, and `batch_size` must equal
`C(selected_count, 2) + selected_count`. `updates.final_update_at` must equal
`transition_after_observations` (the config is rejected otherwise): it makes the update that freezes the ranking happen as soon as the
cutoff is reached, even off the regular cadence, and stops later outcomes from replacing the frozen
version. `response_barrier` makes the switch exact: no participant is assigned by the selection
model after the cutoff outcome is stored.

The treatment and response formats are the same in both stages, so clients need one rendering and
one ingestion path. In evaluation batches, within-selected pairs have nominal (inclusion)
probability `1`, crossing pairs `1 / selected_count`, and every conditional probability is `1`
given the participant's scheduled slot, so held-out analyses can use the prespecified balanced design
directly. A [uniform fallback](bt-set-disagreement.md#uniform-fallback) is accepted only during
selection.

## See also

- [Ranking with Paired Comparisons](../../use/examples/pair-batch-ranking.ipynb) — Example notebook: both
  stages on simulated data, with the balanced schedule and an exact replication

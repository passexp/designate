# Pairwise Rank Then Evaluate

`pairwise_rank_then_evaluate` supports pairwise studies with an adaptive
selection stage and a non-adaptive evaluation stage.

During selection it uses BT set-disagreement. After a configured number of
independent pair outcomes, it fits a separate ridge Bradley--Terry ranking and
freezes the selected and challenger sets. Each later participant receives:

- every unordered pair within the selected set; and
- one perfect matching between selected items and the same number of
  next-ranked challengers.

Successive assignments rotate through balanced matching blocks. A block of
`selected_count` participants covers every selected--challenger pair exactly
once. The schedule position is derived from persisted assignments under the
frozen model version, so retries and process restarts do not reset it.

```yaml
model:
  type: pairwise_rank_then_evaluate
  hyperparameters:
    item_labels: [A, B, C, D, E, F, G, H, I, J]
    batch_size: 15
    n_mc: 250
    selection_ridge_lambda: 0.3
    exploration_floor: 0.30
    initial_uniform_tasks: 300
    transition_after_observations: 1425
    ranking_ridge_lambda: 1.0
    selected_count: 5
    challenger_count: 5
    seed: 42

monitoring:
  batch_size: 300
  retrain_threshold: 3000
  final_update_at: 1425
  update_mode: response_barrier
```

`challenger_count` must equal `selected_count`. `batch_size` must equal
\(\binom{\text{selected_count}}{2}+\text{selected_count}\).
`final_update_at` should equal `transition_after_observations`: it forces the
transition even when the cutoff is not an ordinary update boundary and
disables later outcome-triggered model updates.

The treatment and response representation is identical in both phases, so
clients do not need separate rendering or ingestion paths.

In evaluation treatment vectors, within-selected pairs have inclusion
probability `1`, crossing pairs have marginal inclusion probability
`1 / selected_count`, and realized pairs have conditional probability `1`
given the participant's prescheduled slot. Held-out analyses can therefore use
the prespecified balanced design directly rather than treating it as another
adaptive phase.

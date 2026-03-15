"""Replay engine for estimating treatment assignment probabilities.

Provides two levels of API:

- ``run_replication``: runs a single assignment sequence through the full
  pipeline (preprocess → normalize → compute_probs → assign).  Returns
  per-participant probabilities for that run.  Useful for interactive
  exploration and custom accumulation patterns.

- ``replay``: runs many replications with optional shuffling, accumulating
  only marginal probabilities in O(n_participants × n_treatments) memory.

The engine handles model update semantics transparently:

- **Assignment-time models** (BWD): state updates inside
  ``assign_treatment()`` — no extra action needed.
- **Outcome-time models** (Thompson Sampling, DTS, Tsallis-INF): the engine
  calls ``partial_fit()`` with each participant's outcome after assignment,
  using the "immediate outcome" model.
- **Static models** (Fixed Probability): no state updates.
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from designate.config.schema import ExperimentConfig
from designate.models import get_model_class
from designate.models.base import BaseModel, UpdateSemantics
from designate.preprocessing import (
    build_normalizers,
    build_pipeline,
    covariates_to_array,
    get_feature_order,
    get_normalizable_names,
    preprocess_covariates,
)
from designate.types import DiscreteAssignment
from onorm.normalization_base import Normalizer

from analysis.data import ParticipantData
from onorm import Pipeline

# Re-export so ``from analysis.replay import ParticipantData`` keeps working.
__all__ = [
    "ParticipantData",
    "ReplayResult",
    "ReplicationResult",
    "replay",
    "run_replication",
]


@dataclass
class ReplicationResult:
    """Result of a single assignment replication.

    Attributes:
        order: Participant indices in the processing order used.
        probs: Treatment probabilities at the moment of assignment,
            shape ``(n_participants, n_treatments)``.  Rows are in the
            *original* participant order (not processing order).
        assignments: Treatment label assigned to each participant,
            in original order.
        treatment_labels: Ordered treatment label names corresponding
            to the columns of ``probs``.
    """

    order: list[int]
    probs: np.ndarray
    assignments: list[str]
    treatment_labels: list[str]


@dataclass
class ReplayResult:
    """Aggregated result from many replications.

    Attributes:
        treatment_labels: Ordered treatment label names corresponding
            to the columns of ``marginal_probs``.
        marginal_probs: Mean treatment probabilities averaged over
            replications, shape ``(n_participants, n_treatments)``.
        assignment_counts: Number of times each treatment was assigned
            per participant, shape ``(n_participants, n_treatments)``.
        n_replications: Total number of replications executed.
    """

    treatment_labels: list[str]
    marginal_probs: np.ndarray
    assignment_counts: np.ndarray
    n_replications: int


def _build_model(config: ExperimentConfig, seed: int) -> BaseModel:
    """Instantiate a fresh model from config with a specific seed.

    For outcome-time models, also calls ``train()`` with empty data so
    that the model is in the "trained" state and ready to compute
    probabilities from its prior (and accept ``partial_fit`` updates).
    """
    model_cls = get_model_class(config.model.type)
    hyperparams = dict(config.model.hyperparameters)
    hyperparams["seed"] = seed

    # Ensure treatment labels are available for models that need them
    labels = list(config.treatments.labels or [])
    if "treatment_labels" not in hyperparams and labels:
        hyperparams["treatment_labels"] = labels

    try:
        model = model_cls(**hyperparams)
    except TypeError:
        # Model does not accept seed or treatment_labels (e.g. FixedProbabilityModel)
        hyperparams.pop("seed", None)
        hyperparams.pop("treatment_labels", None)
        model = model_cls(**hyperparams)

    # Outcome-time models need train() called to enter the "trained" state
    # so they can compute probabilities from the prior.
    match model.update_semantics:
        case UpdateSemantics.OUTCOME_TIME:
            model.train(covariates=np.empty((0, 0)), treatments=[], responses=[])
        case UpdateSemantics.STATIC | UpdateSemantics.ASSIGNMENT_TIME:
            pass
        case _ as unreachable:
            msg = f"Unhandled update semantics: {unreachable}"
            raise ValueError(msg)

    return model


def _build_normalizer_state(
    config: ExperimentConfig,
) -> tuple[Pipeline | None, dict[str, Normalizer] | None, list[str]]:
    """Build fresh normalizer(s) from config.

    Returns:
        (pipeline, per_covariate_normalizers, normalizable_names)
    """
    normalizable_names = get_normalizable_names(config)
    if not normalizable_names:
        return None, None, normalizable_names
    try:
        pipeline = build_pipeline(config)
        return pipeline, None, normalizable_names
    except ValueError:
        normalizers = build_normalizers(config)
        return None, (normalizers if normalizers else None), normalizable_names


def _normalize_in_place(
    processed: dict[str, float],
    pipeline: Pipeline | None,
    normalizers: dict[str, Normalizer] | None,
    normalizable_names: list[str],
) -> None:
    """Apply normalizer(s) to processed covariates, mutating in place."""
    if pipeline is not None and normalizable_names:
        x = np.array([processed[name] for name in normalizable_names])
        x_norm = pipeline.partial_fit_transform(x)
        for i, name in enumerate(normalizable_names):
            processed[name] = float(x_norm[i])
    elif normalizers is not None:
        for name, norm in normalizers.items():
            if name in processed:
                x = np.array([processed[name]])
                x_norm = norm.partial_fit_transform(x)
                processed[name] = float(x_norm[0])


def run_replication(
    config: ExperimentConfig,
    participants: ParticipantData,
    seed: int = 42,
    order: list[int] | None = None,
) -> ReplicationResult:
    """Run one full assignment sequence and return per-participant probabilities.

    Faithfully reproduces the production pipeline from
    ``AssignmentService.assign``: preprocess → normalize → compute_probs →
    assign.  For outcome-time models, also calls ``partial_fit`` with the
    participant's response after each assignment (immediate outcome model).

    Args:
        config: Experiment configuration driving model and normalizer setup.
        participants: Structured participant data (covariates + responses).
        seed: Random seed passed to the model constructor.
        order: Processing order as a list of participant indices.
            ``None`` uses the original order ``[0, 1, ..., n-1]``.

    Returns:
        A ``ReplicationResult`` with per-participant probabilities and
        assignments in original participant order.
    """
    n = len(participants)
    if order is None:
        order = list(range(n))

    model = _build_model(config, seed)
    pipeline, normalizers, normalizable_names = _build_normalizer_state(config)
    treatment_labels = list(config.treatments.labels or [])
    feature_order = get_feature_order(config)

    n_treatments = len(treatment_labels)
    probs = np.zeros((n, n_treatments))
    assignments: list[str | None] = [None] * n

    _is_outcome_time = model.update_semantics == UpdateSemantics.OUTCOME_TIME

    for idx in order:
        processed = preprocess_covariates(participants.covariates[idx], config)
        _normalize_in_place(processed, pipeline, normalizers, normalizable_names)
        covariates_array = covariates_to_array(processed, feature_order)

        # Record probabilities BEFORE assignment mutates model state
        prob_dict = model.compute_treatment_probs(covariates_array)
        for t, label in enumerate(treatment_labels):
            probs[idx, t] = prob_dict.get(label, 0.0)

        # Assign and advance model state
        result = model.assign_treatment(covariates_array)
        assert isinstance(result, DiscreteAssignment)
        assignments[idx] = result.label

        # For outcome-time models, feed the response to update model state
        if _is_outcome_time and participants.responses[idx] is not None:
            model.partial_fit(
                covariates=covariates_array,
                treatment=result.label,
                response=participants.responses[idx],
            )

    return ReplicationResult(
        order=order,
        probs=probs,
        assignments=[a or "" for a in assignments],
        treatment_labels=treatment_labels,
    )


def _run_single_replication_worker(
    config_dict: dict[str, Any],
    participants: ParticipantData,
    seed: int,
    perm_indices: list[int],
) -> tuple[np.ndarray, list[str]]:
    """Worker function for parallel execution.

    Accepts serializable arguments so it can be dispatched to a
    ``ProcessPoolExecutor``.

    Returns:
        (probs, assignments) — the same arrays as ``ReplicationResult``.
    """
    config = ExperimentConfig.model_validate(config_dict)
    result = run_replication(config, participants, seed=seed, order=perm_indices)
    return result.probs, result.assignments


def replay(
    config: ExperimentConfig,
    participants: ParticipantData,
    n_replications: int = 1000,
    seed: int = 42,
    shuffle: bool = True,
    n_jobs: int = 1,
) -> ReplayResult:
    """Estimate marginal treatment probabilities via Monte Carlo replications.

    Each replication initialises a fresh model (with seed ``master_seed +
    replication_index``) and, optionally, a random participant ordering.
    Only marginal probabilities are accumulated, so memory usage is
    O(n_participants × n_treatments) regardless of ``n_replications``.

    The engine handles model update semantics transparently:

    - **Assignment-time models** (BWD): state updates inside
      ``assign_treatment()``.
    - **Outcome-time models** (Thompson Sampling, DTS): the engine calls
      ``partial_fit()`` with each participant's outcome after assignment.
    - **Static models** (Fixed Probability): no state updates.

    Args:
        config: Experiment configuration.
        participants: Structured participant data (covariates + responses).
        n_replications: Number of Monte Carlo replications.
        seed: Master random seed for reproducibility.
        shuffle: If ``True``, permute participant order each replication.
            If ``False``, keep original order and only vary the model seed.
        n_jobs: Number of parallel workers.  ``1`` runs sequentially.

    Returns:
        A ``ReplayResult`` with averaged probabilities and assignment counts.
    """
    n = len(participants)
    treatment_labels = list(config.treatments.labels or [])
    n_treatments = len(treatment_labels)

    prob_sum = np.zeros((n, n_treatments))
    assignment_counts = np.zeros((n, n_treatments), dtype=int)
    label_to_idx = {label: i for i, label in enumerate(treatment_labels)}

    rng = np.random.default_rng(seed)
    original_order = list(range(n))

    def _accumulate(probs: np.ndarray, assignments: list[str]) -> None:
        prob_sum[:] += probs
        for i, label in enumerate(assignments):
            t = label_to_idx.get(label)
            if t is not None:
                assignment_counts[i, t] += 1

    if n_jobs == 1:
        for rep in range(n_replications):
            order = rng.permutation(n).tolist() if shuffle else original_order
            rep_seed = seed + rep + 1
            result = run_replication(config, participants, seed=rep_seed, order=order)
            _accumulate(result.probs, result.assignments)
    else:
        config_dict = config.model_dump()

        # Pre-generate all permutations so results are reproducible
        orders = [
            rng.permutation(n).tolist() if shuffle else copy.copy(original_order)
            for _ in range(n_replications)
        ]
        seeds = [seed + rep + 1 for rep in range(n_replications)]

        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            futures = [
                executor.submit(
                    _run_single_replication_worker,
                    config_dict,
                    participants,
                    seeds[rep],
                    orders[rep],
                )
                for rep in range(n_replications)
            ]
            for future in futures:
                probs, assignments = future.result()
                _accumulate(probs, assignments)

    marginal_probs = prob_sum / n_replications

    return ReplayResult(
        treatment_labels=treatment_labels,
        marginal_probs=marginal_probs,
        assignment_counts=assignment_counts,
        n_replications=n_replications,
    )

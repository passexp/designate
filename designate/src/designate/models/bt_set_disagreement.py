"""Bradley--Terry set-disagreement assignment with batched pair feedback.

The model treats one Designate participant as one respondent batch.  Its
``DiscreteAssignment.label`` is a JSON payload containing aligned vectors for
the selected pairs and their propensities.  The participant response is an
aligned binary vector, decoded by ``train`` or ``partial_fit``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from typing import Any

import numpy as np

from designate.models.base import BaseModel
from designate.models.rng import restore_rng_state, serialize_rng_state
from designate.types import (
    Covariates,
    CovariatesBatch,
    DiscreteAssignment,
    Response,
)

BATCH_SCHEMA = "designate.bt_set_disagreement.batch.v1"


@dataclass(frozen=True, slots=True)
class BTBatchAssignment:
    """Decoded, aligned assignment vectors for one respondent."""

    pair_ids: tuple[str, ...]
    nominal_probabilities: tuple[float, ...]
    conditional_probabilities: tuple[float, ...]


def encode_batch_assignment(batch: BTBatchAssignment) -> str:
    """Encode one assignment batch as canonical JSON for treatment storage."""
    _validate_batch_vectors(batch)
    return json.dumps(
        {
            "schema": BATCH_SCHEMA,
            "pair_ids": list(batch.pair_ids),
            "nominal_probabilities": list(batch.nominal_probabilities),
            "conditional_probabilities": list(batch.conditional_probabilities),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def decode_batch_assignment(value: str) -> BTBatchAssignment:
    """Decode and validate a stored assignment batch."""
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("BT batch treatment must be valid JSON") from exc
    if not isinstance(parsed, dict) or parsed.get("schema") != BATCH_SCHEMA:
        raise ValueError(f"BT batch treatment must use schema {BATCH_SCHEMA!r}")
    expected = {
        "schema",
        "pair_ids",
        "nominal_probabilities",
        "conditional_probabilities",
    }
    if set(parsed) != expected:
        raise ValueError(f"BT batch treatment fields must be exactly {sorted(expected)}")
    try:
        batch = BTBatchAssignment(
            pair_ids=tuple(str(pair_id) for pair_id in parsed["pair_ids"]),
            nominal_probabilities=tuple(float(p) for p in parsed["nominal_probabilities"]),
            conditional_probabilities=tuple(float(p) for p in parsed["conditional_probabilities"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("BT batch treatment vectors have invalid values") from exc
    _validate_batch_vectors(batch)
    return batch


def decode_batch_response(value: Any, *, expected_count: int) -> tuple[int, ...]:
    """Decode an aligned binary winner vector.

    Each entry is relative to the canonical pair order: ``1`` means the first
    item won and ``0`` means the second item won.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("BT batch response must be valid JSON") from exc
    if isinstance(value, dict) and set(value) == {"responses"}:
        value = value["responses"]
    if not isinstance(value, list):
        raise ValueError("BT batch response must be a JSON array")
    if len(value) != expected_count:
        raise ValueError(f"BT batch response has {len(value)} entries; expected {expected_count}")
    responses: list[int] = []
    for response in value:
        if isinstance(response, bool):
            response = int(response)
        if not isinstance(response, (int, float)) or response not in {0, 1}:
            raise ValueError("BT batch responses must contain only 0 or 1")
        responses.append(int(response))
    return tuple(responses)


def _validate_batch_vectors(batch: BTBatchAssignment) -> None:
    count = len(batch.pair_ids)
    if count == 0:
        raise ValueError("BT batch must contain at least one pair")
    if len(set(batch.pair_ids)) != count:
        raise ValueError("BT batch pair IDs must be unique")
    if len(batch.nominal_probabilities) != count:
        raise ValueError("BT batch nominal probabilities are misaligned")
    if len(batch.conditional_probabilities) != count:
        raise ValueError("BT batch conditional probabilities are misaligned")
    for probability in (*batch.nominal_probabilities, *batch.conditional_probabilities):
        if not np.isfinite(probability) or probability <= 0 or probability > 1:
            raise ValueError("BT batch probabilities must be finite and in (0, 1]")


def fit_bt_laplace(
    wins: np.ndarray,
    *,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the sum-to-zero ridge Bradley--Terry Laplace approximation."""
    win_matrix = np.asarray(wins, dtype=np.float64)
    if win_matrix.ndim != 2 or win_matrix.shape[0] != win_matrix.shape[1]:
        raise ValueError("BT win counts must be a square matrix")
    if not np.isfinite(ridge_lambda) or ridge_lambda <= 0:
        raise ValueError("ridge_lambda must be positive and finite")

    item_count = win_matrix.shape[0]
    pairs = list(combinations(range(item_count), 2))
    transform = np.vstack((np.eye(item_count - 1), -np.ones((1, item_count - 1))))
    design = np.vstack([transform[left] - transform[right] for left, right in pairs])
    pair_wins = np.array([win_matrix[left, right] for left, right in pairs])
    trials = np.array([win_matrix[left, right] + win_matrix[right, left] for left, right in pairs])
    beta = np.zeros(item_count - 1)
    penalty = transform.T @ transform * ridge_lambda
    for _ in range(100):
        eta = design @ beta
        probability = _sigmoid(eta)
        weight = trials * probability * (1 - probability)
        score = design.T @ (pair_wins - trials * probability) - penalty @ beta
        information = design.T @ (design * weight[:, None]) + penalty
        step = _solve(information, score)
        next_beta = beta + step
        if np.max(np.abs(next_beta - beta)) < 1e-9:
            beta = next_beta
            break
        beta = next_beta

    eta = design @ beta
    probability = _sigmoid(eta)
    weight = trials * probability * (1 - probability)
    information = design.T @ (design * weight[:, None]) + penalty
    covariance_beta = _inverse(information)
    theta = transform @ beta
    covariance = transform @ covariance_beta @ transform.T
    return theta, (covariance + covariance.T) / 2


class BTSetDisagreementModel(BaseModel):
    """Ridge-Laplace Bradley--Terry set-disagreement assignment.

    This ports the prospective Stage 2 procedure from SDR:

    * uniform assignment for the first ``initial_uniform_tasks`` comparisons;
    * ridge-penalized Bradley--Terry Laplace posterior;
    * paired posterior-ranking set disagreement;
    * ranks 2--8 maximum-variance fallback;
    * exploration floor ``floor_multiplier / number_of_pairs``; and
    * stochastic sampling without replacement within a respondent batch.
    """

    uses_observation_stream = True

    def __init__(
        self,
        item_labels: list[str],
        batch_size: int = 15,
        n_mc: int = 250,
        ridge_lambda: float = 0.3,
        exploration_floor: float = 0.30,
        initial_uniform_tasks: int = 300,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if len(item_labels) < 3:
            raise ValueError("BT set-disagreement requires at least three items")
        if len(set(item_labels)) != len(item_labels):
            raise ValueError("BT item labels must be unique")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if n_mc < 1:
            raise ValueError("n_mc must be positive")
        if not np.isfinite(ridge_lambda) or ridge_lambda <= 0:
            raise ValueError("ridge_lambda must be positive and finite")
        if not np.isfinite(exploration_floor) or exploration_floor < 0:
            raise ValueError("exploration_floor must be finite and nonnegative")
        if initial_uniform_tasks < 0:
            raise ValueError("initial_uniform_tasks must be nonnegative")

        self.item_labels = list(item_labels)
        self.batch_size = batch_size
        self.n_mc = n_mc
        self.ridge_lambda = ridge_lambda
        self.exploration_floor = exploration_floor
        self.initial_uniform_tasks = initial_uniform_tasks
        self.seed = seed
        self._seed_entropy = (
            seed if seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
        )
        self._rng = self._interval_rng(stream=1)

        self.pairs = list(combinations(range(len(item_labels)), 2))
        if batch_size > len(self.pairs):
            raise ValueError(
                f"batch_size ({batch_size}) cannot exceed pair count ({len(self.pairs)})"
            )
        self.pair_ids = [f"pair:{left + 1}:{right + 1}" for left, right in self.pairs]
        self._pair_index = {pair_id: index for index, pair_id in enumerate(self.pair_ids)}
        self.wins = np.zeros((len(item_labels), len(item_labels)), dtype=np.float64)
        self._assignment_probabilities = np.full(
            len(self.pairs),
            1 / len(self.pairs),
            dtype=np.float64,
        )
        self._probabilities_dirty = initial_uniform_tasks == 0
        self._is_trained = True
        self._update_metadata()

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Rebuild pairwise win counts from respondent batch rows."""
        if responses is None:
            if treatments:
                raise ValueError("BT set-disagreement requires response vectors")
            responses = []
        if len(treatments) != len(responses):
            raise ValueError("BT treatment and response row counts must match")

        self.wins.fill(0)
        for treatment, response in zip(treatments, responses, strict=True):
            self._consume_batch(treatment, response)
        self._probabilities_dirty = True
        self._is_trained = True
        self._update_metadata()

    def partial_fit(
        self,
        covariates: Covariates,
        treatment: str,
        response: Response = None,
    ) -> None:
        """Incorporate one complete respondent response vector."""
        if response is None:
            raise ValueError("BT set-disagreement requires a response vector")
        self._consume_batch(treatment, response)
        self._is_trained = True
        self._update_metadata()

    def validate_response(self, treatment: str, response: Any) -> None:
        """Require one aligned binary response for every assigned pair."""
        self._decode_observation(treatment, response)

    def validate_observation(
        self,
        treatment: str,
        observation_id: str,
        response: Any,
    ) -> None:
        """Require a binary response for one pair in the assigned batch."""
        batch = self._decode_treatment(treatment)
        if observation_id not in batch.pair_ids:
            raise ValueError(f"BT observation ID {observation_id!r} is not in the assigned batch")
        _decode_binary_response(response)

    def expand_response(self, treatment: str, response: Any) -> list[tuple[str, Any]]:
        """Expand a complete aligned vector into pair-ID observations."""
        batch, outcomes = self._decode_observation(treatment, response)
        return list(zip(batch.pair_ids, outcomes, strict=True))

    def train_observations(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        observation_ids: list[str],
        responses: list[Any],
    ) -> None:
        """Rebuild pairwise win counts from independently stored comparisons."""
        count = len(treatments)
        if len(observation_ids) != count or len(responses) != count:
            raise ValueError("BT observation training vectors must have equal lengths")
        self.wins.fill(0)
        for treatment, observation_id, response in zip(
            treatments,
            observation_ids,
            responses,
            strict=True,
        ):
            self._consume_observation(treatment, observation_id, response)
        self._probabilities_dirty = True
        self._is_trained = True
        self._update_metadata()

    def compute_treatment_probs(
        self,
        processed_covariates: Covariates,
    ) -> dict[str, float]:
        """Return the nominal pair distribution for the next respondent."""
        if self._probabilities_dirty:
            self._refresh_assignment_probabilities()
        return dict(
            zip(
                self.pair_ids,
                self._assignment_probabilities.tolist(),
                strict=True,
            )
        )

    def assign_treatment(self, covariates: Covariates) -> DiscreteAssignment:
        """Sample and encode one complete respondent batch."""
        probability_map = self.compute_treatment_probs(covariates)
        self.last_assignment_probs = probability_map
        probabilities = np.array(
            [probability_map[pair_id] for pair_id in self.pair_ids],
            dtype=np.float64,
        )
        available = list(range(len(self.pairs)))
        chosen: list[int] = []
        nominal: list[float] = []
        conditional: list[float] = []
        for _ in range(self.batch_size):
            remaining = probabilities[available]
            draw_probabilities = remaining / remaining.sum()
            position = int(self._rng.choice(len(available), p=draw_probabilities))
            pair_index = available.pop(position)
            chosen.append(pair_index)
            nominal.append(float(probabilities[pair_index]))
            conditional.append(float(draw_probabilities[position]))

        payload = BTBatchAssignment(
            pair_ids=tuple(self.pair_ids[index] for index in chosen),
            nominal_probabilities=tuple(nominal),
            conditional_probabilities=tuple(conditional),
        )
        return DiscreteAssignment(label=encode_batch_assignment(payload))

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration, win counts, and RNG state."""
        return {
            "version": "1.0",
            "class": "BTSetDisagreementModel",
            "config": {
                "item_labels": self.item_labels,
                "batch_size": self.batch_size,
                "n_mc": self.n_mc,
                "ridge_lambda": self.ridge_lambda,
                "exploration_floor": self.exploration_floor,
                "initial_uniform_tasks": self.initial_uniform_tasks,
                "seed": self.seed,
            },
            "state": {
                "wins": self.wins.tolist(),
                "assignment_probabilities": self._assignment_probabilities.tolist(),
                "probabilities_dirty": self._probabilities_dirty,
                "seed_entropy": self._seed_entropy,
                "is_trained": self._is_trained,
                "n_training_samples": self.metadata.n_training_samples,
                "rng_state": serialize_rng_state(self._rng),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BTSetDisagreementModel:
        """Restore a serialized model."""
        if data.get("class") != "BTSetDisagreementModel":
            raise ValueError(f"Cannot deserialize {data.get('class')} as BTSetDisagreementModel")
        instance = cls(**data["config"])
        state = data["state"]
        wins = np.asarray(state["wins"], dtype=np.float64)
        if wins.shape != instance.wins.shape:
            raise ValueError("Serialized BT win matrix has the wrong shape")
        instance.wins = wins
        probabilities = np.asarray(
            state["assignment_probabilities"],
            dtype=np.float64,
        )
        if probabilities.shape != (len(instance.pairs),):
            raise ValueError("Serialized BT assignment distribution has the wrong shape")
        instance._assignment_probabilities = probabilities
        instance._probabilities_dirty = bool(state["probabilities_dirty"])
        instance._seed_entropy = int(state["seed_entropy"])
        instance._is_trained = bool(state["is_trained"])
        instance.metadata.n_training_samples = int(state["n_training_samples"])
        if "rng_state" in state:
            restore_rng_state(instance._rng, state["rng_state"])
        instance._update_metadata(preserve_count=True)
        return instance

    def _consume_batch(self, treatment: str, response: Any) -> None:
        batch, outcomes = self._decode_observation(treatment, response)
        for pair_id, outcome in zip(batch.pair_ids, outcomes, strict=True):
            self._record_pair_outcome(pair_id, outcome)
        self._probabilities_dirty = True

    def _consume_observation(
        self,
        treatment: str,
        observation_id: str,
        response: Any,
    ) -> None:
        self.validate_observation(treatment, observation_id, response)
        self._record_pair_outcome(observation_id, _decode_binary_response(response))
        self._probabilities_dirty = True

    def _record_pair_outcome(self, pair_id: str, outcome: int) -> None:
        left, right = self.pairs[self._pair_index[pair_id]]
        winner, loser = (left, right) if outcome == 1 else (right, left)
        self.wins[winner, loser] += 1

    def _decode_treatment(self, treatment: str) -> BTBatchAssignment:
        batch = decode_batch_assignment(treatment)
        if len(batch.pair_ids) != self.batch_size:
            raise ValueError(
                f"BT treatment batch has {len(batch.pair_ids)} pairs; expected {self.batch_size}"
            )
        for pair_id in batch.pair_ids:
            if pair_id not in self._pair_index:
                raise ValueError(f"Unknown BT pair ID {pair_id!r}")
        return batch

    def _decode_observation(
        self,
        treatment: str,
        response: Any,
    ) -> tuple[BTBatchAssignment, tuple[int, ...]]:
        batch = self._decode_treatment(treatment)
        outcomes = decode_batch_response(response, expected_count=len(batch.pair_ids))
        return batch, outcomes

    def _set_disagreement_probabilities(
        self,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if rng is None:
            rng = self._interval_rng(stream=0)
        theta, covariance = self._fit_bt_laplace()
        rankings = self._posterior_rankings(theta, covariance, 2 * self.n_mc, rng)
        pair_map = {(left, right): index for index, (left, right) in enumerate(self.pairs)}
        probabilities = np.zeros(len(self.pairs), dtype=np.float64)
        fallback_order = np.argsort(-theta)
        fallback_pool = fallback_order[1 : min(8, len(self.item_labels))]

        for draw in range(self.n_mc):
            ranking1 = rankings[2 * draw]
            ranking2 = rankings[2 * draw + 1]
            left = _ordered_difference(ranking1[:3], ranking2[:3])
            right = _ordered_difference(ranking2[:3], ranking1[:3])
            if not left or not right:
                left = _ordered_difference(ranking1[: min(5, len(ranking1))], ranking2[:5])
                right = _ordered_difference(ranking2[: min(5, len(ranking2))], ranking1[:5])
            if left and right:
                item1 = int(rng.choice(left))
                item2 = int(rng.choice(right))
            else:
                item1, item2 = self._fallback_pair(fallback_pool, covariance)
            pair = (min(item1, item2), max(item1, item2))
            probabilities[pair_map[pair]] += 1

        total = probabilities.sum()
        if total <= 0:
            raise RuntimeError("BT set-disagreement produced no assignment mass")
        return probabilities / total

    def _refresh_assignment_probabilities(self) -> None:
        if self.metadata.n_training_samples < self.initial_uniform_tasks:
            probabilities = np.full(len(self.pairs), 1 / len(self.pairs))
        else:
            probabilities = self._set_disagreement_probabilities(self._interval_rng(stream=0))
            probabilities = self._apply_exploration_floor(probabilities)
        self._assignment_probabilities = probabilities
        self._rng = self._interval_rng(stream=1)
        self._probabilities_dirty = False

    def _interval_rng(self, *, stream: int) -> np.random.Generator:
        sequence = np.random.SeedSequence(
            [self._seed_entropy, self.metadata.n_training_samples, stream]
        )
        return np.random.default_rng(sequence)

    def _fit_bt_laplace(self) -> tuple[np.ndarray, np.ndarray]:
        return fit_bt_laplace(self.wins, ridge_lambda=self.ridge_lambda)

    def _posterior_rankings(
        self,
        theta: np.ndarray,
        covariance: np.ndarray,
        draw_count: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
        root = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0)))
        draws = rng.standard_normal((draw_count, len(theta))) @ root.T + theta
        return np.argsort(-draws, axis=1)

    def _fallback_pair(
        self,
        pool: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[int, int]:
        candidates = list(combinations((int(item) for item in pool), 2))
        if not candidates:
            candidates = list(self.pairs)
        variances = [
            covariance[left, left] + covariance[right, right] - 2 * covariance[left, right]
            for left, right in candidates
        ]
        return candidates[int(np.argmax(variances))]

    def _apply_exploration_floor(self, probabilities: np.ndarray) -> np.ndarray:
        cleaned = np.asarray(probabilities, dtype=np.float64).copy()
        cleaned[~np.isfinite(cleaned) | (cleaned < 0)] = 0
        if cleaned.sum() <= 0:
            cleaned.fill(1 / len(cleaned))
        else:
            cleaned /= cleaned.sum()
        cleaned = np.maximum(cleaned, self.exploration_floor / len(cleaned))
        return cleaned / cleaned.sum()

    def _update_metadata(self, *, preserve_count: bool = False) -> None:
        if not preserve_count:
            self.metadata.n_training_samples = int(self.wins.sum())
        self.metadata.treatment_labels = self.pair_ids
        self.metadata.model_type = "BTSetDisagreement"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.hyperparameters = {
            "batch_size": self.batch_size,
            "n_mc": self.n_mc,
            "ridge_lambda": self.ridge_lambda,
            "exploration_floor": self.exploration_floor,
            "initial_uniform_tasks": self.initial_uniform_tasks,
            "seed": self.seed,
        }
        self.metadata.additional_info = {
            "uses_covariates": False,
            "pairwise_comparisons": True,
            "uses_observation_stream": True,
            "n_items": len(self.item_labels),
            "n_pairs": len(self.pairs),
            "response_encoding": "1=first canonical item wins, 0=second wins",
        }


def _decode_binary_response(value: Any) -> int:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("BT observation response must be valid JSON") from exc
    if isinstance(value, bool):
        value = int(value)
    if not isinstance(value, (int, float)) or value not in {0, 1}:
        raise ValueError("BT observation response must be 0 or 1")
    return int(value)


def _ordered_difference(left: np.ndarray, right: np.ndarray) -> list[int]:
    excluded = set(int(item) for item in right)
    return [int(item) for item in left if int(item) not in excluded]


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, -709, 709)
    return 1 / (1 + np.exp(-clipped))


def _solve(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, vector)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(matrix) @ vector


def _inverse(matrix: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(matrix)

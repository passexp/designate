"""Bradley--Terry set-disagreement assignment with batched pair feedback.

One participant is one respondent batch: the stored treatment is a JSON
payload (:func:`encode_batch_assignment`) listing distinct comparison pairs
with their aligned propensities.  Each pair is an independently keyed
observation (:class:`~designate.models.ObservationStreamModel`): its outcome
is ``1`` if the first item of the canonical pair won and ``0`` if the second
did, and can be submitted on its own as the participant answers.  A complete
response is the aligned vector of those outcomes.

The items are the experiment's treatment labels.  Pair ids are
``"pair:i:j"`` with 1-based item positions ``i < j``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from pydantic import Field

from designate.types import Covariates, DiscreteAssignment, Observation

from .base import ModelMetadata, ModelParams, ObservationStreamModel

BATCH_SCHEMA = "designate.bt_set_disagreement.batch.v1"

#: ``raw_data`` marker on participants registered by :meth:`PairBatchModel.uniform_fallback`.
UNIFORM_FALLBACK = "browser_uniform_fallback"


@dataclass(frozen=True, slots=True)
class BTBatchAssignment:
    """Decoded, aligned assignment vectors for one respondent.

    Attributes:
        pair_ids: The pairs shown, in display order.
        nominal_probabilities: Each pair's probability under the assignment
            distribution (its inclusion probability for a scheduled design).
        conditional_probabilities: Each pair's probability of being drawn in
            its slot, given the pairs drawn before it (sampling without
            replacement).
    """

    pair_ids: tuple[str, ...]
    nominal_probabilities: tuple[float, ...]
    conditional_probabilities: tuple[float, ...]


def encode_batch_assignment(batch: BTBatchAssignment) -> str:
    """Encode one assignment batch as canonical JSON for the ``treatment`` column."""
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
    """Decode and validate a stored assignment batch.

    Raises:
        ValueError: If *value* is not a well-formed batch payload.
    """
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        msg = "BT batch treatment must be valid JSON"
        raise ValueError(msg) from exc
    if not isinstance(parsed, dict) or parsed.get("schema") != BATCH_SCHEMA:
        msg = f"BT batch treatment must use schema {BATCH_SCHEMA!r}"
        raise ValueError(msg)
    expected = {"schema", "pair_ids", "nominal_probabilities", "conditional_probabilities"}
    if set(parsed) != expected:
        msg = f"BT batch treatment fields must be exactly {sorted(expected)}"
        raise ValueError(msg)
    try:
        batch = BTBatchAssignment(
            pair_ids=tuple(str(pair_id) for pair_id in parsed["pair_ids"]),
            nominal_probabilities=tuple(float(p) for p in parsed["nominal_probabilities"]),
            conditional_probabilities=tuple(float(p) for p in parsed["conditional_probabilities"]),
        )
    except (TypeError, ValueError) as exc:
        msg = "BT batch treatment vectors have invalid values"
        raise ValueError(msg) from exc
    _validate_batch_vectors(batch)
    return batch


def decode_batch_response(value: Any, *, expected_count: int) -> tuple[int, ...]:
    """Decode an aligned binary winner vector.

    Accepts a list, a JSON string of one, or ``{"responses": [...]}``.  Each
    entry is relative to the canonical pair order: ``1`` means the first item
    won and ``0`` that the second did.

    Raises:
        ValueError: If the vector is malformed or has the wrong length.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            msg = "BT batch response must be valid JSON"
            raise ValueError(msg) from exc
    if isinstance(value, dict) and set(value) == {"responses"}:
        value = value["responses"]
    if not isinstance(value, list):
        msg = "BT batch response must be a JSON array"
        raise ValueError(msg)
    if len(value) != expected_count:
        msg = f"BT batch response has {len(value)} entries; expected {expected_count}"
        raise ValueError(msg)
    return tuple(decode_binary_response(response) for response in value)


def decode_binary_response(value: Any) -> int:
    """Decode one pair outcome (``0``/``1``, a boolean, or a JSON string of one)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            msg = "BT observation response must be valid JSON"
            raise ValueError(msg) from exc
    if isinstance(value, bool):
        value = int(value)
    if not isinstance(value, int | float) or value not in {0, 1}:
        msg = f"BT observation response must be 0 or 1, got {value!r}"
        raise ValueError(msg)
    return int(value)


def _validate_batch_vectors(batch: BTBatchAssignment) -> None:
    count = len(batch.pair_ids)
    if count == 0:
        msg = "BT batch must contain at least one pair"
        raise ValueError(msg)
    if len(set(batch.pair_ids)) != count:
        msg = "BT batch pair IDs must be unique"
        raise ValueError(msg)
    if len(batch.nominal_probabilities) != count:
        msg = "BT batch nominal probabilities are misaligned"
        raise ValueError(msg)
    if len(batch.conditional_probabilities) != count:
        msg = "BT batch conditional probabilities are misaligned"
        raise ValueError(msg)
    for probability in (*batch.nominal_probabilities, *batch.conditional_probabilities):
        if not np.isfinite(probability) or probability <= 0 or probability > 1:
            msg = "BT batch probabilities must be finite and in (0, 1]"
            raise ValueError(msg)


def fit_bt_laplace(wins: np.ndarray, *, ridge_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    """Fit the sum-to-zero ridge Bradley--Terry model and its Laplace approximation.

    Args:
        wins: Square matrix; ``wins[i, j]`` is how often item ``i`` beat item ``j``.
        ridge_lambda: Ridge penalty on the item scores.

    Returns:
        ``(theta, covariance)``: posterior mode of the item scores (summing
        to zero) and its covariance.
    """
    win_matrix = np.asarray(wins, dtype=np.float64)
    if win_matrix.ndim != 2 or win_matrix.shape[0] != win_matrix.shape[1]:
        msg = "BT win counts must be a square matrix"
        raise ValueError(msg)
    if not np.isfinite(ridge_lambda) or ridge_lambda <= 0:
        msg = "ridge_lambda must be positive and finite"
        raise ValueError(msg)

    item_count = win_matrix.shape[0]
    pairs = list(combinations(range(item_count), 2))
    transform = np.vstack((np.eye(item_count - 1), -np.ones((1, item_count - 1))))
    design = np.vstack([transform[left] - transform[right] for left, right in pairs])
    pair_wins = np.array([win_matrix[left, right] for left, right in pairs])
    trials = np.array([win_matrix[left, right] + win_matrix[right, left] for left, right in pairs])
    beta = np.zeros(item_count - 1)
    penalty = transform.T @ transform * ridge_lambda
    for _ in range(100):
        probability = _sigmoid(design @ beta)
        weight = trials * probability * (1 - probability)
        score = design.T @ (pair_wins - trials * probability) - penalty @ beta
        information = design.T @ (design * weight[:, None]) + penalty
        next_beta = beta + _solve(information, score)
        converged = np.max(np.abs(next_beta - beta)) < 1e-9
        beta = next_beta
        if converged:
            break

    probability = _sigmoid(design @ beta)
    weight = trials * probability * (1 - probability)
    information = design.T @ (design * weight[:, None]) + penalty
    covariance = transform @ _inverse(information) @ transform.T
    return transform @ beta, (covariance + covariance.T) / 2


class PairBatchParams(ModelParams):
    """Hyperparameters shared by the pair-batch models.

    Attributes:
        batch_size: Distinct pairs shown to each participant.
    """

    batch_size: int = Field(default=15, ge=1)


class PairBatchModel(ObservationStreamModel):
    """Common pair universe, batch encoding and observation contract.

    The items are ``treatment_labels``; :meth:`assignment_labels` are the
    pair ids, which key ``compute_treatment_probs`` and the observations.
    """

    params: PairBatchParams

    def _reset(self) -> None:
        if len(self.treatment_labels) < 3:
            msg = f"{type(self).__name__} requires at least three items (treatment labels)"
            raise ValueError(msg)
        self.pairs = list(combinations(range(len(self.treatment_labels)), 2))
        if self.params.batch_size > len(self.pairs):
            msg = (
                f"batch_size ({self.params.batch_size}) cannot exceed the pair count "
                f"({len(self.pairs)})"
            )
            raise ValueError(msg)
        self.pair_ids = [_pair_id(left, right) for left, right in self.pairs]
        self._pair_index = {pair_id: index for index, pair_id in enumerate(self.pair_ids)}

    def assignment_labels(self) -> list[str]:
        """Every pair id, ``"pair:i:j"`` with 1-based item positions ``i < j``."""
        return list(self.pair_ids)

    # ── Observation contract ─────────────────────────────────────────

    def decode_treatment(self, treatment: str) -> BTBatchAssignment:
        """Decode a stored treatment and check it against this model's pairs."""
        batch = decode_batch_assignment(treatment)
        if len(batch.pair_ids) != self.params.batch_size:
            msg = (
                f"BT treatment batch has {len(batch.pair_ids)} pairs; "
                f"expected {self.params.batch_size}"
            )
            raise ValueError(msg)
        unknown = [pair_id for pair_id in batch.pair_ids if pair_id not in self._pair_index]
        if unknown:
            msg = f"Unknown BT pair IDs: {unknown}"
            raise ValueError(msg)
        return batch

    def expand_response(self, treatment: str, response: Any) -> list[tuple[str, Any]]:
        batch = self.decode_treatment(treatment)
        outcomes = decode_batch_response(response, expected_count=len(batch.pair_ids))
        return list(zip(batch.pair_ids, outcomes, strict=True))

    def validate_observation(self, treatment: str, observation_id: str, response: Any) -> None:
        batch = self.decode_treatment(treatment)
        if observation_id not in batch.pair_ids:
            msg = f"BT observation ID {observation_id!r} is not in the assigned batch"
            raise ValueError(msg)
        decode_binary_response(response)

    @property
    def allows_uniform_fallback(self) -> bool:
        """Whether a new :meth:`uniform_fallback` assignment may be registered now."""
        return True

    def uniform_fallback(self, treatment: str) -> str:
        """Validate a client-generated uniform batch; return its canonical encoding.

        A client that could not reach the service may draw its own batch
        uniformly without replacement over every pair.  It is accepted only
        if it has ``batch_size`` distinct known pairs and reports exactly the
        uniform nominal (``1 / n_pairs``) and sequential conditional
        (``1 / (n_pairs - slot)``) probabilities.

        Raises:
            ValueError: If the batch is not a valid uniform draw.
        """
        batch = self.decode_treatment(treatment)
        n_pairs = len(self.pair_ids)
        for slot, (nominal, conditional) in enumerate(
            zip(batch.nominal_probabilities, batch.conditional_probabilities, strict=True)
        ):
            if not math.isclose(nominal, 1 / n_pairs, rel_tol=1e-9, abs_tol=1e-12):
                msg = f"Uniform fallback has an invalid nominal probability in slot {slot + 1}"
                raise ValueError(msg)
            if not math.isclose(conditional, 1 / (n_pairs - slot), rel_tol=1e-9, abs_tol=1e-12):
                msg = f"Uniform fallback has an invalid conditional probability in slot {slot + 1}"
                raise ValueError(msg)
        return encode_batch_assignment(batch)

    def uniform_probs(self) -> dict[str, float]:
        """The uniform distribution over pairs (logged for a fallback assignment)."""
        return dict.fromkeys(self.pair_ids, 1 / len(self.pair_ids))

    # ── Helpers ──────────────────────────────────────────────────────

    def _record(self, wins: np.ndarray, pair_id: str, outcome: Any) -> None:
        left, right = self.pairs[self._pair_index[pair_id]]
        winner, loser = (left, right) if decode_binary_response(outcome) == 1 else (right, left)
        wins[winner, loser] += 1

    def _sample_batch(self, probabilities: np.ndarray, rng: np.random.Generator) -> str:
        """Draw ``batch_size`` distinct pairs without replacement; return the encoded batch."""
        available = list(range(len(self.pairs)))
        chosen: list[int] = []
        nominal: list[float] = []
        conditional: list[float] = []
        for _ in range(self.params.batch_size):
            remaining = probabilities[available]
            draw = remaining / remaining.sum()
            position = int(rng.choice(len(available), p=draw))
            index = available.pop(position)
            chosen.append(index)
            nominal.append(float(probabilities[index]))
            conditional.append(float(draw[position]))
        return encode_batch_assignment(
            BTBatchAssignment(
                pair_ids=tuple(self.pair_ids[index] for index in chosen),
                nominal_probabilities=tuple(nominal),
                conditional_probabilities=tuple(conditional),
            )
        )


class BTSetDisagreementParams(PairBatchParams):
    """Hyperparameters for :class:`BTSetDisagreementModel`.

    Attributes:
        batch_size: Distinct pairs shown to each participant.
        n_mc: Posterior ranking pairs drawn per probability computation.
        ridge_lambda: Ridge penalty of the Bradley--Terry fit.
        exploration_floor: Every pair gets at least
            ``exploration_floor / n_pairs`` before renormalization.
        initial_uniform_tasks: Pair observations to collect under uniform
            assignment before the adaptive rule starts.
    """

    n_mc: int = Field(default=250, ge=1)
    ridge_lambda: float = Field(default=0.3, gt=0, allow_inf_nan=False)
    exploration_floor: float = Field(default=0.30, ge=0, allow_inf_nan=False)
    initial_uniform_tasks: int = Field(default=300, ge=0)


class BTSetDisagreementModel(PairBatchModel):
    """Ridge-Laplace Bradley--Terry set-disagreement assignment.

    * uniform assignment for the first ``initial_uniform_tasks`` pair outcomes;
    * a ridge-penalized Bradley--Terry fit with a Laplace posterior;
    * paired posterior rankings: a pair is drawn from items in one ranking's
      top 3 but not the other's (top 5 if the top 3 agree);
    * a maximum-variance fallback among ranks 2--8 when the rankings agree;
    * the exploration floor ``exploration_floor / n_pairs``; and
    * sampling without replacement within a respondent's batch.

    The assignment distribution is computed once per model version, from a
    generator keyed by ``(seed, number of outcomes)``, so it is a function
    of the training data alone.
    """

    Params = BTSetDisagreementParams
    params: BTSetDisagreementParams

    def _reset(self) -> None:
        super()._reset()
        K = len(self.treatment_labels)
        self.wins = np.zeros((K, K))
        self.probabilities = np.full(len(self.pairs), 1 / len(self.pairs))

    def train(self, observations: Sequence[Observation]) -> None:
        self.fit(self.iter_outcomes(observations))

    def fit(self, outcomes: Iterable[tuple[str, str, Any]]) -> None:
        """Reset and learn from ``(treatment, pair_id, outcome)`` triples."""
        self._reset()
        self.metadata = ModelMetadata()
        for _, pair_id, outcome in outcomes:
            self._record(self.wins, pair_id, outcome)
            self.metadata.n_training_samples += 1
        self.probabilities = self._assignment_probabilities()

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Probability of each pair under the current distribution (pure)."""
        return dict(zip(self.pair_ids, self.probabilities.tolist(), strict=True))

    def assign_treatment(self, covariates: Covariates) -> DiscreteAssignment:
        """Sample one respondent batch; ``last_assignment_probs`` is the pair distribution."""
        self.last_assignment_probs = self.compute_treatment_probs(covariates)
        return DiscreteAssignment(self._sample_batch(self.probabilities, self._rng))

    def _get_state(self) -> dict[str, Any]:
        return {"wins": self.wins.tolist(), "probabilities": self.probabilities.tolist()}

    def _set_state(self, state: dict[str, Any]) -> None:
        wins = np.asarray(state["wins"], dtype=np.float64)
        probabilities = np.asarray(state["probabilities"], dtype=np.float64)
        if wins.shape != self.wins.shape or probabilities.shape != self.probabilities.shape:
            msg = "Serialized BT state does not match the item count"
            raise ValueError(msg)
        self.wins, self.probabilities = wins, probabilities

    # ── Set disagreement ─────────────────────────────────────────────

    def _assignment_probabilities(self) -> np.ndarray:
        n = self.metadata.n_training_samples
        if n < self.params.initial_uniform_tasks:
            return np.full(len(self.pairs), 1 / len(self.pairs))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed % 2**64, n, 0]))
        return self._apply_exploration_floor(self._set_disagreement_probabilities(rng))

    def _set_disagreement_probabilities(self, rng: np.random.Generator) -> np.ndarray:
        theta, covariance = fit_bt_laplace(self.wins, ridge_lambda=self.params.ridge_lambda)
        rankings = _posterior_rankings(theta, covariance, 2 * self.params.n_mc, rng)
        pair_map = {pair: index for index, pair in enumerate(self.pairs)}
        counts = np.zeros(len(self.pairs))
        fallback_pool = np.argsort(-theta)[1 : min(8, len(self.treatment_labels))]

        for draw in range(self.params.n_mc):
            ranking1, ranking2 = rankings[2 * draw], rankings[2 * draw + 1]
            left = _ordered_difference(ranking1[:3], ranking2[:3])
            right = _ordered_difference(ranking2[:3], ranking1[:3])
            if not left or not right:
                left = _ordered_difference(ranking1[:5], ranking2[:5])
                right = _ordered_difference(ranking2[:5], ranking1[:5])
            if left and right:
                item1, item2 = int(rng.choice(left)), int(rng.choice(right))
            else:
                item1, item2 = self._fallback_pair(fallback_pool, covariance)
            counts[pair_map[(min(item1, item2), max(item1, item2))]] += 1
        return counts / counts.sum()

    def _fallback_pair(self, pool: np.ndarray, covariance: np.ndarray) -> tuple[int, int]:
        candidates = list(combinations((int(item) for item in pool), 2)) or list(self.pairs)
        variances = [
            covariance[a, a] + covariance[b, b] - 2 * covariance[a, b] for a, b in candidates
        ]
        return candidates[int(np.argmax(variances))]

    def _apply_exploration_floor(self, probabilities: np.ndarray) -> np.ndarray:
        cleaned = np.asarray(probabilities, dtype=np.float64).copy()
        cleaned[~np.isfinite(cleaned) | (cleaned < 0)] = 0
        if cleaned.sum() <= 0:
            cleaned.fill(1 / len(cleaned))
        else:
            cleaned /= cleaned.sum()
        cleaned = np.maximum(cleaned, self.params.exploration_floor / len(cleaned))
        return cleaned / cleaned.sum()


def _pair_id(left: int, right: int) -> str:
    first, second = sorted((left, right))
    return f"pair:{first + 1}:{second + 1}"


def _posterior_rankings(
    theta: np.ndarray, covariance: np.ndarray, draw_count: int, rng: np.random.Generator
) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
    root = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0)))
    draws = rng.standard_normal((draw_count, len(theta))) @ root.T + theta
    return np.argsort(-draws, axis=1)


def _ordered_difference(left: np.ndarray, right: np.ndarray) -> list[int]:
    excluded = {int(item) for item in right}
    return [int(item) for item in left if int(item) not in excluded]


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(value, -709, 709)))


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

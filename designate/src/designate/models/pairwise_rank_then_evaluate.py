"""Adaptive pairwise selection followed by frozen balanced evaluation."""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import combinations
from typing import Any

import numpy as np

from designate.models.base import BaseModel
from designate.models.bt_set_disagreement import (
    BTBatchAssignment,
    BTSetDisagreementModel,
    encode_batch_assignment,
    fit_bt_laplace,
)
from designate.types import (
    Covariates,
    CovariatesBatch,
    DiscreteAssignment,
    Response,
)


class PairwiseRankThenEvaluateModel(BaseModel):
    """Select a ranked set adaptively, then evaluate it on a frozen schedule.

    The selection phase delegates to :class:`BTSetDisagreementModel`. Once the
    configured independent-observation prefix is available, a separate ridge
    Bradley--Terry fit freezes the item ranking. Evaluation assignments contain
    every pair within the selected set plus one balanced perfect matching
    between selected items and the next-ranked challenger set.
    """

    uses_observation_stream = True
    uses_assignment_index = True

    def __init__(
        self,
        item_labels: list[str],
        batch_size: int = 15,
        n_mc: int = 250,
        selection_ridge_lambda: float = 0.3,
        exploration_floor: float = 0.30,
        initial_uniform_tasks: int = 300,
        transition_after_observations: int = 1425,
        ranking_ridge_lambda: float = 1.0,
        selected_count: int = 5,
        challenger_count: int = 5,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if transition_after_observations < 1:
            raise ValueError("transition_after_observations must be positive")
        if selected_count < 2:
            raise ValueError("selected_count must be at least two")
        if challenger_count != selected_count:
            raise ValueError(
                "balanced perfect matching requires challenger_count == selected_count"
            )
        if selected_count + challenger_count > len(item_labels):
            raise ValueError("selected and challenger sets exceed the item count")
        expected_batch_size = selected_count * (selected_count - 1) // 2 + selected_count
        if batch_size != expected_batch_size:
            raise ValueError(f"batch_size must be {expected_batch_size} for this evaluation design")
        if not np.isfinite(ranking_ridge_lambda) or ranking_ridge_lambda <= 0:
            raise ValueError("ranking_ridge_lambda must be positive and finite")

        self.item_labels = list(item_labels)
        self.batch_size = batch_size
        self.n_mc = n_mc
        self.selection_ridge_lambda = selection_ridge_lambda
        self.exploration_floor = exploration_floor
        self.initial_uniform_tasks = initial_uniform_tasks
        self.transition_after_observations = transition_after_observations
        self.ranking_ridge_lambda = ranking_ridge_lambda
        self.selected_count = selected_count
        self.challenger_count = challenger_count
        self.seed = seed
        self._schedule_entropy = (
            seed if seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
        )

        self._selection_model = self._new_selection_model()
        self.pairs = self._selection_model.pairs
        self.pair_ids = self._selection_model.pair_ids
        self.phase = "selection"
        self.frozen_ranking: tuple[int, ...] = ()
        self._finalist_order: tuple[int, ...] = ()
        self._challenger_order: tuple[int, ...] = ()
        self._is_trained = True
        self._update_metadata()

    @property
    def config(self) -> dict[str, Any]:
        """Return constructor configuration suitable for ``ModelConfig``."""
        return {
            "item_labels": self.item_labels,
            "batch_size": self.batch_size,
            "n_mc": self.n_mc,
            "selection_ridge_lambda": self.selection_ridge_lambda,
            "exploration_floor": self.exploration_floor,
            "initial_uniform_tasks": self.initial_uniform_tasks,
            "transition_after_observations": self.transition_after_observations,
            "ranking_ridge_lambda": self.ranking_ridge_lambda,
            "selected_count": self.selected_count,
            "challenger_count": self.challenger_count,
            "seed": self.seed,
        }

    def _new_selection_model(self) -> BTSetDisagreementModel:
        return BTSetDisagreementModel(
            item_labels=self.item_labels,
            batch_size=self.batch_size,
            n_mc=self.n_mc,
            ridge_lambda=self.selection_ridge_lambda,
            exploration_floor=self.exploration_floor,
            initial_uniform_tasks=self.initial_uniform_tasks,
            seed=self.seed,
        )

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Rebuild selection state from complete response vectors."""
        if responses is None:
            self._selection_model.train(covariates, treatments, responses, **kwargs)
            self._update_metadata()
            return
        if len(treatments) != len(responses) or len(covariates) != len(treatments):
            raise ValueError("Pairwise treatment, response, and covariate rows must align")

        flat_covariates: list[np.ndarray] = []
        flat_treatments: list[str] = []
        observation_ids: list[str] = []
        flat_responses: list[Any] = []
        for covariate_row, treatment, response in zip(
            covariates,
            treatments,
            responses,
            strict=True,
        ):
            for observation_id, outcome in self._selection_model.expand_response(
                treatment,
                response,
            ):
                flat_covariates.append(covariate_row)
                flat_treatments.append(treatment)
                observation_ids.append(observation_id)
                flat_responses.append(outcome)
        self.train_observations(
            np.asarray(flat_covariates, dtype=np.float64),
            flat_treatments,
            observation_ids,
            flat_responses,
        )

    def partial_fit(
        self,
        covariates: Covariates,
        treatment: str,
        response: Response = None,
    ) -> None:
        """Update selection state before the frozen transition."""
        if self.phase == "selection":
            if response is None:
                raise ValueError("Pairwise rank-then-evaluate requires a response vector")
            remaining = (
                self.transition_after_observations
                - self._selection_model.metadata.n_training_samples
            )
            for observation_id, outcome in self._selection_model.expand_response(
                treatment,
                response,
            )[:remaining]:
                self._selection_model._consume_observation(
                    treatment,
                    observation_id,
                    outcome,
                )
            self._selection_model._update_metadata()
            if (
                self._selection_model.metadata.n_training_samples
                >= self.transition_after_observations
            ):
                self._freeze_ranking()
        self._update_metadata()

    def train_observations(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        observation_ids: list[str],
        responses: list[Any],
    ) -> None:
        """Fit selection on exactly the configured observation prefix."""
        count = min(len(treatments), self.transition_after_observations)
        if len(observation_ids) != len(treatments) or len(responses) != len(treatments):
            raise ValueError("Pairwise observation training vectors must have equal lengths")
        self._selection_model.train_observations(
            covariates=covariates[:count],
            treatments=treatments[:count],
            observation_ids=observation_ids[:count],
            responses=responses[:count],
        )
        if len(treatments) >= self.transition_after_observations:
            self._freeze_ranking()
        else:
            self.phase = "selection"
            self.frozen_ranking = ()
            self._finalist_order = ()
            self._challenger_order = ()
        self._is_trained = True
        self._update_metadata()

    def validate_response(self, treatment: str, response: Any) -> None:
        self._selection_model.validate_response(treatment, response)

    def validate_observation(
        self,
        treatment: str,
        observation_id: str,
        response: Any,
    ) -> None:
        self._selection_model.validate_observation(treatment, observation_id, response)

    def expand_response(self, treatment: str, response: Any) -> list[tuple[str, Any]]:
        return self._selection_model.expand_response(treatment, response)

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        if self.phase == "selection":
            return self._selection_model.compute_treatment_probs(processed_covariates)

        probabilities = dict.fromkeys(self.pair_ids, 0.0)
        finalists = self.frozen_ranking[: self.selected_count]
        challengers = self.frozen_ranking[
            self.selected_count : self.selected_count + self.challenger_count
        ]
        for left, right in combinations(finalists, 2):
            probabilities[self._pair_id(left, right)] = 1 / self.batch_size
        crossing_probability = 1 / (self.selected_count * self.batch_size)
        for finalist in finalists:
            for challenger in challengers:
                probabilities[self._pair_id(finalist, challenger)] = crossing_probability
        return probabilities

    def assign_treatment(self, covariates: Covariates) -> DiscreteAssignment:
        if self.phase == "evaluation":
            raise RuntimeError("Evaluation assignment requires a durable assignment index")
        result = self._selection_model.assign_treatment(covariates)
        self.last_assignment_probs = self._selection_model.last_assignment_probs
        return result

    def assign_treatment_at(
        self,
        covariates: Covariates,
        assignment_index: int,
    ) -> DiscreteAssignment:
        if assignment_index < 0:
            raise ValueError("assignment_index must be nonnegative")
        if self.phase == "selection":
            return self.assign_treatment(covariates)

        pair_ids = self._evaluation_pair_ids(assignment_index)
        internal_count = self.selected_count * (self.selected_count - 1) // 2
        payload = BTBatchAssignment(
            pair_ids=pair_ids,
            nominal_probabilities=(1.0,) * internal_count
            + (1 / self.selected_count,) * self.selected_count,
            conditional_probabilities=(1.0,) * len(pair_ids),
        )
        self.last_assignment_probs = self.compute_treatment_probs(covariates)
        return DiscreteAssignment(label=encode_batch_assignment(payload))

    def _freeze_ranking(self) -> None:
        theta, _ = fit_bt_laplace(
            self._selection_model.wins,
            ridge_lambda=self.ranking_ridge_lambda,
        )
        self.frozen_ranking = tuple(int(index) for index in np.argsort(-theta, kind="stable"))
        finalists = np.asarray(self.frozen_ranking[: self.selected_count], dtype=int)
        challengers = np.asarray(
            self.frozen_ranking[self.selected_count : self.selected_count + self.challenger_count],
            dtype=int,
        )
        rng = np.random.default_rng(np.random.SeedSequence([self._schedule_entropy, 2]))
        self._finalist_order = tuple(int(index) for index in rng.permutation(finalists))
        self._challenger_order = tuple(int(index) for index in rng.permutation(challengers))
        self.phase = "evaluation"

    def _evaluation_pair_ids(self, assignment_index: int) -> tuple[str, ...]:
        finalists = self.frozen_ranking[: self.selected_count]
        internal = tuple(self._pair_id(left, right) for left, right in combinations(finalists, 2))
        block, position = divmod(assignment_index, self.selected_count)
        rng = np.random.default_rng(np.random.SeedSequence([self._schedule_entropy, 3, block]))
        shift = int(rng.permutation(self.selected_count)[position])
        crossing = tuple(
            self._pair_id(
                finalist,
                self._challenger_order[(index + shift) % self.selected_count],
            )
            for index, finalist in enumerate(self._finalist_order)
        )
        return internal + crossing

    @staticmethod
    def _pair_id(left: int, right: int) -> str:
        first, second = sorted((left, right))
        return f"pair:{first + 1}:{second + 1}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "1.0",
            "class": "PairwiseRankThenEvaluateModel",
            "config": self.config,
            "state": {
                "selection_model": self._selection_model.to_dict(),
                "phase": self.phase,
                "frozen_ranking": list(self.frozen_ranking),
                "finalist_order": list(self._finalist_order),
                "challenger_order": list(self._challenger_order),
                "schedule_entropy": self._schedule_entropy,
                "is_trained": self._is_trained,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PairwiseRankThenEvaluateModel:
        if data.get("class") != "PairwiseRankThenEvaluateModel":
            raise ValueError(
                f"Cannot deserialize {data.get('class')} as PairwiseRankThenEvaluateModel"
            )
        instance = cls(**data["config"])
        state = data["state"]
        instance._selection_model = BTSetDisagreementModel.from_dict(state["selection_model"])
        instance.pairs = instance._selection_model.pairs
        instance.pair_ids = instance._selection_model.pair_ids
        instance.phase = str(state["phase"])
        instance.frozen_ranking = tuple(int(index) for index in state["frozen_ranking"])
        instance._finalist_order = tuple(int(index) for index in state["finalist_order"])
        instance._challenger_order = tuple(int(index) for index in state["challenger_order"])
        instance._schedule_entropy = int(state["schedule_entropy"])
        instance._is_trained = bool(state["is_trained"])
        instance._update_metadata()
        return instance

    def _update_metadata(self) -> None:
        self.metadata.n_training_samples = self._selection_model.metadata.n_training_samples
        self.metadata.treatment_labels = self.pair_ids
        self.metadata.model_type = "PairwiseRankThenEvaluate"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.hyperparameters = self.config
        self.metadata.additional_info = {
            "uses_covariates": False,
            "pairwise_comparisons": True,
            "uses_observation_stream": True,
            "phase": self.phase,
            "frozen_ranking": [self.item_labels[index] for index in self.frozen_ranking],
        }

"""Adaptive pairwise selection followed by a frozen, balanced evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import Any, Self, cast

import numpy as np
from pydantic import Field, model_validator

from designate.types import Covariates, DiscreteAssignment, Observation

from .base import EVALUATION_STREAM, FINALIST_STREAM, ModelMetadata
from .bt_set_disagreement import (
    BTBatchAssignment,
    BTSetDisagreementModel,
    PairBatchModel,
    PairBatchParams,
    _pair_id,
    encode_batch_assignment,
    fit_bt_laplace,
)

SELECTION = "selection"
EVALUATION = "evaluation"


class PairwiseRankThenEvaluateParams(PairBatchParams):
    """Hyperparameters for :class:`PairwiseRankThenEvaluateModel`.

    Attributes:
        batch_size: Pairs per participant; must equal
            ``C(selected_count, 2) + selected_count``.
        n_mc: Posterior ranking pairs per selection-stage probability computation.
        selection_ridge_lambda: Ridge penalty of the selection-stage fit.
        exploration_floor: Selection-stage exploration floor.
        initial_uniform_tasks: Pair outcomes collected uniformly before
            adaptive selection starts.
        transition_after_observations: Pair outcomes after which the ranking
            is frozen; later outcomes do not change the model.
        ranking_ridge_lambda: Ridge penalty of the fit that freezes the ranking.
        selected_count: Size of the selected (top-ranked) set.
        challenger_count: Size of the next-ranked challenger set; must equal
            ``selected_count``.
    """

    n_mc: int = Field(default=250, ge=1)
    selection_ridge_lambda: float = Field(default=0.3, gt=0, allow_inf_nan=False)
    exploration_floor: float = Field(default=0.30, gt=0, allow_inf_nan=False)
    initial_uniform_tasks: int = Field(default=300, ge=0)
    transition_after_observations: int = Field(default=1425, ge=1)
    ranking_ridge_lambda: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    selected_count: int = Field(default=5, ge=2)
    challenger_count: int = Field(default=5, ge=2)

    @model_validator(mode="after")
    def _check_design(self) -> Self:
        if self.challenger_count != self.selected_count:
            msg = "balanced perfect matching requires challenger_count == selected_count"
            raise ValueError(msg)
        expected = self.selected_count * (self.selected_count - 1) // 2 + self.selected_count
        if self.batch_size != expected:
            msg = f"batch_size must be {expected} for selected_count={self.selected_count}"
            raise ValueError(msg)
        return self


class PairwiseRankThenEvaluateModel(PairBatchModel):
    """Select a ranked set adaptively, then evaluate it on a frozen schedule.

    The selection stage is :class:`BTSetDisagreementModel` trained on the
    first ``transition_after_observations`` pair outcomes.  Once that many
    are available, a separate ridge Bradley--Terry fit freezes the ranking.
    Each evaluation participant then gets every pair within the selected set
    plus one perfect matching between the selected items and the
    next-ranked challengers; a block of ``selected_count`` consecutive
    participants covers every selected--challenger pair exactly once.

    The schedule position is the participant's index within the frozen model
    version (``uses_assignment_index``), derived from stored assignments, so
    retries and restarts do not reset it.  Set ``updates.final_update_at`` to
    ``transition_after_observations`` so the transition happens exactly at
    the cutoff and the frozen version is never replaced.
    """

    Params = PairwiseRankThenEvaluateParams

    @property
    def params(self) -> PairwiseRankThenEvaluateParams:
        return cast(PairwiseRankThenEvaluateParams, self._params)

    uses_assignment_index = True

    def _reset(self) -> None:
        super()._reset()
        p = self.params
        if p.selected_count + p.challenger_count > len(self.treatment_labels):
            msg = "selected and challenger sets exceed the item count"
            raise ValueError(msg)
        self.selection = BTSetDisagreementModel(
            self.treatment_labels,
            seed=self.seed,
            batch_size=p.batch_size,
            n_mc=p.n_mc,
            ridge_lambda=p.selection_ridge_lambda,
            exploration_floor=p.exploration_floor,
            initial_uniform_tasks=p.initial_uniform_tasks,
        )
        self.phase = SELECTION
        self.frozen_ranking: tuple[int, ...] = ()
        self._finalist_order: tuple[int, ...] = ()
        self._challenger_order: tuple[int, ...] = ()

    def train(self, observations: Sequence[Observation]) -> None:
        """Fit selection on the first ``transition_after_observations`` outcomes; freeze after."""
        outcomes = list(self.iter_outcomes(observations))
        cutoff = self.params.transition_after_observations
        self._reset()
        self.selection.fit(outcomes[:cutoff])
        self.metadata = ModelMetadata(n_training_samples=self.selection.metadata.n_training_samples)
        if len(outcomes) >= cutoff:
            self._freeze_ranking()

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        if self.phase == SELECTION:
            return self.selection.compute_treatment_probs(processed_covariates)
        s = self.params.selected_count
        probabilities = dict.fromkeys(self.pair_ids, 0.0)
        finalists = self.frozen_ranking[:s]
        challengers = self.frozen_ranking[s : s + self.params.challenger_count]
        for left, right in combinations(finalists, 2):
            probabilities[_pair_id(left, right)] = 1 / self.params.batch_size
        for finalist in finalists:
            for challenger in challengers:
                probabilities[_pair_id(finalist, challenger)] = 1 / (s * self.params.batch_size)
        return probabilities

    def assign_treatment(self, covariates: Covariates) -> DiscreteAssignment:
        if self.phase == EVALUATION:
            msg = "Evaluation assignment requires the participant's assignment index"
            raise RuntimeError(msg)
        self.last_assignment_probs = self.compute_treatment_probs(covariates)
        return DiscreteAssignment(self._sample_batch(self.selection.probabilities, self._rng))

    def assign_treatment_at(
        self, covariates: Covariates, assignment_index: int
    ) -> DiscreteAssignment:
        if assignment_index < 0:
            msg = f"assignment_index must be non-negative, got {assignment_index}"
            raise ValueError(msg)
        if self.phase == SELECTION:
            return self.assign_treatment(covariates)
        s = self.params.selected_count
        pair_ids = self._evaluation_pair_ids(assignment_index)
        internal = s * (s - 1) // 2
        self.last_assignment_probs = self.compute_treatment_probs(covariates)
        return DiscreteAssignment(
            encode_batch_assignment(
                BTBatchAssignment(
                    pair_ids=pair_ids,
                    nominal_probabilities=(1.0,) * internal + (1 / s,) * s,
                    conditional_probabilities=(1.0,) * len(pair_ids),
                )
            )
        )

    @property
    def allows_uniform_fallback(self) -> bool:
        """Only during selection: the evaluation schedule is not uniform."""
        return self.phase == SELECTION

    def _freeze_ranking(self) -> None:
        theta, _ = fit_bt_laplace(
            self.selection.wins, ridge_lambda=self.params.ranking_ridge_lambda
        )
        s, c = self.params.selected_count, self.params.challenger_count
        self.frozen_ranking = tuple(int(i) for i in np.argsort(-theta, kind="stable"))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed % 2**64, FINALIST_STREAM]))
        finalists = np.asarray(self.frozen_ranking[:s], dtype=int)
        challengers = np.asarray(self.frozen_ranking[s : s + c], dtype=int)
        self._finalist_order = tuple(int(i) for i in rng.permutation(finalists))
        self._challenger_order = tuple(int(i) for i in rng.permutation(challengers))
        self.phase = EVALUATION

    def _evaluation_pair_ids(self, assignment_index: int) -> tuple[str, ...]:
        s = self.params.selected_count
        internal = tuple(_pair_id(a, b) for a, b in combinations(self.frozen_ranking[:s], 2))
        block, position = divmod(assignment_index, s)
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed % 2**64, EVALUATION_STREAM, block])
        )
        shift = int(rng.permutation(s)[position])
        crossing = tuple(
            _pair_id(finalist, self._challenger_order[(index + shift) % s])
            for index, finalist in enumerate(self._finalist_order)
        )
        return internal + crossing

    def _get_state(self) -> dict[str, Any]:
        return {
            "selection": self.selection._get_state(),
            "selection_samples": self.selection.metadata.n_training_samples,
            "phase": self.phase,
            "frozen_ranking": list(self.frozen_ranking),
            "finalist_order": list(self._finalist_order),
            "challenger_order": list(self._challenger_order),
        }

    def _set_state(self, state: dict[str, Any]) -> None:
        self.selection._set_state(state["selection"])
        self.selection.metadata.n_training_samples = int(state["selection_samples"])
        if state["phase"] not in (SELECTION, EVALUATION):
            msg = f"Unknown phase {state['phase']!r}"
            raise ValueError(msg)
        self.phase = state["phase"]
        self.frozen_ranking = tuple(int(i) for i in state["frozen_ranking"])
        self._finalist_order = tuple(int(i) for i in state["finalist_order"])
        self._challenger_order = tuple(int(i) for i in state["challenger_order"])

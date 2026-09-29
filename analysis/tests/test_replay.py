"""Tests for analysis.replay — outcome-adaptive replay and ParticipantData integration."""

from __future__ import annotations

import numpy as np
from analysis.data import ParticipantData
from analysis.replay import ReplicationResult, replay, run_replication
from designate.config.schema import (
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NumericCovariate,
)
from designate.models import ModelType


def _ts_config() -> ExperimentConfig:
    """Thompson Sampling config for testing outcome-adaptive replay."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="ts-test"),
        covariates={"x": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.THOMPSON_SAMPLING,
            hyperparameters={
                "prior_alpha": 1.0,
                "prior_beta": 1.0,
                "outcome_min": 0.0,
                "outcome_max": 1.0,
            },
            seed=42,
        ),
    )


def _bwd_config() -> ExperimentConfig:
    """BWD config for testing assignment-time replay."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="bwd-test"),
        covariates={"x": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.BWD,
            seed=42,
        ),
    )


def _fixed_config() -> ExperimentConfig:
    """Fixed probability config for testing static replay."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="fixed-test"),
        covariates={"x": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY,
        ),
    )


class TestRunReplicationOutcomeAdaptive:
    """Thompson Sampling should adapt when responses are provided."""

    def test_ts_adapts_with_responses(self):
        """TS model probabilities should shift as outcomes are observed."""
        config = _ts_config()
        # 20 participants, all with response=1.0 when assigned "A"
        covariates = [{"x": float(i)} for i in range(20)]
        responses = [1.0] * 20
        participants = ParticipantData.from_covariates(covariates, responses=responses)

        result = run_replication(config, participants, seed=42)
        assert isinstance(result, ReplicationResult)

        # With many observations of response=1.0, later participants should
        # see shifted probabilities (not uniform 0.5/0.5)
        late_probs = result.probs[15:, :]
        # At least some probabilities should differ from 0.5
        assert not np.allclose(late_probs, 0.5, atol=0.05)

    def test_ts_stays_at_prior_without_responses(self):
        """Without responses, TS stays at prior (uniform) throughout."""
        config = _ts_config()
        covariates = [{"x": float(i)} for i in range(10)]
        participants = ParticipantData.from_covariates(covariates)

        result = run_replication(config, participants, seed=42)

        # All probabilities should be approximately 0.5 (prior)
        assert np.allclose(result.probs, 0.5, atol=0.05)


class TestRunReplicationBWD:
    """BWD replay should work as before — responses are ignored."""

    def test_bwd_ignores_responses(self):
        """BWD replay should not crash or behave differently with responses."""
        config = _bwd_config()
        covariates = [{"x": float(i)} for i in range(10)]
        # Provide responses (should be ignored for BWD)
        responses = [1.0] * 10
        participants = ParticipantData.from_covariates(covariates, responses=responses)

        result = run_replication(config, participants, seed=42)
        assert len(result.assignments) == 10
        assert all(a in ("A", "B") for a in result.assignments)

    def test_bwd_works_without_responses(self):
        """BWD works normally without responses."""
        config = _bwd_config()
        covariates = [{"x": float(i)} for i in range(10)]
        participants = ParticipantData.from_covariates(covariates)

        result = run_replication(config, participants, seed=42)
        assert len(result.assignments) == 10


class TestRunReplicationStatic:
    """Fixed probability replay should produce uniform probabilities."""

    def test_fixed_uniform(self):
        config = _fixed_config()
        covariates = [{"x": float(i)} for i in range(5)]
        participants = ParticipantData.from_covariates(covariates)

        result = run_replication(config, participants, seed=42)
        assert np.allclose(result.probs, 0.5)


def test_replay_pairwise_model_uses_pair_labels():
    """Regression: DTS pair labels matched no column, so replay returned all zeros."""
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="dts"),
        covariates={"x": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B", "C"]),
        model=ModelConfig(type=ModelType.DOUBLE_THOMPSON_SAMPLING, hyperparameters={"n_mc": 50}),
    )
    participants = ParticipantData.from_covariates([{"x": float(i)} for i in range(5)])
    result = replay(config, participants, n_replications=3)
    assert result.treatment_labels == ["A,B", "A,C", "B,C"]
    np.testing.assert_allclose(result.marginal_probs.sum(axis=1), 1.0)
    assert result.assignment_counts.sum() == 5 * 3

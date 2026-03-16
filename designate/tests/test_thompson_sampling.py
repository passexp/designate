"""Tests for the Thompson Sampling model."""

from __future__ import annotations

import numpy as np
import pytest
from designate.models.thompson_sampling import ThompsonSamplingModel

# ── Construction ──


def test_init_with_labels():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"])
    assert m.treatment_labels == ["A", "B"]
    assert m.alphas == {"A": 1.0, "B": 1.0}


def test_init_without_labels():
    m = ThompsonSamplingModel()
    assert m.treatment_labels == []
    assert not m.is_trained()


# ── Training ──


def test_train_binary():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=42)
    m.train(
        covariates=np.empty((0, 0)),
        treatments=["A", "B", "A", "B", "A", "B"],
        responses=[1, 0, 1, 0, 1, 0],
    )
    assert m.is_trained()
    # A should have higher alpha (more successes)
    assert m.alphas["A"] > m.alphas["B"]
    assert m.betas["A"] < m.betas["B"]


def test_train_infers_labels():
    m = ThompsonSamplingModel(seed=42)
    m.train(
        covariates=np.empty((0, 0)),
        treatments=["X", "Y", "Z"],
        responses=[1, 0, 1],
    )
    assert m.treatment_labels == ["X", "Y", "Z"]


def test_train_no_responses_raises():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"])
    with pytest.raises(ValueError, match="requires response data"):
        m.train(covariates=np.empty((0, 0)), treatments=["A", "B"])


def test_train_length_mismatch_raises():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"])
    with pytest.raises(ValueError, match="length mismatch"):
        m.train(covariates=np.empty((0, 0)), treatments=["A", "B"], responses=[1])


# ── Rescaling ──


def test_continuous_rescaling():
    m = ThompsonSamplingModel(
        treatment_labels=["A", "B"],
        outcome_min=0.0,
        outcome_max=10.0,
        seed=42,
    )
    m.train(
        covariates=np.empty((0, 0)),
        treatments=["A", "A", "B", "B"],
        responses=[8.0, 9.0, 2.0, 1.0],
    )
    # A should be favoured (higher rescaled outcomes)
    assert m.alphas["A"] > m.alphas["B"]


# ── Inference ──


def test_compute_probs_sums_to_one():
    m = ThompsonSamplingModel(treatment_labels=["A", "B", "C"], seed=42)
    m.train(
        covariates=np.empty((0, 0)),
        treatments=["A", "B", "C", "A", "B", "C"],
        responses=[1, 0, 0, 1, 0, 1],
    )
    probs = m.compute_treatment_probs(np.empty(0))
    assert len(probs) == 3
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_compute_probs_untrained_raises():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"])
    with pytest.raises(ValueError, match="trained"):
        m.compute_treatment_probs(np.empty(0))


def test_dominant_arm_gets_higher_prob():
    rng = np.random.default_rng(0)
    treatments = ["A", "B"] * 100
    responses = [float(t == "A" or rng.random() < 0.1) for t in treatments]

    m = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=0)
    m.train(covariates=np.empty((0, 0)), treatments=treatments, responses=responses)
    probs = m.compute_treatment_probs(np.empty(0))
    assert probs["A"] > probs["B"]


# ── Serialization ──


def test_to_dict_from_dict_roundtrip():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=42)
    m.train(covariates=np.empty((0, 0)), treatments=["A", "B"] * 5, responses=[1.0, 0.0] * 5)

    d = m.to_dict()
    m2 = ThompsonSamplingModel.from_dict(d)

    assert m2.alphas == m.alphas
    assert m2.betas == m.betas
    assert m2.treatment_labels == m.treatment_labels


def test_to_dict_is_json_compatible():
    import json

    m = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=42)
    m.train(covariates=np.empty((0, 0)), treatments=["A", "B"], responses=[1, 0])
    d = m.to_dict()
    # Should roundtrip through JSON without error
    restored = json.loads(json.dumps(d))
    m2 = ThompsonSamplingModel.from_dict(restored)
    assert m2.alphas == m.alphas


# ── Partial fit ──


def test_partial_fit_single_observation():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=42)
    m.partial_fit(np.empty(0), "A", response=1)
    assert m.is_trained()
    assert m.alphas["A"] == pytest.approx(2.0)  # prior 1.0 + 1.0
    assert m.betas["A"] == pytest.approx(1.0)  # prior 1.0 + 0.0


def test_partial_fit_multiple_observations():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=42)
    for _ in range(5):
        m.partial_fit(np.empty(0), "A", response=1)
        m.partial_fit(np.empty(0), "B", response=0)
    assert m.alphas["A"] == pytest.approx(6.0)
    assert m.betas["B"] == pytest.approx(6.0)
    assert m.metadata.n_training_samples == 10


def test_partial_fit_requires_response():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"])
    with pytest.raises(ValueError, match="requires a response"):
        m.partial_fit(np.empty(0), "A")


def test_partial_fit_discovers_new_arm():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=42)
    m.partial_fit(np.empty(0), "C", response=1)
    assert "C" in m.treatment_labels
    assert "C" in m.alphas


def test_partial_fit_inits_from_scratch():
    m = ThompsonSamplingModel(seed=42)
    m.partial_fit(np.empty(0), "X", response=1)
    assert m.treatment_labels == ["X"]
    assert m.is_trained()


# ── Metadata ──


def test_metadata_after_training():
    m = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=42)
    m.train(covariates=np.empty((0, 0)), treatments=["A", "B"], responses=[1, 0])
    meta = m.get_metadata()
    assert meta.model_type == "ThompsonSampling"
    assert meta.n_training_samples == 2
    assert meta.treatment_labels == ["A", "B"]


# ── Registry ──


def test_registry_lookup():
    from designate.models import ModelType, get_model_class

    cls = get_model_class(ModelType.THOMPSON_SAMPLING)
    assert cls is ThompsonSamplingModel

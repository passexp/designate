"""Tests for the Linear Thompson Sampling model."""

from __future__ import annotations

import json

import numpy as np
import pytest
from designate.models.linear_thompson_sampling import LinearThompsonSamplingModel

# ── Construction ──


def test_init_with_labels_and_dim():
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=3, seed=42)
    assert m.treatment_labels == ["A", "B"]
    assert m.D == 3
    assert "A" in m._B and "B" in m._B
    assert m._B["A"].shape == (4, 4)  # D+1 for intercept


def test_init_without_labels():
    m = LinearThompsonSamplingModel()
    assert m.treatment_labels == []
    assert not m.is_trained()


def test_init_no_intercept():
    m = LinearThompsonSamplingModel(treatment_labels=["A"], D=2, intercept=False, seed=0)
    assert m._B["A"].shape == (2, 2)


# ── Training ──


def _make_training_data(n=50, seed=0):
    """Generate training data with 2 covariates and 2 treatments.

    Arm A is better when x1 > 0; arm B is better when x1 < 0.
    """
    rng = np.random.default_rng(seed)
    covariates = {"x1": [], "x2": []}
    treatments = []
    responses = []
    for _ in range(n):
        x1 = rng.standard_normal()
        x2 = rng.standard_normal()
        arm = rng.choice(["A", "B"])
        # True reward: A -> 0.5 + 0.3*x1, B -> 0.5 - 0.3*x1
        if arm == "A":
            r = 0.5 + 0.3 * x1 + 0.05 * rng.standard_normal()
        else:
            r = 0.5 - 0.3 * x1 + 0.05 * rng.standard_normal()
        covariates["x1"].append(x1)
        covariates["x2"].append(x2)
        treatments.append(arm)
        responses.append(float(np.clip(r, 0, 1)))
    return covariates, treatments, responses


def test_train_basic():
    covariates, treatments, responses = _make_training_data()
    m = LinearThompsonSamplingModel(seed=42)
    m.train(covariates=covariates, treatments=treatments, responses=responses)
    assert m.is_trained()
    assert m.treatment_labels == ["A", "B"]
    assert m.D == 2
    assert m.feature_names == ["x1", "x2"]
    assert m._B["A"].shape == (3, 3)  # 2 + intercept


def test_train_infers_labels():
    covariates, treatments, responses = _make_training_data(n=10)
    m = LinearThompsonSamplingModel(seed=42)
    m.train(covariates=covariates, treatments=treatments, responses=responses)
    assert set(m.treatment_labels) == {"A", "B"}


def test_train_no_responses_raises():
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=2)
    with pytest.raises(ValueError, match="requires response data"):
        m.train(covariates={"x1": [1.0], "x2": [2.0]}, treatments=["A"])


def test_train_length_mismatch_raises():
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=1)
    with pytest.raises(ValueError, match="length mismatch"):
        m.train(covariates={"x1": [1.0, 2.0]}, treatments=["A", "B"], responses=[1.0])


# ── Rescaling ──


def test_continuous_rescaling():
    m = LinearThompsonSamplingModel(
        treatment_labels=["A", "B"],
        D=1,
        outcome_min=0.0,
        outcome_max=10.0,
        seed=42,
    )
    covs = {"x": [1.0, 1.0, 1.0, 1.0]}
    m.train(
        covariates=covs,
        treatments=["A", "A", "B", "B"],
        responses=[8.0, 9.0, 2.0, 1.0],
    )
    probs = m.compute_treatment_probs({"x": 1.0})
    # A should be favoured (higher outcomes)
    assert probs["A"] > probs["B"]


# ── Inference ──


def test_compute_probs_sums_to_one():
    covariates, treatments, responses = _make_training_data()
    m = LinearThompsonSamplingModel(seed=42)
    m.train(covariates=covariates, treatments=treatments, responses=responses)
    probs = m.compute_treatment_probs({"x1": 0.5, "x2": -0.3})
    assert len(probs) == 2
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_compute_probs_untrained_raises():
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=2)
    with pytest.raises(ValueError, match="trained"):
        m.compute_treatment_probs({"x1": 0.0, "x2": 0.0})


def test_contextual_probabilities_differ():
    """Different covariates should produce different treatment probabilities."""
    covariates, treatments, responses = _make_training_data(n=200, seed=0)
    m = LinearThompsonSamplingModel(seed=42)
    m.train(covariates=covariates, treatments=treatments, responses=responses)

    # x1 > 0 favours A; x1 < 0 favours B
    probs_pos = m.compute_treatment_probs({"x1": 2.0, "x2": 0.0})
    probs_neg = m.compute_treatment_probs({"x1": -2.0, "x2": 0.0})

    assert probs_pos["A"] > probs_neg["A"]
    assert probs_neg["B"] > probs_pos["B"]


def test_dominant_arm_gets_higher_prob():
    """With a strong signal, the better arm should get higher probability."""
    rng = np.random.default_rng(0)
    n = 200
    covariates = {"x1": [float(rng.standard_normal()) for _ in range(n)]}
    treatments = ["A", "B"] * (n // 2)
    # A is always better
    responses = [0.9 if t == "A" else 0.1 for t in treatments]

    m = LinearThompsonSamplingModel(seed=0)
    m.train(covariates=covariates, treatments=treatments, responses=responses)
    probs = m.compute_treatment_probs({"x1": 0.0})
    assert probs["A"] > probs["B"]


def test_single_arm():
    m = LinearThompsonSamplingModel(treatment_labels=["A"], D=1, seed=42)
    m.partial_fit({"x": 1.0}, "A", response=0.5)
    probs = m.compute_treatment_probs({"x": 1.0})
    assert probs == {"A": 1.0}


# ── Serialization ──


def test_to_dict_from_dict_roundtrip():
    covariates, treatments, responses = _make_training_data(n=20)
    m = LinearThompsonSamplingModel(seed=42)
    m.train(covariates=covariates, treatments=treatments, responses=responses)

    d = m.to_dict()
    m2 = LinearThompsonSamplingModel.from_dict(d)

    assert m2.treatment_labels == m.treatment_labels
    assert m2.D == m.D
    assert m2.feature_names == m.feature_names
    assert m2.t == m.t
    for arm in m.treatment_labels:
        np.testing.assert_array_almost_equal(m2._B[arm], m._B[arm])
        np.testing.assert_array_almost_equal(m2._f[arm], m._f[arm])


def test_to_dict_is_json_compatible():
    covariates, treatments, responses = _make_training_data(n=10)
    m = LinearThompsonSamplingModel(seed=42)
    m.train(covariates=covariates, treatments=treatments, responses=responses)
    d = m.to_dict()
    restored = json.loads(json.dumps(d))
    m2 = LinearThompsonSamplingModel.from_dict(restored)
    assert m2.D == m.D
    assert m2.treatment_labels == m.treatment_labels


def test_from_dict_wrong_class_raises():
    with pytest.raises(ValueError, match="Cannot deserialize"):
        LinearThompsonSamplingModel.from_dict({"class": "WrongModel"})


# ── Partial fit ──


def test_partial_fit_single_observation():
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=1, seed=42)
    m.partial_fit({"x": 1.0}, "A", response=0.8)
    assert m.is_trained()
    assert m.t == 1


def test_partial_fit_multiple_observations():
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=1, seed=42)
    for _ in range(5):
        m.partial_fit({"x": 1.0}, "A", response=0.9)
        m.partial_fit({"x": -1.0}, "B", response=0.1)
    assert m.t == 10
    assert m.metadata.n_training_samples == 10


def test_partial_fit_requires_response():
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=1)
    with pytest.raises(ValueError, match="requires a response"):
        m.partial_fit({"x": 1.0}, "A")


def test_partial_fit_discovers_new_arm():
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=1, seed=42)
    m.partial_fit({"x": 1.0}, "C", response=0.5)
    assert "C" in m.treatment_labels
    assert "C" in m._B


def test_partial_fit_inits_from_scratch():
    m = LinearThompsonSamplingModel(seed=42)
    m.partial_fit({"x": 1.0}, "X", response=0.5)
    assert m.treatment_labels == ["X"]
    assert m.D == 1
    assert m.is_trained()


# ── Covariate handling ──


def test_feature_names_captured():
    m = LinearThompsonSamplingModel(seed=42)
    m.partial_fit({"beta": 1.0, "alpha": 2.0}, "A", response=0.5)
    # Sorted alphabetically
    assert m.feature_names == ["alpha", "beta"]


def test_covariate_mismatch_raises():
    m = LinearThompsonSamplingModel(seed=42)
    m.partial_fit({"x1": 1.0, "x2": 2.0}, "A", response=0.5)
    with pytest.raises(ValueError, match="Covariate keys mismatch"):
        m.partial_fit({"x1": 1.0, "x3": 3.0}, "A", response=0.5)


def test_intercept_adds_dimension():
    m = LinearThompsonSamplingModel(treatment_labels=["A"], D=2, intercept=True, seed=42)
    assert m._effective_dim() == 3
    assert m._B["A"].shape == (3, 3)


def test_no_intercept_dimension():
    m = LinearThompsonSamplingModel(treatment_labels=["A"], D=2, intercept=False, seed=42)
    assert m._effective_dim() == 2
    assert m._B["A"].shape == (2, 2)


# ── Cholesky cache ──


def test_cholesky_cache_matches_B():
    """Cached Cholesky factor L should satisfy L L^T ≈ B after many updates."""
    rng = np.random.default_rng(7)
    m = LinearThompsonSamplingModel(treatment_labels=["A", "B"], D=3, seed=42)
    for _ in range(100):
        covs = {
            "x1": float(rng.standard_normal()),
            "x2": float(rng.standard_normal()),
            "x3": float(rng.standard_normal()),
        }
        arm = rng.choice(["A", "B"])
        m.partial_fit(covs, arm, response=float(rng.random()))

    for arm in m.treatment_labels:
        reconstructed = m._L[arm] @ m._L[arm].T
        np.testing.assert_allclose(reconstructed, m._B[arm], atol=1e-10)


def test_incremental_matches_from_scratch():
    """Online partial_fit should produce identical state to batch train on the same data."""
    rng = np.random.default_rng(99)
    n = 80
    covariates_batch = {
        "x1": [float(rng.standard_normal()) for _ in range(n)],
        "x2": [float(rng.standard_normal()) for _ in range(n)],
    }
    treatments = [rng.choice(["A", "B", "C"]) for _ in range(n)]
    responses = [float(rng.random()) for _ in range(n)]

    # Model 1: batch train (internally replays via partial_fit from a fresh state)
    m_batch = LinearThompsonSamplingModel(seed=42)
    m_batch.train(covariates=covariates_batch, treatments=treatments, responses=responses)

    # Model 2: incremental partial_fit one observation at a time
    m_online = LinearThompsonSamplingModel(seed=42)
    for i in range(n):
        cov_i = {k: covariates_batch[k][i] for k in covariates_batch}
        m_online.partial_fit(cov_i, treatments[i], responses[i])

    # Per-arm state must be identical (label order may differ due to
    # sorted-set in train vs encounter-order in partial_fit)
    assert set(m_batch.treatment_labels) == set(m_online.treatment_labels)
    for arm in m_batch.treatment_labels:
        np.testing.assert_allclose(m_batch._B[arm], m_online._B[arm], atol=1e-12)
        np.testing.assert_allclose(m_batch._f[arm], m_online._f[arm], atol=1e-12)
        np.testing.assert_allclose(m_batch._L[arm], m_online._L[arm], atol=1e-12)


# ── Metadata ──


def test_metadata_after_training():
    covariates, treatments, responses = _make_training_data(n=10)
    m = LinearThompsonSamplingModel(seed=42)
    m.train(covariates=covariates, treatments=treatments, responses=responses)
    meta = m.get_metadata()
    assert meta.model_type == "LinearThompsonSampling"
    assert meta.n_training_samples == 10
    assert meta.n_features == 2
    assert meta.feature_names == ["x1", "x2"]


# ── Registry ──


def test_registry_lookup():
    from designate.models import ModelType, get_model_class

    cls = get_model_class(ModelType.LINEAR_THOMPSON_SAMPLING)
    assert cls is LinearThompsonSamplingModel


def test_model_from_dict_dispatch():
    from designate.models import model_from_dict

    covariates, treatments, responses = _make_training_data(n=10)
    m = LinearThompsonSamplingModel(seed=42)
    m.train(covariates=covariates, treatments=treatments, responses=responses)
    d = m.to_dict()
    m2 = model_from_dict(d)
    assert isinstance(m2, LinearThompsonSamplingModel)
    assert m2.treatment_labels == m.treatment_labels

from typing import Any

import numpy as np
import pytest

from onorm import Normalizer


def test_instantiate():
    """Test that abstract Normalizer class cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Normalizer()  # ty: ignore[abstract-class-instantiation]  (the point of the test)


def test_normalizer_init_called():
    """Test that Normalizer.__init__ is called when creating concrete instances."""

    class ConcreteNormalizer(Normalizer):
        """Minimal concrete implementation for testing."""

        def __init__(self, n_dim):
            super().__init__()  # Explicitly call base class __init__
            self.n_dim = n_dim

        def partial_fit(self, x: np.ndarray) -> None:
            pass

        def transform(self, x: np.ndarray) -> np.ndarray:
            return x

        def reset(self) -> None:
            pass

        def to_dict(self) -> dict[str, Any]:
            return {
                "version": "1.0",
                "class": "ConcreteNormalizer",
                "config": {"n_dim": self.n_dim},
                "state": {},
            }

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "ConcreteNormalizer":
            return cls(n_dim=data["config"]["n_dim"])

    # Create instance - this should call Normalizer.__init__
    normalizer = ConcreteNormalizer(n_dim=3)
    assert normalizer.n_dim == 3


@pytest.mark.parametrize(
    "make",
    [
        lambda: __import__("onorm").StandardScaler(n_dim=2),
        lambda: __import__("onorm").MinMaxScaler(n_dim=2),
        lambda: __import__("onorm").Winsorizer(n_dim=2, clip_q=(0.1, 0.9)),
        lambda: __import__("onorm").QuantileTransformer(n_dim=2),
        lambda: __import__("onorm").MultivariateNormalizer(n_dim=2),
        lambda: __import__("onorm").FeatureHasher(n_dim=2, n_features_out=4, categorical=[1]),
        lambda: __import__("onorm").Pipeline(
            [__import__("onorm").Winsorizer(n_dim=2), __import__("onorm").StandardScaler(n_dim=2)]
        ),
    ],
)
def test_every_normalizer_roundtrips_through_the_registry(make):
    from onorm import normalizer_from_dict

    norm = make()
    rng = np.random.default_rng(0)
    for _ in range(30):
        norm.partial_fit(np.abs(rng.normal(size=2)).round(2))
    restored = normalizer_from_dict(norm.to_dict())
    x = np.array([0.3, 1.0])
    np.testing.assert_allclose(restored.transform(x), norm.transform(x))
    assert type(restored).from_json(norm.to_json()).to_dict() == norm.to_dict()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_input_never_corrupts_state(bad):
    from onorm import MinMaxScaler, MultivariateNormalizer, StandardScaler

    for norm in (StandardScaler(n_dim=2), MinMaxScaler(n_dim=2), MultivariateNormalizer(n_dim=2)):
        norm.partial_fit(np.array([1.0, 2.0]))
        before = norm.to_dict()
        with pytest.raises(ValueError, match="non-finite"):
            norm.partial_fit(np.array([bad, 1.0]))
        assert norm.to_dict() == before


def test_unknown_class_rejected():
    from onorm import normalizer_from_dict

    with pytest.raises(ValueError, match="Unknown normalizer class"):
        normalizer_from_dict({"class": "Nope"})
    with pytest.raises(ValueError, match="Unknown normalizer class"):
        normalizer_from_dict({"class": "Normalizer"})


def test_standard_scaler_without_std_centers_from_the_first_observation():
    from onorm import StandardScaler

    s = StandardScaler(n_dim=1, with_std=False)
    assert s.partial_fit_transform(np.array([3.0]))[0] == 0.0
    assert s.partial_fit_transform(np.array([5.0]))[0] == pytest.approx(1.0)


def test_winsorizer_validates_clip_q():
    from onorm import Winsorizer

    with pytest.raises(ValueError, match="clip_q"):
        Winsorizer(n_dim=1, clip_q=(0.9, 0.1))


def test_pipeline_checks_stage_widths():
    from onorm import OneHotEncoder, Pipeline, StandardScaler

    Pipeline([OneHotEncoder(3), StandardScaler(n_dim=3)])
    with pytest.raises(ValueError, match="stage 1"):
        Pipeline([OneHotEncoder(3), StandardScaler(n_dim=1)])

import hashlib
import struct

import numpy as np

from .normalization_base import StatelessTransform


class FeatureHasher(StatelessTransform):
    """
    Stateless feature hasher that maps categorical or mixed-type features to a
    fixed-dimensional numeric vector using the hashing trick.

    This is analogous to scikit-learn's HashingVectorizer / FeatureHasher but
    designed for onorm's streaming API. Since it requires no fitted state, it uses
    constant memory and works immediately without any training data.

    The hashing trick maps each (feature_index, feature_value) pair to a position
    in the output vector using a hash function, with a random sign flip to maintain
    unbiasedness (the "signed" hashing trick). Multiple features may collide in the
    same bucket, but in expectation the inner products between hashed vectors are
    preserved.

    Parameters
    ----------
    n_dim : int
        Number of input features. Each element of the input array is treated as
        a separate feature.
    n_features_out : int, default=256
        Dimensionality of the output hash space. Larger values reduce collision
        probability but increase memory per observation.
    categorical : list[int] | None, default=None
        Indices of features to treat as categorical. Categorical features are
        hashed by their (rounded) integer value. Non-categorical features are
        multiplied by their numeric value after hashing to the output bucket.
        If None, all features are treated as numeric.
    seed : int, default=0
        Random seed for the hash function (determines sign flips and bucket
        assignments).

    Examples
    --------
    ```{python}
    from onorm import FeatureHasher
    import numpy as np

    # Hash 5-dimensional input to 16-dimensional output
    hasher = FeatureHasher(n_dim=5, n_features_out=16)
    x = np.array([1.0, 2.5, 0.0, -1.3, 4.0])
    x_hashed = hasher.transform(x)
    assert x_hashed.shape == (16,)

    # With categorical features (indices 0 and 3)
    hasher = FeatureHasher(n_dim=5, n_features_out=32, categorical=[0, 3])
    x = np.array([2.0, 1.5, 0.0, 1.0, 3.0])
    x_hashed = hasher.transform(x)
    ```

    Notes
    -----
    - ``partial_fit`` only validates input; the hasher is stateless.
    - For categorical features, the hash key is ``(feature_index, int(value))``
      and the contribution is ±1. For numeric features, the hash key is
      ``feature_index`` and the contribution is ``±value``.
    - The sign flip ensures that ``E[hash(a)^T hash(b)] = a^T b`` (unbiasedness).

    References
    ----------
    Weinberger et al. (2009), "Feature Hashing for Large Scale Multitask Learning"
    """

    _config_fields = ("n_dim", "n_features_out", "categorical", "seed")

    def __init__(
        self,
        n_dim: int,
        n_features_out: int = 256,
        categorical: list[int] | None = None,
        seed: int = 0,
    ) -> None:
        self.n_dim = n_dim
        self.n_features_out = n_features_out
        self.categorical = sorted(set(categorical)) if categorical is not None else []
        self.seed = seed
        # Numeric features hash only their index, so their buckets are fixed.
        self._numeric_buckets = {
            i: self._hash_pair((i,)) for i in range(n_dim) if i not in self.categorical
        }

    @property
    def n_out(self) -> int:
        return self.n_features_out

    def output_names(self, input_names: list[str], prefix: str = "") -> list[str]:
        """``{input}#i`` for a single input, else ``hash#i``."""
        stem = input_names[0] if len(input_names) == 1 else "hash"
        return [f"{stem}#{i}" for i in range(self.n_features_out)]

    def _hash_pair(self, key: tuple[int, ...]) -> tuple[int, int]:
        """Hash a key to a (bucket, sign) pair.

        Uses a deterministic hash (SHA-256) that is independent of
        PYTHONHASHSEED, ensuring consistent results across processes.

        Parameters
        ----------
        key : tuple[int, ...]
            Hashable key identifying a feature (or feature-value pair).

        Returns
        -------
        tuple[int, int]
            (bucket_index, sign) where sign is +1 or -1.
        """
        packed = struct.pack(f">{len(key) + 1}q", *key, self.seed)
        h = int.from_bytes(hashlib.sha256(packed).digest()[:8], "big")
        bucket = h % self.n_features_out
        sign = 1 if (h // self.n_features_out) % 2 == 0 else -1
        return bucket, sign

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Hash input features to a fixed-dimensional output vector.

        Parameters
        ----------
        x : np.ndarray
            A 1-D array of shape (n_dim,) with feature values.

        Returns
        -------
        np.ndarray
            A 1-D array of shape (n_features_out,) with hashed feature values.
        """
        self._validate_input(x)
        out = np.zeros(self.n_features_out, dtype=np.float64)

        for i in range(len(x)):
            if i in self.categorical:
                # Categorical: hash (feature_index, category_value), contribute ±1
                cat_val = int(round(x[i]))
                bucket, sign = self._hash_pair((i, cat_val))
                out[bucket] += sign
            else:
                # Numeric: hash feature_index, contribute ±value
                bucket, sign = self._numeric_buckets[i]
                out[bucket] += sign * x[i]

        return out

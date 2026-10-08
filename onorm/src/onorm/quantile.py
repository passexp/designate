"""
Quantile-based normalization using TDigest for online CDF estimation.
"""

from enum import StrEnum
from typing import Any

import numpy as np
from fastdigest import TDigest

from .normalization_base import Normalizer


class TargetDistribution(StrEnum):
    """Target distribution for quantile normalization."""

    UNIFORM = "uniform"
    NORMAL = "normal"


class QuantileTransformer(Normalizer):
    r"""
    Online quantile-based normalization using marginal CDF estimation.

    Transforms features to follow a uniform distribution on [0, 1] by mapping
    each value to its empirical cumulative distribution function (CDF) value.
    Uses TDigest for efficient online quantile estimation without storing all
    historical data.

    For each feature $i$, the transformation is:

    $$x_{\text{norm},i} = F_i(x_i)$$

    where $F_i$ is the estimated cumulative distribution function for feature $i$.

    Parameters
    ----------
    n_dim : int
        Number of dimensions/features to normalize
    max_centroids : int, default=1000
        Maximum number of centroids for TDigest. Higher values increase precision
        but use more memory. Typically 100-1000 is sufficient.
    target_distribution : TargetDistribution, default=TargetDistribution.UNIFORM
        Target distribution for the transform:
        - 'uniform': Output in [0, 1] (raw CDF values)
        - 'normal': Apply inverse normal CDF to get standard normal output

    Attributes
    ----------
    digests : List[TDigest]
        List of TDigest objects for tracking marginal distributions per feature.

    Examples
    --------
    ```{python}
    from onorm import QuantileTransformer
    import numpy as np

    # Create transformer
    qt = QuantileTransformer(n_dim=3)

    # Fit on skewed data
    X = np.random.exponential(scale=2.0, size=(1000, 3))
    for x in X:
        qt.partial_fit(x)

    # Transform maps to uniform [0, 1]
    x_new = np.array([0.5, 1.0, 5.0])
    x_uniform = qt.transform(x_new.copy())  # Values close to 0, 0.4, 0.9
    ```

    Notes
    -----
    - Transforms arbitrary distributions to uniform [0, 1]
    - Robust to outliers and heavy-tailed distributions
    - TDigest provides approximate quantiles with bounded memory
    - Transformation is monotonic within each feature
    - Features are transformed independently (marginal CDFs)
    - Values outside the observed range are clipped to [0, 1]

    References
    ----------
    [Computing Extremely Accurate Quantiles Using t-Digests](https://arxiv.org/abs/1902.04023)

    See Also
    --------
    Winsorizer : For robust outlier clipping at quantiles
    StandardScaler : For Gaussian-based normalization
    """

    _config_fields = ("n_dim", "max_centroids", "target_distribution")

    def __init__(
        self,
        n_dim: int,
        max_centroids: int = 1000,
        target_distribution: TargetDistribution = TargetDistribution.UNIFORM,
    ) -> None:
        self.n_dim = n_dim
        self.max_centroids = max_centroids
        self.target_distribution = TargetDistribution(target_distribution)
        self.reset()

    def partial_fit(self, x: np.ndarray) -> None:
        """
        Update CDF estimates for each feature.

        Parameters
        ----------
        x : np.ndarray
            A 1-D array of shape (n_dim,) representing a new observation.
        """
        self._validate_input(x)
        for i, xi in enumerate(x):
            self.digests[i].update(xi.item())

    def transform(self, x: np.ndarray) -> np.ndarray:
        """
        Transform data to target distribution using estimated CDFs.

        Parameters
        ----------
        x : np.ndarray
            A 1-D array of shape (n_dim,) to transform.

        Returns
        -------
        np.ndarray
            Transformed array where each value is mapped to its CDF value.
            If target_distribution='uniform': values in [0, 1]
            If target_distribution='normal': values are standard normal

        Notes
        -----
        Values smaller than all observed data receive CDF ≈ 0.
        Values larger than all observed data receive CDF ≈ 1.
        """
        self._validate_input(x)
        if self.target_distribution == TargetDistribution.NORMAL:
            from scipy.stats import norm

        result = x.copy()
        for i in range(self.n_dim):
            if self.digests[i].n_values == 0:
                result[i] = 0.0  # No data yet — return zero
                continue
            # Get CDF value for this observation
            cdf_value = self.digests[i].cdf(x[i].item())

            # Clip to [0, 1] in case of numerical issues
            cdf_value = np.clip(cdf_value, 0.0, 1.0)

            if self.target_distribution == TargetDistribution.UNIFORM:
                result[i] = cdf_value
            else:  # normal
                # Apply inverse normal CDF (probit function)
                # Handle edge cases to avoid inf
                if cdf_value <= 0.0:
                    result[i] = -8.0  # Roughly norm.ppf(1e-15)
                elif cdf_value >= 1.0:
                    result[i] = 8.0  # Roughly norm.ppf(1 - 1e-15)
                else:
                    cdf_value = np.clip(cdf_value, 1e-15, 1 - 1e-15)
                    result[i] = norm.ppf(cdf_value)

        return result

    def reset(self) -> None:
        """
        Reset the transformer to initial state.

        Reinitializes TDigest objects for all features, clearing CDF estimates.
        """
        self.digests: list[TDigest] = [
            TDigest(max_centroids=self.max_centroids) for _ in range(self.n_dim)
        ]

    def _get_state(self) -> dict[str, Any]:
        return {"digests": [digest.to_dict() for digest in self.digests]}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.digests = [TDigest.from_dict(d) for d in state["digests"]]

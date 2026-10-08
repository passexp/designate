from typing import Any

import numpy as np
from fastdigest import TDigest

from .normalization_base import Normalizer


class Winsorizer(Normalizer):
    r"""
    Online winsorizer for robust outlier clipping using TDigest quantiles.

    Clips extreme values to specified quantiles, replacing outliers with the
    values at the quantile boundaries. Uses TDigest for efficient online
    quantile estimation without storing all historical data.

    For each feature $i$, the transformation is:

    $$x_{\text{clip},i} = \begin{cases}
    Q_{\text{lower},i} & \text{if } x_i < Q_{\text{lower},i} \\
    x_i & \text{if } Q_{\text{lower},i} \leq x_i \leq Q_{\text{upper},i} \\
    Q_{\text{upper},i} & \text{if } x_i > Q_{\text{upper},i}
    \end{cases}$$

    where $Q_{\text{lower},i}$ and $Q_{\text{upper},i}$ are the estimated quantiles.

    Parameters
    ----------
    n_dim : int
        Number of dimensions/features to normalize
    clip_q : tuple of float, default=(0.01, 0.99)
        Lower and upper quantiles for clipping, in range [0, 1].  ``(0, 1)``
        clips at the running minimum and maximum, which changes nothing.
        For example, (0.1, 0.9) clips values below the 10th quantile
        and above the 90th quantile.
    max_centroids : int, default=1000
        Maximum number of centroids for TDigest. Higher values increase precision
        but use more memory.

    Attributes
    ----------
    digests : List[TDigest]
        List of TDigest objects for tracking quantiles per feature.

    Examples
    --------
    ```{python}
    from onorm import Winsorizer
    import numpy as np
    winsorizer = Winsorizer(n_dim=3, clip_q=(0.1, 0.9))
    X = np.random.normal(size=(100, 3))
    for x in X:
        winsorizer.partial_fit(x)
    x_new = np.array([10.0, 10.0, 10.0])  # Outlier
    x_clipped = winsorizer.transform(x_new.copy())  # Clips to 90th quantile
    ```

    References
    ----------
    [Computing Extremely Accurate Quantiles Using t-Digests](https://arxiv.org/abs/1902.04023)

    Notes
    -----
    - Winsorization is robust to outliers, unlike min-max scaling
    - TDigest provides approximate quantiles with bounded memory
    - Clipping is applied independently to each feature
    """

    _config_fields = ("n_dim", "clip_q", "max_centroids")

    def __init__(
        self, n_dim: int, clip_q: tuple[float, float] = (0.01, 0.99), max_centroids: int = 1000
    ) -> None:
        lo, hi = clip_q
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError(f"clip_q must satisfy 0 <= low <= high <= 1, got {clip_q}")
        self.clip_q = (float(lo), float(hi))
        self.n_dim = n_dim
        self.max_centroids = max_centroids
        self.reset()

    def partial_fit(self, x: np.ndarray) -> None:
        """
        Update quantile estimates for each feature.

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
        Clip extreme values to learned quantile boundaries.

        Parameters
        ----------
        x : np.ndarray
            A 1-D array of shape (n_dim,) to clip.

        Returns
        -------
        np.ndarray
            Clipped array where values below the lower quantile are set to the
            lower quantile value, and values above the upper quantile are set to
            the upper quantile value.
        """
        self._validate_input(x)
        result = x.copy()
        lo, hi = self.clip_q
        for i, digest in enumerate(self.digests):
            if digest.n_values == 0:
                continue  # No data yet — return input unchanged
            result[i] = np.clip(result[i], digest.quantile(lo), digest.quantile(hi))
        return result

    def reset(self) -> None:
        """
        Reset the winsorizer to initial state.

        Reinitializes TDigest objects for all features, clearing quantile estimates.
        """
        self.digests: list[TDigest] = [
            TDigest(max_centroids=self.max_centroids) for _ in range(self.n_dim)
        ]

    def _get_state(self) -> dict[str, Any]:
        return {"digests": [digest.to_dict() for digest in self.digests]}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.digests = [TDigest.from_dict(d) for d in state["digests"]]

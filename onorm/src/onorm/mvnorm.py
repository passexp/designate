import numpy as np
from scipy.linalg import LinAlgError, cholesky, solve_triangular

from .normalization_base import Normalizer


class MultivariateNormalizer(Normalizer):
    r"""
    Online whitening: zero mean, unit variance and zero correlation.

    Tracks the mean $\hat\mu$ and covariance $\hat\Sigma$ with Welford's
    algorithm and transforms with the inverse lower Cholesky factor of a
    shrunk covariance:

    $$z = L^{-1}(x - \hat\mu), \qquad L L^\top = (1-\alpha)\hat\Sigma + \alpha\,\bar s\,I$$

    where $\bar s = \operatorname{tr}\hat\Sigma / d$.  By default
    $\alpha = d / (n + d)$: the shrinkage keeps the factor well conditioned
    while $n \le d$ or when inputs are collinear (e.g. a one-hot block,
    whose columns sum to one), and vanishes as observations accumulate.

    Parameters
    ----------
    n_dim : int
        Number of dimensions/features in the data.
    shrinkage : float | None, default=None
        Fixed shrinkage weight $\alpha \in [0, 1]$, or ``None`` for the
        adaptive $d/(n+d)$.  ``0.0`` gives exact whitening and raises
        ``ValueError`` if the covariance is singular.

    Attributes
    ----------
    n : int
        Number of observations seen so far.
    muhat : np.ndarray
        Estimated mean vector, shape (n_dim,).
    Sigmahat : np.ndarray
        Sample covariance (unshrunk), shape (n_dim, n_dim).

    Examples
    --------
    ```{python}
    from onorm import MultivariateNormalizer
    import numpy as np
    normalizer = MultivariateNormalizer(n_dim=3)
    cov = np.array([[1, 0.5, 0.3], [0.5, 1, 0.4], [0.3, 0.4, 1]])
    for x in np.random.multivariate_normal([0, 0, 0], cov, size=100):
        normalizer.partial_fit(x)
    z = normalizer.transform(np.array([1.0, 1.0, 1.0]))
    ```

    Notes
    -----
    - ``partial_fit`` is O(d²).  The Cholesky factor is recomputed lazily on
      the first ``transform`` after an update, which is O(d³).
    - Until two observations have been seen, ``transform`` returns zeros.
    - Memory is O(d²), independent of the number of observations.

    References
    ----------
    [Welford's online algorithm](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm)
    """

    _config_fields = ("n_dim", "shrinkage")
    _state_fields = ("n", "muhat", "_M")

    def __init__(self, n_dim: int, shrinkage: float | None = None) -> None:
        if shrinkage is not None and not 0.0 <= shrinkage <= 1.0:
            raise ValueError(f"shrinkage must lie in [0, 1], got {shrinkage}")
        self.n_dim = n_dim
        self.shrinkage = shrinkage
        self.reset()

    def partial_fit(self, x: np.ndarray) -> None:
        """Update the mean and covariance with one observation (Welford)."""
        self._validate_input(x)
        delta_old = x - self.muhat
        self.n += 1
        self.muhat = self.muhat + delta_old / self.n
        self._M = self._M + np.outer(delta_old, x - self.muhat)
        self._L = None

    @property
    def Sigmahat(self) -> np.ndarray:
        """Sample covariance ``M / (n - 1)`` (zeros before two observations)."""
        if self.n < 2:
            return np.zeros((self.n_dim, self.n_dim))
        return self._M / (self.n - 1)

    def _factor(self) -> np.ndarray | None:
        """Lower Cholesky factor of the shrunk covariance, or ``None`` if degenerate."""
        if self._L is None:
            sigma = self.Sigmahat
            scale = np.trace(sigma) / self.n_dim
            if scale <= np.finfo(np.float64).tiny:
                return None
            alpha = self.n_dim / (self.n + self.n_dim) if self.shrinkage is None else self.shrinkage
            shrunk = (1.0 - alpha) * sigma + alpha * scale * np.eye(self.n_dim)
            try:
                self._L = cholesky(shrunk, lower=True, check_finite=False)
            except LinAlgError as exc:
                msg = "Covariance is singular; use shrinkage > 0"
                raise ValueError(msg) from exc
        return self._L

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Whiten ``x``: ``L⁻¹(x − μ̂)``."""
        self._validate_input(x)
        if self.n < 2:
            return np.zeros(self.n_dim)
        centered = x - self.muhat
        L = self._factor()
        if L is None:
            return centered
        return solve_triangular(L, centered, lower=True, check_finite=False)

    def output_names(self, input_names: list[str], prefix: str = "") -> list[str]:
        """Whitened components mix all inputs, so they are numbered ``{prefix}[i]``."""
        return [f"{prefix or 'white'}[{i}]" for i in range(self.n_dim)]

    def reset(self) -> None:
        """Clear the mean and covariance estimates."""
        self.n = 0
        self.muhat = np.zeros(self.n_dim)
        self._M = np.zeros((self.n_dim, self.n_dim))
        self._L: np.ndarray | None = None

    def _set_state(self, state: dict) -> None:
        super()._set_state(state)
        self._L = None

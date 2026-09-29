import numpy as np

from .normalization_base import StatelessTransform


class OrdinalEncoder(StatelessTransform):
    """
    Stateless encoder that validates and optionally scales an integer category index.

    Takes a 1-D array of shape ``(1,)`` containing an integer category index in
    ``[0, n_categories)`` and returns a 1-D array of shape ``(1,)`` with the
    index as a float, optionally scaled to ``[0, 1]``.

    Since the set of categories is fixed at construction, this encoder is fully
    stateless — ``partial_fit`` is a no-op and no historical data is stored.

    Parameters
    ----------
    n_categories : int
        Number of possible categories. Used for validation and scaling.
    scale : bool, default=False
        If True, divide the index by ``(n_categories - 1)`` to normalize
        the output to ``[0, 1]``. Requires ``n_categories >= 2``.

    Examples
    --------
    ```{python}
    from onorm import OrdinalEncoder
    import numpy as np

    # Without scaling: passthrough as float
    encoder = OrdinalEncoder(n_categories=5)
    x = np.array([3.0])
    encoded = encoder.transform(x)  # array([3.0])

    # With scaling: normalized to [0, 1]
    encoder = OrdinalEncoder(n_categories=5, scale=True)
    encoded = encoder.transform(x)  # array([0.75])
    ```

    Notes
    -----
    - Input must be a 1-D array of shape ``(1,)`` with a non-negative integer value.
    - Output shape is ``(1,)``, same as input.
    - ``partial_fit`` and ``reset`` are no-ops since this encoder is stateless.
    """

    _config_fields = ("n_categories", "scale")

    def __init__(self, n_categories: int, scale: bool = False) -> None:
        if n_categories < 1:
            msg = f"n_categories must be >= 1, got {n_categories}"
            raise ValueError(msg)
        if scale and n_categories < 2:
            msg = "scale=True requires n_categories >= 2"
            raise ValueError(msg)
        self.n_dim = 1
        self.n_categories = n_categories
        self.scale = scale

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Encode an integer category index, optionally scaling to [0, 1].

        Parameters
        ----------
        x : np.ndarray
            A 1-D array of shape ``(1,)`` containing the category index.

        Returns
        -------
        np.ndarray
            A 1-D array of shape ``(1,)`` with the ordinal value.

        Raises
        ------
        ValueError
            If the index is out of range ``[0, n_categories)``.
        """
        self._validate_input(x)
        idx = int(round(x[0]))
        if idx < 0 or idx >= self.n_categories:
            msg = f"Category index {idx} out of range [0, {self.n_categories})"
            raise ValueError(msg)
        value = float(idx)
        if self.scale:
            value /= self.n_categories - 1
        return np.array([value], dtype=np.float64)

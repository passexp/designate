import numpy as np

from .normalization_base import StatelessTransform


class OneHotEncoder(StatelessTransform):
    """
    Stateless encoder that converts an integer category index to a one-hot vector.

    Takes a 1-D array of shape ``(1,)`` containing an integer category index in
    ``[0, n_categories)`` and returns a binary vector of shape ``(n_categories,)``
    with a ``1.0`` at the index position and ``0.0`` elsewhere.

    Since the set of categories is fixed at construction, this encoder is fully
    stateless — ``partial_fit`` is a no-op and no historical data is stored.

    Parameters
    ----------
    n_categories : int
        Number of possible categories. Determines the output dimension.
    categories : list[str] | None, default=None
        Optional category names, used only to name the output features.

    Examples
    --------
    ```{python}
    from onorm import OneHotEncoder
    import numpy as np

    encoder = OneHotEncoder(n_categories=4)
    x = np.array([2.0])          # category index 2
    encoded = encoder.transform(x)
    # array([0., 0., 1., 0.])
    ```

    Notes
    -----
    - Input must be a 1-D array of shape ``(1,)`` with a non-negative integer value.
    - Output shape is ``(n_categories,)``, which differs from the input shape.
    - ``partial_fit`` and ``reset`` are no-ops since this encoder is stateless.
    """

    _config_fields = ("n_categories", "categories")

    def __init__(self, n_categories: int, categories: list[str] | None = None) -> None:
        if n_categories < 1:
            msg = f"n_categories must be >= 1, got {n_categories}"
            raise ValueError(msg)
        if categories is not None and len(categories) != n_categories:
            msg = f"categories has {len(categories)} names for {n_categories} categories"
            raise ValueError(msg)
        self.n_dim = 1
        self.n_categories = n_categories
        self.categories = None if categories is None else [str(c) for c in categories]

    @property
    def n_out(self) -> int:
        return self.n_categories

    def output_names(self, input_names: list[str], prefix: str = "") -> list[str]:
        """``{input}={category}`` for each category."""
        cats = self.categories or [str(i) for i in range(self.n_categories)]
        return [f"{input_names[0]}={c}" for c in cats]

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Encode an integer category index as a one-hot vector.

        Parameters
        ----------
        x : np.ndarray
            A 1-D array of shape ``(1,)`` containing the category index.

        Returns
        -------
        np.ndarray
            A 1-D array of shape ``(n_categories,)`` with ``1.0`` at the
            category index and ``0.0`` elsewhere.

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
        out = np.zeros(self.n_categories, dtype=np.float64)
        out[idx] = 1.0
        return out

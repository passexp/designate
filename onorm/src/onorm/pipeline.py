from typing import Any

import numpy as np

from .normalization_base import Normalizer, normalizer_from_dict


class Pipeline(Normalizer):
    """
    Pipeline for chaining multiple normalizers sequentially.

    Applies a sequence of normalizers in order, where each normalizer's output
    becomes the input to the next normalizer. This allows combining different
    normalization strategies (e.g., winsorization followed by standardization).

    During partial_fit, each normalizer is fitted with the transformed output
    from the previous normalizer, ensuring that each stage learns from the
    distribution it will actually see during inference.

    Parameters
    ----------
    normalizers : List[Normalizer]
        Normalizer instances to apply in sequence.  Each stage's ``n_dim``
        must equal the previous stage's ``n_out``.
    n_dim : int | None
        Input width.  Required only for an empty (identity) pipeline.

    Attributes
    ----------
    normalizers : List[Normalizer]
        The list of normalizers in the pipeline.

    Examples
    --------
    ```{python}
    from onorm import Pipeline, Winsorizer, StandardScaler, MinMaxScaler
    import numpy as np
    # Create a pipeline: clip outliers, then standardize, then scale to [0,1]
    pipeline = Pipeline(
        [
            Winsorizer(n_dim=3, clip_q=(0.05, 0.95)),
            StandardScaler(n_dim=3),
            MinMaxScaler(n_dim=3),
        ]
    )
    X = np.random.normal(size=(100, 3))
    for x in X:
        pipeline.partial_fit(x)
    x_new = np.array([2.0, -1.0, 0.5])
    x_normalized = pipeline.transform(x_new.copy())

    # Empty pipeline (identity transformation)
    identity_pipeline = Pipeline([], n_dim=3)
    ```

    Notes
    -----
    - Order matters: Pipeline([A, B]) produces different results than Pipeline([B, A])
    - Each normalizer is fitted with the transformed output from the previous stage
    - Both fitting and transformation are applied sequentially through the chain
    - Empty pipeline returns input unchanged
    """

    def __init__(self, normalizers: list[Normalizer], n_dim: int | None = None) -> None:
        if normalizers:
            n_dim = normalizers[0].n_dim if n_dim is None else n_dim
            width = n_dim
            for i, stage in enumerate(normalizers):
                if stage.n_dim != width:
                    raise ValueError(
                        f"Pipeline stage {i} ({type(stage).__name__}) expects width "
                        f"{stage.n_dim}, but receives {width}"
                    )
                width = stage.n_out
        elif n_dim is None:
            raise ValueError("An empty Pipeline needs an explicit n_dim")
        self.normalizers = list(normalizers)
        self.n_dim = n_dim

    @property
    def n_out(self) -> int:
        return self.normalizers[-1].n_out if self.normalizers else self.n_dim

    def output_names(self, input_names: list[str], prefix: str = "") -> list[str]:
        for stage in self.normalizers:
            input_names = stage.output_names(input_names, prefix)
        return input_names

    def partial_fit(self, x: np.ndarray) -> None:
        """Fit each stage on the output of the previous (already updated) stage."""
        self.partial_fit_transform(x)

    def partial_fit_transform(self, x: np.ndarray) -> np.ndarray:
        """Fit and transform stage by stage in one pass."""
        for stage in self.normalizers:
            x = stage.partial_fit_transform(x)
        return x

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply every stage in order (returns a new array)."""
        for stage in self.normalizers:
            x = stage.transform(x)
        return x

    def reset(self) -> None:
        """Reset every stage."""
        for stage in self.normalizers:
            stage.reset()

    def _get_state(self) -> dict[str, Any]:
        return {"normalizers": [stage.to_dict() for stage in self.normalizers]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Pipeline":
        if data.get("class") != cls.__name__:
            raise ValueError(f"Cannot deserialize {data.get('class')} as {cls.__name__}")
        stages = [normalizer_from_dict(d) for d in data["state"]["normalizers"]]
        return cls(stages, n_dim=data["config"]["n_dim"])

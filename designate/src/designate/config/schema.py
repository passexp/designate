"""Pydantic models for experiment configuration.

An experiment config has three layers:

* ``raw_features`` — the *input schema*: each raw feature's kind, validation
  and default.  Nothing here transforms values; it only encodes each raw
  feature into an input feature.
* ``transforms`` / ``output`` — the *feature graph*: a DAG of named transform
  nodes, each concatenating its inputs (raw features or other transforms) and
  applying a list of steps.  ``output`` names the feature(s) that form the
  output features passed to the assignment model.
* ``treatments``, ``model``, ``outcome``, ``updates`` — what is assigned
  and how the model learns.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator

from designate._hashing import stable_id

# ── Enums ─────────────────────────────────────────────────────────────


class FeatureType(StrEnum):
    """Kind of a raw feature."""

    NUMERIC = "numeric"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    CATEGORICAL = "categorical"
    OPEN_CATEGORICAL = "open_categorical"
    VECTOR = "vector"


class OutcomeType(StrEnum):
    """Type of the experiment outcome variable."""

    BINARY = "binary"
    CONTINUOUS = "continuous"
    ORDINAL = "ordinal"


class TreatmentStructure(StrEnum):
    """Structure of the treatment space."""

    DISCRETE = "discrete"
    FACTORIAL = "factorial"
    CONTINUOUS = "continuous"


class UpdateMode(StrEnum):
    """How the runner triggers threshold-based model updates."""

    POLLING = "polling"
    RESPONSE_BARRIER = "response_barrier"


class Step(StrEnum):
    """Names of the transformation steps available in transform nodes."""

    STANDARD = "standard"
    MINMAX = "minmax"
    WINSORIZE = "winsorize"
    QUANTILE = "quantile"
    WHITEN = "whiten"
    ONEHOT = "onehot"
    ORDINAL = "ordinal"
    HASH = "hash"


# ── Raw features (input schema) ──────────────────────────────────────────


class _RawFeature(BaseModel):
    """Fields shared by every raw feature kind.

    A raw feature with a ``default`` is optional: the default is used when a
    participant omits it.  Without a default it is required.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = ""

    @property
    def width(self) -> int:
        """Number of floats this raw feature contributes to the feature graph."""
        return 1

    def resolve(self, name: str, value: Any) -> Any:
        """Return *value*, or the default when it is missing."""
        if value is None:
            default = getattr(self, "default", None)
            if default is None:
                msg = f"Missing required raw feature: {name}"
                raise ValueError(msg)
            return default
        return value

    def encode(self, name: str, value: Any) -> np.ndarray:
        """Validate a raw value and encode it as an input feature of length ``width``."""
        raise NotImplementedError


class _Bounded(_RawFeature):
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> _Bounded:
        if self.min is not None and self.max is not None and self.min > self.max:
            msg = f"min ({self.min}) must be <= max ({self.max})"
            raise ValueError(msg)
        return self

    def _check(self, name: str, value: float) -> float:
        if not np.isfinite(value):
            msg = f"Raw feature {name!r} value {value} is not finite"
            raise ValueError(msg)
        if self.min is not None and value < self.min:
            msg = f"Raw feature {name!r} value {value} is below minimum {self.min}"
            raise ValueError(msg)
        if self.max is not None and value > self.max:
            msg = f"Raw feature {name!r} value {value} is above maximum {self.max}"
            raise ValueError(msg)
        return value


class NumericFeature(_Bounded):
    """A real-valued raw feature with optional bounds."""

    type: Literal[FeatureType.NUMERIC] = FeatureType.NUMERIC
    default: float | None = None

    def encode(self, name: str, value: Any) -> np.ndarray:
        value = self.resolve(name, value)
        try:
            v = float(value)
        except (TypeError, ValueError) as exc:
            msg = f"Cannot convert raw feature {name!r} value {value!r} to float"
            raise ValueError(msg) from exc
        return np.array([self._check(name, v)])


class IntegerFeature(_Bounded):
    """An integer-valued raw feature with optional bounds."""

    type: Literal[FeatureType.INTEGER] = FeatureType.INTEGER
    default: int | None = None

    def encode(self, name: str, value: Any) -> np.ndarray:
        value = self.resolve(name, value)
        try:
            v = float(value)
        except (TypeError, ValueError) as exc:
            msg = f"Cannot convert raw feature {name!r} value {value!r} to a number"
            raise ValueError(msg) from exc
        if not v.is_integer():
            msg = f"Raw feature {name!r} value {value!r} is not an integer"
            raise ValueError(msg)
        return np.array([self._check(name, v)])


class BooleanFeature(_RawFeature):
    """A true/false raw feature, encoded as 0/1."""

    type: Literal[FeatureType.BOOLEAN] = FeatureType.BOOLEAN
    default: bool | None = None

    def encode(self, name: str, value: Any) -> np.ndarray:
        value = self.resolve(name, value)
        if not isinstance(value, bool | int | float) or value not in (0, 1):
            msg = f"Raw feature {name!r} value {value!r} is not a boolean"
            raise ValueError(msg)
        return np.array([float(value)])


class CategoricalFeature(_RawFeature):
    """A categorical raw feature whose values are known in advance.

    Each value is encoded as its index in ``values``; feed it to an
    ``onehot``, ``ordinal`` or ``hash`` step.  For a vocabulary that is not
    known in advance, use :class:`OpenCategoricalFeature`.
    """

    type: Literal[FeatureType.CATEGORICAL] = FeatureType.CATEGORICAL
    values: list[str] = Field(min_length=1)
    default: str | None = None

    @model_validator(mode="after")
    def _check_values(self) -> CategoricalFeature:
        if len(set(self.values)) != len(self.values):
            msg = f"Categorical values must be unique, got {self.values}"
            raise ValueError(msg)
        if self.default is not None and self.default not in self.values:
            msg = f"default {self.default!r} is not one of {self.values}"
            raise ValueError(msg)
        return self

    def encode(self, name: str, value: Any) -> np.ndarray:
        value = str(self.resolve(name, value))
        try:
            return np.array([float(self.values.index(value))])
        except ValueError:
            msg = (
                f"Invalid value {value!r} for categorical raw feature {name!r}; "
                f"allowed {self.values}"
            )
            raise ValueError(msg) from None


class OpenCategoricalFeature(_RawFeature):
    """A categorical raw feature with an open vocabulary.

    Any string is accepted and encoded as a stable hash id, so the only step
    that can encode it is ``hash``.
    """

    type: Literal[FeatureType.OPEN_CATEGORICAL] = FeatureType.OPEN_CATEGORICAL
    default: str | None = None

    def encode(self, name: str, value: Any) -> np.ndarray:
        return np.array([float(stable_id(str(self.resolve(name, value))))])


class VectorFeature(_RawFeature):
    """A fixed-length real vector supplied by the client (e.g. an embedding)."""

    type: Literal[FeatureType.VECTOR] = FeatureType.VECTOR
    dim: int = Field(ge=1)
    default: list[float] | None = None

    @model_validator(mode="after")
    def _check_default(self) -> VectorFeature:
        if self.default is not None and len(self.default) != self.dim:
            msg = f"default has length {len(self.default)}, expected dim={self.dim}"
            raise ValueError(msg)
        return self

    @property
    def width(self) -> int:
        return self.dim

    def encode(self, name: str, value: Any) -> np.ndarray:
        value = self.resolve(name, value)
        try:
            v = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            msg = f"Raw feature {name!r} must be a list of {self.dim} numbers"
            raise ValueError(msg) from exc
        if v.shape != (self.dim,):
            msg = f"Raw feature {name!r} must have length {self.dim}, got shape {v.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(v)):
            msg = f"Raw feature {name!r} contains non-finite values"
            raise ValueError(msg)
        return v


RawFeatureConfig = Annotated[
    NumericFeature
    | IntegerFeature
    | BooleanFeature
    | CategoricalFeature
    | OpenCategoricalFeature
    | VectorFeature,
    Field(discriminator="type"),
]


# ── Feature graph ─────────────────────────────────────────────────────


class TransformConfig(BaseModel):
    """One transform node of the feature graph.

    The node concatenates ``inputs`` (raw feature or transform names, in order) and
    applies ``steps`` in sequence.  A step is a name (``"standard"``) or a
    one-key mapping from name to parameters
    (``{"winsorize": {"clip_q": [0.01, 0.99]}}``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: list[str] = Field(min_length=1)
    steps: list[Step | dict[Step, dict[str, Any]]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_steps(self) -> TransformConfig:
        for step in self.steps:
            if isinstance(step, dict) and len(step) != 1:
                msg = f"A step mapping must have exactly one key, got {sorted(step)}"
                raise ValueError(msg)
        return self

    def parsed_steps(self) -> list[tuple[Step, dict[str, Any]]]:
        """Steps as ``(name, params)`` pairs."""
        return [
            (Step(step), {}) if isinstance(step, str) else next(iter(step.items()))
            for step in self.steps
        ]


# ── Treatments ────────────────────────────────────────────────────────


class DiscreteTreatments(BaseModel):
    """A fixed set of named arms."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure: Literal[TreatmentStructure.DISCRETE] = TreatmentStructure.DISCRETE
    labels: list[str] = Field(min_length=2)

    @model_validator(mode="after")
    def _check_unique(self) -> DiscreteTreatments:
        if len(set(self.labels)) != len(self.labels):
            msg = f"Treatment labels must be unique, got {self.labels}"
            raise ValueError(msg)
        return self


class FactorialTreatments(BaseModel):
    """Combinations of factor levels (reserved: no model supports it yet)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure: Literal[TreatmentStructure.FACTORIAL] = TreatmentStructure.FACTORIAL
    factors: dict[str, list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_levels(self) -> FactorialTreatments:
        for name, levels in self.factors.items():
            if len(levels) < 2:
                msg = f"Factor {name!r} needs at least 2 levels"
                raise ValueError(msg)
        return self


class ContinuousTreatment(BaseModel):
    """A real-valued treatment on ``[min, max]`` (reserved: no model supports it yet)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure: Literal[TreatmentStructure.CONTINUOUS] = TreatmentStructure.CONTINUOUS
    min: float
    max: float
    name: str = "treatment"

    @model_validator(mode="after")
    def _check_range(self) -> ContinuousTreatment:
        if self.min >= self.max:
            msg = f"min ({self.min}) must be < max ({self.max})"
            raise ValueError(msg)
        return self


def _treatment_structure(value: Any) -> str | None:
    if isinstance(value, dict):
        return str(value.get("structure", "discrete"))
    structure = getattr(value, "structure", None)
    return None if structure is None else str(structure)


TreatmentConfig = Annotated[
    Annotated[DiscreteTreatments, Tag("discrete")]
    | Annotated[FactorialTreatments, Tag("factorial")]
    | Annotated[ContinuousTreatment, Tag("continuous")],
    Discriminator(_treatment_structure),
]


# ── Outcome, model, monitoring ────────────────────────────────────────


class OutcomeConfig(BaseModel):
    """Configuration for the experiment outcome variable."""

    model_config = ConfigDict(extra="forbid")

    type: OutcomeType
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def check_bounds(self) -> OutcomeConfig:
        if self.type == OutcomeType.BINARY and (self.min is not None or self.max is not None):
            msg = "Binary outcomes have implicit bounds [0, 1]; do not specify min/max"
            raise ValueError(msg)
        if self.min is not None and self.max is not None and self.min >= self.max:
            msg = f"min ({self.min}) must be < max ({self.max})"
            raise ValueError(msg)
        return self

    def validate_response(self, response: Any) -> None:
        """Raise ``ValueError`` unless *response* is a numeric outcome of this type."""
        if not isinstance(response, int | float) or not math.isfinite(response):
            msg = f"A {self.type} outcome must be a finite number, got {response!r}"
            raise ValueError(msg)
        if self.type == OutcomeType.BINARY and response not in (0, 1):
            msg = f"A binary outcome must be 0 or 1, got {response!r}"
            raise ValueError(msg)
        if (self.min is not None and response < self.min) or (
            self.max is not None and response > self.max
        ):
            msg = f"Outcome {response!r} is outside [{self.min}, {self.max}]"
            raise ValueError(msg)


class ModelConfig(BaseModel):
    """Configuration for the treatment assignment model.

    ``type`` names a registered model (see :func:`designate.models.register_model`);
    ``hyperparameters`` are validated against that model's ``Params``.
    Treatment labels and the feature dimension are derived from the rest of
    the config and must not be repeated here.
    """

    model_config = ConfigDict(extra="forbid")

    type: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = None

    @model_validator(mode="after")
    def check_hyperparameters(self) -> ModelConfig:
        from designate.models import get_model_class

        try:
            cls = get_model_class(self.type)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from None
        derived = {"treatment_labels", "treatments", "D", "seed"} & set(self.hyperparameters)
        if derived:
            msg = (
                f"hyperparameters {sorted(derived)} are derived from the experiment config "
                "(treatments, the output features, model.seed); remove them"
            )
            raise ValueError(msg)
        cls.Params.model_validate(self.hyperparameters)
        return self


class BalancerConfig(BaseModel):
    """Configuration for the covariate-adaptive balancer."""

    model_config = ConfigDict(extra="forbid")

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class ExperimentMetadata(BaseModel):
    """Experiment metadata."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""


class UpdatesConfig(BaseModel):
    """When the runner updates the model, counted in new outcome units.

    An outcome unit is a participant response, or one independently keyed
    observation for an observation-stream model (e.g. one pair outcome for
    ``bt_set_disagreement``).

    Attributes:
        incremental_every: Fold the units not yet used into the current
            model once this many have accumulated (models that cannot
            update incrementally are rebuilt instead).
        retrain_every: Rebuild the model from every unit once this many
            have arrived since the last full rebuild.  Takes precedence when
            both are due.
        final_update_at: Optional cumulative milestone: once this many units
            exist, one last update is made (even off the regular cadence)
            and no threshold-triggered update follows it.
        mode: ``polling`` checks the thresholds in the background;
            ``response_barrier`` checks them synchronously after each
            response is stored and holds new assignments until any resulting
            update is loaded, so a threshold closes the old model exactly.
    """

    model_config = ConfigDict(extra="forbid")

    incremental_every: int = Field(default=50, ge=1)
    retrain_every: int = Field(default=500, ge=1)
    final_update_at: int | None = Field(default=None, ge=1)
    mode: UpdateMode = UpdateMode.POLLING


class ExperimentConfig(BaseModel):
    """Root experiment configuration.

    The feature graph is built once during validation, so an unknown input,
    a cycle, a width mismatch or a misplaced categorical is reported when the
    config is loaded rather than at the first assignment.
    """

    model_config = ConfigDict(extra="forbid")

    experiment: ExperimentMetadata
    raw_features: dict[str, RawFeatureConfig]
    transforms: dict[str, TransformConfig] = Field(default_factory=dict)
    output: str | list[str] | None = None
    treatments: TreatmentConfig
    outcome: OutcomeConfig | None = None
    model: ModelConfig
    balancer: BalancerConfig | None = None
    updates: UpdatesConfig = Field(default_factory=UpdatesConfig)

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        if not isinstance(self.treatments, DiscreteTreatments):
            msg = (
                f"{self.treatments.structure!s} treatments are reserved and not yet supported "
                "by any model; use structure: discrete"
            )
            raise ValueError(msg)
        if self.output is None and self.transforms:
            msg = "`output` must name the feature(s) that form the output features"
            raise ValueError(msg)
        if self.output is not None and not self.transforms:
            msg = "`output` requires a `transforms` block; remove it to use the default graph"
            raise ValueError(msg)
        from designate.models import ObservationStreamModel, build_model
        from designate.preprocessing import build_graph
        from designate.types import PairAssignment

        build_graph(self)
        try:  # checks that depend on the labels (fixed_probability keys, the length of bwd.q)
            model = build_model(self)
        except TypeError as exc:
            msg = f"model {self.model.type!r}: {exc}"
            raise ValueError(msg) from exc
        if model.result_type is PairAssignment and self.outcome is not None:
            msg = (
                f"model {self.model.type!r} takes the winning arm (or 'tie') as its response; "
                "remove the numeric `outcome` block"
            )
            raise ValueError(msg)
        if isinstance(model, ObservationStreamModel) and self.outcome is not None:
            msg = (
                f"model {self.model.type!r} defines its own response format; "
                "remove the numeric `outcome` block"
            )
            raise ValueError(msg)
        from designate.models import BaseModel, PairwiseRankThenEvaluateModel
        from designate.models.base import ASSIGNMENT_METHOD_KEY

        accepts_fallback = type(model).uniform_fallback is not BaseModel.uniform_fallback
        if accepts_fallback and ASSIGNMENT_METHOD_KEY in self.raw_features:
            msg = (
                f"model {self.model.type!r} accepts client-drawn fallback assignments, which "
                f"are marked in raw_data as {ASSIGNMENT_METHOD_KEY!r}; rename that raw feature"
            )
            raise ValueError(msg)

        if isinstance(model, PairwiseRankThenEvaluateModel):
            cutoff = model.params.transition_after_observations
            if self.updates.final_update_at != cutoff:
                msg = (
                    f"model {self.model.type!r} requires updates.final_update_at == "
                    f"transition_after_observations ({cutoff}): a later model version "
                    "would restart the evaluation schedule"
                )
                raise ValueError(msg)
        return self

    @property
    def treatment_labels(self) -> list[str]:
        """Arm labels, in order."""
        assert isinstance(self.treatments, DiscreteTreatments)
        return list(self.treatments.labels)

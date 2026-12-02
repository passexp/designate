"""Model base classes.

Every model subclasses exactly one of three bases, which fixes *when* its
learned state changes and therefore how the update service rebuilds it:

* :class:`StaticModel` — never learns (e.g. fixed probabilities).
* :class:`AssignmentTimeModel` — learns inside :meth:`assign_treatment`,
  before any outcome is observed (e.g. BWD).  Rebuilt by :meth:`replay`
  over every assigned unit in assignment order.
* :class:`OutcomeModel` — learns from observed outcomes.  Rebuilt by
  :meth:`train` over responded units.  Subclass :class:`IncrementalModel`
  instead when single observations can be folded in with ``partial_fit``,
  or :class:`ObservationStreamModel` when each participant contributes
  several independently keyed outcomes (e.g. one per task in a batch).

Mixins add capabilities orthogonal to that choice:

* :class:`CovariateModel` — consumes the covariate vector and needs its
  dimension ``D``, which :func:`designate.models.build_model` injects.

Hyperparameters are declared as a nested pydantic ``Params`` model, so
configs are validated when loaded and defaults live in one place.
Serialization is a template: subclasses supply ``_get_state`` /
``_set_state`` and the base handles construction arguments, RNG state and
metadata.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, ClassVar, Self

import numpy as np
from pydantic import BaseModel as _PydanticModel
from pydantic import ConfigDict

from designate._hashing import stable_id
from designate.types import AssignmentResult, Covariates, DiscreteAssignment, Observation

from .rng import restore_rng_state, serialize_rng_state

FORMAT_VERSION = 2


#: ``raw_data`` marker on participants registered by :meth:`BaseModel.uniform_fallback`.
UNIFORM_FALLBACK = "browser_uniform_fallback"
#: ``raw_data`` key holding that marker; reserved (no covariate may use it) for such models.
ASSIGNMENT_METHOD_KEY = "assignment_method"


class ModelParams(_PydanticModel):
    """Base for a model's hyperparameters.  Unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass
class ModelMetadata:
    """Bookkeeping that travels with a serialized model."""

    trained_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    n_training_samples: int = 0


def validate_probabilities(probs: dict[str, float]) -> None:
    """Raise ``ValueError`` unless *probs* is a probability distribution."""
    total = sum(probs.values())
    if not 0.99 <= total <= 1.01:
        msg = f"Probabilities sum to {total}, not 1.0"
        raise ValueError(msg)
    for treatment, prob in probs.items():
        if not 0.0 <= prob <= 1.0:
            msg = f"Invalid probability {prob} for treatment {treatment!r}"
            raise ValueError(msg)


class BaseModel(ABC):
    """Common construction, sampling and serialization for all models.

    Args:
        treatment_labels: The arms, in a fixed order.  Copied.
        seed: Experiment seed.  ``None`` draws one, which is then stored
            with the model, so every model has a fixed seed.
        **params: Hyperparameters, validated against ``Params``.

    ``compute_treatment_probs`` is a **pure query**: it may advance the
    random generator (Monte Carlo) but must not change learned state.
    ``assign_treatment`` samples from those probabilities and records them
    in ``last_assignment_probs``.

    Randomness has two sources.  :meth:`assign` draws from a generator keyed
    by ``(seed, participant key)``, so an assignment depends only on the
    model state, the covariates and the participant — not on how many
    assignments came before, restarts or which process served it.  The
    model's own generator is advanced only by training.
    """

    Params: ClassVar[type[ModelParams]] = ModelParams
    result_type: ClassVar[type[AssignmentResult]] = DiscreteAssignment
    uses_assignment_index: ClassVar[bool] = False
    """``True`` if assignments follow a prespecified schedule: the service then
    passes each participant's position within the model version to
    :meth:`assign_treatment_at`."""
    params: ModelParams

    def __init__(
        self, treatment_labels: Sequence[str], *, seed: int | None = None, **params: Any
    ) -> None:
        labels = [str(t) for t in treatment_labels]
        if not labels:
            msg = f"{type(self).__name__} requires at least one treatment label"
            raise ValueError(msg)
        if len(labels) != len(set(labels)):
            msg = f"treatment_labels must be unique, got {labels}"
            raise ValueError(msg)
        self.treatment_labels = labels
        self.seed = int(np.random.default_rng().integers(2**63)) if seed is None else int(seed)
        self.params = self.Params.model_validate(params)
        self._rng = np.random.default_rng(self.seed % 2**64)
        self.metadata = ModelMetadata()
        self.last_assignment_probs: dict[str, float] | None = None
        self._reset()

    # ── Subclass contract ────────────────────────────────────────────

    @abstractmethod
    def _reset(self) -> None:
        """Set learned state to the prior."""

    @abstractmethod
    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Return assignment probabilities keyed by treatment label (pure query)."""

    def _get_state(self) -> dict[str, Any]:
        """Return learned state as JSON-compatible data."""
        return {}

    def _set_state(self, state: dict[str, Any]) -> None:  # noqa: B027 - optional hook
        """Restore learned state produced by :meth:`_get_state`."""

    def _init_kwargs(self) -> dict[str, Any]:
        """Constructor arguments sufficient to rebuild a fresh instance."""
        return {
            "treatment_labels": list(self.treatment_labels),
            "seed": self.seed,
            **self.params.model_dump(mode="json"),
        }

    # ── Assignment ───────────────────────────────────────────────────

    def assignment_labels(self) -> list[str]:
        """Every label an assignment can take (the keys of ``compute_treatment_probs``)."""
        return list(self.treatment_labels)

    def assign(
        self, covariates: Covariates, *, key: str, assignment_index: int | None = None
    ) -> AssignmentResult:
        """Assign the participant identified by *key* (the entry point services use).

        Runs :meth:`assign_treatment` with the generator keyed by
        ``(seed, key)``, so the same model state, covariates and key always
        give the same assignment and probabilities.  For a model with
        ``uses_assignment_index``, *assignment_index* (the number of
        participants already assigned under this model version) is passed to
        :meth:`assign_treatment_at` instead.
        """
        with self._keyed_rng(key):
            if assignment_index is None:
                return self.assign_treatment(covariates)
            return self.assign_treatment_at(covariates, assignment_index)

    @contextmanager
    def _keyed_rng(self, key: str) -> Iterator[None]:
        saved = self._rng
        self._rng = np.random.default_rng([self.seed % 2**64, stable_id(key)])
        try:
            yield
        finally:
            self._rng = saved

    def assign_treatment(self, covariates: Covariates) -> AssignmentResult:
        """Sample a treatment from :meth:`compute_treatment_probs` (uses the current generator)."""
        probs = self.compute_treatment_probs(covariates)
        self.last_assignment_probs = probs
        keys = list(probs)
        weights = np.array([probs[k] for k in keys])
        key = keys[int(self._rng.choice(len(keys), p=weights / weights.sum()))]
        return self.result_type.from_label(key)

    def assign_treatment_at(
        self, covariates: Covariates, assignment_index: int
    ) -> AssignmentResult:
        """Assign the participant at zero-based *assignment_index* within this model version.

        Models with a prespecified schedule set ``uses_assignment_index`` and
        override this; the default ignores the index.
        """
        if assignment_index < 0:
            msg = f"assignment_index must be non-negative, got {assignment_index}"
            raise ValueError(msg)
        return self.assign_treatment(covariates)

    # ── Client-drawn fallback assignments ────────────────────────────

    @property
    def allows_uniform_fallback(self) -> bool:
        """Whether a new :meth:`uniform_fallback` assignment may be registered now."""
        return False

    def uniform_fallback(self, treatment: str) -> str:
        """Validate a client-drawn uniform assignment; return its canonical encoding.

        Models that accept one override this, :attr:`allows_uniform_fallback`
        and, if a treatment has several encodings, :meth:`canonical_treatment`.

        Raises:
            ValueError: If the model takes no fallback or *treatment* is not a
                valid uniform draw.
        """
        msg = f"{type(self).__name__} does not accept fallback assignments"
        raise ValueError(msg)

    def uniform_probs(self) -> dict[str, float]:
        """The uniform distribution over :meth:`assignment_labels` (logged for a fallback)."""
        labels = self.assignment_labels()
        return dict.fromkeys(labels, 1 / len(labels))

    def canonical_treatment(self, treatment: str) -> str:
        """*treatment* in the encoding :meth:`uniform_fallback` returns (for comparison)."""
        return treatment

    def _label_index(self, label: str) -> int:
        """Index of *label* in ``treatment_labels``; raise if unknown."""
        try:
            return self.treatment_labels.index(label)
        except ValueError:
            msg = f"Unknown treatment {label!r}; expected one of {self.treatment_labels}"
            raise ValueError(msg) from None

    def validate_response(self, treatment: str, response: Any) -> None:
        """Raise ``ValueError`` if *response* is not a valid outcome for *treatment*.

        Called before a response is stored, so a bad response is rejected at
        submission instead of breaking a later model update.  Any non-null
        value is accepted by default.
        """
        if response is None:
            msg = "response must not be null"
            raise ValueError(msg)

    # ── Serialization ────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "format_version": FORMAT_VERSION,
            "class": type(self).__name__,
            "init": self._init_kwargs(),
            "state": self._get_state(),
            "rng_state": serialize_rng_state(self._rng),
            "trained_at": self.metadata.trained_at.isoformat(),
            "n_training_samples": self.metadata.n_training_samples,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Rebuild a model serialized by :meth:`to_dict`."""
        if data.get("format_version") != FORMAT_VERSION:
            msg = f"Unsupported model format version {data.get('format_version')!r}"
            raise ValueError(msg)
        if data.get("class") != cls.__name__:
            msg = f"Cannot deserialize {data.get('class')} as {cls.__name__}"
            raise ValueError(msg)
        instance = cls(**data["init"])
        instance._set_state(data["state"])
        restore_rng_state(instance._rng, data["rng_state"])
        instance.metadata = ModelMetadata(
            trained_at=datetime.fromisoformat(data["trained_at"]),
            n_training_samples=data["n_training_samples"],
        )
        return instance


class CovariateModel(BaseModel):
    """Mixin for models that consume the covariate vector.

    ``D`` is the processed feature dimension; :func:`build_model` injects it
    from the experiment's preprocessing, so configs never state it.
    """

    def __init__(
        self,
        treatment_labels: Sequence[str],
        *,
        D: int,
        seed: int | None = None,
        **params: Any,
    ) -> None:
        if D < 0:
            msg = f"D must be non-negative, got {D}"
            raise ValueError(msg)
        self.D = int(D)
        super().__init__(treatment_labels, seed=seed, **params)

    def _init_kwargs(self) -> dict[str, Any]:
        return {**super()._init_kwargs(), "D": self.D}


class StaticModel(BaseModel):
    """A model whose probabilities never change."""


class AssignmentTimeModel(BaseModel):
    """A model that updates inside :meth:`assign_treatment`.

    Subclasses override ``assign_treatment`` to sample *and* advance their
    state (incrementing ``metadata.n_training_samples``), and implement
    :meth:`absorb` to advance it by recorded assignments instead.  Its state
    is therefore a function of the assignment history in order, and
    ``metadata.n_training_samples`` is how many of those assignments it has
    seen — which lets the assignment service bring a loaded version up to
    date with assignments recorded after it.
    """

    @abstractmethod
    def assign_treatment(self, covariates: Covariates) -> AssignmentResult:
        """Assign and advance state (**mutates**)."""

    @abstractmethod
    def absorb(self, observations: Sequence[Observation]) -> None:
        """Advance state by recorded assignments, in order, as if made live."""

    def replay(self, observations: Sequence[Observation]) -> None:
        """Reset to the prior and absorb the full assignment history."""
        self._reset()
        self.metadata = ModelMetadata()
        self.absorb(observations)


class OutcomeModel(BaseModel):
    """A model that learns from observed outcomes.

    Responses must be finite numbers (booleans count as 0/1) unless a
    subclass overrides :meth:`validate_response`.
    """

    def validate_response(self, treatment: str, response: Any) -> None:
        super().validate_response(treatment, response)
        if not isinstance(response, int | float) or not math.isfinite(response):
            msg = f"{type(self).__name__} needs a finite numeric response, got {response!r}"
            raise ValueError(msg)

    @abstractmethod
    def train(self, observations: Sequence[Observation]) -> None:
        """Reset to the prior and learn from *observations*."""


class IncrementalModel(OutcomeModel):
    """An outcome model that can fold in one observation at a time.

    Subclasses implement :meth:`_update`; :meth:`train` is a reset followed
    by one ``partial_fit`` per observation.
    """

    @abstractmethod
    def _update(self, observation: Observation) -> None:
        """Incorporate one observation into learned state."""

    def partial_fit(self, observation: Observation) -> None:
        """Update learned state with a single observation (**mutates**)."""
        if observation.response is None:
            msg = f"{type(self).__name__} requires a response"
            raise ValueError(msg)
        self._update(observation)
        self.metadata.n_training_samples += 1

    def train(self, observations: Sequence[Observation]) -> None:
        self._reset()
        self.metadata = ModelMetadata()
        for observation in observations:
            self.partial_fit(observation)


class ObservationStreamModel(OutcomeModel):
    """An outcome model whose participants contribute independently keyed observations.

    The stored treatment defines a set of observation ids (e.g. the tasks in
    a batch).  Each observation's outcome can be submitted on its own — and
    revised — as it arrives, so a participant who leaves partway still
    contributes what they answered.  A complete response is the same
    outcomes in one payload; :meth:`expand_response` maps it onto the ids.

    Observation-stream models are rebuilt from the latest stored observation
    snapshot on every update (they are never folded in incrementally), so a
    revision replaces the value it revises instead of being counted twice.
    :meth:`train` receives one :class:`Observation` per stored observation,
    with ``observation_id`` set; :meth:`iter_outcomes` also accepts complete
    responses (``observation_id`` of ``None``), as the library and replay
    paths supply them.
    """

    @abstractmethod
    def expand_response(self, treatment: str, response: Any) -> list[tuple[str, Any]]:
        """Split a complete *response* into ``(observation_id, outcome)`` pairs.

        Raises:
            ValueError: If *response* is not a valid complete response for *treatment*.
        """

    @abstractmethod
    def validate_observation(self, treatment: str, observation_id: str, response: Any) -> None:
        """Raise ``ValueError`` unless *response* is a valid outcome for *observation_id*.

        The participant's stored *treatment* is authoritative: an id it does
        not contain is invalid.  Must not mutate model state.
        """

    def validate_response(self, treatment: str, response: Any) -> None:
        BaseModel.validate_response(self, treatment, response)
        self.expand_response(treatment, response)

    def iter_outcomes(self, observations: Sequence[Observation]) -> Iterator[tuple[str, str, Any]]:
        """``(treatment, observation_id, outcome)`` for each observation, in order.

        Complete responses are expanded with :meth:`expand_response`.
        """
        for obs in observations:
            if obs.observation_id is None:
                for observation_id, outcome in self.expand_response(obs.treatment, obs.response):
                    yield obs.treatment, observation_id, outcome
            else:
                self.validate_observation(obs.treatment, obs.observation_id, obs.response)
                yield obs.treatment, obs.observation_id, obs.response

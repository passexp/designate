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
* :class:`ContextFreeModel` — assignment probabilities that do not depend
  on covariates, computed once per model version by :meth:`BaseModel.prepare`
  (in the background, when the version is built) and stored with it.

Hyperparameters are declared as a nested pydantic ``Params`` model, so
configs are validated when loaded and defaults live in one place.
Serialization is a template: subclasses supply ``_get_state`` /
``_set_state`` and the base handles construction arguments, RNG state and
metadata.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from collections.abc import Generator, Iterator, Sequence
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
"""Blob format of a model whose ``policy_version`` is 1 (what designate-core 0.1.0 reads)."""
POLICY_FORMAT_VERSION = 3
"""Blob format of a model with a later policy.  Readers before policy versions
accept only :data:`FORMAT_VERSION`, so they refuse these blobs instead of
serving them under the old policy."""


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

    Randomness has three sources.  :meth:`assign` draws from a generator
    keyed by ``(seed, participant key)``, so an assignment depends only on
    the model state, the covariates and the participant — not on how many
    assignments came before, restarts or which process served it.
    :meth:`version_rng` is keyed by ``(seed, n_training_samples)``, for
    work done once per model version in :meth:`prepare`.  The model's own
    generator is advanced only by training.

    :meth:`prepare` precomputes whatever assignment needs from the learned
    state (posterior draws, or the whole probability vector of a
    :class:`ContextFreeModel`).  It is computed when a version is stored
    (if the model stores it) or loaded, so requests only read the result,
    and recomputed after ``metadata`` is replaced or its
    ``n_training_samples`` changes.
    """

    Params: ClassVar[type[ModelParams]] = ModelParams
    result_type: ClassVar[type[AssignmentResult]] = DiscreteAssignment
    policy_version: ClassVar[int] = 1
    """Version of the model's assignment policy, stored with each model version.

    Bump it when a release changes how the same learned state maps to
    assignment probabilities; the assignment service then refuses to serve a
    version stored under the old policy (see :attr:`stored_policy_version`)
    instead of serving it with a different policy under the same version id.
    """
    uses_assignment_index: ClassVar[bool] = False
    """``True`` if assignments follow a prespecified schedule: the service then
    passes each participant's position within the model version to
    :meth:`assign_treatment_at`."""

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
        self._params = self.Params.model_validate(params)
        self._rng = np.random.default_rng(self.seed % 2**64)
        self._prepared: Any = None
        self._prepared_n = -1
        self.stored_policy_version = self.policy_version
        self.metadata = ModelMetadata()
        self.last_assignment_probs: dict[str, float] | None = None
        self._reset()

    @property
    def metadata(self) -> ModelMetadata:
        """Training metadata.  Replacing it (a reset) discards prepared data."""
        return self._metadata

    @metadata.setter
    def metadata(self, value: ModelMetadata) -> None:
        self._metadata = value
        self._prepared = None

    @property
    def params(self) -> ModelParams:
        """Validated hyperparameters: an instance of ``Params`` (read-only).

        Subclasses narrow the type by overriding this property; the property
        is read-only so the narrowed override is sound.
        """
        return self._params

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

    # ── Per-version precomputation ───────────────────────────────────

    #: Whether :meth:`to_dict` stores the result of :meth:`_compute_prepared`
    #: (which must then be JSON-compatible), so loading a version skips it.
    _store_prepared: ClassVar[bool] = False

    def prepare(self) -> None:
        """Precompute what assignment needs from the current learned state.

        Called by the assignment service when a version is loaded (and when
        a version that stores the result is serialized), so requests only
        read the result; called lazily otherwise.  The result is kept until
        ``metadata.n_training_samples`` changes or ``metadata`` is replaced,
        so learned state must change only together with one of those (as
        ``train``, ``partial_fit``, ``replay`` and ``absorb`` do).
        Deterministic: anything random comes from :meth:`version_rng`, so a
        version rebuilt from the same data (for example by replay) prepares
        identically.
        """
        n = self.metadata.n_training_samples
        if self._prepared is None or self._prepared_n != n:
            self._prepared = self._compute_prepared()
            self._prepared_n = n

    def _compute_prepared(self) -> Any:
        """What :meth:`prepare` stores.  Default: nothing to precompute."""
        return {}

    def version_rng(self, stream: int = 0) -> np.random.Generator:
        """A generator keyed by ``(seed, n_training_samples, stream)``.

        It depends only on the experiment seed and how much data the version
        learned from, so it is the same in every process that builds or
        loads that version.  Use it for Monte Carlo work in :meth:`prepare`.
        """
        n = self.metadata.n_training_samples
        return np.random.default_rng(np.random.SeedSequence([self.seed % 2**64, n, stream]))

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
    def _keyed_rng(self, key: str) -> Generator[None]:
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
        """Serialize to a JSON-compatible dict.

        A model with ``_store_prepared`` includes its prepared data (see
        :meth:`prepare`), computing it first if needed.
        """
        data = {
            "format_version": FORMAT_VERSION if self.policy_version == 1 else POLICY_FORMAT_VERSION,
            "class": type(self).__name__,
            "init": self._init_kwargs(),
            "state": self._get_state(),
            "rng_state": serialize_rng_state(self._rng),
            "trained_at": self.metadata.trained_at.isoformat(),
            "n_training_samples": self.metadata.n_training_samples,
            "policy_version": self.policy_version,
        }
        if self._store_prepared:
            self.prepare()
            data["prepared"] = copy.deepcopy(self._prepared)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Rebuild a model serialized by :meth:`to_dict`."""
        if data.get("format_version") not in (FORMAT_VERSION, POLICY_FORMAT_VERSION):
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
        # Blobs written before policy versions were recorded have policy 1.
        instance.stored_policy_version = int(data.get("policy_version", 1))
        if cls._store_prepared and data.get("prepared") is not None:
            instance._prepared = copy.deepcopy(data["prepared"])
            instance._prepared_n = instance.metadata.n_training_samples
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


class ContextFreeModel(BaseModel):
    """A model whose assignment probabilities do not depend on covariates.

    The probability vector is a function of the model version alone, so it
    is computed once per version by :meth:`prepare` — in the background,
    when the version is built — stored with it, and every assignment under
    the version reads the same vector.  Subclasses implement
    :meth:`_version_probs`, drawing any Monte Carlo samples from
    :meth:`version_rng`.  A subclass that overrides ``compute_treatment_probs``
    (for example to add an exploration floor) should start from ``super()``
    so requests keep reading the precomputed vector.
    """

    _store_prepared = True

    @abstractmethod
    def _version_probs(self) -> dict[str, float]:
        """The assignment probabilities under the current learned state."""

    def _compute_prepared(self) -> dict[str, float]:
        return self._version_probs()

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """The version's precomputed probabilities (computed now if not yet prepared)."""
        self.prepare()
        return dict(self._prepared)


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
    a batch).  Each observation's outcome is submitted under its id — and
    may be revised — as it arrives, so a participant who leaves partway
    still contributes what they answered.  Keyed observations are the only
    outcome representation: these models take no participant-level response
    (:meth:`validate_response` rejects one).

    Observation-stream models are rebuilt from the latest stored observation
    snapshot on every update (they are never folded in incrementally), so a
    revision replaces the value it revises instead of being counted twice.
    :meth:`train` receives one :class:`Observation` per stored observation,
    with ``observation_id`` set.
    """

    @abstractmethod
    def validate_observation(self, treatment: str, observation_id: str, response: Any) -> None:
        """Raise ``ValueError`` unless *response* is a valid outcome for *observation_id*.

        The participant's stored *treatment* is authoritative: an id it does
        not contain is invalid.  Must not mutate model state.
        """

    def validate_response(self, treatment: str, response: Any) -> None:
        msg = (
            f"{type(self).__name__} takes independently keyed observations, "
            "not a participant-level response"
        )
        raise ValueError(msg)

    def iter_outcomes(self, observations: Sequence[Observation]) -> Iterator[tuple[str, str, Any]]:
        """``(treatment, observation_id, outcome)`` for each observation, in order.

        Raises:
            ValueError: If an observation has no ``observation_id`` or is invalid.
        """
        for obs in observations:
            if obs.observation_id is None:
                msg = f"{type(self).__name__} requires observations keyed by observation_id"
                raise ValueError(msg)
            self.validate_observation(obs.treatment, obs.observation_id, obs.response)
            yield obs.treatment, obs.observation_id, obs.response

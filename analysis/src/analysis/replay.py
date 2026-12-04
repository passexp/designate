"""Replay an experiment's assignment process.

One simulator, :func:`simulate`, re-runs the production pipeline over the
participants in assignment order: the same processed covariates, the same
update schedule (which responses each model version learned from) and
assignments keyed by ``(seed, participant_id)``.  Responses follow the
**sharp null**: each participant's logged response is reused whatever
treatment the simulation assigns.

It has two uses:

- :func:`replicate` — exact replication.  With the production seed nothing
  differs from production, so every simulated treatment and probability
  must equal the logged one; the report lists any that do not.
- :func:`replay` — the randomization distribution under the sharp null:
  the same simulation with other seeds, accumulating marginal assignment
  probabilities and, optionally, a test statistic per replication.

Pairwise models (DTS) log the winner of the pair shown, which has no
meaning for a different pair, so they support exact replication only.  The
same holds for the observation-stream models (``bt_set_disagreement``,
``pairwise_rank_then_evaluate``), whose outcomes are keyed by the pairs of
the logged batch.  Their versions are rebuilt from the stored observations
(``ParticipantData.observations``), not from participant-level responses.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cloudpickle
import numpy as np
from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, VersionKind
from designate.models import (
    AssignmentTimeModel,
    BaseModel,
    ObservationStreamModel,
    StaticModel,
    build_model,
    deserialize_model,
    get_model_class,
    register_model,
    serialize_model,
)
from designate.models.base import ASSIGNMENT_METHOD_KEY, UNIFORM_FALLBACK
from designate.preprocessing import Preprocessor, features_to_array
from designate.services.model_update import build_version
from designate.services.monitor import due_update, update_kind
from designate.types import Observation, PairAssignment

from analysis.data import ParticipantData

__all__ = [
    "ParticipantData",
    "ReplayResult",
    "ReplicationReport",
    "ReplicationResult",
    "Schedule",
    "replay",
    "replicate",
    "simulate",
]

Statistic = Callable[["ReplicationResult", ParticipantData], float]


# ── Update schedule ──────────────────────────────────────────────────


@dataclass(frozen=True)
class Schedule:
    """When each model version was built and what it learned from.

    Attributes:
        kinds: Kind of each version, oldest first.
        assigned_with: For each participant, the index of the version that
            assigned it (``None`` for a client-drawn uniform fallback, which
            no version assigned).
        trained_by: For each participant, the index of the first version
            that learned from its response (``None`` if none did).
        observations_trained_by: The same for each of
            ``ParticipantData.observations`` (observation-stream models).
    """

    kinds: list[VersionKind]
    assigned_with: list[int | None]
    trained_by: list[int | None]
    observations_trained_by: list[int | None] = field(default_factory=list)

    @classmethod
    def from_db(cls, db: DatabaseBackend, data: ParticipantData) -> Schedule:
        """The schedule production actually followed (versions and stamps in *db*)."""
        versions = db.list_versions()
        index = {v.version: i for i, v in enumerate(versions)}
        unknown = {
            str(v)
            for i, v in enumerate(data.model_version)
            if v not in index and not (v is None and _is_fallback(data, i))
        }
        if unknown:
            msg = (
                f"Participants without a known model version: {sorted(unknown)} "
                "(load assigned participants only)"
            )
            raise ValueError(msg)

        def stamp(version: str | None) -> int | None:
            return None if version is None else index[version]

        return cls(
            kinds=[v.kind for v in versions],
            assigned_with=[stamp(v) for v in data.model_version],
            trained_by=[stamp(v) for v in data.trained_version],
            observations_trained_by=[stamp(o.trained_version) for o in data.observations],
        )

    @classmethod
    def from_updates(cls, config: ExperimentConfig, data: ParticipantData) -> Schedule:
        """The schedule production follows in ``response_barrier`` mode if every
        response arrives right after its assignment (for data without a
        logged schedule).

        After each response the thresholds are checked with production's
        rule (:func:`designate.services.due_update`, including
        ``updates.final_update_at``) and the due update is made as
        :class:`~designate.services.ModelUpdateService` makes it
        (:func:`designate.services.update_kind`).

        Raises:
            ValueError: For an observation-stream model, whose outcomes only
                exist for logged batches (use :meth:`from_db`).
        """
        model_cls = get_model_class(config.model.type)
        if issubclass(model_cls, ObservationStreamModel):
            msg = (
                f"{model_cls.__name__} learns from observations keyed by the logged "
                "treatments; use Schedule.from_db"
            )
            raise ValueError(msg)
        kinds = [VersionKind.INITIAL]
        n_responses = [0]  # per version, as in model_versions.n_responses
        assigned_with: list[int | None] = []
        trained_by: list[int | None] = [None] * len(data)
        untrained: list[int] = []
        total = 0
        static = issubclass(model_cls, StaticModel)

        for i, response in enumerate(data.responses):
            assigned_with.append(len(kinds) - 1)
            if response is None or static:
                continue
            total += 1
            untrained.append(i)
            baseline = max(
                n
                for n, k in zip(n_responses, kinds, strict=True)
                if k is not VersionKind.INCREMENTAL
            )
            action = due_update(
                config.updates,
                total=total,
                untrained=len(untrained),
                latest=n_responses[-1],
                baseline=baseline,
            )
            kind = update_kind(action, model_cls)
            if kind is None:
                continue
            kinds.append(kind)
            n_responses.append(total)
            for j in untrained:
                trained_by[j] = len(kinds) - 1
            untrained.clear()
        return cls(kinds=kinds, assigned_with=assigned_with, trained_by=trained_by)


# ── Results ──────────────────────────────────────────────────────────


@dataclass
class ReplicationResult:
    """One simulated run, in participant (assignment) order.

    Attributes:
        probs: Assignment probabilities, shape ``(n_participants, n_labels)``.
        assignments: Assigned label per participant.
        treatment_labels: Labels for the columns of ``probs`` (arm labels,
            or ``"A,B"`` pair labels for pairwise models).
    """

    probs: np.ndarray
    assignments: list[str]
    treatment_labels: list[str]


@dataclass
class ReplicationReport:
    """Comparison of an exact replication with the logged assignments.

    Attributes:
        result: The simulated run.
        treatment_mismatches: Participant indices whose treatment differs.
        probability_mismatches: Participant indices whose logged
            probabilities differ from the simulated ones.
    """

    result: ReplicationResult
    treatment_mismatches: list[int] = field(default_factory=list)
    probability_mismatches: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` if every logged treatment and probability was reproduced."""
        return not self.treatment_mismatches and not self.probability_mismatches


@dataclass
class ReplayResult:
    """The randomization distribution over many seeds.

    Attributes:
        treatment_labels: Labels for the columns of the arrays.
        marginal_probs: Mean assignment probabilities, shape
            ``(n_participants, n_labels)``.
        assignment_counts: Times each label was assigned per participant.
        n_replications: Number of replications.
        statistics: The statistic's value per replication (empty without one).
    """

    treatment_labels: list[str]
    marginal_probs: np.ndarray
    assignment_counts: np.ndarray
    n_replications: int
    statistics: np.ndarray


# ── Simulation ───────────────────────────────────────────────────────


def _features(config: ExperimentConfig, data: ParticipantData) -> list[np.ndarray]:
    """Logged model inputs, or (for data without them) a fresh preprocessor's output."""
    preprocessor = Preprocessor(config)
    logged = [p for p in data.processed if p is not None]
    if len(logged) == len(data):
        return [features_to_array(p, preprocessor.feature_names) for p in logged]
    return [preprocessor.partial_fit_transform(c) for c in data.covariates]


def _is_fallback(data: ParticipantData, i: int) -> bool:
    """Whether participant *i* drew its own treatment (a uniform fallback registration)."""
    raw = data.covariates[i]
    return isinstance(raw, dict) and raw.get(ASSIGNMENT_METHOD_KEY) == UNIFORM_FALLBACK


def _group(versions: list[int | None]) -> dict[int, list[int]]:
    """Participant (or observation) indices, in order, per version index."""
    groups: dict[int, list[int]] = {}
    for i, k in enumerate(versions):
        if k is not None:
            groups.setdefault(k, []).append(i)
    return groups


def _stored(model: BaseModel) -> BaseModel:
    """The model as production serves it: stored with its version, then reloaded."""
    return deserialize_model(serialize_model(model))


class _Run:
    """State of one simulation: the features and what has been assigned so far."""

    def __init__(
        self, config: ExperimentConfig, data: ParticipantData, seed: int, *, replicating: bool
    ) -> None:
        self.config, self.data, self.seed = config, data, seed
        self.replicating = replicating
        self.features = _features(config, data)
        self.prior = build_model(config, seed=seed)
        self.labels = self.prior.assignment_labels()
        n = len(data)
        self.probs = np.zeros((n, len(self.labels)))
        self.assignments: list[str] = [""] * n
        self.propensity: list[float | None] = [None] * n
        self._row = {pid: i for i, pid in enumerate(data.participant_id)}

    def assign(self, model: BaseModel, i: int, position: int) -> None:
        """Assign participant *i*, the *position*-th one its model version assigns."""
        index = position if model.uses_assignment_index else None
        result = model.assign(
            self.features[i], key=self.data.participant_id[i], assignment_index=index
        )
        label = result.to_label()
        p = model.last_assignment_probs or {}
        self.probs[i] = [p.get(t, 0.0) for t in self.labels]
        self.assignments[i] = label
        self.propensity[i] = p.get(label)

    def keep_logged(self, i: int) -> None:
        """Participant *i* drew its own treatment (a uniform fallback): no model assigns it."""
        label = self.data.treatments[i]
        assert label is not None
        p = self.data.assignment_probs[i] or {}
        self.probs[i] = [p.get(t, 0.0) for t in self.labels]
        self.assignments[i] = label

    def _outcome_treatment(self, i: int, kind: str) -> str:
        """The treatment participant *i*'s outcome is learned under.

        The outcomes of *kind* are defined only for the logged treatment.
        If the simulation assigned another one, an exact replication goes on
        with the logged treatment (the report lists the mismatch) and a
        sharp-null replay is not defined.
        """
        logged = self.data.treatments[i]
        if self.assignments[i] == logged:
            return self.assignments[i]
        if self.replicating and logged is not None:
            return logged
        msg = (
            f"Sharp-null replay is not defined for {kind} responses: participant "
            f"{self.data.participant_id[i]!r} was shown {self.assignments[i]!r}, not the "
            f"logged {logged!r}; use replicate()"
        )
        raise ValueError(msg)

    def observation(self, i: int) -> Observation:
        """Participant *i*'s logged response under its simulated treatment (sharp null)."""
        treatment = self.assignments[i]
        if self.prior.result_type is PairAssignment:
            treatment = self._outcome_treatment(i, "pairwise (DTS)")
        return Observation(self.features[i], treatment, self.data.responses[i], self.propensity[i])

    def keyed_observation(self, j: int) -> Observation:
        """Stored observation *j*, which is keyed by its participant's logged treatment."""
        record = self.data.observations[j]
        i = self._row[record.participant_id]
        return Observation(
            self.features[i],
            self._outcome_treatment(i, "independently keyed"),
            record.response,
            observation_id=record.observation_id,
        )

    def version(
        self, k: int, kind: VersionKind, previous: BaseModel, trained: dict[int, list[int]]
    ) -> BaseModel:
        """The model of version *k*, built from the previous one as production builds it.

        *trained* maps a version index to the participants whose responses
        it used first, in assignment order — for an observation-stream
        model, to the stored observations it used first, in recorded order.
        Like production, the version is built with
        :func:`designate.services.build_version`, stored and reloaded; the
        reloaded model assigns and is the base of the next incremental
        version.
        """
        if kind is VersionKind.INCREMENTAL and k == 0:
            msg = "Version 0 is incremental but there is no model to update"
            raise ValueError(msg)
        units: list[Observation] = []
        new: list[Observation] = []
        if kind is VersionKind.FULL:
            used = sorted(i for j, rows in trained.items() if j <= k for i in rows)
            unit = (
                self.keyed_observation
                if isinstance(self.prior, ObservationStreamModel)
                else self.observation
            )
            units = [unit(i) for i in used]
        elif kind is VersionKind.INCREMENTAL:
            new = [self.observation(i) for i in trained.get(k, [])]
        model = build_version(
            self.config, kind, previous=previous, units=units, new=new, seed=self.seed
        )
        return _stored(model)

    def result(self) -> ReplicationResult:
        return ReplicationResult(self.probs, self.assignments, self.labels)


def simulate(
    config: ExperimentConfig,
    data: ParticipantData,
    schedule: Schedule,
    *,
    seed: int,
) -> ReplicationResult:
    """Re-run the assignment process under the sharp null.

    Args:
        config: Experiment configuration.
        data: Participants in assignment order.
        schedule: Update schedule (:meth:`Schedule.from_db` for production's).
        seed: Experiment seed keying every assignment.

    A participant without an assigning version (a client-drawn uniform
    fallback) keeps its logged treatment.  An observation-stream model's
    versions are rebuilt from ``data.observations``.

    Raises:
        ValueError: If a pairwise or observation-stream model is assigned a
            treatment other than the logged one for a participant whose
            outcomes it learns from.
    """
    return _simulate(config, data, schedule, seed, replicating=False)


def _simulate(
    config: ExperimentConfig,
    data: ParticipantData,
    schedule: Schedule,
    seed: int,
    *,
    replicating: bool,
) -> ReplicationResult:
    n = len(data)
    if (
        len(schedule.assigned_with) != n
        or len(schedule.trained_by) != n
        or len(schedule.observations_trained_by) != len(data.observations)
    ):
        msg = "schedule does not match the participants"
        raise ValueError(msg)
    run = _Run(config, data, seed, replicating=replicating)
    if isinstance(run.prior, AssignmentTimeModel):
        # Learns from each assignment; production's replay + catch-up is the same walk.
        for i in range(n):
            run.assign(run.prior, i, i)
        return run.result()

    for i, k in enumerate(schedule.assigned_with):
        if k is None:
            run.keep_logged(i)
    assigned = _group(schedule.assigned_with)
    trained = _group(
        schedule.observations_trained_by
        if isinstance(run.prior, ObservationStreamModel)
        else schedule.trained_by
    )
    model = run.prior
    for k, kind in enumerate(schedule.kinds):
        model = run.version(k, kind, model, trained)
        for position, i in enumerate(assigned.get(k, [])):
            run.assign(model, i, position)
    return run.result()


def replicate(
    config: ExperimentConfig,
    data: ParticipantData,
    schedule: Schedule,
    *,
    seed: int,
    rtol: float = 1e-9,
) -> ReplicationReport:
    """Reproduce production exactly and report any participant that differs.

    For a pairwise or observation-stream model, a participant whose
    simulated treatment differs is reported and its outcomes are learned
    under the logged treatment, so one mismatch does not end the run.  An
    outcome revised after a version learned from it is replayed with its
    latest value, which can itself cause mismatches.

    Args:
        seed: The production seed
            (:func:`designate.services.experiment_seed`).
        rtol: Relative tolerance for comparing logged probabilities.
    """
    result = _simulate(config, data, schedule, seed, replicating=True)
    report = ReplicationReport(result)
    for i, logged in enumerate(data.treatments):
        if result.assignments[i] != logged:
            report.treatment_mismatches.append(i)
        probs = data.assignment_probs[i]
        if probs is not None:
            expected = [probs.get(t, 0.0) for t in result.treatment_labels]
            if not np.allclose(result.probs[i], expected, rtol=rtol, atol=0.0):
                report.probability_mismatches.append(i)
    return report


def _initialize_replay_model(name: str, model_class: bytes) -> None:
    """Register the parent's selected model even in a freshly spawned worker.

    The payload is produced locally by replay(), including notebook-defined
    classes that cannot be imported by module name in a child process.
    """
    register_model(name, cloudpickle.loads(model_class))


def _replication(
    config_dict: dict[str, Any],
    data: ParticipantData,
    schedule: Schedule,
    seed: int,
    statistic: Statistic | None,
) -> tuple[np.ndarray, list[str], float | None]:
    config = ExperimentConfig.model_validate(config_dict)
    result = simulate(config, data, schedule, seed=seed)
    return result.probs, result.assignments, None if statistic is None else statistic(result, data)


def replay(
    config: ExperimentConfig,
    data: ParticipantData,
    schedule: Schedule,
    *,
    n_replications: int = 1000,
    seed: int = 42,
    statistic: Statistic | None = None,
    n_jobs: int = 1,
) -> ReplayResult:
    """The randomization distribution of the design under the sharp null.

    Replication *r* runs :func:`simulate` with seed ``seed + r + 1``; the
    participants, their order, their responses and the update schedule stay
    fixed.  Memory is ``O(n_participants × n_labels)``.

    Args:
        statistic: Optional ``f(result, data) -> float`` evaluated on each
            replication (for example a difference in means), for
            randomization inference.  Must be picklable when ``n_jobs > 1``.
        n_jobs: Worker processes; ``1`` runs sequentially. The registered
            model class is serialized into workers, including notebook-defined
            custom models.
    """
    labels = build_model(config).assignment_labels()
    index = {label: j for j, label in enumerate(labels)}
    prob_sum = np.zeros((len(data), len(labels)))
    counts = np.zeros((len(data), len(labels)), dtype=int)
    stats: list[float] = []
    args = [
        (config.model_dump(), data, schedule, seed + r + 1, statistic)
        for r in range(n_replications)
    ]

    def accumulate(out: tuple[np.ndarray, list[str], float | None]) -> None:
        probs, assignments, value = out
        prob_sum[:] += probs
        for i, label in enumerate(assignments):
            counts[i, index[label]] += 1
        if value is not None:
            stats.append(value)

    if n_jobs == 1:
        for a in args:
            accumulate(_replication(*a))
    else:
        model_class = cloudpickle.dumps(get_model_class(config.model.type))
        with ProcessPoolExecutor(
            max_workers=n_jobs,
            initializer=_initialize_replay_model,
            initargs=(config.model.type, model_class),
        ) as pool:
            for out in pool.map(_replication, *zip(*args, strict=True)):
                accumulate(out)

    return ReplayResult(
        treatment_labels=labels,
        marginal_probs=prob_sum / max(n_replications, 1),
        assignment_counts=counts,
        n_replications=n_replications,
        statistics=np.array(stats),
    )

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
meaning for a different pair, so they support exact replication only.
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
    IncrementalModel,
    StaticModel,
    build_model,
    deserialize_model,
    get_model_class,
    register_model,
    serialize_model,
)
from designate.preprocessing import Preprocessor, features_to_array
from designate.services.model_update import fold, rebuild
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
            assigned it.
        trained_by: For each participant, the index of the first version
            that learned from its response (``None`` if none did).
    """

    kinds: list[VersionKind]
    assigned_with: list[int]
    trained_by: list[int | None]

    @classmethod
    def from_db(cls, db: DatabaseBackend, data: ParticipantData) -> Schedule:
        """The schedule production actually followed (versions and stamps in *db*)."""
        versions = db.list_versions()
        index = {v.version: i for i, v in enumerate(versions)}
        unknown = {str(v) for v in data.model_version if v not in index}
        if unknown:
            msg = (
                f"Participants without a known model version: {sorted(unknown)} "
                "(load assigned participants only)"
            )
            raise ValueError(msg)
        return cls(
            kinds=[v.kind for v in versions],
            assigned_with=[index[v] for v in data.model_version if v is not None],
            trained_by=[None if v is None else index[v] for v in data.trained_version],
        )

    @classmethod
    def from_updates(cls, config: ExperimentConfig, data: ParticipantData) -> Schedule:
        """The schedule the config's ``updates`` rule gives if every response
        arrives right after its assignment (for data without a logged schedule)."""
        model_cls = get_model_class(config.model.type)
        every, retrain = config.updates.incremental_every, config.updates.retrain_every
        kinds = [VersionKind.INITIAL]
        assigned_with: list[int] = []
        trained_by: list[int | None] = [None] * len(data)
        untrained: list[int] = []
        responses = at_last_full = 0

        def commit(kind: VersionKind) -> None:
            kinds.append(kind)
            for i in untrained:
                trained_by[i] = len(kinds) - 1
            untrained.clear()

        for i, response in enumerate(data.responses):
            assigned_with.append(len(kinds) - 1)
            if response is None or issubclass(model_cls, StaticModel):
                continue
            responses += 1
            untrained.append(i)
            if responses - at_last_full >= retrain:
                commit(VersionKind.FULL)
                at_last_full = responses
            elif len(untrained) >= every:
                incremental = issubclass(model_cls, IncrementalModel)
                commit(VersionKind.INCREMENTAL if incremental else VersionKind.FULL)
                if not incremental:
                    at_last_full = responses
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


def _group(versions: list[int] | list[int | None]) -> dict[int, list[int]]:
    """Participant indices (in order) per version index."""
    groups: dict[int, list[int]] = {}
    for i, k in enumerate(versions):
        if k is not None:
            groups.setdefault(k, []).append(i)
    return groups


def _copy(model: BaseModel) -> BaseModel:
    """A copy exactly as production reloads it (through the stored blob)."""
    return deserialize_model(serialize_model(model))


class _Run:
    """State of one simulation: the features and what has been assigned so far."""

    def __init__(self, config: ExperimentConfig, data: ParticipantData, seed: int) -> None:
        self.config, self.data, self.seed = config, data, seed
        self.features = _features(config, data)
        self.prior = build_model(config, seed=seed)
        self.labels = self.prior.assignment_labels()
        n = len(data)
        self.probs = np.zeros((n, len(self.labels)))
        self.assignments: list[str] = [""] * n
        self.propensity: list[float | None] = [None] * n

    def assign(self, model: BaseModel, i: int) -> None:
        result = model.assign(self.features[i], key=self.data.participant_id[i])
        label = result.to_label()
        p = model.last_assignment_probs or {}
        self.probs[i] = [p.get(t, 0.0) for t in self.labels]
        self.assignments[i] = label
        self.propensity[i] = p.get(label)

    def observation(self, i: int) -> Observation:
        """Participant *i*'s logged response under its simulated treatment (sharp null)."""
        logged = self.data.treatments[i]
        if self.prior.result_type is PairAssignment and self.assignments[i] != logged:
            msg = (
                "Sharp-null replay is not defined for pairwise (DTS) responses: participant "
                f"{self.data.participant_id[i]!r} was shown {self.assignments[i]!r}, not the "
                f"logged {logged!r}; use replicate()"
            )
            raise ValueError(msg)
        return Observation(
            self.features[i], self.assignments[i], self.data.responses[i], self.propensity[i]
        )

    def version(
        self, k: int, kind: VersionKind, model: BaseModel, trained: dict[int, list[int]]
    ) -> BaseModel:
        """The model of version *k*, built from the previous one as production did.

        *trained* maps a version index to the participants whose responses
        it used first, in assignment order.
        """
        if kind is VersionKind.FULL:
            used = sorted(i for j, rows in trained.items() if j <= k for i in rows)
            return rebuild(self.config, [self.observation(i) for i in used], seed=self.seed)
        if kind is VersionKind.INCREMENTAL:
            if k == 0 or not isinstance(model, IncrementalModel):
                msg = f"Version {k} is incremental but there is no incremental model to update"
                raise ValueError(msg)
            model = _copy(model)
            assert isinstance(model, IncrementalModel)
            fold(model, [self.observation(i) for i in trained.get(k, [])])
            return model
        return self.prior if k == 0 else build_model(self.config, seed=self.seed)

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

    Raises:
        ValueError: If a pairwise model is assigned a pair other than the
            logged one for a participant whose response it learns from.
    """
    n = len(data)
    if len(schedule.assigned_with) != n or len(schedule.trained_by) != n:
        msg = "schedule does not match the participants"
        raise ValueError(msg)
    run = _Run(config, data, seed)
    if isinstance(run.prior, AssignmentTimeModel):
        # Learns from each assignment; production's replay + catch-up is the same walk.
        for i in range(n):
            run.assign(run.prior, i)
        return run.result()

    assigned, trained = _group(schedule.assigned_with), _group(schedule.trained_by)
    model = run.prior
    for k, kind in enumerate(schedule.kinds):
        model = run.version(k, kind, model, trained)
        for i in assigned.get(k, []):
            run.assign(model, i)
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

    Args:
        seed: The production seed
            (:func:`designate.services.experiment_seed`).
        rtol: Relative tolerance for comparing logged probabilities.
    """
    result = simulate(config, data, schedule, seed=seed)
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

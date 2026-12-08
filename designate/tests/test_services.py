"""Tests for AssignmentService, MonitorService, and ModelUpdateService."""

from __future__ import annotations

import json
from collections.abc import Generator
from typing import Any

import pytest
from designate.config.schema import (
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    FeatureConfig,
    ModelConfig,
    NumericCovariate,
    OutcomeConfig,
    OutcomeType,
    UpdatesConfig,
)
from designate.db.base import Predicate, VersionKind
from designate.db.sqlite import SQLiteBackend
from designate.models import (
    BWDModel,
    FixedProbabilityModel,
    ModelType,
    ThompsonSamplingModel,
    TsallisInfModel,
)
from designate.models.serialization import deserialize_model
from designate.preprocessing import features_to_array
from designate.services.assignment import AssignmentService
from designate.services.model_update import ModelUpdateService, experiment_seed
from designate.services.monitor import MonitorAction, MonitorService, due_update, update_kind
from designate.storage.memory import MemoryStorage
from designate.types import DiscreteAssignment

# ── Fixtures ──


def _config(model_type: str = ModelType.FIXED_PROBABILITY, **model: Any) -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="test-experiment"),
        covariates={"age": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(type=model_type, **model),
        updates=UpdatesConfig(incremental_every=3, retrain_every=10),
    )


@pytest.fixture()
def config() -> ExperimentConfig:
    return _config()


@pytest.fixture()
def ts_config() -> ExperimentConfig:
    return _config(ModelType.THOMPSON_SAMPLING, seed=0)


@pytest.fixture()
def db() -> Generator[SQLiteBackend]:
    backend = SQLiteBackend(":memory:")
    yield backend
    backend.close()


@pytest.fixture()
def storage() -> MemoryStorage:
    return MemoryStorage()


def _seed_model(config: ExperimentConfig, db: SQLiteBackend, storage: MemoryStorage) -> str:
    return ModelUpdateService(config, db, storage).ensure_initial_model()


def _assign_and_respond(svc: AssignmentService, db: SQLiteBackend, ids: range, response=1) -> None:
    for i in ids:
        svc.assign(f"p{i}", {"age": 20 + i})
        db.record_response(f"p{i}", response)


def _latest_model(db, storage):
    return deserialize_model(storage.load_model(db.latest_version().version))


# ── AssignmentService ──


class TestAssignmentService:
    def test_assign_persists_to_db(self, config, db, storage):
        _seed_model(config, db, storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()
        treatment = svc.assign("p1", {"age": 30})
        assert isinstance(treatment, DiscreteAssignment)
        row = db.get_participant(
            "p1", ["treatment", "raw_data", "model_version", "assignment_probs"]
        )
        assert row["treatment"] == treatment.label
        assert row["raw_data"] == {"age": 30}
        assert row["model_version"] == svc.model_version
        assert row["assignment_probs"] == {"A": 0.5, "B": 0.5}

    def test_duplicate_assign_returns_existing(self, config, db, storage):
        _seed_model(config, db, storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()
        first = svc.assign("p1", {"age": 30})
        assert all(svc.assign("p1", {"age": 99}) == first for _ in range(5))
        assert db.count_participants() == 1

    def test_assign_without_model_raises(self, config, db, storage):
        with pytest.raises(RuntimeError, match="No model loaded"):
            AssignmentService(config, db, storage).assign("p1", {"age": 30})

    def test_load_model_no_versions_raises(self, config, db, storage):
        with pytest.raises(RuntimeError, match="No model versions"):
            AssignmentService(config, db, storage).load_model()

    def test_load_latest_and_specific_versions(self, config, db, storage):
        v1 = _seed_model(config, db, storage)
        v2 = ModelUpdateService(config, db, storage).train()
        svc = AssignmentService(config, db, storage)
        svc.load_model()
        assert svc.model_version == v2
        svc.load_model(v1)
        assert svc.model_version == v1

    def test_orphan_blob_is_never_loaded(self, config, db, storage):
        """A blob without a version row (an interrupted update) is ignored."""
        v1 = _seed_model(config, db, storage)
        storage.save_model("v99999999T000000000000", storage.load_model(v1))
        svc = AssignmentService(config, db, storage)
        svc.load_model()
        assert svc.model_version == v1


class TestPreparedVersions:
    """Per-version work happens when a version is built or loaded, not per request."""

    def test_versions_are_stored_prepared(self, ts_config, db, storage):
        v0 = _seed_model(ts_config, db, storage)
        assert "prepared" in json.loads(storage.load_model(v0))
        svc = AssignmentService(ts_config, db, storage)
        svc.load_model()
        _assign_and_respond(svc, db, range(5))
        v1 = ModelUpdateService(ts_config, db, storage).incremental_update()
        stored = json.loads(storage.load_model(v1))
        assert stored["prepared"] == _latest_model(db, storage).compute_treatment_probs([])

    def test_refuses_a_version_stored_under_another_policy(self, ts_config, db, storage):
        v0 = _seed_model(ts_config, db, storage)
        legacy = json.loads(storage.load_model(v0))
        del legacy["policy_version"]  # as written by 0.1.0
        storage.save_model(v0, json.dumps(legacy).encode())
        with pytest.raises(RuntimeError, match="assignment policy 1"):
            AssignmentService(ts_config, db, storage).load_model()

    def test_unchanged_policies_load_blobs_without_a_policy_version(self, db, storage):
        config = _config(ModelType.TSALLIS_INF)
        v0 = _seed_model(config, db, storage)
        legacy = json.loads(storage.load_model(v0))
        del legacy["policy_version"]
        storage.save_model(v0, json.dumps(legacy).encode())
        AssignmentService(config, db, storage).load_model()

    def test_requests_read_the_loaded_vector(self, ts_config, db, storage, monkeypatch):
        _seed_model(ts_config, db, storage)
        svc = AssignmentService(ts_config, db, storage)
        svc.load_model()
        model = svc._model
        assert model is not None and model._prepared is not None
        monkeypatch.setattr(model, "_version_probs", lambda: pytest.fail("computed per request"))
        for i in range(5):
            svc.assign(f"p{i}", {"age": 20 + i})
        probs = {
            json.dumps(db.get_participant(f"p{i}", ["assignment_probs"])["assignment_probs"])
            for i in range(5)
        }
        assert len(probs) == 1


# ── ModelUpdateService ──


class TestModelUpdateService:
    def test_initial_model_is_recorded_once(self, config, db, storage):
        svc = ModelUpdateService(config, db, storage)
        v = svc.ensure_initial_model()
        assert svc.ensure_initial_model() == v
        record = db.latest_version()
        assert (record.version, record.kind, record.n_responses) == (v, VersionKind.INITIAL, 0)

    def test_train_outcome_model_stamps_responses(self, ts_config, db, storage):
        _seed_model(ts_config, db, storage)
        assign = AssignmentService(ts_config, db, storage)
        assign.load_model()
        _assign_and_respond(assign, db, range(4))
        assign.assign("pending", {"age": 1})

        version = ModelUpdateService(ts_config, db, storage).train()
        record = db.latest_version()
        assert (record.version, record.kind, record.n_responses) == (version, VersionKind.FULL, 4)
        stamped = db.query_participants(
            ["participant_id", "trained_version"], [Predicate.RESPONDED]
        )
        assert {r["trained_version"] for r in stamped} == {version}
        assert db.get_participant("pending", ["trained_version"])["trained_version"] is None
        model = _latest_model(db, storage)
        assert isinstance(model, ThompsonSamplingModel)
        assert sum(model.alphas.values()) == pytest.approx(2 + 4)

    def test_train_without_data_raises(self, ts_config, db, storage):
        with pytest.raises(RuntimeError, match="No training data"):
            ModelUpdateService(ts_config, db, storage).train()

    def test_train_stores_preprocessor(self, ts_config, db, storage):
        _seed_model(ts_config, db, storage)
        assign = AssignmentService(ts_config, db, storage)
        assign.load_model()
        _assign_and_respond(assign, db, range(2))
        ModelUpdateService(ts_config, db, storage).train(assign.preprocessor_state())
        assert db.latest_version().preprocessor == assign.preprocessor_state()

    def test_incremental_update_uses_each_response_once(self, ts_config, db, storage):
        _seed_model(ts_config, db, storage)
        assign = AssignmentService(ts_config, db, storage)
        assign.load_model()
        update = ModelUpdateService(ts_config, db, storage)

        _assign_and_respond(assign, db, range(3))
        update.incremental_update()
        _assign_and_respond(assign, db, range(3, 5))
        v = update.incremental_update()

        model = _latest_model(db, storage)
        assert sum(model.alphas.values()) == pytest.approx(2 + 5)
        record = db.latest_version()
        assert (record.version, record.kind, record.n_responses) == (v, VersionKind.INCREMENTAL, 5)
        with pytest.raises(RuntimeError, match="No new responses"):
            update.incremental_update()

    def test_response_recorded_during_an_update_is_used_next_time(self, ts_config, db, storage):
        """Regression: a response committed while an update ran was skipped forever."""
        _seed_model(ts_config, db, storage)
        assign = AssignmentService(ts_config, db, storage)
        assign.load_model()
        update = ModelUpdateService(ts_config, db, storage)
        _assign_and_respond(assign, db, range(3))
        assign.assign("late", {"age": 1})

        real_query = update._query

        def query_then_respond(*where):
            rows = real_query(*where)
            db.record_response("late", 1)  # arrives after the query, before the commit
            return rows

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(update, "_query", query_then_respond)
            update.incremental_update()
        assert db.get_participant("late", ["trained_version"])["trained_version"] is None
        update.incremental_update()
        assert sum(_latest_model(db, storage).alphas.values()) == pytest.approx(2 + 4)

    def test_full_retrain_after_incrementals_matches(self, ts_config, db, storage):
        _seed_model(ts_config, db, storage)
        assign = AssignmentService(ts_config, db, storage)
        assign.load_model()
        update = ModelUpdateService(ts_config, db, storage)
        _assign_and_respond(assign, db, range(3), response=1)
        update.incremental_update()
        _assign_and_respond(assign, db, range(3, 6), response=0)
        update.incremental_update()
        incremental = _latest_model(db, storage)
        update.train()
        full = _latest_model(db, storage)
        assert full.alphas == pytest.approx(incremental.alphas)
        assert full.betas == pytest.approx(incremental.betas)

    def test_errors_propagate_instead_of_silently_retraining(self, db, storage):
        config = _config(ModelType.TSALLIS_INF)
        _seed_model(config, db, storage)
        db.upsert_participant("p1", {"processed_data": {"age": 1.0}, "treatment": "A"})
        db.record_response("p1", 1)  # no assignment_probs → no logged propensity
        with pytest.raises(ValueError, match="logged propensity"):
            ModelUpdateService(config, db, storage).incremental_update()
        assert db.latest_version().kind == VersionKind.INITIAL

    def test_tsallis_uses_logged_propensities(self, db, storage):
        config = _config(ModelType.TSALLIS_INF, hyperparameters={"outcome_mode": "loss"})
        _seed_model(config, db, storage)
        for pid, t, p in [("a", "A", 0.25), ("b", "B", 0.5)]:
            db.upsert_participant(
                pid, {"processed_data": {"age": 1.0}, "treatment": t, "assignment_probs": {t: p}}
            )
            db.record_response(pid, 1.0)
        ModelUpdateService(config, db, storage).incremental_update()
        model = _latest_model(db, storage)
        assert isinstance(model, TsallisInfModel)
        assert model.cumulative_losses == pytest.approx({"A": 4.0, "B": 2.0})

    def test_bwd_replays_every_assignment(self, db, storage):
        config = _config(ModelType.BWD, seed=1)
        _seed_model(config, db, storage)
        assign = AssignmentService(config, db, storage)
        assign.load_model()
        for i in range(6):
            assign.assign(f"p{i}", {"age": float(i)})
        db.record_response("p0", 1)
        ModelUpdateService(config, db, storage).incremental_update()  # falls back to train
        model = _latest_model(db, storage)
        assert isinstance(model, BWDModel)
        assert model.metadata.n_training_samples == 6
        record = db.latest_version()
        assert (record.kind, record.n_responses) == (VersionKind.FULL, 1)
        assert db.count_participants([Predicate.RESPONDED, Predicate.UNTRAINED]) == 0

    def test_bwd_restart_absorbs_assignments_after_the_loaded_version(self, db, storage):
        """Regression: a restarted service served a walk missing recent assignments."""
        config = _config(ModelType.BWD, seed=3)
        _seed_model(config, db, storage)
        live = AssignmentService(config, db, storage)
        live.load_model()
        for i in range(8):
            live.assign(f"p{i}", {"age": float(i)})

        restarted = AssignmentService(config, db, storage)
        restarted.load_model()
        assert restarted.model.to_dict()["state"] == live.model.to_dict()["state"]
        assert restarted.model.to_dict()["rng_state"] == live.model.to_dict()["rng_state"]
        assert restarted.assign("next", {"age": 1.0}) == live.model.result_type.from_label(
            db.get_participant("next", ["treatment"])["treatment"]
        )

    def test_bwd_retrain_keeps_assignments_made_while_training(self, db, storage):
        config = _config(ModelType.BWD, seed=4)
        _seed_model(config, db, storage)
        assign = AssignmentService(config, db, storage)
        assign.load_model()
        for i in range(5):
            assign.assign(f"p{i}", {"age": float(i)})
        version = ModelUpdateService(config, db, storage).train()
        for i in range(5, 8):  # assigned after the training query, before the swap
            assign.assign(f"p{i}", {"age": float(i)})
        expected = assign.model.to_dict()["state"]
        assign.load_model(version)
        assert assign.model.metadata.n_training_samples == 8
        assert assign.model.to_dict()["state"] == expected

    def test_static_model(self, config, db, storage):
        update = ModelUpdateService(config, db, storage)
        v = update.ensure_initial_model()
        assert update.incremental_update() == v
        assert update.train() != v  # a manual rebuild still records a version


# ── MonitorService ──


class TestResponseValidation:
    def _svc(self, config, db, storage) -> AssignmentService:
        _seed_model(config, db, storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()
        svc.assign("p1", {"age": 30})
        return svc

    @pytest.mark.parametrize("bad", ["yes", float("nan"), [1], {"r": 1}])
    def test_outcome_model_needs_a_number(self, ts_config, db, storage, bad):
        svc = self._svc(ts_config, db, storage)
        with pytest.raises(ValueError, match="finite numeric"):
            svc.record_response("p1", bad)
        assert db.get_participant("p1", ["response"])["response"] is None

    def test_numbers_and_booleans_accepted(self, ts_config, db, storage):
        svc = self._svc(ts_config, db, storage)
        svc.record_response("p1", True)
        assert db.get_participant("p1", ["response"])["response"] is True

    def test_outcome_block_is_enforced(self, db, storage):
        config = _config(ModelType.THOMPSON_SAMPLING).model_copy(
            update={"outcome": OutcomeConfig(type=OutcomeType.BINARY)}
        )
        svc = self._svc(config, db, storage)
        with pytest.raises(ValueError, match="0 or 1"):
            svc.record_response("p1", 0.5)
        svc.record_response("p1", 1)

    def test_static_model_accepts_any_non_null_value(self, config, db, storage):
        svc = self._svc(config, db, storage)
        with pytest.raises(ValueError, match="null"):
            svc.record_response("p1", None)
        svc.record_response("p1", {"clicked": True})

    def test_unassigned_participant(self, config, db, storage):
        svc = self._svc(config, db, storage)
        with pytest.raises(KeyError):
            svc.record_response("nobody", 1)


class TestExperimentSeed:
    def test_retrains_keep_the_initial_seed(self, db, storage):
        config = _config(ModelType.THOMPSON_SAMPLING)  # no seed configured
        _seed_model(config, db, storage)
        seed = _latest_model(db, storage).seed
        assert experiment_seed(db, storage) == seed
        svc = AssignmentService(config, db, storage)
        svc.load_model()
        _assign_and_respond(svc, db, range(4))
        ModelUpdateService(config, db, storage).train()
        assert _latest_model(db, storage).seed == seed

    def test_assignment_is_reproducible_from_version_and_participant(self, db, storage):
        """The stored version, processed covariates and participant id determine
        the logged treatment and probabilities (no dependence on process history)."""
        config = _config(ModelType.THOMPSON_SAMPLING)
        _seed_model(config, db, storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()
        _assign_and_respond(svc, db, range(5))
        row = db.get_participant("p4", ["treatment", "assignment_probs", "processed_data"])
        model = _latest_model(db, storage)
        x = features_to_array(row["processed_data"], svc.feature_names)
        assert model.assign(x, key="p4").to_label() == row["treatment"]
        assert model.last_assignment_probs == row["assignment_probs"]


class TestMonitorService:
    def test_static_models_never_update(self, config, db, storage):
        _seed_model(config, db, storage)
        assign = AssignmentService(config, db, storage)
        assign.load_model()
        _assign_and_respond(assign, db, range(20))
        assert MonitorService(config, db).check_thresholds() == MonitorAction.NONE

    def test_incremental_then_retrain_cadence(self, ts_config, db, storage):
        """Regression: one shared counter reset at every update, so retrains never ran."""
        _seed_model(ts_config, db, storage)
        assign = AssignmentService(ts_config, db, storage)
        assign.load_model()
        update = ModelUpdateService(ts_config, db, storage)
        monitor = MonitorService(ts_config, db)  # incremental_every=3, retrain_every=10

        actions = []
        for i in range(12):
            _assign_and_respond(assign, db, range(i, i + 1))
            action = monitor.check_thresholds()
            actions.append(action)
            if action == MonitorAction.INCREMENTAL_UPDATE:
                update.incremental_update()
            elif action == MonitorAction.FULL_RETRAIN:
                update.train()

        incremental, full, none = (
            MonitorAction.INCREMENTAL_UPDATE,
            MonitorAction.FULL_RETRAIN,
            MonitorAction.NONE,
        )
        assert actions == [none, none, incremental] * 3 + [full, none, none]

    def test_nothing_due_initially(self, ts_config, db, storage):
        _seed_model(ts_config, db, storage)
        assert MonitorService(ts_config, db).check_thresholds() == MonitorAction.NONE


# ── AssignmentService with a feature graph ──


@pytest.fixture()
def norm_config() -> ExperimentConfig:
    """Standardize age and income together; income is optional with a default."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="norm-experiment"),
        covariates={
            "age": NumericCovariate(),
            "income": NumericCovariate(default=50_000.0),
        },
        features={"x": FeatureConfig(inputs=["age", "income"], steps=["standard"])},
        output="x",
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(type=ModelType.FIXED_PROBABILITY),
    )


def _stats(svc: AssignmentService) -> dict:
    return json.loads(svc._preprocessor.to_json())


class TestDueUpdate:
    def _due(
        self,
        final: int | None = None,
        *,
        total: int,
        untrained: int,
        latest: int | None = None,
        baseline: int = 0,
    ) -> MonitorAction:
        updates = UpdatesConfig(incremental_every=5, retrain_every=20, final_update_at=final)
        return due_update(
            updates,
            total=lambda: total,
            untrained=lambda: untrained,
            latest=lambda: latest,
            baseline=lambda: baseline,
        )

    def test_thresholds(self):
        assert self._due(total=4, untrained=4) is MonitorAction.NONE
        assert self._due(total=5, untrained=5) is MonitorAction.INCREMENTAL_UPDATE
        assert self._due(total=20, untrained=5, latest=15) is MonitorAction.FULL_RETRAIN
        assert self._due(total=20, untrained=0, latest=20, baseline=20) is MonitorAction.NONE

    def test_final_update(self):
        due = self._due(final=7, total=7, untrained=2, latest=5)
        assert due is MonitorAction.INCREMENTAL_UPDATE
        assert self._due(final=7, total=40, untrained=33, latest=7) is MonitorAction.NONE

    def test_counts_only_what_the_rule_needs(self):
        updates = UpdatesConfig(incremental_every=5, retrain_every=20, final_update_at=7)
        due = due_update(
            updates,
            total=lambda: 40,
            untrained=lambda: pytest.fail("untrained counted"),
            latest=lambda: 7,
            baseline=lambda: pytest.fail("baseline looked up"),
        )
        assert due is MonitorAction.NONE

    def test_update_kind(self):
        inc, full = MonitorAction.INCREMENTAL_UPDATE, MonitorAction.FULL_RETRAIN
        assert update_kind(inc, ThompsonSamplingModel) is VersionKind.INCREMENTAL
        assert update_kind(full, ThompsonSamplingModel) is VersionKind.FULL
        assert update_kind(inc, BWDModel) is VersionKind.FULL
        assert update_kind(inc, FixedProbabilityModel) is None
        assert update_kind(MonitorAction.NONE, ThompsonSamplingModel) is None


class TestAssignmentServicePreprocessing:
    def test_processed_data_is_the_feature_vector(self, norm_config, db, storage):
        _seed_model(norm_config, db, storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()
        for i in range(5):
            svc.assign(f"p{i}", {"age": 20 + 10 * i, "income": 1000.0 * i})
        rows = [db.get_participant(f"p{i}", ["processed_data"]) for i in range(5)]
        assert all(set(r["processed_data"]) == {"age", "income"} for r in rows)
        assert len({r["processed_data"]["age"] for r in rows}) > 1

    def test_missing_optional_covariate_uses_default(self, norm_config, db, storage):
        """Regression: a missing optional normalized covariate used to raise KeyError."""
        _seed_model(norm_config, db, storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()
        svc.assign("p1", {"age": 30})
        assert db.get_participant("p1", ["raw_data"])["raw_data"] == {"age": 30}

    def test_missing_required_covariate_raises(self, norm_config, db, storage):
        _seed_model(norm_config, db, storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()
        with pytest.raises(ValueError, match="Missing required covariate: age"):
            svc.assign("p1", {"income": 1.0})
        assert db.get_participant("p1", ["treatment"]) is None

    def test_state_survives_model_reload(self, norm_config, db, storage):
        """Regression: loading a new model version used to reset normalizer statistics."""
        _seed_model(norm_config, db, storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()
        for i in range(5):
            svc.assign(f"p{i}", {"age": 20 + 10 * i})
        before = _stats(svc)
        svc.load_model(ModelUpdateService(norm_config, db, storage).train())
        assert _stats(svc) == before

    def test_state_restored_by_a_fresh_service(self, norm_config, db, storage):
        _seed_model(norm_config, db, storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()
        for i in range(5):
            svc.assign(f"p{i}", {"age": 20 + 10 * i})
        svc.save_preprocessor()

        fresh = AssignmentService(norm_config, db, storage)
        fresh.load_model()
        assert _stats(fresh) == _stats(svc)

    def test_predict_normalizes_without_learning(self, norm_config, db, storage):
        """Regression: Experiment.predict used to skip normalization entirely."""
        _seed_model(norm_config, db, storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()
        for i in range(5):
            svc.assign(f"p{i}", {"age": 20 + 10 * i})
        before = _stats(svc)
        probs = svc.predict({"age": 1e6})
        assert probs == pytest.approx({"A": 0.5, "B": 0.5})
        assert _stats(svc) == before

    def test_save_preprocessor_without_model_raises(self, norm_config, db, storage):
        svc = AssignmentService(norm_config, db, storage)
        with pytest.raises(RuntimeError, match="No model loaded"):
            svc.save_preprocessor()

    def test_feature_names(self, norm_config, db, storage):
        assert AssignmentService(norm_config, db, storage).feature_names == ["age", "income"]

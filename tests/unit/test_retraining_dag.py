"""
Unit tests for the retraining DAG's task functions (airflow/dags/retraining_pipeline.py).

Airflow is not installed on the host or in CI (apache-airflow 2.7.3 needs Python < 3.12),
so a minimal fake `airflow` package is placed in sys.modules before the DAG file is
imported. Task functions are called with a fake context whose task_instance keeps XComs
in a dict.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

DAG_PATH = Path(__file__).resolve().parents[2] / "airflow" / "dags" / "retraining_pipeline.py"


class FakeSkipException(Exception):
    """Stands in for airflow.exceptions.AirflowSkipException."""


class FakeOperator:
    def __init__(self, task_id, python_callable=None, **kwargs):
        self.task_id = task_id
        self.python_callable = python_callable

    def __rshift__(self, other):
        return other


class FakeDAG:
    def __init__(self, dag_id, **kwargs):
        self.dag_id = dag_id
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeTaskInstance:
    """xcom_push/xcom_pull backed by a dict keyed by (task_id, key)."""

    def __init__(self, xcoms=None):
        self.xcoms = dict(xcoms or {})
        self.task_id = None

    def xcom_push(self, key, value):
        self.xcoms[(self.task_id, key)] = value

    def xcom_pull(self, task_ids, key):
        return self.xcoms.get((task_ids, key))


class FakeDecisionsRepository:
    """Captures retraining_decisions inserts instead of writing to PostgreSQL."""

    inserts: list = []

    def insert(self, **kwargs):
        FakeDecisionsRepository.inserts.append(kwargs)
        return f"decision-{len(FakeDecisionsRepository.inserts)}"

    def get_last_promotion_time(self):
        return None


@pytest.fixture
def dag_module(monkeypatch):
    airflow = types.ModuleType("airflow")
    airflow.DAG = FakeDAG
    exceptions = types.ModuleType("airflow.exceptions")
    exceptions.AirflowSkipException = FakeSkipException
    operators = types.ModuleType("airflow.operators")
    python_operators = types.ModuleType("airflow.operators.python")
    python_operators.PythonOperator = FakeOperator
    python_operators.BranchPythonOperator = FakeOperator
    for name, module in {
        "airflow": airflow,
        "airflow.exceptions": exceptions,
        "airflow.operators": operators,
        "airflow.operators.python": python_operators,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("retraining_pipeline_under_test", DAG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def decisions(monkeypatch):
    FakeDecisionsRepository.inserts = []
    monkeypatch.setattr(
        "src.storage.repositories.RetrainingDecisionsRepository", FakeDecisionsRepository
    )
    return FakeDecisionsRepository.inserts


def _context(ti, task_id, dag_run=None):
    ti.task_id = task_id
    return {"task_instance": ti, "dag_run": dag_run}


CHECK = "check_retraining_needed"
TRAIN = "train_shadow_model"
EVALUATE = "evaluate_models_replay"
GATE = "run_evaluation_gate"


def _after_check(extra=None):
    xcoms = {
        (CHECK, "trigger_reason"): "manual",
        (CHECK, "production_version"): 3,
        (CHECK, "coverage_stats"): {"labeled_predictions": 300, "coverage_rate": 0.5},
        (CHECK, "drift_detected"): False,
        (CHECK, "drift_details"): {"drift_share": 0.1, "drifted_feature_names": []},
    }
    xcoms.update(extra or {})
    return FakeTaskInstance(xcoms)


class TestDagDefinition:
    def test_dag_settings(self, dag_module):
        assert dag_module.default_args["retries"] == 0
        assert dag_module.dag.kwargs["max_active_runs"] == 1
        assert dag_module.dag.kwargs["catchup"] is False
        assert dag_module.dag.kwargs["start_date"].tzinfo is not None
        assert "provide_context" not in DAG_PATH.read_text(encoding="utf-8")


class TestTriggerReason:
    @pytest.mark.parametrize(
        "dag_run,expected",
        [
            (
                SimpleNamespace(conf={"trigger_reason": "drift_alert"}, run_type="manual"),
                "drift_alert",
            ),
            (SimpleNamespace(conf={"trigger_reason": "bogus"}, run_type="manual"), "manual"),
            (SimpleNamespace(conf={}, run_type="manual"), "manual"),
            (SimpleNamespace(conf=None, run_type="scheduled"), "scheduled"),
            (None, "scheduled"),
        ],
    )
    def test_resolution(self, dag_module, dag_run, expected):
        assert dag_module._resolve_trigger_reason({"dag_run": dag_run}) == expected


class TestTrainingAborted:
    """Failure path (a): training aborts -> skip decision + downstream tasks skipped."""

    def test_aborted_training_records_skip_and_skips_downstream(
        self, dag_module, decisions, monkeypatch
    ):
        predictions = pd.DataFrame(
            {
                "prediction_id": [f"p{i}" for i in range(10)],
                "application_date": pd.date_range("2026-11-19", periods=10, freq="min"),
            }
        )
        labels = pd.DataFrame({"prediction_id": ["p1"], "true_label": [1]})
        monkeypatch.setattr(
            "src.storage.prediction_logger.get_prediction_logger",
            lambda: SimpleNamespace(get_predictions_with_features=lambda: predictions),
        )
        monkeypatch.setattr(
            "src.storage.label_store.get_label_store",
            lambda: SimpleNamespace(get_labeled_predictions=lambda *a: labels),
        )

        class AbortingTrainer:
            FEATURE_COLUMNS: list = []

            def prepare_training_data_temporal(self, **kwargs):
                assert kwargs["min_eval_samples"] == dag_module.MIN_EVAL_SAMPLES
                status = {"valid": False, "message": "Eval set too small: 3 < 100", "issues": []}
                return None, None, None, None, status

            def train_shadow_model(self, *args, **kwargs):
                return None, "run-1", {"status": "aborted", "reason": "Eval set too small: 3 < 100"}

        monkeypatch.setattr("src.retraining.shadow_trainer.ShadowModelTrainer", AbortingTrainer)

        ti = _after_check()
        with pytest.raises(FakeSkipException):
            dag_module.train_shadow_model(**_context(ti, TRAIN))

        assert ti.xcoms[(TRAIN, "training_status")] == "aborted"
        assert (TRAIN, "shadow_version") not in ti.xcoms
        assert len(decisions) == 1
        recorded = decisions[0]
        assert recorded["action"] == "skip"
        assert recorded["trigger_reason"] == "manual"
        assert recorded["decision_details"]["failed_gate"] == "training_aborted"
        assert "Eval set too small" in recorded["decision_details"]["reason"]
        assert recorded["decision_details"]["production_model_version"] == 3

        # The replay task is skipped too (no shadow version), not failed
        with pytest.raises(FakeSkipException):
            dag_module.evaluate_models_replay(**_context(ti, EVALUATE))

    def test_empty_evaluation_window_is_treated_as_abort(self, dag_module, decisions, monkeypatch):
        predictions = pd.DataFrame(
            {
                "prediction_id": ["p1", "p2"],
                "application_date": pd.date_range("2026-11-19", periods=2, freq="min"),
            }
        )
        monkeypatch.setattr(
            "src.storage.prediction_logger.get_prediction_logger",
            lambda: SimpleNamespace(get_predictions_with_features=lambda: predictions),
        )
        monkeypatch.setattr(
            "src.storage.label_store.get_label_store",
            lambda: SimpleNamespace(
                get_labeled_predictions=lambda *a: pd.DataFrame(
                    {"prediction_id": ["p1"], "true_label": [0]}
                )
            ),
        )

        seen = {}

        class EmptyWindowTrainer:
            def prepare_training_data_temporal(self, **kwargs):
                raise ValueError("Empty evaluation window")

            def train_shadow_model(self, *args, validation_status=None, **kwargs):
                seen["status"] = validation_status
                return None, "run-2", {"status": "aborted", "reason": validation_status["message"]}

        monkeypatch.setattr("src.retraining.shadow_trainer.ShadowModelTrainer", EmptyWindowTrainer)

        ti = _after_check()
        with pytest.raises(FakeSkipException):
            dag_module.train_shadow_model(**_context(ti, TRAIN))

        assert seen["status"]["valid"] is False
        assert decisions[0]["decision_details"]["failed_gate"] == "training_aborted"


class TestGateFailurePaths:
    """Failure path (b): the gate throws -> minimal decision, reject branch, no crash later."""

    def _gate_inputs(self):
        return _after_check(
            {
                (TRAIN, "shadow_version"): "7",
                (TRAIN, "shadow_run_id"): "run-7",
                (EVALUATE, "is_first_deployment"): False,
                (EVALUATE, "production_version"): 3,
                (EVALUATE, "prod_metrics"): {"num_samples": 300},
                (EVALUATE, "shadow_metrics"): {"num_samples": 300},
                (EVALUATE, "comparison"): {"roc_auc_improvement_pct": 5.0, "brier_change": 0.0},
            }
        )

    def test_gate_exception_pushes_minimal_decision_and_rejects(
        self, dag_module, decisions, monkeypatch
    ):
        class ExplodingGate:
            def __init__(self, **kwargs):
                pass

            def evaluate(self, **kwargs):
                raise RuntimeError("boom")

        monkeypatch.setattr("src.retraining.evaluation_gate.EvaluationGate", ExplodingGate)

        ti = self._gate_inputs()
        branch = dag_module.run_evaluation_gate(**_context(ti, GATE))

        assert branch == "reject_shadow_model"
        decision = ti.xcoms[(GATE, "decision")]
        assert decision["final_decision"] is False
        assert decision["failed_gate"] == "gate_error"
        assert decision["reason"] == ["gate error: boom"]
        assert decisions[0]["action"] == "reject"
        assert decisions[0]["decision_details"]["failed_gate"] == "gate_error"

    def test_gate_success_records_lineage(self, dag_module, decisions, monkeypatch):
        class PassingGate:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def evaluate(self, **kwargs):
                return True, {"final_decision": True, "reason": ["All gates passed."]}

        monkeypatch.setattr("src.retraining.evaluation_gate.EvaluationGate", PassingGate)

        ti = self._gate_inputs()
        branch = dag_module.run_evaluation_gate(**_context(ti, GATE))

        assert branch == "promote_shadow_model"
        assert decisions[0]["action"] == "promote"
        assert decisions[0]["trigger_reason"] == "manual"
        details = decisions[0]["decision_details"]
        assert details["production_model_version"] == 3
        assert details["shadow_model_version"] == "7"
        assert details["auc_improvement_pct"] == 5.0
        # The decision id is passed on so model_versions.decision_id links to it
        assert ti.xcoms[(GATE, "decision_id")] == "decision-1"
        assert ti.xcoms[(GATE, "decision")]["decision_id"] == "decision-1"

    @pytest.mark.parametrize("task", ["reject_model", "promote_model"])
    def test_promote_and_reject_tolerate_missing_decision(self, dag_module, monkeypatch, task):
        calls = {}

        class FakePromoter:
            def promote_to_production(self, **kwargs):
                calls["promote"] = kwargs
                return {"success": True, "new_production_version": "7"}

            def reject_shadow_model(self, **kwargs):
                calls["reject"] = kwargs
                return {"success": True}

        monkeypatch.setattr("src.retraining.model_promoter.ModelPromoter", FakePromoter)

        ti = FakeTaskInstance({(TRAIN, "shadow_run_id"): "run-7"})  # no decision pushed
        getattr(dag_module, task)(**_context(ti, task))

        made = calls["reject"] if task == "reject_model" else calls["promote"]
        assert made["evaluation_decision"] == {}
        assert made["decision_id"] is None

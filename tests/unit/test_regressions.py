"""
Regression tests for runtime-critical behaviour.

Verifies:
1. Drift artifact persistence (drift_summary_ref and HTML/JSON report refs).
2. Data context normalization (labeled_samples vs labeled_predictions, coverage_rate vs
   coverage_pct) in retraining_decisions and in the evaluation gate.
3. model_versions upserts (ROC-AUC, lineage).
4. Model rejection, promotion and rollback paths (registry + model_versions).
5. Dataset and reference hashes independent of the OS line ending.
"""

from unittest.mock import MagicMock, patch
import pytest
from datetime import datetime

from src.analytics.drift_detection import DriftDetector
from src.retraining.model_promoter import ModelPromoter
from src.retraining.evaluation_gate import EvaluationGate
from src.storage.repositories import ModelVersionsRepository, RetrainingDecisionsRepository


@pytest.mark.unit
@pytest.mark.regression
class TestRegressions:
    """Runtime-critical behaviour that must keep working."""

    def test_drift_artifact_persistence(
        self,
        temp_monitoring_dir,
        sample_reference_data,
        sample_predictions_df,
        feature_columns,
        numerical_features,
    ):
        """
        Regression: DriftDetector._save_outputs must return drift_summary_ref and drift_report_ref.
        """
        detector = DriftDetector(
            reference_data=sample_reference_data,
            feature_columns=feature_columns,
            numerical_features=numerical_features,
        )

        results = detector.detect_drift(
            sample_predictions_df,
            report_dir=temp_monitoring_dir,
            html_policy="always",
        )

        assert "drift_summary_ref" in results
        assert "drift_report_ref" in results
        assert results["drift_summary_ref"] is not None
        assert results["drift_report_ref"] is not None

    @patch("src.storage.repositories.get_db_manager")
    def test_retraining_decisions_data_context_normalization(self, mock_get_db):
        """
        Regression: RetrainingDecisionsRepository.insert must accept:
        - labeled_predictions -> labeled_samples
        - coverage_rate (0.0 - 1.0) -> coverage_pct (0 - 100)
        - label_coverage_pct -> coverage_pct
        """
        mock_db = MagicMock()
        mock_get_db.return_value = mock_db

        repo = RetrainingDecisionsRepository()

        # Case 1: labeled_predictions and coverage_rate
        data_context_1 = {
            "labeled_predictions": 150,
            "coverage_rate": 0.75,
        }
        repo.insert(
            timestamp=datetime.now(),
            trigger_reason="scheduled",
            action="promote",
            drift_context={"feature_drift_ratio": 0.1, "num_drifted_features": 1},
            data_context=data_context_1,
            decision_details={"reason": "Passed gate"},
        )

        query, params = mock_db.execute_query.call_args[0]
        # Check labeled_samples (index 8) and coverage_pct (index 9)
        assert params[8] == 150
        assert params[9] == 75.0

        # Case 2: labeled_samples and label_coverage_pct
        data_context_2 = {
            "labeled_samples": 200,
            "label_coverage_pct": 85.5,
        }
        repo.insert(
            timestamp=datetime.now(),
            trigger_reason="drift_alert",
            action="reject",
            drift_context={"drift_share": 0.3},
            data_context=data_context_2,
            decision_details={"reason": "Failed gate"},
        )

        query2, params2 = mock_db.execute_query.call_args[0]
        assert params2[8] == 200
        assert params2[9] == 85.5

    def test_evaluation_gate_coverage_rate_normalization(self):
        """
        Regression: EvaluationGate.evaluate must parse coverage_rate (0-1) as a percentage,
        as well as coverage_pct / label_coverage_pct (already in %).
        """
        gate = EvaluationGate(
            min_coverage_pct=50.0,
            promotion_cooldown_days=0,
            last_promotion_time_provider=lambda: None,
        )
        cm = {
            "true_positives": 15,
            "false_negatives": 15,
            "true_negatives": 260,
            "false_positives": 10,
        }
        metrics = {"num_samples": 300, "confusion_matrix": cm}
        comparison = {"roc_auc_improvement_pct": 5.0, "brier_change": 0.0}

        for coverage_stats, expected_pct, expected_pass in [
            ({"coverage_rate": 0.6}, 60.0, True),
            ({"coverage_rate": 0.4}, 40.0, False),
            ({"coverage_pct": 55.0}, 55.0, True),
            ({"label_coverage_pct": 45.0}, 45.0, False),
        ]:
            should_promote, decision = gate.evaluate(metrics, metrics, comparison, coverage_stats)
            coverage_gate = decision["gate_results"]["minimum_coverage"]
            assert coverage_gate["coverage_pct"] == pytest.approx(expected_pct)
            assert coverage_gate["passed"] is expected_pass
            assert should_promote is expected_pass
            if not expected_pass:
                assert decision["failed_gate"] == "insufficient_coverage"

    @patch("src.storage.repositories.get_db_manager")
    def test_model_versions_upsert_records_roc_auc_and_lineage(self, mock_get_db):
        """
        model_versions records ROC-AUC (the promotion metric) and, on conflict, only
        overwrites decision_id, trained_at and metrics when a new value is provided.
        """
        mock_db = MagicMock()
        mock_get_db.return_value = mock_db
        repo = ModelVersionsRepository()

        repo.insert_or_update(
            model_name="credit-risk-model",
            version="5",
            stage="Production",
            training_context={"trained_at": "2026-11-19T10:00:00", "promoted_at": "now"},
            metrics={
                "num_samples": 300,
                "primary_metrics": {"f1_score": 0.4, "roc_auc": 0.81},
                "calibration_metrics": {"brier_score": 0.06},
            },
            decision_id="decision-1",
        )

        query, params = mock_db.execute_query.call_args[0]
        assert "roc_auc" in query
        for column in ("decision_id", "trained_at", "f1_score", "brier_score", "roc_auc"):
            assert f"COALESCE(EXCLUDED.{column}, model_versions.{column})" in query
        assert params[1] == 5
        assert params[3] == "2026-11-19T10:00:00"  # trained_at
        assert params[8:12] == (0.4, 0.06, 0.81, 300)  # f1, brier, roc_auc, num_samples
        assert params[13] == "decision-1"

        # Flat metrics (initial training) are accepted too
        repo.insert_or_update(
            model_name="credit-risk-model",
            version=1,
            stage="Production",
            metrics={"f1_score": 0.3, "brier_score": 0.05, "roc_auc": 0.86, "num_samples": 30000},
        )
        _, params = mock_db.execute_query.call_args[0]
        assert params[8:12] == (0.3, 0.05, 0.86, 30000)
        assert params[13] is None

    @patch("src.retraining.model_promoter.ModelVersionsRepository")
    @patch("src.retraining.model_promoter.MlflowClient")
    def test_rejection_path_records_to_database(
        self, mock_client_cls, mock_repo_cls, temp_monitoring_dir
    ):
        """
        Regression: ModelPromoter.reject_shadow_model must record the rejection in ModelVersionsRepository.
        """
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_version = MagicMock()
        mock_version.version = "3"
        mock_client.get_latest_versions.return_value = [mock_version]
        mock_client.search_model_versions.return_value = [mock_version]

        mock_repo = MagicMock()
        mock_repo_cls.return_value = mock_repo

        promoter = ModelPromoter(model_name="credit-risk-model", decisions_path=temp_monitoring_dir)
        eval_decision = {
            "final_decision": False,
            "reason": ["Insufficient improvement"],
            "metrics": {"f1_score": 0.65},
            "trigger_context": {"trigger_reason": "scheduled"},
        }

        result = promoter.reject_shadow_model(
            shadow_run_id="run_12345",
            evaluation_decision=eval_decision,
            rejected_by="evaluation_gate",
        )

        assert result["success"] is True
        assert result["action"] == "rejected"
        assert mock_repo.insert_or_update.called
        call_kwargs = mock_repo.insert_or_update.call_args[1]
        assert call_kwargs["stage"] == "Archived"
        assert call_kwargs["version"] == 3

    @patch("src.retraining.model_promoter.ModelVersionsRepository")
    @patch("src.retraining.model_promoter.MlflowClient")
    def test_promotion_path_records_to_database(
        self, mock_client_cls, mock_repo_cls, temp_monitoring_dir
    ):
        """
        Regression: ModelPromoter.promote_to_production must promote the shadow version and record to database.
        """
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        # Mock current prod
        current_prod = MagicMock()
        current_prod.version = "1"
        # Mock shadow
        shadow_version = MagicMock()
        shadow_version.version = "2"

        mock_client.get_latest_versions.side_effect = lambda name, stages: (
            [current_prod] if stages == ["Production"] else [shadow_version]
        )
        mock_client.search_model_versions.return_value = [shadow_version]

        mock_repo = MagicMock()
        mock_repo_cls.return_value = mock_repo

        promoter = ModelPromoter(model_name="credit-risk-model", decisions_path=temp_monitoring_dir)
        eval_decision = {
            "final_decision": True,
            "metrics": {"f1_score": 0.85},
            "trigger_context": {"trigger_reason": "scheduled"},
        }

        result = promoter.promote_to_production(
            shadow_run_id="run_shadow_999",
            evaluation_decision=eval_decision,
        )

        assert result["success"] is True
        assert result["new_production_version"] == "2"
        assert mock_repo.insert_or_update.called
        call_kwargs = mock_repo.insert_or_update.call_args[1]
        assert call_kwargs["stage"] == "Production"
        assert call_kwargs["version"] == 2

        # The previous Production row must be archived BEFORE the new one is recorded,
        # or the one_production_model unique index rejects the insert
        call_names = [c[0] for c in mock_repo.method_calls]
        assert "archive_production_version" in call_names
        assert call_names.index("archive_production_version") < call_names.index("insert_or_update")

    @patch("src.retraining.model_promoter.ModelVersionsRepository")
    @patch("src.retraining.model_promoter.MlflowClient")
    def test_rollback_path(self, mock_client_cls, mock_repo_cls, temp_monitoring_dir):
        """
        Regression: ModelPromoter.rollback_to_version must transition target version back to Production.
        """
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        current_prod = MagicMock()
        current_prod.version = "2"
        mock_client.get_latest_versions.return_value = [current_prod]

        mock_repo = MagicMock()
        mock_repo_cls.return_value = mock_repo

        promoter = ModelPromoter(model_name="credit-risk-model", decisions_path=temp_monitoring_dir)
        result = promoter.rollback_to_version("1")

        assert result["success"] is True
        assert result["restored_version"] == "1"
        assert mock_client.transition_model_version_stage.called

    def test_dataset_hashes_ignore_os_line_endings(self, sample_reference_data):
        """
        to_csv() defaults to os.linesep, so the hashes must be computed with a fixed "\n":
        otherwise Windows would hash "\r\n" and never match the hashes made in the containers.
        """
        import hashlib
        import os

        from scripts.bootstrap_reference import compute_reference_hash, verify_reference_integrity
        from src.utils.dataset_fingerprint import compute_dataframe_hash

        lf_hash = hashlib.sha256(
            sample_reference_data.to_csv(index=False, lineterminator="\n").encode()
        ).hexdigest()

        with patch.object(os, "linesep", "\r\n"):
            assert compute_reference_hash(sample_reference_data) == lf_hash
            windows_fingerprint = compute_dataframe_hash(sample_reference_data)
        with patch.object(os, "linesep", "\n"):
            assert compute_dataframe_hash(sample_reference_data) == windows_fingerprint

        # The committed baseline (hashed inside a Linux container) verifies on any OS
        assert verify_reference_integrity("monitoring/reference") is True

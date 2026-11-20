"""
Integration tests for the monitoring pipeline.

Runs MonitoringJob.run_monitoring_job end to end (Evidently drift detection, report files,
trigger, database row) with the external pieces mocked: the prediction logger, the
monitoring_metrics repository, the MLflow Production lookup and the Airflow trigger.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts.bootstrap_reference import compute_reference_hash
from src.monitoring.monitoring_job import MonitoringJob


@pytest.fixture
def monitoring(tmp_path, sample_reference_data, monkeypatch):
    """A MonitoringJob over a temporary base reference and report folder."""
    monkeypatch.setenv("MONITORING_MIN_SAMPLES", "200")

    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    sample_reference_data.to_csv(reference_dir / "reference_data.csv", index=False)
    stored = pd.read_csv(reference_dir / "reference_data.csv")
    (reference_dir / "reference_metadata.json").write_text(
        json.dumps({"reference_hash": compute_reference_hash(stored), "source": "test"})
    )

    with patch("src.monitoring.monitoring_job.MonitoringMetricsRepository") as repo_cls:
        job = MonitoringJob(reference_dir=str(reference_dir), reports_dir=str(tmp_path / "reports"))
    job.metrics_repo = repo_cls.return_value
    return job, tmp_path / "reports"


def _live(predictions: pd.DataFrame, version: str = "1") -> pd.DataFrame:
    """The fixture's predictions as if they were served in the last hour by `version`."""
    df = predictions.copy()
    df["timestamp"] = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=30)
    df["model_version"] = version
    return df


def _run(job, predictions, trigger_result, html_reports="never"):
    fake_logger = MagicMock()
    fake_logger.get_recent_predictions.return_value = predictions
    with patch(
        "src.storage.prediction_logger.get_prediction_logger", return_value=fake_logger
    ), patch.object(job, "resolve_production_version", return_value="1"), patch(
        "src.monitoring.monitoring_job.maybe_trigger_retraining", return_value=trigger_result
    ) as trigger:
        result = job.run_monitoring_job(24, html_reports=html_reports)
    return result, trigger


class TestMonitoringPipeline:
    """Test suite for monitoring pipeline."""

    def test_clean_traffic_no_drift_and_row_recorded(self, monitoring, sample_predictions_df):
        job, reports = monitoring
        not_triggered = {"triggered": False, "reason": "below threshold", "dag_run_id": None}

        result, trigger = _run(job, _live(sample_predictions_df), not_triggered)

        assert result["status"] == "success"
        assert result["reference_version"] == "base"
        assert result["production_model_version"] == "1"
        assert result["drift_metrics"]["dataset_drift_detected"] is False
        assert result["retraining_trigger"] == not_triggered

        # the trigger always gets the summary and its file, and decides itself
        (drift_summary, summary_ref), _ = trigger.call_args
        assert (
            drift_summary["feature_drift_ratio"] == result["drift_metrics"]["feature_drift_ratio"]
        )
        assert Path(summary_ref).exists() and Path(summary_ref).parent == reports
        assert list(reports.glob("drift_report_*.html")) == []  # html_reports="never"

        insert = job.metrics_repo.insert.call_args.kwargs
        assert insert["num_predictions"] == len(sample_predictions_df)
        assert insert["lookback_hours"] == 24
        assert insert["retraining_triggered"] is False
        assert insert["drift_summary_ref"] == summary_ref
        assert insert["proxy_metrics"]["positive_rate"] == pytest.approx(
            sample_predictions_df["prediction"].mean()
        )

    def test_drift_triggers_retraining(self, monitoring, sample_predictions_df):
        job, reports = monitoring
        drifted = sample_predictions_df.copy()
        for col in ["MonthlyIncome", "DebtRatio", "age", "RevolvingUtilizationOfUnsecuredLines"]:
            drifted[col] = drifted[col] * 4 + 100
        drifted["NumberOfOpenCreditLinesAndLoans"] += 30
        triggered = {"triggered": True, "reason": "triggered", "dag_run_id": "drift_alert_x"}

        result, trigger = _run(job, _live(drifted), triggered, html_reports="always")

        drift = result["drift_metrics"]
        assert drift["dataset_drift_detected"] is True
        assert drift["feature_drift_ratio"] >= 0.3
        assert "MonthlyIncome" in drift["drifted_features"]
        trigger.assert_called_once()
        assert result["retraining_trigger"]["dag_run_id"] == "drift_alert_x"

        insert = job.metrics_repo.insert.call_args.kwargs
        assert insert["retraining_triggered"] is True
        assert insert["drift_summary"]["dataset_drift_detected"] is True
        assert insert["drift_summary"]["num_drifted_features"] == drift["num_drifted_features"]

        # the summary file names the reference and Production version it was compared with
        summary = json.loads(Path(result["drift_summary_ref"]).read_text())
        assert summary["reference_version"] == "base"
        assert summary["production_model_version"] == "1"
        assert Path(result["drift_report_ref"]).exists()  # html_reports="always"

    def test_other_model_versions_are_ignored(self, monitoring, sample_predictions_df):
        job, _ = monitoring
        never_called = {"triggered": False, "reason": "", "dag_run_id": None}

        result, trigger = _run(job, _live(sample_predictions_df, version="2"), never_called)

        # Production is v1: predictions served by v2 are not compared with v1's baseline
        assert result["status"] == "insufficient_data"
        assert result["num_predictions"] == 0
        trigger.assert_not_called()
        job.metrics_repo.insert.assert_not_called()

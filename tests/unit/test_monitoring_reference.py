"""
Unit tests for the version-scoped reference baseline and monitoring hygiene.

Covers: reference resolution per Production version, prediction filtering by model
version, the insufficient-data result, the baseline written at promotion and the
reference rows logged by the shadow trainer. MLflow and PostgreSQL are mocked.
"""

import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from scripts.bootstrap_reference import compute_reference_hash, verify_reference_integrity
from src.features.schema import FEATURE_COLUMNS
from src.monitoring.monitoring_job import MonitoringJob
from src.retraining.model_promoter import ModelPromoter


def _write_reference(directory: Path, df: pd.DataFrame, **extra) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    df.to_csv(directory / "reference_data.csv", index=False)
    metadata = {
        "reference_hash": compute_reference_hash(pd.read_csv(directory / "reference_data.csv"))
    }
    metadata.update(extra)
    (directory / "reference_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def _features(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({col: rng.random(n) for col in FEATURE_COLUMNS})


@pytest.fixture
def reference_root(tmp_path):
    _write_reference(tmp_path, _features(50, seed=1))
    return tmp_path


@pytest.fixture
def job(reference_root):
    with patch("src.monitoring.monitoring_job.MonitoringMetricsRepository"):
        return MonitoringJob(reference_dir=str(reference_root))


class TestReferenceResolution:
    def test_base_reference_without_a_version_baseline(self, job):
        label, data, _ = job.resolve_reference("3")
        assert label == "base"
        assert data is job.reference_data

    def test_unknown_version_uses_base_reference(self, job):
        assert job.resolve_reference(None)[0] == "base"

    def test_promoted_version_uses_its_own_baseline(self, job, reference_root):
        _write_reference(reference_root / "model_v5", _features(30, seed=2), model_version=5)

        label, data, metadata = job.resolve_reference("5")

        assert label == "model_v5"
        assert len(data) == 30
        assert metadata["model_version"] == 5
        # cached: the second call does not re-read (or re-verify) the files
        with patch("src.monitoring.monitoring_job.verify_reference_integrity") as verify:
            assert job.resolve_reference("5")[0] == "model_v5"
            verify.assert_not_called()

    def test_corrupt_version_baseline_falls_back_to_base(self, job, reference_root):
        _write_reference(reference_root / "model_v6", _features(30, seed=3))
        # tamper with the data after the hash was recorded
        (reference_root / "model_v6" / "reference_data.csv").write_text(
            _features(30, seed=4).to_csv(index=False), encoding="utf-8"
        )

        assert job.resolve_reference("6")[0] == "base"


class TestProductionVersionLookup:
    def test_mlflow_registry_first(self, job):
        client = MagicMock()
        client.get_latest_versions.return_value = [MagicMock(version="7")]
        with patch("mlflow.tracking.MlflowClient", return_value=client):
            assert job.resolve_production_version() == "7"

    def test_falls_back_to_model_versions_table(self, job):
        with patch("mlflow.tracking.MlflowClient", side_effect=RuntimeError("mlflow down")), patch(
            "src.monitoring.monitoring_job.ModelVersionsRepository"
        ) as repo:
            repo.return_value.get_production_version.return_value = 4
            assert job.resolve_production_version() == "4"

    def test_none_when_both_sources_fail(self, job):
        with patch("mlflow.tracking.MlflowClient", side_effect=RuntimeError("mlflow down")), patch(
            "src.monitoring.monitoring_job.ModelVersionsRepository",
            side_effect=RuntimeError("db down"),
        ):
            assert job.resolve_production_version() is None


class TestPredictionFiltering:
    def _recent(self):
        now = pd.Timestamp.now(tz="UTC")
        return pd.DataFrame(
            {
                "prediction_id": ["a", "b", "c", "d"],
                "timestamp": [now, now, now, now - pd.Timedelta(hours=30)],
                "model_version": ["3", "5", "5", "5"],
            }
        )

    def test_only_the_production_versions_predictions_in_the_window(self, job):
        fake_logger = MagicMock()
        fake_logger.get_recent_predictions.return_value = self._recent()
        with patch("src.storage.prediction_logger.get_prediction_logger", return_value=fake_logger):
            df = job.load_predictions(lookback_hours=24, model_version="5")

        assert df["prediction_id"].tolist() == ["b", "c"]
        fake_logger.get_recent_predictions.assert_called_once_with(days=1)

    def test_no_version_keeps_all_models(self, job):
        fake_logger = MagicMock()
        fake_logger.get_recent_predictions.return_value = self._recent()
        with patch("src.storage.prediction_logger.get_prediction_logger", return_value=fake_logger):
            df = job.load_predictions(lookback_hours=24, model_version=None)

        assert df["prediction_id"].tolist() == ["a", "b", "c"]

    def test_insufficient_data_reports_counts(self, job, monkeypatch):
        monkeypatch.setenv("MONITORING_MIN_SAMPLES", "200")
        with patch.object(job, "resolve_production_version", return_value="5"), patch.object(
            job, "load_predictions", return_value=pd.DataFrame({"prediction_id": range(42)})
        ):
            result = job.run_monitoring_job(24)

        assert result == {
            "status": "insufficient_data",
            "num_predictions": 42,
            "min_required": 200,
            "production_model_version": "5",
        }


class TestBaselineAtPromotion:
    def test_write_reference_baseline(self, tmp_path):
        source_csv = tmp_path / "artifact.csv"
        _features(25, seed=5).to_csv(source_csv, index=False)

        def download_artifacts(run_id, path, dst_path):
            assert path == "reference/reference_data.csv"
            target = Path(dst_path) / "reference_data.csv"
            shutil.copyfile(source_csv, target)
            return str(target)

        with patch("src.retraining.model_promoter.MlflowClient") as client_cls:
            client_cls.return_value.download_artifacts.side_effect = download_artifacts
            promoter = ModelPromoter(
                decisions_path=str(tmp_path / "decisions"),
                reference_root=str(tmp_path / "reference"),
            )
            directory = promoter.write_reference_baseline("run-9", "9")

        assert directory == str(tmp_path / "reference" / "model_v9")
        metadata = json.loads((Path(directory) / "reference_metadata.json").read_text())
        assert metadata["model_version"] == 9
        assert metadata["source"] == "shadow_evaluation_window"
        assert metadata["num_samples"] == 25
        assert metadata["features"] == FEATURE_COLUMNS
        assert verify_reference_integrity(directory) is True

    def test_baseline_failure_does_not_undo_promotion(self, tmp_path):
        with patch("src.retraining.model_promoter.MlflowClient") as client_cls, patch(
            "src.retraining.model_promoter.ModelVersionsRepository"
        ):
            client = client_cls.return_value
            client.search_model_versions.return_value = [MagicMock(version="9")]
            client.get_latest_versions.return_value = [MagicMock(version="8")]
            client.download_artifacts.side_effect = RuntimeError("artifact missing")

            promoter = ModelPromoter(
                decisions_path=str(tmp_path / "decisions"),
                reference_root=str(tmp_path / "reference"),
            )
            result = promoter.promote_to_production("run-9", {"metrics": {}})

        assert result["success"] is True
        assert result["new_production_version"] == "9"
        assert result["record"]["reference_baseline"] is None
        client.transition_model_version_stage.assert_any_call(
            name="credit-risk-model",
            version="9",
            stage="Production",
            archive_existing_versions=False,
        )


class TestShadowReferenceArtifact:
    @patch("src.retraining.shadow_trainer.mlflow")
    def test_evaluation_rows_are_logged_as_reference(self, mock_mlflow):
        from src.retraining.shadow_trainer import ShadowModelTrainer

        captured = {}

        def log_artifact(path, artifact_path=None):
            captured["artifact_path"] = artifact_path
            captured["rows"] = pd.read_csv(path)

        mock_mlflow.log_artifact.side_effect = log_artifact
        mock_mlflow.tracking.MlflowClient.return_value.search_model_versions.return_value = []

        rng = np.random.default_rng(0)
        X_train = pd.DataFrame({col: rng.random(60) for col in FEATURE_COLUMNS})
        X_eval = pd.DataFrame({col: rng.random(40) for col in reversed(FEATURE_COLUMNS)})
        y_train = pd.Series(rng.integers(0, 2, 60))
        y_eval = pd.Series(rng.integers(0, 2, 40))

        ShadowModelTrainer().train_shadow_model(X_train, y_train, X_eval[FEATURE_COLUMNS], y_eval)

        assert captured["artifact_path"] == "reference"
        assert list(captured["rows"].columns) == FEATURE_COLUMNS
        assert len(captured["rows"]) == 40

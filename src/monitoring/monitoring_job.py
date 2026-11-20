"""
Monitoring job: drift detection for the current Production model, plus the drift ->
retraining trigger.

Each run:
1. Resolves the current Production model version (MLflow registry, else model_versions)
2. Loads the last `lookback_hours` of predictions served by that version
3. Compares them with that version's reference baseline: monitoring/reference/model_v{N}/
   when a promoted model has one, else the base reference (the initial model's data)
4. Writes the drift summary (and per policy the Evidently HTML report)
5. Triggers the retraining DAG when drift exceeds the threshold (retraining_trigger)
6. Records the run in the monitoring_metrics table
"""

from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import pandas as pd
from datetime import datetime
import logging
from src.analytics.proxy_metrics import analyze_proxy_metrics
from src.analytics.drift_detection import DriftDetector, load_reference_data
from src.config import settings
from src.orchestration.retraining_trigger import maybe_trigger_retraining
from src.storage.repositories import ModelVersionsRepository, MonitoringMetricsRepository
from scripts.bootstrap_reference import verify_reference_integrity
from src.features.schema import (
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

BASE_REFERENCE_LABEL = "base"


class MonitoringJob:
    def __init__(
        self,
        reference_dir: str = "/app/monitoring/reference",
        reports_dir: str = "/app/monitoring/reports/drift_reports",
    ):
        # Base reference = the initial model's training data; promoted models get
        # their own baseline in <reference_dir>/model_v{N}/ (written by ModelPromoter)
        self.reference_dir = reference_dir
        self.reports_dir = reports_dir

        self.metrics_repo = MonitoringMetricsRepository()
        self._reference_cache: Dict[str, Tuple[pd.DataFrame, Dict]] = {}

        logger.info("Verifying reference data integrity...")
        self.reference_data, self.reference_metadata = self._load_reference(reference_dir)
        logger.info("Monitoring job initialized with PostgreSQL storage")

    # ------------------------------------------------------------------
    # Production version and its reference baseline
    # ------------------------------------------------------------------
    def _load_reference(self, directory: str) -> Tuple[pd.DataFrame, Dict]:
        """Verify and load a reference baseline once; later calls use the cache."""
        if directory not in self._reference_cache:
            verify_reference_integrity(directory)
            self._reference_cache[directory] = load_reference_data(directory)
        return self._reference_cache[directory]

    def resolve_production_version(self) -> Optional[str]:
        """Current Production version: MLflow registry first, model_versions table second."""
        try:
            import mlflow

            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            client = mlflow.tracking.MlflowClient()
            versions = client.get_latest_versions(settings.MODEL_NAME, stages=["Production"])
            if versions:
                return str(versions[0].version)
        except Exception as e:
            logger.warning(f"Could not read the Production version from MLflow: {e}")

        try:
            version = ModelVersionsRepository().get_production_version(settings.MODEL_NAME)
            if version is not None:
                return str(version)
        except Exception as e:
            logger.warning(f"Could not read the Production version from model_versions: {e}")

        return None

    def resolve_reference(
        self, production_version: Optional[str]
    ) -> Tuple[str, pd.DataFrame, Dict]:
        """
        (label, data, metadata) of the baseline to compare against: the Production
        version's own baseline when it exists and verifies, else the base reference.
        """
        if production_version:
            directory = Path(self.reference_dir) / f"model_v{production_version}"
            if (directory / "reference_data.csv").exists():
                try:
                    data, metadata = self._load_reference(str(directory))
                    return f"model_v{production_version}", data, metadata
                except Exception as e:
                    logger.error(
                        f"Reference baseline {directory} failed to load or verify ({e}); "
                        f"using the base reference instead"
                    )
        return BASE_REFERENCE_LABEL, self.reference_data, self.reference_metadata

    # ------------------------------------------------------------------
    # Monitoring run
    # ------------------------------------------------------------------
    def load_predictions(
        self, lookback_hours: int = 24, model_version: Optional[str] = None
    ) -> pd.DataFrame:
        """Predictions of the last `lookback_hours`, optionally only those of one model version."""
        from src.storage.prediction_logger import get_prediction_logger

        logger_inst = get_prediction_logger()
        days = max(1, -(-lookback_hours // 24))  # ceil: enough days to cover the window
        df = logger_inst.get_recent_predictions(days=days)

        if len(df) == 0:
            return df

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=lookback_hours)
            df = df[df["timestamp"] > cutoff]

        if model_version is not None and "model_version" in df.columns:
            df = df[df["model_version"].astype(str) == str(model_version)]
        return df

    def run_monitoring_job(
        self, lookback_hours: int = 24, html_reports: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run one monitoring pass.

        Args:
            lookback_hours: Window of predictions to analyse
            html_reports: Override of settings.DRIFT_HTML_REPORTS for this run
                ("always", "on_drift", "never")
        """
        run_timestamp = datetime.now()
        production_version = self.resolve_production_version()
        predictions = self.load_predictions(lookback_hours, model_version=production_version)
        min_samples = settings.MONITORING_MIN_SAMPLES

        if len(predictions) < min_samples:
            logger.info(
                f"Monitoring skipped: insufficient_data ({len(predictions)}/{min_samples}) "
                f"for Production v{production_version} in the last {lookback_hours}h"
            )
            return {
                "status": "insufficient_data",
                "num_predictions": len(predictions),
                "min_required": min_samples,
                "production_model_version": production_version,
            }

        reference_label, reference_data, reference_metadata = self.resolve_reference(
            production_version
        )

        # "partial" if any stage below fails; the scheduler logs this status
        results: Dict[str, Any] = {
            "status": "success",
            "timestamp": run_timestamp.isoformat(),
            "num_predictions": len(predictions),
            "production_model_version": production_version,
            "reference_version": reference_label,
        }

        # --- PROXY METRICS ---
        proxy_results: Dict[str, Any]
        try:
            proxy_results = analyze_proxy_metrics(predictions)
            results["proxy_metrics"] = proxy_results
        except Exception as e:
            proxy_results = {"status": "error", "error": str(e)}
            results["proxy_metrics"] = proxy_results
            results["status"] = "partial"

        # --- DRIFT DETECTION ---
        drift_summary: Dict[str, Any] = {}
        drift_summary_ref = None
        drift_ok = False
        try:
            drift_detector = DriftDetector(
                reference_data=reference_data,
                feature_columns=FEATURE_COLUMNS,
                numerical_features=NUMERICAL_FEATURES,
                categorical_features=CATEGORICAL_FEATURES,
                reference_metadata=reference_metadata,
            )
            drift_results = drift_detector.detect_drift(
                predictions,
                report_dir=self.reports_dir,
                html_policy=html_reports,
                extra_fields={
                    "reference_version": reference_label,
                    "production_model_version": production_version,
                    "num_predictions": len(predictions),
                },
            )
            if drift_results.get("status") in ("error", "parse_error"):
                results["status"] = "partial"
            else:
                drift_ok = True

            drift_summary = {
                "dataset_drift_detected": drift_results.get("dataset_drift_detected", False),
                "feature_drift_ratio": drift_results.get("drift_share", 0.0),
                "num_drifted_features": drift_results.get("num_drifted_features", 0),
                "drifted_features": [
                    f["feature"]
                    for f in drift_results.get("features", [])
                    if f.get("drift_detected")
                ],
            }

            drift_summary_ref = drift_results.get("drift_summary_ref")
            results["drift_metrics"] = drift_summary
            results["drift_summary_ref"] = drift_summary_ref
            results["drift_report_ref"] = drift_results.get("drift_report_ref")

            logger.info(
                f"Drift vs reference {reference_label} (Production v{production_version}, "
                f"{len(predictions)} predictions): "
                f"{drift_summary['num_drifted_features']}/{len(FEATURE_COLUMNS)} features drifted, "
                f"dataset drift={drift_summary['dataset_drift_detected']}"
            )

        except Exception as e:
            logger.exception(f"Drift detection failed in monitoring job: {e}")
            drift_summary = {"status": "error", "error": str(e)}
            results["drift_metrics"] = drift_summary
            results["status"] = "partial"

        # --- DRIFT -> RETRAINING TRIGGER ---
        if drift_ok:
            trigger = maybe_trigger_retraining(drift_summary, drift_summary_ref)
        else:
            trigger = {"triggered": False, "reason": "drift detection failed", "dag_run_id": None}
        results["retraining_trigger"] = trigger

        # --- WRITE TO DATABASE ---
        self._write_to_database(
            timestamp=run_timestamp,
            lookback_hours=lookback_hours,
            num_predictions=len(predictions),
            proxy_metrics=proxy_results,
            drift_summary=drift_summary,
            drift_summary_ref=drift_summary_ref,
            retraining_triggered=bool(trigger.get("triggered")),
        )

        return results

    def _write_to_database(
        self,
        timestamp: datetime,
        lookback_hours: int,
        num_predictions: int,
        proxy_metrics: Dict[str, Any],
        drift_summary: Dict[str, Any],
        drift_summary_ref: Any = None,
        retraining_triggered: bool = False,
    ):
        overall_stats = proxy_metrics.get("overall_stats", {})

        self.metrics_repo.insert(
            timestamp=timestamp,
            lookback_hours=lookback_hours,
            num_predictions=num_predictions,
            proxy_metrics={
                "positive_rate": overall_stats.get("positive_rate"),
                "probability_mean": overall_stats.get("probability_mean"),
                "probability_std": overall_stats.get("probability_std"),
                "entropy": proxy_metrics.get("entropy"),
            },
            drift_summary={
                "dataset_drift_detected": drift_summary.get("dataset_drift_detected", False),
                "feature_drift_ratio": drift_summary.get("feature_drift_ratio", 0.0),
                "num_drifted_features": drift_summary.get("num_drifted_features", 0),
            },
            drift_summary_ref=drift_summary_ref,
            retraining_triggered=retraining_triggered,
        )


_monitoring_job_instance: MonitoringJob | None = None


def run_monitoring_job(
    lookback_hours: int = 24, html_reports: Optional[str] = None
) -> Dict[str, Any]:
    """Module-level entrypoint used by the scheduler service and the scenario script."""
    global _monitoring_job_instance
    if _monitoring_job_instance is None:
        _monitoring_job_instance = MonitoringJob()
    return _monitoring_job_instance.run_monitoring_job(
        lookback_hours=lookback_hours, html_reports=html_reports
    )

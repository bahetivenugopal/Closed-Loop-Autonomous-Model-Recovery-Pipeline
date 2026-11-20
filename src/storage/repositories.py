"""
Repository layer: one class per table of the MLOps database.

Tables and views are defined in scripts/db/schema.sql and described in docs/database.md.
"""

import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
import logging
from .db_manager import get_db_manager

logger = logging.getLogger(__name__)


class MonitoringMetricsRepository:
    """
    Repository for monitoring_metrics table.

    Labels arrive asynchronously, so label counts are not stored here: retraining_decisions
    records them at decision time.
    """

    def __init__(self):
        self.db = get_db_manager()

    def insert(
        self,
        timestamp: datetime,
        lookback_hours: int,
        num_predictions: int,
        proxy_metrics: Dict,
        drift_summary: Dict,
        drift_summary_ref: str = None,
        retraining_triggered: bool = False,
    ) -> str:
        """
        Insert monitoring metrics.

        Args:
            timestamp: Monitoring run timestamp
            lookback_hours: Lookback window
            num_predictions: Number of predictions analyzed
            proxy_metrics: Dict with proxy metrics
            drift_summary: Dict with drift detection results
            drift_summary_ref: Reference to drift summary file
            retraining_triggered: Whether this run triggered the retraining DAG

        Returns:
            Record ID (UUID)
        """
        record_id = str(uuid.uuid4())

        query = """
        INSERT INTO monitoring_metrics (
            id, timestamp, lookback_hours, num_predictions,
            positive_rate, probability_mean, probability_std, entropy,
            dataset_drift_detected, feature_drift_ratio, num_drifted_features,
            drift_summary_ref, retraining_triggered
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        """

        params = (
            record_id,
            timestamp,
            lookback_hours,
            num_predictions,
            proxy_metrics.get("positive_rate"),
            proxy_metrics.get("probability_mean"),
            proxy_metrics.get("probability_std"),
            proxy_metrics.get("entropy"),
            drift_summary.get("dataset_drift_detected", False),
            drift_summary.get("feature_drift_ratio", 0.0),
            drift_summary.get("num_drifted_features", 0),
            drift_summary_ref,
            bool(retraining_triggered),
        )

        self.db.execute_query(query, params)
        logger.info(f"Inserted monitoring metrics: {record_id}")

        return record_id

    def triggered_within(self, minutes: int) -> bool:
        """True if a monitoring run triggered retraining in the last `minutes` (debounce)."""
        # timestamps are written as naive UTC (container time), so compare in UTC
        query = """
        SELECT EXISTS (
            SELECT 1 FROM monitoring_metrics
            WHERE retraining_triggered
              AND timestamp > (NOW() AT TIME ZONE 'UTC') - (%s * INTERVAL '1 minute')
        )
        """
        rows = self.db.execute_query(query, (int(minutes),))
        return bool(rows and rows[0][0])


class RetrainingDecisionsRepository:
    """
    Repository for retraining_decisions table.

    Each row also records the label data at decision time (labeled_samples, coverage_pct).
    The full gate results are kept in the JSON decision records written by ModelPromoter.
    """

    def __init__(self):
        self.db = get_db_manager()

    def insert(
        self,
        timestamp: datetime,
        trigger_reason: str,
        action: str,
        drift_context: Dict,
        data_context: Dict,
        decision_details: Dict,
    ) -> str:
        """
        Insert retraining decision.

        Args:
            timestamp: Decision timestamp
            trigger_reason: Why retraining was considered (scheduled/manual/drift_alert)
            action: Decision outcome (train/skip/promote/reject)
            drift_context: Drift information at decision time
            data_context: Data availability context (labels, coverage)
            decision_details: Gate results, reason, etc.

        Returns:
            Decision ID (UUID)
        """
        decision_id = str(uuid.uuid4())

        query = """
        INSERT INTO retraining_decisions (
            id, timestamp, trigger_reason, action,
            feature_drift_ratio, num_drifted_features, dataset_drift_detected, drifted_features,
            labeled_samples, coverage_pct,
            failed_gate, reason,
            shadow_model_version, production_model_version,
            f1_improvement_pct, auc_improvement_pct, brier_change,
            drift_summary_ref, evaluation_report_ref
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        """

        # Normalize data_context
        labeled_samples = None
        coverage_pct = None
        if data_context:
            if "labeled_samples" in data_context and data_context["labeled_samples"] is not None:
                labeled_samples = int(data_context["labeled_samples"])
            elif (
                "labeled_predictions" in data_context
                and data_context["labeled_predictions"] is not None
            ):
                labeled_samples = int(data_context["labeled_predictions"])

            if "coverage_pct" in data_context and data_context["coverage_pct"] is not None:
                coverage_pct = float(data_context["coverage_pct"])
            elif (
                "label_coverage_pct" in data_context
                and data_context["label_coverage_pct"] is not None
            ):
                coverage_pct = float(data_context["label_coverage_pct"])
            elif "coverage_rate" in data_context and data_context["coverage_rate"] is not None:
                coverage_pct = float(data_context["coverage_rate"]) * 100.0

        # Normalize drift_context
        feature_drift_ratio = None
        num_drifted_features = 0
        dataset_drift_detected = False
        drifted_features = []
        if drift_context:
            if (
                "feature_drift_ratio" in drift_context
                and drift_context["feature_drift_ratio"] is not None
            ):
                feature_drift_ratio = float(drift_context["feature_drift_ratio"])
            elif "drift_share" in drift_context and drift_context["drift_share"] is not None:
                feature_drift_ratio = float(drift_context["drift_share"])

            num_drifted_features = int(
                drift_context.get(
                    "num_drifted_features",
                    len(
                        drift_context.get(
                            "drifted_features", drift_context.get("drifted_feature_names", [])
                        )
                    ),
                )
            )
            dataset_drift_detected = bool(drift_context.get("dataset_drift_detected", False))
            drifted_features = drift_context.get(
                "drifted_features", drift_context.get("drifted_feature_names", [])
            )

        params = (
            decision_id,
            timestamp,
            trigger_reason,
            action,
            feature_drift_ratio,
            num_drifted_features,
            dataset_drift_detected,
            drifted_features,
            labeled_samples,
            coverage_pct,
            decision_details.get("failed_gate"),
            decision_details.get("reason"),
            decision_details.get("shadow_model_version"),
            decision_details.get("production_model_version"),
            decision_details.get("f1_improvement_pct"),
            decision_details.get("auc_improvement_pct"),
            decision_details.get("brier_change"),
            decision_details.get("drift_summary_ref"),
            decision_details.get("evaluation_report_ref"),
        )

        self.db.execute_query(query, params)
        logger.info(f"Inserted retraining decision: {decision_id} (action={action})")

        return decision_id

    def get_history(self, limit: int = 50) -> List[Dict]:
        """Get decision history."""
        query = """
        SELECT * FROM v_decision_history
        LIMIT %s
        """

        rows = self.db.execute_query(query, (limit,))

        columns = [
            "timestamp",
            "action",
            "trigger_reason",
            "feature_drift_ratio",
            "labeled_samples",
            "coverage_pct",
            "failed_gate",
            "reason",
            "shadow_model_version",
            "production_model_version",
        ]

        return [dict(zip(columns, row)) for row in rows]

    def count_by_action(self) -> Dict[str, int]:
        """Number of decisions per action (train/skip/promote/reject)."""
        rows = self.db.execute_query(
            "SELECT action, COUNT(*) FROM retraining_decisions GROUP BY action"
        )
        return {row[0]: int(row[1]) for row in rows}

    def get_last_promotion_time(self) -> Optional[datetime]:
        """Timestamp of the most recent 'promote' decision (None if there is none)."""
        rows = self.db.execute_query(
            "SELECT max(timestamp) FROM retraining_decisions WHERE action = 'promote'"
        )
        return rows[0][0] if rows else None


class ModelVersionsRepository:
    """
    Repository for model_versions table.

    The partial unique index one_production_model allows one Production row per model.
    """

    def __init__(self):
        self.db = get_db_manager()

    def insert_or_update(
        self,
        model_name: str,
        version: Any,
        stage: str,
        training_context: Dict = None,
        metrics: Dict = None,
        decision_id: str = None,
    ):
        """
        Insert or update model version.

        On conflict the stage and lifecycle timestamps are overwritten; decision_id,
        trained_at and the metrics are only updated when the new value is provided.

        Recording a second Production row for a model raises an error (one_production_model
        index): call archive_production_version first.
        """
        if training_context is None:
            training_context = {}

        query = """
        INSERT INTO model_versions (
            model_name, version, stage,
            trained_at, promoted_at, archived_at,
            trigger_reason, training_run_id,
            f1_score, brier_score, roc_auc, num_samples,
            feature_drift_ratio_at_training,
            decision_id
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON CONFLICT (model_name, version)
        DO UPDATE SET
            stage = EXCLUDED.stage,
            promoted_at = EXCLUDED.promoted_at,
            archived_at = EXCLUDED.archived_at,
            trained_at = COALESCE(EXCLUDED.trained_at, model_versions.trained_at),
            f1_score = COALESCE(EXCLUDED.f1_score, model_versions.f1_score),
            brier_score = COALESCE(EXCLUDED.brier_score, model_versions.brier_score),
            roc_auc = COALESCE(EXCLUDED.roc_auc, model_versions.roc_auc),
            num_samples = COALESCE(EXCLUDED.num_samples, model_versions.num_samples),
            decision_id = COALESCE(EXCLUDED.decision_id, model_versions.decision_id),
            updated_at = CURRENT_TIMESTAMP
        """

        f1_score = None
        brier_score = None
        roc_auc = None
        num_samples = None

        if metrics:
            if "primary_metrics" in metrics:
                f1_score = metrics["primary_metrics"].get("f1_score")
                roc_auc = metrics["primary_metrics"].get("roc_auc")
            elif "f1_score" in metrics:
                f1_score = metrics.get("f1_score")

            if roc_auc is None and "roc_auc" in metrics:
                roc_auc = metrics.get("roc_auc")

            if "calibration_metrics" in metrics:
                brier_score = metrics["calibration_metrics"].get("brier_score")
            elif "brier_score" in metrics:
                brier_score = metrics.get("brier_score")

            num_samples = metrics.get("num_samples")

        params = (
            model_name,
            int(version),
            stage,
            training_context.get("trained_at"),
            training_context.get("promoted_at"),
            training_context.get("archived_at"),
            training_context.get("trigger_reason"),
            training_context.get("training_run_id"),
            f1_score,
            brier_score,
            roc_auc,
            num_samples,
            training_context.get("feature_drift_ratio_at_training"),
            decision_id,
        )

        self.db.execute_query(query, params)
        logger.info(f"Upserted model version: {model_name} v{version} ({stage})")

    def get_production_version(self, model_name: str) -> Optional[int]:
        """Version recorded as Production in model_versions (None if there is none)."""
        rows = self.db.execute_query(
            "SELECT version FROM model_versions WHERE model_name = %s AND stage = 'Production'",
            (model_name,),
        )
        return int(rows[0][0]) if rows else None

    def archive_production_version(self, model_name: str, archived_at: Any = None) -> int:
        """
        Move the current Production row (if any) to Archived.

        Call this before recording a new Production version: the one_production_model
        unique index allows only ONE Production row per model_name.

        Returns:
            Number of rows archived (0 or 1)
        """
        query = """
        UPDATE model_versions
        SET stage = 'Archived', archived_at = %s, updated_at = CURRENT_TIMESTAMP
        WHERE model_name = %s AND stage = 'Production'
        """

        rowcount = self.db.execute_query(query, (archived_at or datetime.now(), model_name))
        logger.info(f"Archived {rowcount} Production row(s) for {model_name}")
        return rowcount


class PredictionsRepository:
    """
    Repository for predictions table.
    Enforces durability, JSONB features storage, and idempotent inserts.
    """

    def __init__(self):
        self.db = get_db_manager()

    def insert(
        self,
        prediction_id: str,
        timestamp: Any,
        model_version: str,
        prediction: int,
        probability: float,
        features: Dict[str, Any],
        application_date: Optional[Any] = None,
        request_id: Optional[str] = None,
    ) -> str:
        """
        Idempotent prediction insertion (ON CONFLICT DO NOTHING).
        """
        import json

        query = """
        INSERT INTO predictions (
            prediction_id, timestamp, model_version,
            prediction, probability, application_date,
            features, request_id
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON CONFLICT (prediction_id) DO NOTHING
        """

        features_json = json.dumps(features) if isinstance(features, dict) else str(features)

        params = (
            prediction_id,
            timestamp,
            str(model_version),
            int(prediction),
            float(probability),
            application_date or timestamp,
            features_json,
            request_id,
        )

        self.db.execute_query(query, params)
        logger.debug(f"Persisted prediction {prediction_id} to database")
        return prediction_id

    def get_by_id(self, prediction_id: str) -> Optional[Dict]:
        """Fetch single prediction record by ID."""
        import json

        query = """
        SELECT prediction_id, timestamp, model_version, prediction, probability, application_date, features, request_id
        FROM predictions
        WHERE prediction_id = %s
        """
        rows = self.db.execute_query(query, (prediction_id,))
        if not rows:
            return None
        r = rows[0]
        feats = r[6]
        if isinstance(feats, str):
            try:
                feats = json.loads(feats)
            except Exception:
                pass

        return {
            "prediction_id": r[0],
            "timestamp": r[1],
            "model_version": r[2],
            "prediction": r[3],
            "probability": r[4],
            "application_date": r[5],
            "features": feats,
            "request_id": r[7],
        }

    def get_recent_predictions(self, days: int = 30) -> List[Dict]:
        """Retrieve recent predictions within window."""
        import json

        query = """
        SELECT prediction_id, timestamp, model_version, prediction, probability, application_date, features, request_id
        FROM predictions
        WHERE timestamp >= NOW() - (%s || ' days')::INTERVAL
        ORDER BY timestamp DESC
        """
        rows = self.db.execute_query(query, (days,))
        columns = [
            "prediction_id",
            "timestamp",
            "model_version",
            "prediction",
            "probability",
            "application_date",
            "features",
            "request_id",
        ]
        result = []
        for row in rows:
            record = dict(zip(columns, row))
            if isinstance(record.get("features"), str):
                try:
                    record["features"] = json.loads(record["features"])
                except Exception:
                    pass
            result.append(record)
        return result

    def count(self) -> int:
        """Count total stored predictions."""
        rows = self.db.execute_query("SELECT COUNT(*) FROM predictions")
        return rows[0][0] if rows else 0


class LabelsRepository:
    """
    Repository for labels table with upsert idempotency.
    """

    def __init__(self):
        self.db = get_db_manager()

    def insert_or_update(
        self,
        prediction_id: str,
        true_label: int,
        label_source: str = "manual",
        label_timestamp: Optional[Any] = None,
        days_delayed: Optional[int] = None,
    ) -> str:
        """
        Idempotent label insertion/update.
        """
        query = """
        INSERT INTO labels (
            prediction_id, true_label, label_source,
            label_timestamp, days_delayed
        ) VALUES (
            %s, %s, %s, %s, %s
        )
        ON CONFLICT (prediction_id)
        DO UPDATE SET
            true_label = EXCLUDED.true_label,
            label_source = EXCLUDED.label_source,
            label_timestamp = EXCLUDED.label_timestamp,
            days_delayed = EXCLUDED.days_delayed,
            updated_at = CURRENT_TIMESTAMP
        """

        params = (
            prediction_id,
            int(true_label),
            label_source,
            label_timestamp or datetime.now(),
            days_delayed,
        )

        self.db.execute_query(query, params)
        logger.debug(f"Persisted label for prediction {prediction_id} (label={true_label})")
        return prediction_id

    def get_labeled_predictions(self, limit: Optional[int] = None) -> List[Dict]:
        """Get dataset of predictions joined with ground truth labels."""
        import json

        query = """
        SELECT
            prediction_id, prediction_timestamp, model_version,
            prediction, probability, application_date, features,
            true_label, label_timestamp, label_source, days_delayed
        FROM v_labeled_predictions
        ORDER BY prediction_timestamp DESC
        """
        if limit:
            query += f" LIMIT {int(limit)}"

        rows = self.db.execute_query(query)
        columns = [
            "prediction_id",
            "prediction_timestamp",
            "model_version",
            "prediction",
            "probability",
            "application_date",
            "features",
            "true_label",
            "label_timestamp",
            "label_source",
            "days_delayed",
        ]
        result = []
        for row in rows:
            rec = dict(zip(columns, row))
            if isinstance(rec.get("features"), str):
                try:
                    rec["features"] = json.loads(rec["features"])
                except Exception:
                    pass
            result.append(rec)
        return result

    def get_coverage_stats(self) -> Dict[str, Any]:
        """Calculate total predictions vs labeled predictions count and coverage rate."""
        query = """
        SELECT
            (SELECT COUNT(*) FROM predictions) as total_predictions,
            (SELECT COUNT(*) FROM labels) as labeled_predictions
        """
        rows = self.db.execute_query(query)
        total = rows[0][0] if rows else 0
        labeled = rows[0][1] if rows else 0
        rate = (labeled / total) if total > 0 else 0.0
        return {
            "total_predictions": total,
            "labeled_predictions": labeled,
            "coverage_rate": rate,
            "coverage_pct": rate * 100.0,
            "unlabeled_predictions": max(0, total - labeled),
        }

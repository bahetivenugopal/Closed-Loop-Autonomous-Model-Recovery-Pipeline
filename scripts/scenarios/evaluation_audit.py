"""
Evaluation audit: totals that show what the self-healing loop has done so far.

Collects:
- prediction and label volumes, label coverage
- latest drift summary details
- drift injection event counts
- retraining decision counts (retraining_decisions table, the source of truth;
  the JSON audit files in monitoring/retraining/decisions are shown as secondary info)
- current production model and its key metrics from MLflow

Usage (inside the API container):
    docker compose exec api python scripts/scenarios/evaluation_audit.py
The scenario runner (run_scenario.py) calls main() at the end of a run.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any

sys.path.append("/app")

import mlflow  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

SUMMARIES_DIR = Path("/app/monitoring/reports/drift_reports")
DRIFT_LOG_PATH = Path("/app/monitoring/drift_injections/drift_log.json")
DECISIONS_DIR = Path("/app/monitoring/retraining/decisions")


def _safe_read_json(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def main() -> None:
    logger.info("=" * 80)
    logger.info("EVALUATION AUDIT")
    logger.info("=" * 80)

    from src.config import settings
    from src.storage.repositories import (
        LabelsRepository,
        PredictionsRepository,
        RetrainingDecisionsRepository,
    )

    pred_repo = PredictionsRepository()
    label_repo = LabelsRepository()

    total_predictions = pred_repo.count()
    coverage_stats = label_repo.get_coverage_stats()
    total_labels = coverage_stats.get("labeled_predictions", 0)
    coverage_pct = coverage_stats.get("coverage_pct", 0.0)

    logger.info("\n[1/6] Data volumes")
    logger.info("Predictions: %s", total_predictions)
    logger.info("Labels: %s", total_labels)
    logger.info("Coverage: %.1f%%", coverage_pct)

    logger.info("\n[2/6] Drift summaries")
    drift_summaries = sorted(SUMMARIES_DIR.glob("drift_summary_*.json"))
    logger.info("Drift summary files: %s (kept on disk)", len(drift_summaries))

    latest_summary = _safe_read_json(drift_summaries[-1]) if drift_summaries else {}
    if latest_summary:
        logger.info(
            "Latest drift_share: %.3f | num_drifted_features: %s/%s | reference: %s",
            float(latest_summary.get("drift_share", 0.0)),
            latest_summary.get("num_drifted_features", 0),
            latest_summary.get("num_features_evaluated", "?"),
            latest_summary.get("reference_version", "base"),
        )

    logger.info("\n[3/6] Drift injections")
    drift_log = _safe_read_json(DRIFT_LOG_PATH)
    events = drift_log.get("drift_events", []) if isinstance(drift_log, dict) else []
    logger.info("Drift injection events logged: %s", len(events))

    logger.info("\n[4/6] Retraining decisions (retraining_decisions table)")
    counts = RetrainingDecisionsRepository().count_by_action()
    logger.info(
        "Train: %s | Skip: %s | Promote: %s | Reject: %s",
        counts.get("train", 0),
        counts.get("skip", 0),
        counts.get("promote", 0),
        counts.get("reject", 0),
    )
    decision_files = sorted(DECISIONS_DIR.glob("decision_*.json"))
    logger.info("Audit files in %s: %s", DECISIONS_DIR, len(decision_files))

    logger.info("\n[5/6] Current production model")
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    versions = client.get_latest_versions(settings.MODEL_NAME, stages=["Production"])

    if versions:
        production = versions[0]
        logger.info("Production version: v%s", production.version)
        logger.info("Production run_id: %s", production.run_id)

        run = client.get_run(production.run_id)
        metrics = run.data.metrics
        logger.info("Decision threshold: %s", run.data.params.get("decision_threshold", "0.5"))
        interesting_keys = [
            "diagnostic_accuracy",
            "diagnostic_precision",
            "diagnostic_recall",
            "diagnostic_f1_score",
            "diagnostic_roc_auc",
            "diagnostic_brier_score",
            "test_accuracy",
            "test_f1",
            "test_roc_auc",
            "test_brier_score",
        ]

        for key in interesting_keys:
            if key in metrics:
                logger.info("%s: %.6f", key, float(metrics[key]))
    else:
        logger.warning("No model in Production stage.")

    logger.info("\n[6/6] Summary")
    logger.info(
        "Coverage %.1f%%, %s drift summaries on disk, %s promotions and %s rejections recorded.",
        coverage_pct,
        len(drift_summaries),
        counts.get("promote", 0),
        counts.get("reject", 0),
    )

    logger.info("=" * 80)
    logger.info("EVALUATION AUDIT COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

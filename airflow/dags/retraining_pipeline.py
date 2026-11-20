"""
Retraining pipeline DAG for self-healing ML system.

This DAG:
1. Checks if retraining is needed (labelled data + coverage; drift is recorded as context)
2. Trains shadow model with temporal windows
3. Performs replay-based evaluation (both models on identical rows)
4. Runs evaluation gate
5. Promotes or rejects shadow model

TRIGGERS (recorded as retraining_decisions.trigger_reason):
  - drift_alert: the monitoring job triggers a run through the Airflow REST API when the
    share of drifted features reaches DRIFT_TRIGGER_THRESHOLD (DRIFT_AUTO_RETRAIN=true)
  - scheduled: weekly run (routine maintenance)
  - manual: operator trigger (Airflow UI, CLI or REST API without a trigger_reason)
The trigger only starts the pipeline; the evaluation gate decides whether to promote.
"""

from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.operators.python import PythonOperator, BranchPythonOperator
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import pandas as pd
import sys
import logging

sys.path.append("/app")

logger = logging.getLogger(__name__)

MODEL_NAME = "credit-risk-model"
VALID_TRIGGER_REASONS = ("scheduled", "manual", "drift_alert")

# Labelled rows needed in the evaluation window. Training aborts below this (run ends
# 'success' with the downstream tasks skipped) instead of failing later in the replay.
MIN_EVAL_SAMPLES = 100


# ============================================================
# Helpers
# ============================================================


def _resolve_trigger_reason(context) -> str:
    """drift_alert / manual / scheduled: dag_run.conf wins, then the run type."""
    dag_run = context.get("dag_run")
    conf = (getattr(dag_run, "conf", None) or {}) if dag_run is not None else {}
    reason = conf.get("trigger_reason")
    if reason in VALID_TRIGGER_REASONS:
        return reason
    if dag_run is not None and getattr(dag_run, "run_type", None) == "manual":
        return "manual"
    return "scheduled"


def _mlflow_client():
    import mlflow
    from src.config import settings

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    return mlflow.tracking.MlflowClient()


def _get_production_version(client=None) -> Optional[int]:
    """Current Production version in the MLflow registry (None if there is none)."""
    client = client or _mlflow_client()
    versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
    return int(versions[0].version) if versions else None


def _drift_context(drift_detected, drift_details) -> Dict[str, Any]:
    """retraining_decisions drift columns from the DriftSignalChecker result."""
    drift_details = drift_details or {}
    drifted_features = drift_details.get("drifted_feature_names", [])
    return {
        "feature_drift_ratio": drift_details.get("drift_share", 0.0),
        "num_drifted_features": len(drifted_features),
        "dataset_drift_detected": bool(drift_detected),
        "drifted_features": drifted_features,
    }


def _record_decision(
    trigger_reason: str,
    action: str,
    drift_detected,
    drift_details,
    coverage_stats,
    decision_details: Dict[str, Any],
) -> Optional[str]:
    """Insert a retraining_decisions row (non-critical) and return its id."""
    from src.storage.repositories import RetrainingDecisionsRepository

    try:
        decision_id = RetrainingDecisionsRepository().insert(
            timestamp=pd.Timestamp.now(),
            trigger_reason=trigger_reason,
            action=action,
            drift_context=_drift_context(drift_detected, drift_details),
            data_context=coverage_stats or {},
            decision_details=decision_details,
        )
        logger.info(f"✅ Decision logged to database ({action}, {trigger_reason})")
        return decision_id
    except Exception as e:
        logger.warning(f"Decision logging failed (non-critical): {e}")
        return None


def _upstream(ti, key: str, task_id: str = "check_retraining_needed"):
    return ti.xcom_pull(task_ids=task_id, key=key)


def _compute_temporal_windows(predictions_df: pd.DataFrame) -> Dict[str, str]:
    """70% oldest predictions train, the newest 30% evaluate (no overlap)."""
    dates = pd.to_datetime(predictions_df["application_date"]).sort_values().reset_index(drop=True)
    split_idx = int(len(dates) * 0.7)
    train_end = dates.iloc[split_idx]
    return {
        "train_end": str(train_end),
        "eval_start": str(train_end + pd.Timedelta(seconds=1)),
        "eval_end": str(dates.max() + pd.Timedelta(seconds=1)),
    }


# ============================================================
# Task Functions
# ============================================================


def check_retraining_needed(**context):
    """
    Task 1: Determine if retraining should proceed.

    Checks (in order):
    1. Sufficient labeled data available? (MIN_LABELED_SAMPLES)
    2. Coverage acceptable? (MIN_LABEL_COVERAGE_PCT, the same value the gate uses)
    3. Drift signals from the monitoring job's drift summaries (recorded as context)

    The trigger reason (drift_alert / manual / scheduled) changes how the run is logged
    and recorded; the data sufficiency rules are the same for every trigger.

    Returns:
        'train_shadow_model' or 'skip_retraining'
    """
    from src.storage.prediction_logger import get_prediction_logger
    from src.storage.label_store import get_label_store
    from src.analytics.drift_signals import DriftSignalChecker
    from src.config import settings

    ti = context["task_instance"]
    dag_run = context.get("dag_run")
    conf = (getattr(dag_run, "conf", None) or {}) if dag_run is not None else {}

    trigger_reason = _resolve_trigger_reason(context)
    ti.xcom_push(key="trigger_reason", value=trigger_reason)
    ti.xcom_push(key="drift_summary_ref", value=conf.get("drift_summary_ref"))

    logger.info("=" * 80)
    logger.info(f"CHECKING RETRAINING CONDITIONS (trigger: {trigger_reason})")
    logger.info("=" * 80)

    if trigger_reason == "drift_alert":
        logger.warning("=" * 80)
        logger.warning("🔔 DRIFT-TRIGGERED RUN (started by the monitoring job)")
        logger.warning(f"  Feature drift ratio at trigger: {conf.get('feature_drift_ratio')}")
        logger.warning(f"  Drift summary: {conf.get('drift_summary_ref')}")
        logger.warning("  Data sufficiency rules still apply; the gate decides promotion.")
        logger.warning("=" * 80)

    production_version = None
    try:
        production_version = _get_production_version()
        logger.info(f"Current Production model: v{production_version}")
    except Exception as e:
        logger.warning(f"Could not read the Production model version from MLflow: {e}")
    ti.xcom_push(key="production_version", value=production_version)

    try:
        pred_logger = get_prediction_logger()
        label_store = get_label_store()

        # ============================================================
        # Step 1: Check Data Availability
        # ============================================================
        logger.info("\n[Step 1/3] Checking data availability...")

        predictions_df = pred_logger.get_recent_predictions(days=30)

        if predictions_df.empty:
            logger.warning("No predictions in last 30 days. Skipping retraining.")
            _record_decision(
                trigger_reason,
                "skip",
                False,
                {},
                {"labeled_samples": 0, "coverage_pct": 0.0},
                {
                    "reason": "No predictions in the last 30 days",
                    "production_model_version": production_version,
                    "drift_summary_ref": conf.get("drift_summary_ref"),
                },
            )
            return "skip_retraining"

        # Check label coverage
        coverage = label_store.get_label_coverage(predictions_df)

        logger.info(f"  Total predictions: {coverage['total_predictions']}")
        logger.info(f"  Labeled predictions: {coverage['labeled_predictions']}")
        logger.info(f"  Coverage: {coverage['coverage_rate']*100:.1f}%")

        # Minimum requirements (one coverage value shared with the evaluation gate)
        min_labeled_samples = settings.MIN_LABELED_SAMPLES
        min_coverage_rate = settings.MIN_LABEL_COVERAGE_PCT / 100.0

        has_sufficient_data = (
            coverage["labeled_predictions"] >= min_labeled_samples
            and coverage["coverage_rate"] >= min_coverage_rate
        )

        if not has_sufficient_data:
            logger.warning(
                f"Insufficient data: {coverage['labeled_predictions']} labeled "
                f"({coverage['coverage_rate']*100:.1f}% coverage); need "
                f"{min_labeled_samples} labeled and {settings.MIN_LABEL_COVERAGE_PCT}% coverage"
            )

        # ============================================================
        # Step 2: Check drift signals (monitoring job's drift summaries)
        # ============================================================
        logger.info("\n[Step 2/3] Checking drift signals from the monitoring job...")

        drift_checker = DriftSignalChecker(
            drift_threshold=settings.DRIFT_TRIGGER_THRESHOLD,
            lookback_hours=24,  # Check last 24 hours of drift reports
        )

        drift_detected, drift_details = drift_checker.check_drift_signals()

        logger.info(f"  Drift detected: {drift_detected}")
        logger.info(f"  Observed drift_share: {drift_details.get('drift_share', 0.0):.3f}")
        logger.info(f"  Num drifted features: {drift_details.get('num_drifted_features', 0)}")
        if drift_detected:
            logger.warning(f"  ⚠️ Drift share: {drift_details['drift_share']:.3f}")
            logger.warning(f"  ⚠️ Threshold: {drift_checker.drift_threshold}")
            drifted_features = drift_details.get("drifted_feature_names", [])
            if drifted_features:
                logger.warning(f"  ⚠️ Drifted features: {drifted_features}")
            logger.warning(f"  ⚠️ Drift events: {len(drift_details.get('drift_timestamps', []))}")
        else:
            logger.info(
                f"  No significant drift (observed drift_share: {drift_details.get('drift_share', 0.0):.3f})"
            )

        # ============================================================
        # Step 3: Make Retraining Decision
        # ============================================================
        logger.info("\n[Step 3/3] Making retraining decision...")

        # Store common info for downstream tasks
        ti.xcom_push(key="coverage_stats", value=coverage)
        ti.xcom_push(key="labeled_count", value=coverage["labeled_predictions"])
        ti.xcom_push(key="drift_detected", value=drift_detected)
        ti.xcom_push(key="drift_details", value=drift_details)

        if has_sufficient_data:
            logger.info("=" * 80)
            logger.info(f"✅ {trigger_reason.upper()} RETRAINING")
            logger.info(f"Labeled samples: {coverage['labeled_predictions']} ✓")
            logger.info(f"Coverage: {coverage['coverage_rate']*100:.1f}% ✓")
            logger.info("Proceeding with shadow model training...")
            logger.info("=" * 80)
        else:
            logger.info("=" * 80)
            logger.info("⏸️ SKIPPING RETRAINING")
            logger.info("Reasons:")
            logger.info(f"  - Sufficient data: {has_sufficient_data}")
            logger.info(f"  - Drift detected (context only): {drift_detected}")
            logger.info("Will retry on the next trigger (drift alert, schedule or manual).")
            logger.info("=" * 80)

        # Log decision to database (both 'train' and 'skip'), BEFORE returning the branch
        _record_decision(
            trigger_reason,
            "train" if has_sufficient_data else "skip",
            drift_detected,
            drift_details,
            coverage,
            {
                "reason": (
                    "Insufficient data" if not has_sufficient_data else "Proceeding with training"
                ),
                "shadow_model_version": None,
                "production_model_version": production_version,
                "drift_summary_ref": conf.get("drift_summary_ref"),
            },
        )

        return "train_shadow_model" if has_sufficient_data else "skip_retraining"

    except Exception as e:
        logger.error(f"Error checking retraining conditions: {e}")
        logger.exception("Full traceback:")
        return "skip_retraining"


def train_shadow_model(**context):
    """
    Task 2: Train shadow model using temporal windows.

    Uses:
    - Temporal train/eval split (no random splits)
    - Recent labeled data
    - Same architecture as production
    - Trigger reason from upstream task (drift alert, scheduled or manual)

    If the data does not pass validation (e.g. too few labelled rows in the evaluation
    window), a 'skip' decision is recorded and the downstream tasks are skipped.
    """
    from src.storage.prediction_logger import get_prediction_logger
    from src.storage.label_store import get_label_store
    from src.retraining.shadow_trainer import ShadowModelTrainer

    logger.info("=" * 80)
    logger.info("TRAINING SHADOW MODEL")
    logger.info("=" * 80)

    ti = context["task_instance"]
    trigger_reason = _upstream(ti, "trigger_reason") or "scheduled"
    drift_details = _upstream(ti, "drift_details")

    logger.info(f"Trigger reason: {trigger_reason.upper()}")
    if trigger_reason == "drift_alert" and drift_details:
        logger.info(f"Observed drift_share: {drift_details.get('drift_share', 'N/A')}")
        logger.info(f"Drifted features: {drift_details.get('drifted_feature_names', [])}")

    try:
        # Get data
        pred_logger = get_prediction_logger()
        predictions_df = pred_logger.get_predictions_with_features()

        label_store = get_label_store()
        labels_df = label_store.get_labeled_predictions()

        if predictions_df.empty or labels_df.empty:
            raise ValueError("No data available for training")

        # Compute temporal windows dynamically from data (reused by the replay evaluation)
        windows = _compute_temporal_windows(predictions_df)
        ti.xcom_push(key="temporal_windows", value=windows)

        logger.info("Temporal windows:")
        logger.info(f"  Train: up to {windows['train_end']}")
        logger.info(f"  Eval: {windows['eval_start']} to {windows['eval_end']}")

        trainer = ShadowModelTrainer()

        try:
            (
                X_train,
                X_eval,
                y_train,
                y_eval,
                validation_status,
            ) = trainer.prepare_training_data_temporal(
                predictions_df=predictions_df,
                labels_df=labels_df,
                train_end_date=windows["train_end"],
                eval_start_date=windows["eval_start"],
                eval_end_date=windows["eval_end"],
                min_eval_samples=MIN_EVAL_SAMPLES,
            )
        except ValueError as e:
            # Empty training or evaluation window: not enough data, not a crash
            X_train = X_eval = y_train = y_eval = None
            validation_status = {"valid": False, "message": str(e), "issues": ["empty_window"]}

        # Train shadow model with validation status and trigger reason
        model, run_id, train_result = trainer.train_shadow_model(
            X_train,
            y_train,
            X_eval,
            y_eval,
            trigger_reason=f"airflow_{trigger_reason}",  # e.g. "airflow_drift_alert"
            validation_status=validation_status,
        )

        # Check if training was aborted
        if train_result.get("status") == "aborted":
            reason = train_result.get("reason")
            logger.warning(f"⚠️ Shadow model training aborted: {reason}")
            ti.xcom_push(key="training_status", value="aborted")
            _record_decision(
                trigger_reason,
                "skip",
                _upstream(ti, "drift_detected"),
                drift_details,
                _upstream(ti, "coverage_stats"),
                {
                    "reason": f"Training aborted: {reason}",
                    "failed_gate": "training_aborted",
                    "shadow_model_version": None,
                    "production_model_version": _upstream(ti, "production_version"),
                    "drift_summary_ref": _upstream(ti, "drift_summary_ref"),
                },
            )
            raise AirflowSkipException(f"Shadow model training aborted: {reason}")

        logger.info(f"✅ Shadow model trained: {run_id}")

        # Get shadow model version from MLflow
        client = _mlflow_client()
        shadow_versions = client.search_model_versions(f"name='{MODEL_NAME}' and run_id='{run_id}'")

        shadow_version = shadow_versions[0].version if shadow_versions else None

        # Store for next tasks
        ti.xcom_push(key="shadow_run_id", value=run_id)
        ti.xcom_push(key="shadow_version", value=shadow_version)
        ti.xcom_push(key="training_status", value="success")

        return run_id

    except AirflowSkipException:
        raise
    except Exception as e:
        logger.error(f"Shadow model training failed: {e}")
        logger.exception("Full traceback:")
        raise


def evaluate_models_replay(**context):
    """
    Task 3: Replay-based evaluation (CRITICAL: identical samples).

    Re-scores evaluation data with:
    - Production model
    - Shadow model

    Ensures fair comparison on same data. Each model's 0/1 predictions use its own
    decision threshold; segment performance is computed per age band.
    """
    from src.analytics.decision_threshold import get_decision_threshold
    from src.analytics.model_evaluator import AGE_SEGMENT_BINS, ModelEvaluator
    from src.storage.prediction_logger import get_prediction_logger
    from src.storage.label_store import get_label_store
    from src.retraining.shadow_trainer import ShadowModelTrainer

    logger.info("=" * 80)
    logger.info("REPLAY-BASED EVALUATION")
    logger.info("=" * 80)

    ti = context["task_instance"]

    # Get shadow model info
    shadow_version = _upstream(ti, "shadow_version", task_id="train_shadow_model")
    shadow_run_id = _upstream(ti, "shadow_run_id", task_id="train_shadow_model")

    if not shadow_version:
        raise AirflowSkipException("No shadow model version: training did not register a model")

    try:
        client = _mlflow_client()

        # Production version looked up once by check_retraining_needed (fallback: ask MLflow)
        prod_version = _upstream(ti, "production_version")
        if prod_version is None:
            prod_version = _get_production_version(client)

        if prod_version is None:
            logger.warning("No production model found. First deployment scenario.")
            # First deployment - no comparison needed
            ti.xcom_push(key="is_first_deployment", value=True)
            return

        # Get evaluation data (predictions with labels)
        pred_logger = get_prediction_logger()
        label_store = get_label_store()

        predictions_df = pred_logger.get_predictions_with_features()
        labeled_df = label_store.get_labeled_predictions(predictions_df)

        if labeled_df.empty:
            raise ValueError("No labeled predictions for evaluation")

        # Use the same eval window as training (pushed by train_shadow_model)
        windows = _upstream(ti, "temporal_windows", task_id="train_shadow_model")
        if not windows:
            windows = _compute_temporal_windows(predictions_df)
        eval_start = pd.to_datetime(windows["eval_start"])
        eval_end = pd.to_datetime(windows["eval_end"])

        labeled_df["application_date"] = pd.to_datetime(labeled_df["application_date"])
        eval_df = labeled_df[
            (labeled_df["application_date"] >= eval_start)
            & (labeled_df["application_date"] < eval_end)
        ].copy()

        if len(eval_df) < MIN_EVAL_SAMPLES:
            raise ValueError(f"Insufficient evaluation samples: {len(eval_df)}")

        logger.info(f"Evaluation samples: {len(eval_df)}")

        # Decision thresholds of both models (0.5 when a model has none stored)
        prod_run_id = client.get_model_version(MODEL_NAME, str(prod_version)).run_id
        production_threshold = get_decision_threshold(prod_run_id, client)
        shadow_threshold = get_decision_threshold(shadow_run_id, client)
        logger.info(
            f"Decision thresholds: production v{prod_version}={production_threshold:.2f}, "
            f"shadow v{shadow_version}={shadow_threshold:.2f}"
        )

        # Replay-based evaluation
        evaluator = ModelEvaluator(segment_bins=AGE_SEGMENT_BINS)

        feature_columns = ShadowModelTrainer.FEATURE_COLUMNS

        prod_metrics, shadow_metrics = evaluator.replay_evaluation(
            eval_df=eval_df,
            production_model_version=str(prod_version),
            shadow_model_version=str(shadow_version),
            feature_columns=feature_columns,
            production_threshold=production_threshold,
            shadow_threshold=shadow_threshold,
        )

        # Compare
        comparison = evaluator.compare_models(prod_metrics, shadow_metrics)

        logger.info("=" * 80)
        logger.info(f"ROC-AUC improvement: {comparison['roc_auc_improvement_pct']:+.2f}%")
        logger.info(f"F1 improvement (informational): {comparison['f1_improvement_pct']:+.2f}%")
        logger.info(f"Brier change: {comparison['brier_change']:+.4f}")
        logger.info("=" * 80)

        # Store for gate
        ti.xcom_push(key="prod_metrics", value=prod_metrics)
        ti.xcom_push(key="shadow_metrics", value=shadow_metrics)
        ti.xcom_push(key="comparison", value=comparison)
        ti.xcom_push(key="production_version", value=prod_version)
        ti.xcom_push(key="is_first_deployment", value=False)

    except Exception as e:
        logger.error(f"Replay evaluation failed: {e}")
        logger.exception("Full traceback:")
        raise


def run_evaluation_gate(**context):
    """
    Task 4: Run evaluation gate (multi-criteria decision).

    Thresholds come from settings (env vars); the cooldown is read from the
    retraining_decisions table. Includes drift context in decision metadata.

    Returns:
        'promote_shadow_model' or 'reject_shadow_model'
    """
    from src.config import settings
    from src.retraining.evaluation_gate import EvaluationGate

    logger.info("=" * 80)
    logger.info("RUNNING EVALUATION GATE")
    logger.info("=" * 80)

    ti = context["task_instance"]
    trigger_reason = _upstream(ti, "trigger_reason") or "scheduled"
    drift_detected = _upstream(ti, "drift_detected")
    drift_details = _upstream(ti, "drift_details")
    coverage_stats = _upstream(ti, "coverage_stats")
    shadow_version = _upstream(ti, "shadow_version", task_id="train_shadow_model")
    production_version = _upstream(
        ti, "production_version", task_id="evaluate_models_replay"
    ) or _upstream(ti, "production_version")
    decision_id = None

    try:
        # Check if first deployment
        is_first_deployment = _upstream(ti, "is_first_deployment", task_id="evaluate_models_replay")

        if is_first_deployment:
            logger.info("✅ First deployment - auto-promoting")
            decision = {
                "timestamp": pd.Timestamp.now().isoformat(),
                "final_decision": True,
                "reason": ["First model deployment - no comparison needed"],
                "trigger_context": {"trigger_reason": trigger_reason},
            }
            ti.xcom_push(key="decision", value=decision)
            return "promote_shadow_model"

        # Get evaluation results
        prod_metrics = _upstream(ti, "prod_metrics", task_id="evaluate_models_replay")
        shadow_metrics = _upstream(ti, "shadow_metrics", task_id="evaluate_models_replay")
        comparison = _upstream(ti, "comparison", task_id="evaluate_models_replay")

        # Initialize gate (thresholds from settings; cooldown from the decision log)
        gate = EvaluationGate(
            min_auc_improvement_pct=settings.GATE_MIN_AUC_IMPROVEMENT_PCT,
            max_brier_degradation=settings.GATE_MAX_BRIER_DEGRADATION,
            max_segment_regression_pct=settings.GATE_MAX_SEGMENT_REGRESSION_PCT,
            min_samples_for_decision=settings.GATE_MIN_SAMPLES,
            min_positives=settings.GATE_MIN_POSITIVES,
            min_coverage_pct=settings.MIN_LABEL_COVERAGE_PCT,
            promotion_cooldown_days=settings.PROMOTION_COOLDOWN_DAYS,
        )

        # Run gate
        should_promote, decision = gate.evaluate(
            production_metrics=prod_metrics,
            shadow_metrics=shadow_metrics,
            comparison=comparison,
            coverage_stats=coverage_stats,
        )
        # Replay metrics of both models; ModelPromoter records the shadow's in model_versions
        decision["metrics"] = shadow_metrics
        decision["production_metrics"] = prod_metrics
        decision["comparison"] = comparison
        decision["shadow_model_version"] = shadow_version
        decision["production_model_version"] = production_version

        # Log gate decision to database; its id links the model version (model_versions)
        decision_id = _record_decision(
            trigger_reason,
            "promote" if should_promote else "reject",
            drift_detected,
            drift_details,
            coverage_stats,
            {
                "reason": "; ".join(decision["reason"]),
                "failed_gate": decision.get("failed_gate") if not should_promote else None,
                "shadow_model_version": shadow_version,
                "production_model_version": production_version,
                "f1_improvement_pct": comparison.get("f1_improvement_pct"),
                "auc_improvement_pct": comparison.get("roc_auc_improvement_pct"),
                "brier_change": comparison.get("brier_change"),
                "drift_summary_ref": _upstream(ti, "drift_summary_ref"),
            },
        )
        decision["decision_id"] = decision_id
        ti.xcom_push(key="decision_id", value=decision_id)

        # Add drift context to decision metadata
        decision["trigger_context"] = {
            "trigger_reason": trigger_reason,
            "drift_detected": bool(drift_detected),
            "drift_details": drift_details,
        }

        # Add explicit drift interpretation for clarity
        drift_share = drift_details.get("drift_share", 0.0) if drift_details else 0.0
        drifted_feature_names = (
            drift_details.get("drifted_feature_names", []) if drift_details else []
        )

        if drift_details and drift_share > 0:
            drift_interpretation = (
                f"Dataset-level drift detected (drift_share={drift_share:.3f}). "
                f"Feature attribution available for {len(drifted_feature_names)} features."
            )
        else:
            drift_interpretation = "No significant drift detected."

        decision["drift_interpretation"] = drift_interpretation

        logger.info("=" * 80)
        logger.info(f"Gate Decision: {'PROMOTE' if should_promote else 'REJECT'}")
        logger.info(f"Trigger: {trigger_reason.upper()}")
        if trigger_reason == "drift_alert":
            logger.info(f"Drift score: {drift_share:.3f}")
        logger.info(f"Drift interpretation: {drift_interpretation}")
        logger.info(f"Reason: {decision['reason']}")
        logger.info("=" * 80)

        # Store decision
        ti.xcom_push(key="decision", value=decision)

        return "promote_shadow_model" if should_promote else "reject_shadow_model"

    except Exception as e:
        logger.error(f"Evaluation gate failed: {e}")
        logger.exception("Full traceback:")
        decision = {
            "timestamp": pd.Timestamp.now().isoformat(),
            "final_decision": False,
            "reason": [f"gate error: {e}"],
            "failed_gate": "gate_error",
            "trigger_context": {"trigger_reason": trigger_reason},
        }
        if decision_id is None:
            decision_id = _record_decision(
                trigger_reason,
                "reject",
                drift_detected,
                drift_details,
                coverage_stats,
                {
                    "reason": f"gate error: {e}",
                    "failed_gate": "gate_error",
                    "shadow_model_version": shadow_version,
                    "production_model_version": production_version,
                },
            )
            ti.xcom_push(key="decision_id", value=decision_id)
        decision["decision_id"] = decision_id
        ti.xcom_push(key="decision", value=decision)
        return "reject_shadow_model"


def promote_model(**context):
    """Task 5a: Promote shadow model to production."""
    from src.retraining.model_promoter import ModelPromoter

    logger.info("=" * 80)
    logger.info("PROMOTING SHADOW MODEL")
    logger.info("=" * 80)

    ti = context["task_instance"]

    try:
        shadow_run_id = _upstream(ti, "shadow_run_id", task_id="train_shadow_model")
        decision = _upstream(ti, "decision", task_id="run_evaluation_gate") or {}
        decision_id = _upstream(ti, "decision_id", task_id="run_evaluation_gate")

        # Log trigger context
        trigger_context = decision.get("trigger_context") or {}
        trigger_reason = (
            trigger_context.get("trigger_reason") or _upstream(ti, "trigger_reason") or "unknown"
        )

        logger.info(f"Promotion trigger: {trigger_reason.upper()}")
        if trigger_reason == "drift_alert":
            drift_details = trigger_context.get("drift_details") or {}
            logger.info(f"Responding to drift: {drift_details.get('drift_share', 'N/A')}")

        if not shadow_run_id:
            raise ValueError("No shadow model run to promote")

        promoter = ModelPromoter()
        result = promoter.promote_to_production(
            shadow_run_id=shadow_run_id,
            evaluation_decision=decision,
            promoted_by="airflow_dag",
            decision_id=decision_id,
        )

        if result["success"]:
            logger.info(f"✅ Promotion successful: v{result['new_production_version']}")
            if trigger_reason == "drift_alert":
                logger.info("🔄 Drift-triggered retraining completed successfully")
        else:
            logger.error(f"❌ Promotion failed: {result.get('error')}")
            raise ValueError(result.get("error"))

    except Exception as e:
        logger.error(f"Promotion task failed: {e}")
        logger.exception("Full traceback:")
        raise


def reject_model(**context):
    """Task 5b: Reject shadow model (SUCCESSFUL outcome)."""
    from src.retraining.model_promoter import ModelPromoter

    logger.info("=" * 80)
    logger.info("REJECTING SHADOW MODEL (SUCCESSFUL GATE OPERATION)")
    logger.info("=" * 80)

    ti = context["task_instance"]

    try:
        shadow_run_id = _upstream(ti, "shadow_run_id", task_id="train_shadow_model")
        decision = _upstream(ti, "decision", task_id="run_evaluation_gate") or {}
        decision_id = _upstream(ti, "decision_id", task_id="run_evaluation_gate")

        # Log trigger context
        trigger_context = decision.get("trigger_context") or {}
        trigger_reason = (
            trigger_context.get("trigger_reason") or _upstream(ti, "trigger_reason") or "unknown"
        )

        logger.info(f"Rejection context: {trigger_reason.upper()}")
        logger.info(f"Failed gate: {decision.get('failed_gate', 'unknown')}")
        if trigger_reason == "drift_alert":
            logger.warning("⚠️ Drift was detected but shadow model did not meet quality gates")
            logger.warning("System correctly prevented deployment of inadequate model")

        if not shadow_run_id:
            logger.warning("No shadow model run to archive; nothing else to do")
            return

        promoter = ModelPromoter()
        promoter.reject_shadow_model(
            shadow_run_id=shadow_run_id,
            evaluation_decision=decision,
            rejected_by="airflow_dag",
            decision_id=decision_id,
        )

        logger.info("✅ Rejection recorded successfully")
        logger.info("   Gate prevented inadequate model deployment")

    except Exception as e:
        logger.error(f"Rejection task failed: {e}")
        logger.exception("Full traceback:")
        raise


def log_skip(**context):
    """Log when retraining is skipped."""
    logger.info("=" * 80)
    logger.info("RETRAINING SKIPPED")
    logger.info("Not enough labelled data or label coverage for a fair retraining")
    logger.info("(details in the check_retraining_needed log and in retraining_decisions).")
    logger.info("Will retry on the next trigger: drift alert, weekly schedule or manual.")
    logger.info("=" * 80)


# ============================================================
# DAG Definition
# ============================================================

default_args = {
    "owner": "mlops-team",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    # Failures here are deterministic (data or code); a retry would only delay the result
    "retries": 0,
}

with DAG(
    dag_id="retraining_pipeline",
    default_args=default_args,
    description="Self-healing ML retraining pipeline with drift detection and evaluation gates",
    schedule_interval="@weekly",  # routine run; the monitoring job also triggers runs on drift
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,  # one retraining at a time; later triggers queue behind it
    tags=["mlops", "retraining", "self-healing"],
) as dag:
    # Task 1: Check conditions (branching) - includes drift context
    check_task = BranchPythonOperator(
        task_id="check_retraining_needed",
        python_callable=check_retraining_needed,
    )

    # Task 2: Train shadow model
    train_task = PythonOperator(task_id="train_shadow_model", python_callable=train_shadow_model)

    # Task 3: Replay evaluation
    evaluate_task = PythonOperator(
        task_id="evaluate_models_replay",
        python_callable=evaluate_models_replay,
    )

    # Task 4: Evaluation gate (branching)
    gate_task = BranchPythonOperator(
        task_id="run_evaluation_gate", python_callable=run_evaluation_gate
    )

    # Task 5a: Promote
    promote_task = PythonOperator(task_id="promote_shadow_model", python_callable=promote_model)

    # Task 5b: Reject
    reject_task = PythonOperator(task_id="reject_shadow_model", python_callable=reject_model)

    # Task 6: Skip handler
    skip_task = PythonOperator(task_id="skip_retraining", python_callable=log_skip)

    # Define workflow
    check_task >> [train_task, skip_task]
    train_task >> evaluate_task >> gate_task
    gate_task >> [promote_task, reject_task]

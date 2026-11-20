"""
Containerized training script with MLflow tracking.
Logs dataset fingerprint, all metrics, and registers model.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from datetime import datetime
import os

from src.analytics.decision_threshold import THRESHOLD_PARAM, select_decision_threshold
from src.config import settings
from src.utils.dataset_fingerprint import get_dataset_metadata
from src.features.schema import TARGET_COLUMN, extract_features, validate_features
from src.storage.repositories import ModelVersionsRepository

# MLflow configuration
MLFLOW_TRACKING_URI = settings.MLFLOW_TRACKING_URI
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

EXPERIMENT_NAME = "credit-risk-prediction"
MODEL_NAME = "credit-risk-model"


def prepare_data(df: pd.DataFrame) -> tuple:
    """
    Prepare data for training using canonical feature schema.
    Validates dataset schema and extracts canonical features in exact order.
    """
    df_clean = df.fillna(df.median(numeric_only=True))

    is_valid, issues = validate_features(df_clean)
    if not is_valid:
        raise ValueError(f"Training dataset schema validation failed: {issues}")

    X = extract_features(df_clean)
    y = df_clean[TARGET_COLUMN]

    return X, y


def compute_metrics(y_true, y_pred, y_pred_proba, prefix: str = "") -> dict:
    """
    Compute all evaluation metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        prefix: Metric name prefix (e.g., 'train_', 'test_')
    """
    return {
        f"{prefix}accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{prefix}f1": float(f1_score(y_true, y_pred, zero_division=0)),
        f"{prefix}roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
        f"{prefix}brier_score": float(brier_score_loss(y_true, y_pred_proba)),
    }


def train_and_log(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    dataset_metadata: dict,
    model_params: dict,
) -> str:
    """
    Train model and log everything to MLflow.

    Returns:
        run_id: MLflow run ID
    """
    # Set experiment
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
        run_id = run.info.run_id
        print(f"\n🚀 MLflow Run ID: {run_id}")

        # --- LOG DATASET FINGERPRINT (CRITICAL) ---
        mlflow.log_params(dataset_metadata)
        print(f"📊 Dataset hash: {dataset_metadata['dataset_hash'][:16]}...")

        # --- LOG MODEL PARAMETERS ---
        mlflow.log_params(model_params)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])

        # --- TRAIN MODEL ---
        print("🎯 Training model...")
        model = RandomForestClassifier(**model_params)
        model.fit(X_train, y_train)

        # --- COMPUTE PREDICTIONS ---
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        y_proba_train = model.predict_proba(X_train)[:, 1]
        y_proba_test = model.predict_proba(X_test)[:, 1]

        # --- COMPUTE METRICS ---
        train_metrics = compute_metrics(y_train, y_pred_train, y_proba_train, "train_")
        test_metrics = compute_metrics(y_test, y_pred_test, y_proba_test, "test_")

        all_metrics = {**train_metrics, **test_metrics}
        mlflow.log_metrics(all_metrics)

        # --- DECISION THRESHOLD (max F1 on the test split; the API uses it for 0/1 predictions)
        decision_threshold = select_decision_threshold(y_test, y_proba_test)
        mlflow.log_param(THRESHOLD_PARAM, decision_threshold)
        y_pred_threshold = (y_proba_test >= decision_threshold).astype(int)
        threshold_metrics = {
            "test_f1_at_threshold": float(f1_score(y_test, y_pred_threshold, zero_division=0)),
            "test_precision_at_threshold": float(
                precision_score(y_test, y_pred_threshold, zero_division=0)
            ),
            "test_recall_at_threshold": float(
                recall_score(y_test, y_pred_threshold, zero_division=0)
            ),
        }
        mlflow.log_metrics(threshold_metrics)

        # --- PRINT KEY METRICS ---
        print("\n📊 Model Performance:")
        print(f"  Test ROC AUC:     {test_metrics['test_roc_auc']:.4f}")
        print(f"  Test F1 (0.5):    {test_metrics['test_f1']:.4f}")
        print(f"  Test Brier Score: {test_metrics['test_brier_score']:.4f}")
        print(
            f"  Decision threshold: {decision_threshold:.2f} "
            f"(test F1 {threshold_metrics['test_f1_at_threshold']:.4f}, "
            f"precision {threshold_metrics['test_precision_at_threshold']:.4f}, "
            f"recall {threshold_metrics['test_recall_at_threshold']:.4f})"
        )

        # --- LOG FEATURE IMPORTANCE ---
        feature_importance = pd.DataFrame(
            {"feature": X_train.columns, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)

        # Save as artifact
        import tempfile

        importance_file = os.path.join(tempfile.gettempdir(), "feature_importance.csv")
        feature_importance.to_csv(importance_file, index=False)
        mlflow.log_artifact(importance_file, "feature_importance")

        print("\n🔍 Top 5 Features:")
        for idx, row in feature_importance.head().iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")

        # --- LOG MODEL WITH SIGNATURE ---
        signature = infer_signature(X_train, model.predict(X_train))

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=signature,
            registered_model_name=MODEL_NAME,
            input_example=X_train.iloc[:1],
        )

        print(f"\n💾 Model registered: {MODEL_NAME}")
        print(
            f"🔗 View run: {MLFLOW_TRACKING_URI}/#/experiments/{mlflow.get_experiment_by_name(EXPERIMENT_NAME).experiment_id}/runs/{run_id}"
        )

        return run_id


def promote_to_production(model_name: str, run_id: str):
    """
    Promote the model version of this run to Production stage.

    Used only for the initial model. Later models are promoted by the retraining
    DAG, and only after they pass the evaluation gate.
    """
    client = mlflow.tracking.MlflowClient()

    # Get model version for this run
    versions = client.search_model_versions(f"name='{model_name}' and run_id='{run_id}'")

    if not versions:
        print("⚠️  Model not found in registry")
        return

    version = versions[0].version

    # Transition to Production
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Production",
        archive_existing_versions=True,  # Archive old production models
    )

    print(f"\n✅ Model version {version} promoted to Production")
    print("   Previous Production models archived")

    record_production_model(model_name, version, run_id)


def record_production_model(model_name: str, version, run_id: str, promoted_at: str = None):
    """
    Record a Production version in the operational model_versions table.

    Non-critical: the MLflow registry stays the source of truth, so a database
    failure only prints a warning.
    """
    try:
        run = mlflow.tracking.MlflowClient().get_run(run_id)
        # num_samples = rows the recorded metrics were measured on (the test split), matching
        # what ModelPromoter records for shadow models (their replay-evaluation sample count)
        test_size = run.data.params.get("test_size")

        model_repo = ModelVersionsRepository()
        # Only one Production row is allowed per model (one_production_model index)
        model_repo.archive_production_version(model_name)
        model_repo.insert_or_update(
            model_name=model_name,
            version=int(version),
            stage="Production",
            training_context={
                "trained_at": datetime.fromtimestamp(run.info.start_time / 1000).isoformat(),
                "promoted_at": promoted_at or datetime.now().isoformat(),
                "trigger_reason": "initial_training",
                "training_run_id": run_id,
            },
            metrics={
                "f1_score": run.data.metrics.get("test_f1"),
                "brier_score": run.data.metrics.get("test_brier_score"),
                "roc_auc": run.data.metrics.get("test_roc_auc"),
                "num_samples": int(test_size) if test_size else None,
            },
        )
        print(f"   Recorded v{version} in model_versions table")
    except Exception as e:
        print(f"⚠️  Could not record model version in database (non-critical): {e}")


def main():
    """Main training pipeline."""

    print("=" * 60)
    print("🚀 CONTAINERIZED TRAINING PIPELINE")
    print("=" * 60)

    # --- LOAD DATA ---
    data_path = settings.DATA_PATH
    if not os.path.exists(data_path) and os.path.exists("data/cs-training.csv"):
        data_path = "data/cs-training.csv"  # running on the host from the project root
    print(f"\n📁 Loading data from: {data_path}")

    df = pd.read_csv(data_path)
    print(f"   Dataset shape: {df.shape}")

    # --- COMPUTE DATASET FINGERPRINT ---
    dataset_metadata = get_dataset_metadata(df)
    print("\n🔍 Dataset Fingerprint:")
    print(f"   Hash: {dataset_metadata['dataset_hash'][:16]}...")
    print(f"   Rows: {dataset_metadata['dataset_rows']:,}")
    print(f"   Columns: {dataset_metadata['dataset_columns']}")

    # --- PREPARE DATA ---
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n📊 Data Split:")
    print(f"   Train: {len(X_train):,} samples")
    print(f"   Test:  {len(X_test):,} samples")

    # --- MODEL PARAMETERS ---
    model_params = {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": -1,
    }

    # --- TRAIN AND LOG ---
    run_id = train_and_log(X_train, y_train, X_test, y_test, dataset_metadata, model_params)

    # --- PROMOTE TO PRODUCTION ---
    print("\n🎯 Promoting model to Production stage...")
    promote_to_production(MODEL_NAME, run_id)

    print("\n" + "=" * 60)
    print("✨ TRAINING COMPLETE")
    print("=" * 60)
    print(f"Run ID: {run_id}")
    print(f"MLflow UI: {MLFLOW_TRACKING_URI}")
    print(f"Model: {MODEL_NAME} (Production)")
    print("=" * 60)
    print("Training features:", list(X_train.columns))
    print("Number of features:", X_train.shape[1])


if __name__ == "__main__":
    main()

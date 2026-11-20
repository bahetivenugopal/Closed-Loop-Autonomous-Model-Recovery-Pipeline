"""
Model evaluator with replay-based evaluation.

Models are compared on identical samples: the stored predictions of the evaluation window
(with their features and ground-truth labels) are re-scored by both the Production model
and the shadow model, and both are measured on exactly the same rows, overall and per
segment (age band). These replay metrics are what the evaluation gate decides on.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)
from sklearn.calibration import calibration_curve
from typing import Dict, List, Tuple
import logging
import mlflow

from src.analytics.decision_threshold import DEFAULT_DECISION_THRESHOLD
from src.config import settings

logger = logging.getLogger(__name__)

# Segment gate: age bands [0,30) [30,45) [45,60) [60,200) -> "<30", "30-45", "45-60", "60+"
AGE_SEGMENT_BINS: Dict[str, List[float]] = {"age": [0, 30, 45, 60, 200]}

# Segments smaller than this are too noisy to judge
MIN_SEGMENT_SAMPLES = 30
# ROC-AUC needs enough of BOTH classes: with a ~7% default rate an age band often holds
# only 3-5 defaults, and an AUC from so few positives swings by +-0.1 on noise alone
MIN_SEGMENT_CLASS_COUNT = 10


class ModelEvaluator:
    """
    Evaluate models with ground truth labels.

    Supports:
    - Standard evaluation (y_true vs y_pred)
    - Replay-based evaluation (re-score with both models)
    """

    def __init__(
        self,
        segment_features: List[str] = None,
        mlflow_tracking_uri: str = None,
        segment_bins: Dict[str, List[float]] = None,
    ):
        """
        Initialize evaluator.

        Args:
            segment_features: Features for segment analysis (default: the keys of segment_bins)
            mlflow_tracking_uri: MLflow server (default: settings.MLFLOW_TRACKING_URI)
            segment_bins: Bin edges per continuous feature, e.g. AGE_SEGMENT_BINS; segments
                are left-closed bands such as "<30", "30-45", "60+"
        """
        self.segment_bins = segment_bins or {}
        self.segment_features = segment_features or list(self.segment_bins.keys())
        mlflow.set_tracking_uri(mlflow_tracking_uri or settings.MLFLOW_TRACKING_URI)  # type: ignore
        self.client = mlflow.tracking.MlflowClient()

    def evaluate_predictions(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        y_prob: pd.Series,
        segment_data: pd.DataFrame = None,
    ) -> Dict:
        """
        Standard evaluation (already predicted).

        Args:
            y_true: Ground truth
            y_pred: Predicted classes
            y_prob: Predicted probabilities
            segment_data: Optional segment features

        Returns:
            Metrics dictionary
        """
        if len(y_true) == 0:
            return {"status": "no_labels"}

        results = {
            "num_samples": len(y_true),
            "primary_metrics": self._compute_primary_metrics(y_true, y_pred, y_prob),
            "calibration_metrics": self._compute_calibration_metrics(y_true, y_prob),
            "confusion_matrix": self._compute_confusion_matrix(y_true, y_pred),
        }

        if segment_data is not None and len(self.segment_features) > 0:
            results["segment_performance"] = self._compute_segment_metrics(
                y_true, y_prob, segment_data
            )

        return results

    @staticmethod
    def _band_labels(edges: List[float]) -> List[str]:
        """Labels for left-closed bins: [0, 30, 45, 60, 200] -> <30, 30-45, 45-60, 60+."""

        def fmt(value: float) -> str:
            return f"{value:g}"

        if len(edges) == 2:
            return [f"{fmt(edges[0])}-{fmt(edges[1])}"]
        middle = [f"{fmt(a)}-{fmt(b)}" for a, b in zip(edges[1:-2], edges[2:-1])]
        return [f"<{fmt(edges[1])}"] + middle + [f"{fmt(edges[-2])}+"]

    def build_segment_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """One segment column per segment feature (binned into bands when bins are configured)."""
        columns = {}
        for feature in self.segment_features:
            if feature not in df.columns:
                continue
            if feature in self.segment_bins:
                edges = self.segment_bins[feature]
                bands = pd.cut(
                    df[feature], bins=edges, right=False, labels=self._band_labels(edges)
                )
                columns[feature] = bands.astype(str)
            else:
                columns[feature] = df[feature].astype(str)
        return pd.DataFrame(columns, index=df.index)

    def replay_evaluation(
        self,
        eval_df: pd.DataFrame,
        production_model_version: str,
        shadow_model_version: str,
        feature_columns: List[str],
        production_threshold: float = DEFAULT_DECISION_THRESHOLD,
        shadow_threshold: float = DEFAULT_DECISION_THRESHOLD,
    ) -> Tuple[Dict, Dict]:
        """
        REPLAY-BASED EVALUATION (identical samples).

        Steps:
        1. Load production and shadow models from MLflow
        2. Re-score eval_df with BOTH models
        3. Compare metrics on SAME data (overall and per segment)

        Args:
            eval_df: DataFrame with features and true_label
            production_model_version: Production model version
            shadow_model_version: Shadow model version
            feature_columns: Feature column names
            production_threshold: Production model's decision threshold (class predictions)
            shadow_threshold: Shadow model's decision threshold (class predictions)

        Returns:
            (production_metrics, shadow_metrics)
        """
        logger.info("=" * 80)
        logger.info("REPLAY-BASED EVALUATION (PROMOTION AUTHORITY)")
        logger.info("⚠️  These metrics determine promotion decisions")
        logger.info("=" * 80)

        # Validate input
        if "true_label" not in eval_df.columns:
            raise ValueError("eval_df must have 'true_label' column")

        missing_features = set(feature_columns) - set(eval_df.columns)
        if missing_features:
            raise ValueError(f"Missing features in eval_df: {missing_features}")

        # Positional index so predictions, labels and segments line up row by row
        eval_df = eval_df.reset_index(drop=True)
        X_eval = eval_df[feature_columns]
        y_true = eval_df["true_label"].astype(int)
        segment_data = self.build_segment_data(eval_df) if self.segment_features else None

        logger.info(f"Evaluation samples: {len(eval_df)}")
        logger.info(f"Features: {len(feature_columns)}")

        # Load production model
        logger.info(f"\nLoading production model (v{production_model_version})...")
        prod_model = self._load_model_from_registry(
            model_name="credit-risk-model", version=production_model_version
        )

        # Load shadow model
        logger.info(f"Loading shadow model (v{shadow_model_version})...")
        shadow_model = self._load_model_from_registry(
            model_name="credit-risk-model", version=shadow_model_version
        )

        # Re-score with production model (class predictions at its own decision threshold)
        logger.info("\n[1/2] Re-scoring with PRODUCTION model...")
        prod_prob = prod_model.predict_proba(X_eval)[:, 1]
        prod_pred = (prod_prob >= production_threshold).astype(int)

        prod_metrics = self.evaluate_predictions(
            y_true, pd.Series(prod_pred), pd.Series(prod_prob), segment_data=segment_data
        )
        prod_metrics["decision_threshold"] = float(production_threshold)

        logger.info(f"  Production F1: {prod_metrics['primary_metrics']['f1_score']:.4f}")
        logger.info(f"  Production Brier: {prod_metrics['calibration_metrics']['brier_score']:.4f}")

        # Re-score with shadow model
        logger.info("\n[2/2] Re-scoring with SHADOW model...")
        shadow_prob = shadow_model.predict_proba(X_eval)[:, 1]
        shadow_pred = (shadow_prob >= shadow_threshold).astype(int)

        shadow_metrics = self.evaluate_predictions(
            y_true, pd.Series(shadow_pred), pd.Series(shadow_prob), segment_data=segment_data
        )
        shadow_metrics["decision_threshold"] = float(shadow_threshold)

        logger.info(f"  Shadow F1: {shadow_metrics['primary_metrics']['f1_score']:.4f}")
        logger.info(f"  Shadow Brier: {shadow_metrics['calibration_metrics']['brier_score']:.4f}")

        # Log comparison
        f1_diff = (
            shadow_metrics["primary_metrics"]["f1_score"]
            - prod_metrics["primary_metrics"]["f1_score"]
        )
        logger.info(f"\n✅ Replay complete. F1 difference: {f1_diff:+.4f}")

        return prod_metrics, shadow_metrics

    def _load_model_from_registry(self, model_name: str, version: str):
        """
        Load model from MLflow registry.

        Args:
            model_name: Registered model name
            version: Model version

        Returns:
            Loaded sklearn model
        """
        import tempfile

        model_uri = f"models:/{model_name}/{version}"

        # Use a temporary directory for the downloaded model to avoid permission issues
        # with the shared MLflow artifacts volume
        with tempfile.TemporaryDirectory() as tmpdir:
            model = mlflow.sklearn.load_model(model_uri, dst_path=tmpdir)
            logger.info(f"  Loaded: {model_uri}")
            return model

    def compare_models(self, production_metrics: Dict, shadow_metrics: Dict) -> Dict:
        """
        Compare shadow vs production.

        Args:
            production_metrics: Production model metrics
            shadow_metrics: Shadow model metrics

        Returns:
            Comparison dictionary
        """
        if not production_metrics or not shadow_metrics:
            return {"status": "insufficient_data"}

        prod_primary = production_metrics.get("primary_metrics", {})
        shadow_primary = shadow_metrics.get("primary_metrics", {})

        prod_calib = production_metrics.get("calibration_metrics", {})
        shadow_calib = shadow_metrics.get("calibration_metrics", {})

        prod_f1 = prod_primary.get("f1_score", 0)
        shadow_f1 = shadow_primary.get("f1_score", 0)

        prod_auc = prod_primary.get("roc_auc", 0)
        shadow_auc = shadow_primary.get("roc_auc", 0)

        comparison = {
            "f1_improvement": shadow_f1 - prod_f1,
            "f1_improvement_pct": (((shadow_f1 - prod_f1) / prod_f1 * 100) if prod_f1 > 0 else 0.0),
            "roc_auc_improvement": shadow_auc - prod_auc,
            # Promotion metric (EvaluationGate gate 5)
            "roc_auc_improvement_pct": (
                ((shadow_auc - prod_auc) / prod_auc * 100) if prod_auc > 0 else 0.0
            ),
            "brier_change": (shadow_calib.get("brier_score", 1) - prod_calib.get("brier_score", 1)),
            "calibration_degraded": (
                shadow_calib.get("brier_score", 1) > prod_calib.get("brier_score", 0)
            ),
        }

        return comparison

    def _compute_primary_metrics(
        self, y_true: pd.Series, y_pred: pd.Series, y_prob: pd.Series
    ) -> Dict:
        """Core classification metrics."""
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_prob)),
        }

    def _compute_calibration_metrics(self, y_true: pd.Series, y_prob: pd.Series) -> Dict:
        """Calibration metrics."""
        brier = float(brier_score_loss(y_true, y_prob))

        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_prob, n_bins=10, strategy="uniform"
            )
            ece = float(np.mean(np.abs(fraction_of_positives - mean_predicted_value)))
        except Exception as e:
            logger.warning(f"Could not compute ECE: {e}")
            ece = None

        return {"brier_score": brier, "expected_calibration_error": ece}

    def _compute_confusion_matrix(self, y_true: pd.Series, y_pred: pd.Series) -> Dict:
        """Confusion matrix."""
        # labels=[0, 1] keeps the 2x2 shape even when a slice holds a single class
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return {
            "true_negatives": int(cm[0, 0]),
            "false_positives": int(cm[0, 1]),
            "false_negatives": int(cm[1, 0]),
            "true_positives": int(cm[1, 1]),
        }

    def _compute_segment_metrics(
        self, y_true: pd.Series, y_prob: pd.Series, segment_data: pd.DataFrame
    ) -> Dict:
        """
        Per-segment ROC-AUC.

        Segments with fewer than MIN_SEGMENT_SAMPLES rows, or fewer than
        MIN_SEGMENT_CLASS_COUNT rows of either class (ROC-AUC is undefined for one class and
        pure noise for a handful), are skipped and logged. F1 is not used: at a fixed
        threshold it is unstable on small slices.
        """
        y_true_arr = np.asarray(y_true).astype(int)
        y_prob_arr = np.asarray(y_prob, dtype=float)
        segment_results = {}

        for feature in self.segment_features:
            if feature not in segment_data.columns:
                continue

            values = segment_data[feature].to_numpy()
            feature_results = {}

            for segment in pd.unique(values):
                mask = values == segment
                num_samples = int(mask.sum())
                if num_samples < MIN_SEGMENT_SAMPLES:
                    continue

                segment_true = y_true_arr[mask]
                positives = int(segment_true.sum())
                negatives = num_samples - positives
                if min(positives, negatives) < MIN_SEGMENT_CLASS_COUNT:
                    logger.info(
                        f"  Segment {feature}={segment} skipped: {positives} positives / "
                        f"{negatives} negatives (need {MIN_SEGMENT_CLASS_COUNT} of each)"
                    )
                    continue

                feature_results[str(segment)] = {
                    "num_samples": num_samples,
                    "positives": positives,
                    "roc_auc": float(roc_auc_score(segment_true, y_prob_arr[mask])),
                }

            segment_results[feature] = feature_results

        return segment_results

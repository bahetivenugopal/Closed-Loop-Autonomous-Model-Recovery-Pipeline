"""
Unit tests for model evaluator logic.

Tests model evaluation and performance metrics calculation.
"""

import sys

import pandas as pd
import numpy as np
from unittest.mock import patch
from src.analytics.model_evaluator import AGE_SEGMENT_BINS, ModelEvaluator
from src.features.schema import FEATURE_COLUMNS
from src.retraining.evaluation_gate import EvaluationGate

sys.path.append("/app")


class TestModelEvaluator:
    """Test suite for ModelEvaluator class."""

    def test_initialization(self):
        """Test ModelEvaluator initializes correctly."""
        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator()
            assert evaluator is not None

    def test_calculate_binary_metrics(self, sample_labels_df):
        """Test binary classification metrics calculation."""
        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator()

            # Create true labels and predictions
            y_true = pd.Series(sample_labels_df["true_label"].values)
            y_pred = pd.Series(np.random.binomial(1, 0.1, len(y_true)))
            y_prob = pd.Series(np.random.beta(2, 8, len(y_true)))

            # Calculate metrics
            metrics = evaluator.evaluate_predictions(y_true=y_true, y_pred=y_pred, y_prob=y_prob)

            # Check metrics structure
            assert isinstance(metrics, dict)
            # Metrics are nested under primary_metrics
            if "primary_metrics" in metrics:
                primary = metrics["primary_metrics"]
                assert "f1_score" in primary or "accuracy" in primary
            else:
                assert "f1_score" in metrics or "accuracy" in metrics

    def test_confusion_matrix_calculation(self, sample_labels_df):
        """Test confusion matrix calculation."""
        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator()

            y_true = pd.Series(sample_labels_df["true_label"].values)
            y_pred = pd.Series(np.random.binomial(1, 0.1, len(y_true)))
            y_prob = pd.Series(np.random.beta(2, 8, len(y_true)))

            # Calculate metrics (which includes confusion matrix)
            metrics = evaluator.evaluate_predictions(y_true, y_pred, y_prob)

            assert "confusion_matrix" in metrics
            assert metrics["confusion_matrix"] is not None

    def test_roc_auc_calculation(self, sample_labels_df):
        """Test ROC AUC calculation."""
        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator()

            y_true = pd.Series(sample_labels_df["true_label"].values)
            y_prob = pd.Series(np.random.beta(2, 8, len(y_true)))
            y_pred = pd.Series((y_prob > 0.5).astype(int))

            # Calculate metrics
            metrics = evaluator.evaluate_predictions(y_true, y_pred, y_prob)

            # ROC AUC should be in metrics or primary_metrics
            if "primary_metrics" in metrics:
                assert (
                    "roc_auc" in metrics["primary_metrics"]
                    or "accuracy" in metrics["primary_metrics"]
                )
            else:
                assert "roc_auc" in metrics or "accuracy" in metrics


class _FixedProbabilityModel:
    """Stand-in for a registry model: returns preset probabilities row by row."""

    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, X):
        assert len(X) == len(self.probabilities)
        return np.column_stack([1 - self.probabilities, self.probabilities])


def _banded_eval_df():
    """60 rows per age band (12 defaults, 48 non-defaults) for the four AGE_SEGMENT_BINS bands."""
    rows = []
    for age in (25, 40, 50, 70):  # <30, 30-45, 45-60, 60+
        for label in [1] * 12 + [0] * 48:
            row = {col: 1.0 for col in FEATURE_COLUMNS}
            row["age"] = age
            row["true_label"] = label
            rows.append(row)
    return pd.DataFrame(rows)


def _band_probabilities(positive_values, negative_values):
    return list(positive_values) + list(negative_values)


class TestSegmentEvaluation:
    """Segment gate inputs: age bands, ROC-AUC per band, robustness to single-class slices."""

    def test_age_bands_and_labels(self):
        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator(segment_bins=AGE_SEGMENT_BINS)

        assert evaluator.segment_features == ["age"]
        segments = evaluator.build_segment_data(pd.DataFrame({"age": [18, 29, 30, 44, 45, 60, 99]}))
        assert segments["age"].tolist() == ["<30", "<30", "30-45", "30-45", "45-60", "60+", "60+"]

    def test_segment_metrics_use_roc_auc_and_skip_single_class_bands(self):
        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator(segment_bins=AGE_SEGMENT_BINS)

        # 40 rows aged 40 with both classes; 40 rows aged 70 that are all non-defaults
        y_true = pd.Series([1] * 10 + [0] * 30 + [0] * 40)
        y_prob = pd.Series(np.linspace(0.9, 0.1, 80))
        y_pred = (y_prob >= 0.5).astype(int)
        segment_data = evaluator.build_segment_data(pd.DataFrame({"age": [40] * 40 + [70] * 40}))

        metrics = evaluator.evaluate_predictions(y_true, y_pred, y_prob, segment_data=segment_data)

        age_segments = metrics["segment_performance"]["age"]
        assert set(age_segments) == {"30-45"}  # the single-class 60+ band is skipped
        assert age_segments["30-45"]["roc_auc"] == 1.0
        assert age_segments["30-45"]["num_samples"] == 40
        assert age_segments["30-45"]["positives"] == 10

    def test_bands_with_few_defaults_are_skipped(self):
        """A band needs MIN_SEGMENT_CLASS_COUNT rows of each class; AUC on 5 defaults is noise."""
        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator(segment_bins=AGE_SEGMENT_BINS)

        # 30-45: 12 defaults (judged); 60+: 5 defaults among 60 rows (skipped)
        y_true = pd.Series([1] * 12 + [0] * 48 + [1] * 5 + [0] * 55)
        y_prob = pd.Series(np.linspace(0.9, 0.1, 120))
        segments = evaluator.build_segment_data(pd.DataFrame({"age": [40] * 60 + [70] * 60}))

        metrics = evaluator.evaluate_predictions(
            y_true, (y_prob >= 0.5).astype(int), y_prob, segment_data=segments
        )

        assert set(metrics["segment_performance"]["age"]) == {"30-45"}

    def test_single_class_confusion_matrix_does_not_raise(self):
        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator()

        cm = evaluator._compute_confusion_matrix(pd.Series([0, 0, 0]), pd.Series([0, 0, 0]))
        assert cm == {
            "true_negatives": 3,
            "false_positives": 0,
            "false_negatives": 0,
            "true_positives": 0,
        }

    def test_replay_segment_regression_is_rejected_by_gate(self):
        """A shadow that is better overall but much worse on one age band is rejected."""
        eval_df = _banded_eval_df()

        # Production: the same moderate ranking in every band
        production_band = _band_probabilities(
            np.linspace(0.35, 0.70, 12), np.linspace(0.05, 0.60, 48)
        )
        # Shadow: perfect in three bands, no ranking at all (0.5 everywhere) for <30
        young_band = [0.5] * 60
        good_band = _band_probabilities([0.9] * 12, [0.1] * 48)

        production = _FixedProbabilityModel(production_band * 4)
        shadow = _FixedProbabilityModel(young_band + good_band * 3)

        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator(segment_bins=AGE_SEGMENT_BINS)
        models = {"1": production, "2": shadow}
        with patch.object(
            ModelEvaluator,
            "_load_model_from_registry",
            side_effect=lambda model_name, version: models[version],
        ):
            prod_metrics, shadow_metrics = evaluator.replay_evaluation(
                eval_df,
                production_model_version="1",
                shadow_model_version="2",
                feature_columns=FEATURE_COLUMNS,
                production_threshold=0.5,
                shadow_threshold=0.5,
            )

        assert set(prod_metrics["segment_performance"]["age"]) == {"<30", "30-45", "45-60", "60+"}
        assert shadow_metrics["segment_performance"]["age"]["<30"]["roc_auc"] == 0.5
        assert prod_metrics["decision_threshold"] == 0.5

        comparison = evaluator.compare_models(prod_metrics, shadow_metrics)
        assert comparison["roc_auc_improvement_pct"] > 2.0  # better overall ...

        gate = EvaluationGate(
            min_samples_for_decision=200,
            min_coverage_pct=0.0,
            promotion_cooldown_days=0,
            last_promotion_time_provider=lambda: None,
        )
        should_promote, decision = gate.evaluate(
            prod_metrics, shadow_metrics, comparison, coverage_stats={}
        )

        assert should_promote is False  # ... but the <30 band regresses
        assert decision["failed_gate"] == "segment_regression"
        assert decision["gate_results"]["no_segment_regression"]["issues"][0].startswith("age=<30")

    def test_replay_uses_each_models_decision_threshold(self):
        eval_df = _banded_eval_df()
        probabilities = [0.3] * len(eval_df)

        with patch("src.analytics.model_evaluator.mlflow"):
            evaluator = ModelEvaluator()
        with patch.object(
            ModelEvaluator,
            "_load_model_from_registry",
            return_value=_FixedProbabilityModel(probabilities),
        ):
            prod_metrics, shadow_metrics = evaluator.replay_evaluation(
                eval_df,
                production_model_version="1",
                shadow_model_version="2",
                feature_columns=FEATURE_COLUMNS,
                production_threshold=0.5,
                shadow_threshold=0.2,
            )

        # 0.3 is below production's 0.5 (nobody flagged) and above the shadow's 0.2 (all flagged)
        assert prod_metrics["confusion_matrix"]["true_positives"] == 0
        assert shadow_metrics["confusion_matrix"]["false_negatives"] == 0
        assert shadow_metrics["decision_threshold"] == 0.2

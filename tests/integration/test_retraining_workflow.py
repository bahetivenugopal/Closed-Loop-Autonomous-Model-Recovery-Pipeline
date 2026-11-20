"""
Integration tests for the retraining workflow.

Runs the real code path the DAG uses: temporal data preparation and shadow training
(ShadowModelTrainer, MLflow patched), replay of both models on the same evaluation rows
(ModelEvaluator), comparison and the evaluation gate.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.analytics.model_evaluator import AGE_SEGMENT_BINS, ModelEvaluator
from src.features.schema import FEATURE_COLUMNS
from src.retraining.evaluation_gate import EvaluationGate
from src.retraining.shadow_trainer import ShadowModelTrainer


def _traffic(n: int = 1200, seed: int = 0):
    """Labelled live traffic where defaults depend on delinquency and utilisation."""
    rng = np.random.default_rng(seed)
    features = pd.DataFrame(
        {
            "RevolvingUtilizationOfUnsecuredLines": rng.random(n),
            "age": rng.integers(21, 80, n),
            "NumberOfTime30_59DaysPastDueNotWorse": rng.integers(0, 4, n),
            "DebtRatio": rng.random(n) * 2,
            "MonthlyIncome": rng.integers(1000, 15000, n).astype(float),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(0, 20, n),
            "NumberOfTimes90DaysLate": rng.integers(0, 4, n),
            "NumberRealEstateLoansOrLines": rng.integers(0, 5, n),
            "NumberOfTime60_89DaysPastDueNotWorse": rng.integers(0, 3, n),
            "NumberOfDependents": rng.integers(0, 5, n),
        }
    )
    risk = (
        1.2 * features["NumberOfTimes90DaysLate"]
        + 2.0 * features["RevolvingUtilizationOfUnsecuredLines"]
        + rng.normal(0, 0.8, n)
    )
    labels = (risk > np.quantile(risk, 0.8)).astype(int)  # ~20% defaults

    predictions = features.copy()
    predictions["prediction_id"] = [f"pred_{i}" for i in range(n)]
    predictions["application_date"] = pd.date_range("2026-11-19 08:00", periods=n, freq="s")
    label_df = pd.DataFrame({"prediction_id": predictions["prediction_id"], "true_label": labels})
    return predictions, label_df


def _windows(predictions: pd.DataFrame):
    dates = predictions["application_date"].sort_values().reset_index(drop=True)
    train_end = dates.iloc[int(len(dates) * 0.7)]
    return (
        str(train_end),
        str(train_end + pd.Timedelta(seconds=1)),
        str(dates.max() + pd.Timedelta(seconds=1)),
    )


def _gate():
    return EvaluationGate(
        min_samples_for_decision=200,
        min_positives=20,
        min_coverage_pct=30.0,
        promotion_cooldown_days=0,
        last_promotion_time_provider=lambda: None,
    )


@pytest.fixture
def trained_shadow():
    predictions, labels = _traffic()
    train_end, eval_start, eval_end = _windows(predictions)

    with patch("src.retraining.shadow_trainer.mlflow") as mock_mlflow, patch(
        "src.analytics.model_evaluator.mlflow"
    ):
        mock_mlflow.tracking.MlflowClient.return_value.search_model_versions.return_value = []
        trainer = ShadowModelTrainer()
        X_train, X_eval, y_train, y_eval, status = trainer.prepare_training_data_temporal(
            predictions_df=predictions,
            labels_df=labels,
            train_end_date=train_end,
            eval_start_date=eval_start,
            eval_end_date=eval_end,
            min_eval_samples=100,
        )
        model, run_id, result = trainer.train_shadow_model(
            X_train, y_train, X_eval, y_eval, validation_status=status
        )
        logged_threshold = mock_mlflow.log_param.call_args_list

    eval_df = X_eval.copy()
    eval_df["true_label"] = y_eval.values
    return {
        "status": status,
        "result": result,
        "model": model,
        "eval_df": eval_df,
        "train_size": len(X_train),
        "logged_params": {c.args[0]: c.args[1] for c in logged_threshold if len(c.args) == 2},
    }


def _replay(production_model, shadow_model, eval_df):
    with patch("src.analytics.model_evaluator.mlflow"):
        evaluator = ModelEvaluator(segment_bins=AGE_SEGMENT_BINS)
    models = {"1": production_model, "2": shadow_model}
    with patch.object(
        ModelEvaluator,
        "_load_model_from_registry",
        side_effect=lambda model_name, version: models[version],
    ):
        prod_metrics, shadow_metrics = evaluator.replay_evaluation(
            eval_df, "1", "2", FEATURE_COLUMNS, production_threshold=0.5, shadow_threshold=0.3
        )
    return prod_metrics, shadow_metrics, evaluator.compare_models(prod_metrics, shadow_metrics)


class TestRetrainingWorkflow:
    """Test suite for retraining workflow."""

    def test_temporal_split_and_training(self, trained_shadow):
        assert trained_shadow["status"]["valid"] is True
        assert trained_shadow["result"]["status"] == "success"
        # temporal 70/30 split of the labelled traffic, no overlap
        assert trained_shadow["train_size"] == 840
        assert len(trained_shadow["eval_df"]) == 359
        # the shadow run records its own decision threshold
        threshold = trained_shadow["logged_params"]["decision_threshold"]
        assert 0.05 <= threshold <= 0.95

    def test_better_shadow_is_promoted(self, trained_shadow):
        eval_df = trained_shadow["eval_df"]
        # "Production" that ranks no better than chance
        weak = DummyClassifier(strategy="prior").fit(
            eval_df[FEATURE_COLUMNS], eval_df["true_label"]
        )

        prod_metrics, shadow_metrics, comparison = _replay(weak, trained_shadow["model"], eval_df)

        assert comparison["roc_auc_improvement_pct"] > 2.0
        should_promote, decision = _gate().evaluate(
            prod_metrics, shadow_metrics, comparison, {"coverage_rate": 1.0}
        )
        assert should_promote is True, decision["reason"]
        assert decision["gate_results"]["sufficient_positives"]["positives"] >= 20

    def test_shadow_identical_to_production_is_rejected(self, trained_shadow):
        model = trained_shadow["model"]

        prod_metrics, shadow_metrics, comparison = _replay(model, model, trained_shadow["eval_df"])

        assert comparison["roc_auc_improvement_pct"] == pytest.approx(0.0)
        should_promote, decision = _gate().evaluate(
            prod_metrics, shadow_metrics, comparison, {"coverage_rate": 1.0}
        )
        assert should_promote is False
        assert decision["failed_gate"] == "insufficient_improvement"

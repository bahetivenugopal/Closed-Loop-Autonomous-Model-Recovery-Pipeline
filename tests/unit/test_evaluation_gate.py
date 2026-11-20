"""
Unit tests for evaluation gate logic.

CRITICAL: These tests verify the decision-making logic
that determines whether shadow models get promoted.

The cooldown source is injected (last_promotion_time_provider), so no test touches the
database or the filesystem.
"""

from datetime import datetime, timedelta, timezone

import pytest
from src.retraining.evaluation_gate import EvaluationGate

COVERAGE_50 = {"label_coverage_pct": 50.0, "labeled_samples": 125, "total_samples": 250}


def _no_previous_promotion():
    return None


def _confusion(positives: int = 30, negatives: int = 220) -> dict:
    """Confusion matrix with the given number of positive labels (TP + FN)."""
    tp = positives // 2
    return {
        "true_positives": tp,
        "false_negatives": positives - tp,
        "true_negatives": negatives - 5,
        "false_positives": 5,
    }


def _gate(**overrides) -> EvaluationGate:
    params = dict(
        min_auc_improvement_pct=2.0,
        max_brier_degradation=0.01,
        min_samples_for_decision=200,
        min_positives=20,
        min_coverage_pct=0.0,  # Disable coverage check unless a test sets it
        promotion_cooldown_days=0,
        last_promotion_time_provider=_no_previous_promotion,
    )
    params.update(overrides)
    return EvaluationGate(**params)


def _good_case():
    production_metrics = {
        "num_samples": 250,
        "primary_metrics": {"f1_score": 0.80, "roc_auc": 0.85},
        "calibration_metrics": {"brier_score": 0.15},
        "confusion_matrix": _confusion(),
    }
    shadow_metrics = {
        "num_samples": 250,
        "primary_metrics": {"f1_score": 0.84, "roc_auc": 0.88},  # AUC +3.5%
        "calibration_metrics": {"brier_score": 0.145},  # Slight improvement
        "confusion_matrix": _confusion(),
    }
    comparison = {
        "roc_auc_improvement_pct": 3.53,
        "f1_improvement_pct": 5.0,
        "brier_change": -0.005,
    }
    return production_metrics, shadow_metrics, comparison


class TestEvaluationGate:
    """Test suite for EvaluationGate class."""

    def test_gate_passes_on_good_shadow_model(self):
        """Test that gate approves a clearly better model."""
        production_metrics, shadow_metrics, comparison = _good_case()

        should_promote, decision = _gate().evaluate(
            production_metrics, shadow_metrics, comparison, COVERAGE_50
        )

        assert should_promote is True
        assert decision["final_decision"] is True
        assert all(gate["passed"] for gate in decision["gate_results"].values())
        assert "failed_gate" not in decision

    def test_gate_fails_on_insufficient_improvement(self):
        """Test that gate rejects model with insufficient ROC-AUC improvement."""
        production_metrics, shadow_metrics, _ = _good_case()
        comparison = {
            "roc_auc_improvement_pct": 0.625,
            "f1_improvement_pct": 6.25,
            "brier_change": 0.0,
        }

        should_promote, decision = _gate().evaluate(
            production_metrics, shadow_metrics, comparison, COVERAGE_50
        )

        assert should_promote is False
        assert decision["final_decision"] is False
        # Check for improvement gate failure (a better F1 alone does not promote)
        assert any(
            "Insufficient ROC-AUC improvement" in str(reason)
            for reason in decision.get("reason", [])
        )
        # The failing gate is recorded (retraining_decisions.failed_gate)
        assert decision["failed_gate"] == "insufficient_improvement"

    def test_gate_promotes_better_ranked_model_despite_lower_f1(self):
        """
        Drift scenario: the gate judges ROC-AUC + Brier, not F1.
        A shadow model with F1 ~ 0 but a much better ranking and calibration is promoted.
        """
        from src.analytics.model_evaluator import ModelEvaluator

        production_metrics = {
            "num_samples": 300,
            "primary_metrics": {"f1_score": 0.14, "roc_auc": 0.60},
            "calibration_metrics": {"brier_score": 0.37},
            "confusion_matrix": _confusion(positives=25, negatives=275),
        }
        shadow_metrics = {
            "num_samples": 300,
            "primary_metrics": {"f1_score": 0.0, "roc_auc": 0.75},
            "calibration_metrics": {"brier_score": 0.06},
            "confusion_matrix": _confusion(positives=25, negatives=275),
        }

        comparison = ModelEvaluator().compare_models(production_metrics, shadow_metrics)
        assert comparison["f1_improvement_pct"] == pytest.approx(-100.0)
        assert comparison["roc_auc_improvement_pct"] == pytest.approx(25.0)

        should_promote, decision = _gate().evaluate(
            production_metrics, shadow_metrics, comparison, coverage_stats={}
        )

        assert should_promote is True
        assert "failed_gate" not in decision

    def test_gate_fails_on_calibration_degradation(self):
        """Test that gate rejects model with worse calibration."""
        production_metrics, shadow_metrics, _ = _good_case()
        comparison = {
            "roc_auc_improvement_pct": 5.0,
            "f1_improvement_pct": 6.25,
            "brier_change": 0.05,  # Exceeds threshold
        }

        should_promote, decision = _gate().evaluate(
            production_metrics, shadow_metrics, comparison, COVERAGE_50
        )

        assert should_promote is False
        assert any("Calibration degraded" in str(reason) for reason in decision["reason"])
        assert decision["failed_gate"] == "calibration_degraded"

    def test_gate_fails_on_insufficient_samples(self):
        """Test that gate requires minimum sample size."""
        production_metrics = {"num_samples": 150}
        shadow_metrics = {"num_samples": 150}

        should_promote, decision = _gate().evaluate(
            production_metrics, shadow_metrics, {}, COVERAGE_50
        )

        assert should_promote is False
        assert "Insufficient samples" in decision["reason"][0]
        assert decision["failed_gate"] == "insufficient_samples"

    def test_threshold_customization(self):
        """Test that custom thresholds work correctly."""
        # Stricter gate: requires 5% ROC-AUC improvement
        strict_gate = _gate(min_auc_improvement_pct=5.0, max_brier_degradation=0.005)

        production_metrics, shadow_metrics, _ = _good_case()
        comparison = {"roc_auc_improvement_pct": 3.75, "brier_change": 0.0}

        should_promote, decision = strict_gate.evaluate(
            production_metrics, shadow_metrics, comparison, COVERAGE_50
        )

        # Should fail the strict gate on the improvement threshold (not on anything else)
        assert should_promote is False
        assert decision["failed_gate"] == "insufficient_improvement"

        # The same model passes the default 2% threshold
        should_promote, _ = _gate().evaluate(
            production_metrics, shadow_metrics, comparison, COVERAGE_50
        )
        assert should_promote is True

    def test_missing_coverage_stats_fail_closed(self):
        """Coverage gating enabled but no coverage data: reject (fail closed)."""
        production_metrics, shadow_metrics, comparison = _good_case()

        should_promote, decision = _gate(min_coverage_pct=30.0).evaluate(
            production_metrics, shadow_metrics, comparison
        )

        assert should_promote is False
        assert decision["failed_gate"] == "coverage_stats_missing"

    def test_gate_fails_on_insufficient_coverage(self):
        production_metrics, shadow_metrics, comparison = _good_case()

        should_promote, decision = _gate(min_coverage_pct=30.0).evaluate(
            production_metrics, shadow_metrics, comparison, {"coverage_rate": 0.2}
        )

        assert should_promote is False
        assert decision["failed_gate"] == "insufficient_coverage"
        assert decision["gate_results"]["minimum_coverage"]["coverage_pct"] == pytest.approx(20.0)


class TestPositivesGate:
    """Gate 2: enough defaults among the evaluation rows for a meaningful ROC-AUC."""

    @pytest.mark.parametrize("positives,expected", [(19, False), (20, True), (45, True)])
    def test_min_positives(self, positives, expected):
        production_metrics, shadow_metrics, comparison = _good_case()
        shadow_metrics["confusion_matrix"] = _confusion(positives=positives)

        should_promote, decision = _gate(min_positives=20).evaluate(
            production_metrics, shadow_metrics, comparison, COVERAGE_50
        )

        assert should_promote is expected
        assert decision["gate_results"]["sufficient_positives"]["positives"] == positives
        if not expected:
            assert decision["failed_gate"] == "insufficient_positives"
            assert "Insufficient positives" in decision["reason"][0]

    def test_missing_confusion_matrix_counts_as_zero_positives(self):
        production_metrics, shadow_metrics, comparison = _good_case()
        del shadow_metrics["confusion_matrix"]

        should_promote, decision = _gate().evaluate(
            production_metrics, shadow_metrics, comparison, COVERAGE_50
        )

        assert should_promote is False
        assert decision["failed_gate"] == "insufficient_positives"


class TestPromotionCooldown:
    """Gate 4: cooldown from the decision log (injected provider)."""

    def _evaluate(self, gate):
        production_metrics, shadow_metrics, comparison = _good_case()
        return gate.evaluate(production_metrics, shadow_metrics, comparison, COVERAGE_50)

    def test_cooldown_blocks_within_window_and_passes_after(self):
        two_days_ago = datetime.now() - timedelta(days=2)
        should_promote, decision = self._evaluate(
            _gate(promotion_cooldown_days=7, last_promotion_time_provider=lambda: two_days_ago)
        )
        assert should_promote is False
        assert decision["failed_gate"] == "promotion_cooldown"
        assert "Cooldown active: last promotion 2 days ago, need 5 more days" in decision["reason"]

        eight_days_ago = datetime.now() - timedelta(days=8)
        should_promote, decision = self._evaluate(
            _gate(promotion_cooldown_days=7, last_promotion_time_provider=lambda: eight_days_ago)
        )
        assert should_promote is True
        assert decision["gate_results"]["promotion_cooldown"]["passed"] is True

    def test_no_previous_promotion_passes(self):
        should_promote, decision = self._evaluate(
            _gate(promotion_cooldown_days=7, last_promotion_time_provider=lambda: None)
        )
        assert should_promote is True
        assert "No previous promotions" in decision["gate_results"]["promotion_cooldown"]["message"]

    def test_zero_days_always_passes_without_reading_history(self):
        def must_not_be_called():
            raise AssertionError("cooldown history must not be read when the cooldown is 0")

        should_promote, decision = self._evaluate(
            _gate(promotion_cooldown_days=0, last_promotion_time_provider=must_not_be_called)
        )
        assert should_promote is True
        assert "disabled" in decision["gate_results"]["promotion_cooldown"]["message"]

    def test_unreadable_history_fails_closed(self):
        def broken_provider():
            raise RuntimeError("database unavailable")

        should_promote, decision = self._evaluate(
            _gate(promotion_cooldown_days=7, last_promotion_time_provider=broken_provider)
        )
        assert should_promote is False
        assert decision["failed_gate"] == "promotion_cooldown"

    def test_timezone_aware_timestamps_are_supported(self):
        one_day_ago_utc = datetime.now(timezone.utc) - timedelta(days=1)
        should_promote, decision = self._evaluate(
            _gate(promotion_cooldown_days=7, last_promotion_time_provider=lambda: one_day_ago_utc)
        )
        assert should_promote is False
        assert decision["failed_gate"] == "promotion_cooldown"


class TestSegmentGate:
    """Gate 7: no age band may lose more than max_segment_regression_pct of ROC-AUC."""

    def _with_segments(self, shadow_young_auc: float):
        production_metrics, shadow_metrics, comparison = _good_case()
        production_metrics["segment_performance"] = {
            "age": {"<30": {"roc_auc": 0.80}, "30-45": {"roc_auc": 0.78}}
        }
        shadow_metrics["segment_performance"] = {
            "age": {"<30": {"roc_auc": shadow_young_auc}, "30-45": {"roc_auc": 0.84}}
        }
        return _gate(max_segment_regression_pct=5.0).evaluate(
            production_metrics, shadow_metrics, comparison, COVERAGE_50
        )

    def test_regression_in_one_band_rejects(self):
        should_promote, decision = self._with_segments(shadow_young_auc=0.70)  # -12.5%

        assert should_promote is False
        assert decision["failed_gate"] == "segment_regression"
        issues = decision["gate_results"]["no_segment_regression"]["issues"]
        assert len(issues) == 1 and issues[0].startswith("age=<30: ROC-AUC dropped 12.5%")

    def test_small_drop_within_tolerance_passes(self):
        should_promote, decision = self._with_segments(shadow_young_auc=0.77)  # -3.75%

        assert should_promote is True
        assert decision["gate_results"]["no_segment_regression"]["issues"] == []

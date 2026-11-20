"""
Unit tests for per-model decision thresholds (src/analytics/decision_threshold.py).
"""

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.analytics.decision_threshold import (
    DEFAULT_DECISION_THRESHOLD,
    get_decision_threshold,
    select_decision_threshold,
)


class TestSelectDecisionThreshold:
    def test_picks_the_f1_maximising_threshold(self):
        # Positives score 0.30-0.40, negatives below 0.25: any cut-off in (0.25, 0.30] is perfect
        y_true = np.array([1] * 10 + [0] * 90)
        y_prob = np.concatenate([np.linspace(0.30, 0.40, 10), np.linspace(0.01, 0.25, 90)])

        threshold = select_decision_threshold(y_true, y_prob)

        assert threshold == pytest.approx(0.26)  # lowest of the tied perfect thresholds
        assert threshold < 0.5

    def test_ties_go_to_the_lower_threshold(self):
        # Every threshold between 0.05 and 0.60 separates the classes perfectly
        y_true = np.array([1, 1, 0, 0])
        y_prob = np.array([0.9, 0.8, 0.04, 0.03])

        assert select_decision_threshold(y_true, y_prob) == pytest.approx(0.05)

    def test_result_is_one_of_the_candidates(self):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, 200)
        y_prob = rng.random(200)

        threshold = select_decision_threshold(y_true, y_prob)

        assert 0.05 <= threshold <= 0.95
        assert threshold == round(threshold, 2)

    @pytest.mark.parametrize("y_true", [np.zeros(10), np.ones(10), np.array([])])
    def test_single_class_or_empty_returns_default(self, y_true):
        y_prob = np.linspace(0, 1, len(y_true))
        assert select_decision_threshold(y_true, y_prob) == DEFAULT_DECISION_THRESHOLD


class TestGetDecisionThreshold:
    def _client(self, params):
        client = MagicMock()
        client.get_run.return_value.data.params = params
        return client

    def test_reads_the_run_param(self):
        assert get_decision_threshold("run1", self._client({"decision_threshold": "0.17"})) == 0.17

    def test_defaults_to_half_when_the_param_is_missing(self):
        # e.g. a model registered by hand, without the run param
        assert get_decision_threshold("run1", self._client({})) == 0.5

    def test_defaults_to_half_without_run_or_on_errors(self):
        client = MagicMock()
        client.get_run.side_effect = RuntimeError("MLflow down")

        assert get_decision_threshold(None, client) == 0.5
        assert get_decision_threshold("run1", client) == 0.5

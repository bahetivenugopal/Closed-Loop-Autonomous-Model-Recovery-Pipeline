"""
Unit tests for drift detection logic.

Tests the core drift detection functionality without external dependencies.
"""

import sys

import pytest
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from src.analytics.drift_detection import DriftDetector, apply_report_retention
from src.analytics.drift_signals import DriftSignalChecker

sys.path.append("/app")


class TestDriftDetector:
    """Test suite for DriftDetector class."""

    def test_initialization(self, sample_reference_data, feature_columns, numerical_features):
        """Test DriftDetector initializes correctly."""
        detector = DriftDetector(
            reference_data=sample_reference_data,
            feature_columns=feature_columns,
            numerical_features=numerical_features,
        )

        assert detector.reference_data is not None
        assert len(detector.feature_columns) == len(feature_columns)
        assert len(detector.reference_data) > 0

    def test_no_drift_on_identical_data(
        self, sample_reference_data, feature_columns, numerical_features
    ):
        """Test that identical data shows no drift."""
        detector = DriftDetector(
            reference_data=sample_reference_data,
            feature_columns=feature_columns,
            numerical_features=numerical_features,
        )

        # Test on same data (should show minimal/no drift)
        results = detector.detect_drift(current_data=sample_reference_data, save_report=False)

        assert "dataset_drift_detected" in results
        # Identical data should have low drift share
        if "drift_share" in results:
            assert results["drift_share"] <= 0.5

    def test_drift_on_shifted_data(
        self, sample_reference_data, feature_columns, numerical_features
    ):
        """Test drift detection on intentionally shifted data."""
        detector = DriftDetector(
            reference_data=sample_reference_data,
            feature_columns=feature_columns,
            numerical_features=numerical_features,
        )

        # Create shifted data
        current_data = sample_reference_data.copy()
        current_data["MonthlyIncome"] = current_data["MonthlyIncome"] * 1.5  # 50% increase
        current_data["age"] = current_data["age"] + 10  # Age shift

        results = detector.detect_drift(current_data=current_data, save_report=False)

        # Should detect drift
        assert "drift_share" in results
        assert results["num_drifted_features"] > 0

    def test_drift_share_is_observed_share_not_threshold(
        self, sample_reference_data, feature_columns, numerical_features
    ):
        """
        drift_share must be the OBSERVED share of drifted features, not Evidently's own
        "drift_share" field, which is the 0.5 threshold for declaring dataset drift.
        """
        detector = DriftDetector(
            reference_data=sample_reference_data,
            feature_columns=feature_columns,
            numerical_features=numerical_features,
        )

        # Shift exactly 2 of 10 features far enough to always drift
        current_data = sample_reference_data.copy()
        current_data["MonthlyIncome"] = current_data["MonthlyIncome"] * 3
        current_data["age"] = current_data["age"] + 30

        results = detector.detect_drift(current_data=current_data, save_report=False)

        expected = results["num_drifted_features"] / results["num_features_evaluated"]
        assert results["drift_share"] == pytest.approx(expected)
        assert results["drift_share"] < 0.5
        assert results["drift_share_threshold"] == pytest.approx(0.5)

    def test_handles_empty_current_data(
        self, sample_reference_data, feature_columns, numerical_features
    ):
        """Test that detector handles empty current data gracefully."""
        detector = DriftDetector(
            reference_data=sample_reference_data,
            feature_columns=feature_columns,
            numerical_features=numerical_features,
        )

        empty_df = pd.DataFrame(columns=feature_columns)
        results = detector.detect_drift(current_data=empty_df, save_report=False)

        assert results.get("status") == "no_data"

    def test_feature_drift_details(
        self, sample_reference_data, feature_columns, numerical_features
    ):
        """Test that per-feature drift details are included."""
        detector = DriftDetector(
            reference_data=sample_reference_data,
            feature_columns=feature_columns,
            numerical_features=numerical_features,
        )

        # Create data with drift in specific features
        current_data = sample_reference_data.copy()
        current_data["MonthlyIncome"] = current_data["MonthlyIncome"] * 2

        results = detector.detect_drift(current_data=current_data, save_report=False)

        # One entry per monitored feature, with the statistical test and its verdict
        assert [detail["feature"] for detail in results["features"]] == feature_columns
        income = next(d for d in results["features"] if d["feature"] == "MonthlyIncome")
        assert income["drift_detected"] is True
        assert income["stat_test"] and income["drift_score"] is not None
        assert results["num_drifted_features"] == sum(
            d["drift_detected"] for d in results["features"]
        )


class TestReportPolicyAndRetention:
    """HTML report policy (always / on_drift / never), per-run override and retention."""

    def _detector(self, sample_reference_data, feature_columns, numerical_features):
        return DriftDetector(
            reference_data=sample_reference_data,
            feature_columns=feature_columns,
            numerical_features=numerical_features,
        )

    def _shifted(self, data):
        shifted = data.copy()
        for col in ["MonthlyIncome", "age", "DebtRatio", "RevolvingUtilizationOfUnsecuredLines"]:
            shifted[col] = shifted[col] * 3 + 50
        shifted["NumberOfOpenCreditLinesAndLoans"] = shifted["NumberOfOpenCreditLinesAndLoans"] + 40
        shifted["NumberRealEstateLoansOrLines"] = shifted["NumberRealEstateLoansOrLines"] + 40
        return shifted

    def test_on_drift_policy_skips_html_without_drift(
        self, sample_reference_data, feature_columns, numerical_features, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("DRIFT_HTML_REPORTS", "on_drift")
        detector = self._detector(sample_reference_data, feature_columns, numerical_features)

        result = detector.detect_drift(sample_reference_data, report_dir=str(tmp_path))

        assert result["dataset_drift_detected"] is False
        assert result["drift_report_ref"] is None
        assert len(list(tmp_path.glob("drift_summary_*.json"))) == 1
        assert list(tmp_path.glob("drift_report_*.html")) == []

    def test_on_drift_policy_writes_html_on_drift(
        self, sample_reference_data, feature_columns, numerical_features, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("DRIFT_HTML_REPORTS", "on_drift")
        detector = self._detector(sample_reference_data, feature_columns, numerical_features)

        result = detector.detect_drift(
            self._shifted(sample_reference_data), report_dir=str(tmp_path)
        )

        assert result["dataset_drift_detected"] is True
        assert result["drift_report_ref"].endswith(".html")
        assert len(list(tmp_path.glob("drift_report_*.html"))) == 1

    @pytest.mark.parametrize("policy,expect_html", [("always", True), ("never", False)])
    def test_override_beats_the_setting(
        self,
        sample_reference_data,
        feature_columns,
        numerical_features,
        tmp_path,
        monkeypatch,
        policy,
        expect_html,
    ):
        # setting says the opposite of the per-run override
        monkeypatch.setenv("DRIFT_HTML_REPORTS", "never" if expect_html else "always")
        detector = self._detector(sample_reference_data, feature_columns, numerical_features)

        result = detector.detect_drift(
            self._shifted(sample_reference_data), report_dir=str(tmp_path), html_policy=policy
        )

        assert (result["drift_report_ref"] is not None) is expect_html
        assert bool(list(tmp_path.glob("drift_report_*.html"))) is expect_html
        # the JSON summary is always written and records the summary's own path
        summary = json.loads(Path(result["drift_summary_ref"]).read_text())
        assert summary["drift_summary_ref"] == result["drift_summary_ref"]

    def test_extra_fields_are_saved_in_the_summary(
        self, sample_reference_data, feature_columns, numerical_features, tmp_path
    ):
        detector = self._detector(sample_reference_data, feature_columns, numerical_features)

        result = detector.detect_drift(
            sample_reference_data,
            report_dir=str(tmp_path),
            extra_fields={"reference_version": "model_v5", "production_model_version": "5"},
        )

        summary = json.loads(Path(result["drift_summary_ref"]).read_text())
        assert summary["reference_version"] == "model_v5"
        assert summary["production_model_version"] == "5"

    def test_retention_keeps_newest_summaries_and_their_html(self, tmp_path):
        stamps = [f"20261119_10{minute:02d}00" for minute in range(60)]
        for i, stamp in enumerate(stamps):
            (tmp_path / f"drift_summary_{stamp}.json").write_text("{}")
            if i % 2 == 0:
                (tmp_path / f"drift_report_{stamp}.html").write_text("<html/>")
        (tmp_path / "drift_report_20261001_000000.html").write_text("<html/>")  # orphan

        deleted = apply_report_retention(str(tmp_path), keep=50)

        kept_summaries = sorted(p.name for p in tmp_path.glob("drift_summary_*.json"))
        assert kept_summaries == [f"drift_summary_{s}.json" for s in stamps[10:]]
        kept_html = sorted(p.name for p in tmp_path.glob("drift_report_*.html"))
        assert kept_html == [
            f"drift_report_{s}.html" for s in stamps[10:] if int(s[-4:-2]) % 2 == 0
        ]
        assert deleted == 10 + 5 + 1

    def test_detect_drift_applies_retention_setting(
        self, sample_reference_data, feature_columns, numerical_features, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("DRIFT_REPORT_RETENTION", "3")
        for minute in range(5):
            (tmp_path / f"drift_summary_20200101_00{minute:02d}00.json").write_text("{}")
        detector = self._detector(sample_reference_data, feature_columns, numerical_features)

        detector.detect_drift(sample_reference_data, report_dir=str(tmp_path))

        assert len(list(tmp_path.glob("drift_summary_*.json"))) == 3


class TestDriftSignalCheckerUtc:
    def test_recent_utc_summary_is_counted(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DRIFT_TRIGGER_THRESHOLD", "0.3")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        old = (datetime.now(timezone.utc) - timedelta(hours=30)).strftime("%Y%m%d_%H%M%S")
        summary = {
            "drift_share": 0.6,
            "features": [{"feature": "MonthlyIncome", "drift_detected": True}],
        }
        (tmp_path / f"drift_summary_{stamp}.json").write_text(json.dumps(summary))
        (tmp_path / f"drift_summary_{old}.json").write_text(json.dumps(summary))

        checker = DriftSignalChecker(reports_path=str(tmp_path), lookback_hours=24)
        drift_detected, details = checker.check_drift_signals()

        assert checker.drift_threshold == 0.3  # default comes from settings
        assert drift_detected is True
        assert details["num_reports_checked"] == 1
        assert details["drifted_feature_names"] == ["MonthlyIncome"]

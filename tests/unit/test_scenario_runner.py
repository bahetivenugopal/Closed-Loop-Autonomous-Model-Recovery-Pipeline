"""
Unit tests for the end-to-end scenario runner's pure parts and the monitoring pause lock.

scripts/scenarios/run_scenario.py talks to live services in its steps; here only the
argument parsing, explanations and formatting are tested, plus the pause lock that the
runner and the monitoring scheduler share.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "scenarios"))

import run_scenario as runner  # noqa: E402
from src.orchestration import monitoring_pause  # noqa: E402


class TestArguments:
    def test_defaults(self):
        args = runner.parse_args([])
        assert args.scenario == "downturn"
        assert (args.baseline_samples, args.drift_samples, args.coverage, args.seed) == (
            400,
            3000,
            50.0,
            42,
        )
        assert args.no_pause is False
        assert args.timeout_minutes == 10.0

    def test_all_options(self):
        args = runner.parse_args(
            [
                "--scenario",
                "population",
                "--baseline-samples",
                "300",
                "--drift-samples",
                "900",
                "--coverage",
                "60",
                "--seed",
                "7",
                "--no-pause",
                "--timeout-minutes",
                "3",
            ]
        )
        assert args.scenario == "population"
        assert (args.baseline_samples, args.drift_samples, args.coverage, args.seed) == (
            300,
            900,
            60.0,
            7,
        )
        assert args.no_pause is True
        assert args.timeout_minutes == 3.0

    @pytest.mark.parametrize(
        "argv",
        [
            ["--scenario", "tsunami"],
            ["--coverage", "0"],
            ["--coverage", "150"],
            ["--drift-samples", "0"],
            ["--timeout-minutes", "0"],
        ],
    )
    def test_invalid_arguments_are_rejected(self, argv):
        with pytest.raises(SystemExit):
            runner.parse_args(argv)


class TestExplanations:
    @pytest.mark.parametrize(
        "reason,expected",
        [
            ("auto-retrain disabled (DRIFT_AUTO_RETRAIN=false)", "DRIFT_AUTO_RETRAIN=true"),
            ("below threshold (0.20 < 0.30)", "--drift-samples"),
            ("debounced (retraining already triggered in the last 60 min)", "DEBOUNCE"),
            ("active run (drift_alert_20261119T100000)", "Let it finish"),
            ("error: Airflow API call failed (401)", "AIRFLOW_USERNAME"),
            ("something new", "something new"),
        ],
    )
    def test_every_not_triggered_reason_is_explained(self, reason, expected):
        lines = runner.explain_no_trigger({"triggered": False, "reason": reason})
        assert any(expected in line for line in lines), lines

    def test_host_path(self):
        path = "/app/monitoring/reports/drift_reports/drift_report_20261119_100000.html"
        assert runner.host_path(path) == (
            "monitoring\\reports\\drift_reports\\drift_report_20261119_100000.html"
        )
        assert runner.host_path(None) == "-"

    def test_drift_lines(self):
        drifted = runner.drift_lines(
            {
                "status": "success",
                "num_predictions": 3400,
                "production_model_version": "1",
                "reference_version": "base",
                "drift_metrics": {
                    "num_drifted_features": 6,
                    "feature_drift_ratio": 0.6,
                    "dataset_drift_detected": True,
                    "drifted_features": ["DebtRatio", "MonthlyIncome"],
                },
            }
        )
        assert "6/10" in drifted[1] and "YES" in drifted[2]
        assert "DebtRatio, MonthlyIncome" in drifted[3]

        insufficient = runner.drift_lines(
            {
                "status": "insufficient_data",
                "num_predictions": 12,
                "min_required": 200,
                "production_model_version": "2",
            }
        )
        assert insufficient == ["Not enough predictions to analyse: 12/200 served by v2."]


def _evaluation(failed_at: str = None):
    gate_results = {
        "sufficient_samples": {"passed": True, "num_samples": 533, "min_required": 200},
        "sufficient_positives": {"passed": True, "positives": 45, "min_required": 20},
        "minimum_coverage": {"passed": True, "coverage_pct": 50.9, "min_required_pct": 30.0},
        "promotion_cooldown": {
            "passed": True,
            "message": "Cooldown disabled (PROMOTION_COOLDOWN_DAYS=0)",
            "cooldown_days": 0,
        },
        "metric_improvement": {"passed": True, "roc_auc_improvement_pct": 31.1, "threshold": 2.0},
        "calibration_maintained": {"passed": True, "brier_change": -0.2938, "threshold": 0.01},
        "no_segment_regression": {"passed": True, "issues": [], "max_regression_pct": 5.0},
    }
    if failed_at:
        keys = list(gate_results)
        gate_results[failed_at]["passed"] = False
        for later in keys[keys.index(failed_at) + 1 :]:
            del gate_results[later]
    return {
        "gate_results": gate_results,
        "production_metrics": {
            "primary_metrics": {"roc_auc": 0.547},
            "calibration_metrics": {"brier_score": 0.358},
        },
        "metrics": {
            "primary_metrics": {"roc_auc": 0.716},
            "calibration_metrics": {"brier_score": 0.064},
            "segment_performance": {"age": {"30-45": {}, "45-60": {}, "60+": {}}},
        },
    }


class TestGateTable:
    def test_all_gates_passed(self):
        lines = runner.format_gate_table(_evaluation())

        assert len(lines) == 1 + 7  # header + one line per gate
        assert all("PASS" in line for line in lines[1:])
        auc = next(line for line in lines if "ROC-AUC" in line)
        assert "0.547 -> 0.716 (+31.1 %)" in auc and ">= +2.0 %" in auc
        brier = next(line for line in lines if "Brier" in line)
        assert "0.358 -> 0.064" in brier
        assert "3 band(s) judged" in lines[-1]

    def test_failed_gate_and_gates_not_reached(self):
        lines = runner.format_gate_table(_evaluation(failed_at="metric_improvement"))

        auc = next(line for line in lines if "ROC-AUC" in line)
        assert "FAIL" in auc
        assert "not reached" in next(line for line in lines if "Brier" in line)
        assert "not reached" in lines[-1]
        assert all("PASS" in line for line in lines[1:5])


class TestMonitoringPause:
    def test_pause_resume_and_expiry(self, tmp_path):
        lock = tmp_path / ".scenario_lock"
        assert monitoring_pause.background_monitoring_paused(lock) is False

        monitoring_pause.pause_background_monitoring(30, lock_path=lock)
        assert monitoring_pause.background_monitoring_paused(lock) is True

        monitoring_pause.resume_background_monitoring(lock)
        assert monitoring_pause.background_monitoring_paused(lock) is False
        monitoring_pause.resume_background_monitoring(lock)  # already gone: no error

        expired = datetime.now(timezone.utc) - timedelta(minutes=1)
        lock.write_text(json.dumps({"expires_at": expired.isoformat()}))
        assert monitoring_pause.background_monitoring_paused(lock) is False

        lock.write_text("not json")
        assert monitoring_pause.background_monitoring_paused(lock) is False

    def test_scheduler_skips_runs_while_paused(self):
        from src.orchestration.scheduler import SimpleScheduler

        job = MagicMock(return_value={"status": "success"})
        with patch("src.orchestration.scheduler.get_db_manager"):
            scheduler = SimpleScheduler(interval_seconds=60, job_function=job)

        with patch("src.orchestration.scheduler.background_monitoring_paused", return_value=True):
            assert scheduler.run_once() == {"status": "paused"}
        job.assert_not_called()

        with patch("src.orchestration.scheduler.background_monitoring_paused", return_value=False):
            assert scheduler.run_once()["status"] == "success"
        job.assert_called_once()

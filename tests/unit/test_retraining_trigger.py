"""
Unit tests for the drift -> retraining trigger (src/orchestration/retraining_trigger.py).

`requests` and the monitoring_metrics repository are mocked: no Airflow, no database.
"""

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.orchestration import retraining_trigger as trigger
from src.storage.repositories import MonitoringMetricsRepository

DRIFTED = {"feature_drift_ratio": 0.6, "dataset_drift_detected": True}
SUMMARY_REF = "/app/monitoring/reports/drift_reports/drift_summary_20261119_100000.json"


def _response(json_data=None, status=200):
    response = MagicMock()
    response.status_code = status
    response.json.return_value = json_data or {}
    if status >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status}")
    return response


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("DRIFT_AUTO_RETRAIN", "true")
    monkeypatch.setenv("DRIFT_TRIGGER_THRESHOLD", "0.3")
    monkeypatch.setenv("DRIFT_TRIGGER_DEBOUNCE_MINUTES", "60")
    monkeypatch.setenv("AIRFLOW_API_URL", "http://airflow-webserver:8080/api/v1")
    monkeypatch.setenv("AIRFLOW_USERNAME", "airflow_user")
    monkeypatch.setenv("AIRFLOW_PASSWORD", "airflow_pass")
    return monkeypatch


@pytest.fixture
def not_debounced():
    with patch.object(trigger, "_recently_triggered", return_value=False) as mocked:
        yield mocked


class TestTriggerRules:
    def test_flag_off_never_triggers(self, env):
        env.setenv("DRIFT_AUTO_RETRAIN", "false")
        with patch.object(trigger.requests, "get") as get, patch.object(
            trigger.requests, "post"
        ) as post, patch.object(trigger, "_recently_triggered") as debounce:
            result = trigger.maybe_trigger_retraining(DRIFTED, SUMMARY_REF)

        assert result == {
            "triggered": False,
            "reason": "auto-retrain disabled (DRIFT_AUTO_RETRAIN=false)",
            "dag_run_id": None,
        }
        get.assert_not_called()
        post.assert_not_called()
        debounce.assert_not_called()

    def test_below_threshold_does_not_trigger(self, env):
        with patch.object(trigger.requests, "post") as post:
            result = trigger.maybe_trigger_retraining({"feature_drift_ratio": 0.2}, SUMMARY_REF)

        assert result["triggered"] is False
        assert result["reason"].startswith(trigger.REASON_BELOW_THRESHOLD)
        post.assert_not_called()

    def test_threshold_is_inclusive(self, env, not_debounced):
        with patch.object(
            trigger.requests, "get", return_value=_response({"dag_runs": []})
        ), patch.object(trigger.requests, "post", return_value=_response({"dag_run_id": "x"})):
            result = trigger.maybe_trigger_retraining({"feature_drift_ratio": 0.3}, SUMMARY_REF)

        assert result["triggered"] is True

    def test_debounced_within_window(self, env):
        with patch.object(
            trigger, "_recently_triggered", return_value=True
        ) as debounce, patch.object(trigger.requests, "post") as post:
            result = trigger.maybe_trigger_retraining(DRIFTED, SUMMARY_REF)

        debounce.assert_called_once_with(60)
        assert result["triggered"] is False
        assert result["reason"].startswith(trigger.REASON_DEBOUNCED)
        post.assert_not_called()

    def test_debounce_history_error_does_not_raise(self, env):
        with patch.object(
            trigger, "_recently_triggered", side_effect=RuntimeError("db down")
        ), patch.object(trigger.requests, "post") as post:
            result = trigger.maybe_trigger_retraining(DRIFTED, SUMMARY_REF)

        assert result["triggered"] is False
        assert result["reason"].startswith(trigger.REASON_ERROR)
        post.assert_not_called()

    def test_active_run_blocks_new_trigger(self, env, not_debounced):
        active = {"dag_runs": [{"dag_run_id": "drift_alert_20261119T100000", "state": "running"}]}
        with patch.object(
            trigger.requests, "get", return_value=_response(active)
        ) as get, patch.object(trigger.requests, "post") as post:
            result = trigger.maybe_trigger_retraining(DRIFTED, SUMMARY_REF)

        assert result["triggered"] is False
        assert result["reason"] == "active run (drift_alert_20261119T100000)"
        post.assert_not_called()
        _, kwargs = get.call_args
        assert ("state", "queued") in kwargs["params"] and ("state", "running") in kwargs["params"]

    def test_triggers_dag_run_with_basic_auth_and_conf(self, env, not_debounced):
        with patch.object(
            trigger.requests, "get", return_value=_response({"dag_runs": []})
        ), patch.object(
            trigger.requests, "post", return_value=_response({"dag_run_id": "ok"})
        ) as post:
            result = trigger.maybe_trigger_retraining(DRIFTED, SUMMARY_REF)

        assert result["triggered"] is True
        assert result["reason"] == trigger.REASON_TRIGGERED
        assert result["dag_run_id"].startswith("drift_alert_")

        (url,), kwargs = post.call_args
        assert url == "http://airflow-webserver:8080/api/v1/dags/retraining_pipeline/dagRuns"
        assert kwargs["auth"] == ("airflow_user", "airflow_pass")
        assert kwargs["timeout"] == 10
        assert kwargs["json"]["dag_run_id"] == result["dag_run_id"]
        assert kwargs["json"]["conf"] == {
            "trigger_reason": "drift_alert",
            "feature_drift_ratio": 0.6,
            "drift_summary_ref": SUMMARY_REF,
        }

    @pytest.mark.parametrize("failing", ["get", "post"])
    def test_http_errors_mean_not_triggered(self, env, not_debounced, failing):
        get = _response({"dag_runs": []})
        post = _response({"dag_run_id": "x"})
        if failing == "get":
            get = _response(status=401)
        else:
            post = _response(status=500)
        with patch.object(trigger.requests, "get", return_value=get), patch.object(
            trigger.requests, "post", return_value=post
        ):
            result = trigger.maybe_trigger_retraining(DRIFTED, SUMMARY_REF)

        assert result["triggered"] is False
        assert result["reason"].startswith(trigger.REASON_ERROR)

    def test_network_error_means_not_triggered(self, env, not_debounced):
        with patch.object(
            trigger.requests, "get", side_effect=requests.ConnectionError("airflow unreachable")
        ):
            result = trigger.maybe_trigger_retraining(DRIFTED, SUMMARY_REF)

        assert result["triggered"] is False
        assert "airflow unreachable" in result["reason"]


class TestRestHelpers:
    def test_get_dag_run_and_task_instances(self, env):
        with patch.object(
            trigger.requests,
            "get",
            side_effect=[
                _response({"dag_run_id": "r1", "state": "success"}),
                _response(
                    {"task_instances": [{"task_id": "train_shadow_model", "state": "success"}]}
                ),
            ],
        ) as get:
            assert trigger.get_dag_run("r1")["state"] == "success"
            assert trigger.get_task_instances("r1")[0]["task_id"] == "train_shadow_model"

        urls = [call.args[0] for call in get.call_args_list]
        assert urls == [
            "http://airflow-webserver:8080/api/v1/dags/retraining_pipeline/dagRuns/r1",
            "http://airflow-webserver:8080/api/v1/dags/retraining_pipeline/dagRuns/r1/taskInstances",
        ]


class TestTriggerPersistence:
    @patch("src.storage.repositories.get_db_manager")
    def test_monitoring_row_records_trigger(self, mock_get_db):
        mock_db = MagicMock()
        mock_get_db.return_value = mock_db

        MonitoringMetricsRepository().insert(
            timestamp="2026-11-19T10:00:00",
            lookback_hours=24,
            num_predictions=400,
            proxy_metrics={},
            drift_summary={"feature_drift_ratio": 0.6},
            drift_summary_ref=SUMMARY_REF,
            retraining_triggered=True,
        )

        query, params = mock_db.execute_query.call_args[0]
        assert "retraining_triggered" in query
        assert params[-1] is True

    @patch("src.storage.repositories.get_db_manager")
    def test_debounce_query(self, mock_get_db):
        mock_db = MagicMock()
        mock_db.execute_query.return_value = [(True,)]
        mock_get_db.return_value = mock_db

        assert MonitoringMetricsRepository().triggered_within(60) is True
        query, params = mock_db.execute_query.call_args[0]
        assert "retraining_triggered" in query and params == (60,)

"""
Integration tests for API endpoints.

Tests the API as a whole, including request/response flow, reliability, readiness, and error safety.
"""

import sys
from unittest.mock import MagicMock
import pytest
from starlette.testclient import TestClient
import src.api_mlflow as api_module
from src.api_mlflow import app
from src.features.schema import FEATURE_COLUMNS

sys.path.append("/app")


VALID_INPUT = {
    "RevolvingUtilizationOfUnsecuredLines": 0.766127,
    "age": 45,
    "NumberOfTime30_59DaysPastDueNotWorse": 2,
    "DebtRatio": 0.802982,
    "MonthlyIncome": 9120.0,
    "NumberOfOpenCreditLinesAndLoans": 13,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 6,
    "NumberOfTime60_89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 2,
}


@pytest.fixture
def client():
    """Fixture to provide a TestClient instance for ASGI app testing."""
    return TestClient(app)


class TestAPIEndpoints:
    """Test suite for API endpoints."""

    def test_root_endpoint(self, client):
        """Test root endpoint returns 200."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "Credit Risk Prediction API"
        assert data["status"] == "healthy"
        assert "phase" not in data

    def test_health_liveness_endpoint(self, client):
        """Test lightweight health/liveness check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data

    def test_readiness_endpoint_unready_without_model(self, client, monkeypatch):
        """Test readiness check returns 503 when model is not loaded."""
        monkeypatch.setattr(api_module, "model", None)
        monkeypatch.setattr(api_module, "model_version", None)

        response = client.get("/ready")
        assert response.status_code == 503
        assert "Service not ready" in response.json()["detail"]

    def test_readiness_endpoint_ready_with_model(self, client, monkeypatch):
        """Test readiness check returns 200 when model is loaded and storage accessible."""
        mock_model = MagicMock()
        monkeypatch.setattr(api_module, "model", mock_model)
        monkeypatch.setattr(api_module, "model_version", "1")

        response = client.get("/ready")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ready"
        assert data["ready"] is True
        assert data["model_loaded"] is True
        assert data["storage_accessible"] is True

    def test_model_info_endpoint(self, client, monkeypatch):
        """Test model info endpoint."""
        mock_model = MagicMock()
        monkeypatch.setattr(api_module, "model", mock_model)
        monkeypatch.setattr(api_module, "model_version", "1")

        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert data["model_name"] == "credit-risk-model"
        assert data["model_version"] == "1"

    def test_request_correlation_headers(self, client):
        """Test request correlation ID generation and propagation."""
        custom_request_id = "req_custom_test_12345"
        response = client.get("/health", headers={"X-Request-ID": custom_request_id})
        assert response.status_code == 200
        assert response.headers.get("X-Request-ID") == custom_request_id

        # Auto-generated request ID when not provided
        response_auto = client.get("/health")
        assert response_auto.status_code == 200
        assert "X-Request-ID" in response_auto.headers
        assert response_auto.headers["X-Request-ID"].startswith("req_")

    def test_predict_endpoint_validation(self, client):
        """Test that predict endpoint validates input schema."""
        invalid_input = {
            "age": 45
            # Missing other required fields
        }

        response = client.post("/predict", json=invalid_input)
        assert response.status_code == 422  # Pydantic validation error

    @pytest.mark.timeout(5)
    def test_predict_endpoint_valid_input(self, client, monkeypatch):
        """Test prediction with valid input and mock model."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0]
        mock_model.predict_proba.return_value = [[0.85, 0.15]]

        monkeypatch.setattr(api_module, "model", mock_model)
        monkeypatch.setattr(api_module, "model_version", "1")

        valid_input = {
            "RevolvingUtilizationOfUnsecuredLines": 0.766127,
            "age": 45,
            "NumberOfTime30_59DaysPastDueNotWorse": 2,
            "DebtRatio": 0.802982,
            "MonthlyIncome": 9120.0,
            "NumberOfOpenCreditLinesAndLoans": 13,
            "NumberOfTimes90DaysLate": 0,
            "NumberRealEstateLoansOrLines": 6,
            "NumberOfTime60_89DaysPastDueNotWorse": 0,
            "NumberOfDependents": 2,
        }

        response = client.post(
            "/predict",
            json=valid_input,
            headers={"X-Request-ID": "req_test_predict_001"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["prediction"] == 0
        assert data["probability"] == 0.15
        assert data["model_version"] == "1"
        assert "prediction_id" in data
        assert data["request_id"] == "req_test_predict_001"
        assert response.headers.get("X-Request-ID") == "req_test_predict_001"

    @pytest.mark.parametrize("threshold,expected", [(0.5, 0), (0.15, 1), (0.10, 1), (0.16, 0)])
    def test_predict_applies_the_models_decision_threshold(
        self, client, monkeypatch, threshold, expected
    ):
        """The 0/1 prediction is probability >= the loaded model's decision threshold."""
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = [[0.85, 0.15]]
        monkeypatch.setattr(api_module, "model", mock_model)
        monkeypatch.setattr(api_module, "model_version", "4")
        monkeypatch.setattr(api_module, "decision_threshold", threshold)

        response = client.post("/predict", json=VALID_INPUT)

        assert response.status_code == 200
        assert response.json()["prediction"] == expected
        assert response.json()["probability"] == 0.15
        mock_model.predict.assert_not_called()

    def test_model_info_reports_decision_threshold(self, client, monkeypatch):
        monkeypatch.setattr(api_module, "model", MagicMock())
        monkeypatch.setattr(api_module, "model_version", "4")
        monkeypatch.setattr(api_module, "decision_threshold", 0.17)

        response = client.get("/model/info")

        assert response.status_code == 200
        assert response.json()["decision_threshold"] == 0.17

    def test_load_production_model_reads_threshold_from_run(self, monkeypatch):
        """load_production_model loads the exact Production version and its run's threshold."""
        version_info = MagicMock(version="4", run_id="run-4")
        client = MagicMock()
        client.get_latest_versions.return_value = [version_info]
        client.get_run.return_value.data.params = {"decision_threshold": "0.21"}
        loaded = MagicMock()

        monkeypatch.setattr(api_module.mlflow.tracking, "MlflowClient", lambda: client)
        monkeypatch.setattr(api_module.mlflow.sklearn, "load_model", lambda uri: loaded)
        monkeypatch.setattr(api_module, "model", None)
        monkeypatch.setattr(api_module, "model_version", None)
        monkeypatch.setattr(api_module, "model_uri", None)
        monkeypatch.setattr(api_module, "decision_threshold", 0.5)

        api_module.load_production_model()

        assert api_module.model is loaded
        assert api_module.model_version == "4"
        assert api_module.model_uri == "models:/credit-risk-model/4"
        assert api_module.decision_threshold == 0.21

    def test_predict_model_unavailable_returns_503(self, client, monkeypatch):
        """Test that 503 is returned when model is not available."""
        monkeypatch.setattr(api_module, "model", None)

        valid_input = {
            "RevolvingUtilizationOfUnsecuredLines": 0.5,
            "age": 30,
            "NumberOfTime30_59DaysPastDueNotWorse": 0,
            "DebtRatio": 0.3,
            "MonthlyIncome": 5000.0,
            "NumberOfOpenCreditLinesAndLoans": 5,
            "NumberOfTimes90DaysLate": 0,
            "NumberRealEstateLoansOrLines": 1,
            "NumberOfTime60_89DaysPastDueNotWorse": 0,
            "NumberOfDependents": 0,
        }

        response = client.post("/predict", json=valid_input)
        assert response.status_code == 503
        assert response.json()["detail"] == "Model not loaded"

    def test_predict_safe_error_response_no_leakage(self, client, monkeypatch):
        """Test that unexpected internal exceptions do not leak stack traces or secret strings to clients."""
        mock_model = MagicMock()
        mock_model.predict_proba.side_effect = RuntimeError(
            "Secret database connection failed at internal_host:5432/pass=secret123"
        )

        monkeypatch.setattr(api_module, "model", mock_model)
        monkeypatch.setattr(api_module, "model_version", "1")

        valid_input = {
            "RevolvingUtilizationOfUnsecuredLines": 0.5,
            "age": 30,
            "NumberOfTime30_59DaysPastDueNotWorse": 0,
            "DebtRatio": 0.3,
            "MonthlyIncome": 5000.0,
            "NumberOfOpenCreditLinesAndLoans": 5,
            "NumberOfTimes90DaysLate": 0,
            "NumberRealEstateLoansOrLines": 1,
            "NumberOfTime60_89DaysPastDueNotWorse": 0,
            "NumberOfDependents": 0,
        }

        response = client.post("/predict", json=valid_input)
        assert response.status_code == 500
        # Safe generic response returned
        assert response.json()["detail"] == "Prediction failed"
        # Verify internal secret error is NOT in response body
        assert "secret123" not in response.text
        assert "RuntimeError" not in response.text

    def test_predict_endpoint_invalid_values(self, client):
        """Test that invalid feature values are rejected with 422."""
        invalid_input = {
            "RevolvingUtilizationOfUnsecuredLines": 0.5,
            "age": -5,  # Invalid age
            "NumberOfTime30_59DaysPastDueNotWorse": 2,
            "DebtRatio": 0.8,
            "MonthlyIncome": 9120.0,
            "NumberOfOpenCreditLinesAndLoans": 13,
            "NumberOfTimes90DaysLate": 0,
            "NumberRealEstateLoansOrLines": 6,
            "NumberOfTime60_89DaysPastDueNotWorse": 0,
            "NumberOfDependents": 2,
        }

        response = client.post("/predict", json=invalid_input)
        assert response.status_code == 422

    def test_cors_headers(self, client):
        """Test CORS headers are present."""
        response = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert response.status_code == 200
        assert "access-control-allow-origin" in response.headers

    def test_monitoring_stats_endpoint(self, client):
        """Test monitoring stats endpoint."""
        response = client.get("/monitoring/stats")
        assert response.status_code in [200, 500]


class TestModelRefresh:
    """The registry is asked at most once per MODEL_REFRESH_SECONDS (T7.1)."""

    def _setup(self, monkeypatch, latest="3"):
        monkeypatch.setenv("TESTING", "false")
        monkeypatch.setenv("MODEL_REFRESH_SECONDS", "30")
        client = MagicMock()
        client.get_latest_versions.return_value = [MagicMock(version=latest)]
        monkeypatch.setattr(api_module.mlflow.tracking, "MlflowClient", lambda: client)
        monkeypatch.setattr(api_module, "model", MagicMock())
        monkeypatch.setattr(api_module, "model_version", "3")
        monkeypatch.setattr(api_module, "_last_checked_version", "3")
        monkeypatch.setattr(api_module, "_last_refresh_check", 0.0)
        reload = MagicMock()
        monkeypatch.setattr(api_module, "load_production_model", reload)
        return client, reload

    def test_registry_checked_at_most_once_per_interval(self, monkeypatch):
        client, reload = self._setup(monkeypatch)
        clock = iter([1000.0, 1010.0, 1031.0])
        monkeypatch.setattr(api_module.time, "monotonic", lambda: next(clock))

        api_module.check_and_reload_model_if_needed()  # t=1000: first check
        api_module.check_and_reload_model_if_needed()  # t=1010: within 30 s -> skipped
        api_module.check_and_reload_model_if_needed()  # t=1031: interval passed -> check

        assert client.get_latest_versions.call_count == 2
        reload.assert_not_called()

    def test_new_production_version_is_loaded(self, monkeypatch):
        client, reload = self._setup(monkeypatch, latest="5")
        monkeypatch.setattr(api_module.time, "monotonic", lambda: 5000.0)

        assert api_module.check_and_reload_model_if_needed() is True
        reload.assert_called_once()
        assert api_module._last_checked_version == "5"

    def test_model_receives_named_features(self, client, monkeypatch):
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = [[0.9, 0.1]]
        monkeypatch.setattr(api_module, "model", mock_model)
        monkeypatch.setattr(api_module, "model_version", "3")

        response = client.post("/predict", json=VALID_INPUT)

        assert response.status_code == 200
        (features,), _ = mock_model.predict_proba.call_args
        assert list(features.columns) == FEATURE_COLUMNS


class TestReadinessAndStats:
    def test_ready_503_when_postgres_unreachable(self, client, monkeypatch):
        monkeypatch.setenv("TESTING", "false")
        monkeypatch.setattr(api_module, "model", MagicMock())
        monkeypatch.setattr(api_module, "model_version", "3")
        broken_db = MagicMock()
        broken_db.execute_query.side_effect = RuntimeError("connection refused")
        monkeypatch.setattr("src.storage.db_manager.get_db_manager", lambda: broken_db)

        response = client.get("/ready")

        assert response.status_code == 503
        assert "Prediction storage (PostgreSQL) is not accessible" in response.json()["detail"]

    def test_ready_200_when_postgres_reachable(self, client, monkeypatch):
        monkeypatch.setenv("TESTING", "false")
        monkeypatch.setattr(api_module, "model", MagicMock())
        monkeypatch.setattr(api_module, "model_version", "3")
        monkeypatch.setattr("src.storage.db_manager.get_db_manager", lambda: MagicMock())

        response = client.get("/ready")

        assert response.status_code == 200
        assert response.json()["storage_accessible"] is True

    def test_health_has_no_fake_counter(self, client):
        assert "predictions_logged" not in client.get("/health").json()

    def _stats_with(self, monkeypatch, total, recent):
        repo = MagicMock()
        repo.count.return_value = total
        repo.get_recent_predictions.return_value = recent
        monkeypatch.setattr("src.storage.repositories.PredictionsRepository", lambda: repo)

    def test_stats_without_any_predictions(self, client, monkeypatch):
        self._stats_with(monkeypatch, total=0, recent=[])
        assert client.get("/monitoring/stats").json()["status"] == "no_predictions"

    def test_stats_with_only_old_predictions(self, client, monkeypatch):
        self._stats_with(monkeypatch, total=4208, recent=[])

        data = client.get("/monitoring/stats").json()

        assert data["status"] == "no_recent_predictions"
        assert data["total_predictions"] == 4208
        assert "30 days" in data["message"]

    def test_stats_with_recent_predictions(self, client, monkeypatch):
        recent = [{"prediction": p, "probability": 0.1 + p * 0.5} for p in (0, 0, 1, 0)]
        self._stats_with(monkeypatch, total=10, recent=recent)

        data = client.get("/monitoring/stats").json()

        assert data["status"] == "ok"
        assert data["recent_100"]["count"] == 4
        assert data["recent_100"]["positive_rate"] == 0.25


def test_model_info_refreshes_like_predict(client, monkeypatch):
    """/model/info runs the same throttled registry check, so it reports a promotion."""
    refresh = MagicMock()
    monkeypatch.setattr(api_module, "check_and_reload_model_if_needed", refresh)
    monkeypatch.setattr(api_module, "model", MagicMock())
    monkeypatch.setattr(api_module, "model_version", "2")

    assert client.get("/model/info").status_code == 200
    refresh.assert_called_once()

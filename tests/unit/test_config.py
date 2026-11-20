"""
Unit test suite for configuration and secrets hardening.

Verifies:
1. Centralized Settings configuration module functionality (defaults and overrides).
2. Absence of plaintext production passwords in .env.example.
3. Disabled exposure of Airflow configuration in docker-compose.
"""

from pathlib import Path
import pytest

from src.config import Settings

# (setting, env var, default, override value as string, expected override value)
TUNABLE_SETTINGS = [
    ("PROMOTION_COOLDOWN_DAYS", "PROMOTION_COOLDOWN_DAYS", 7, "0", 0),
    ("GATE_MIN_AUC_IMPROVEMENT_PCT", "GATE_MIN_AUC_IMPROVEMENT_PCT", 2.0, "3.5", 3.5),
    ("GATE_MAX_BRIER_DEGRADATION", "GATE_MAX_BRIER_DEGRADATION", 0.01, "0.02", 0.02),
    ("GATE_MAX_SEGMENT_REGRESSION_PCT", "GATE_MAX_SEGMENT_REGRESSION_PCT", 5.0, "7.5", 7.5),
    ("GATE_MIN_SAMPLES", "GATE_MIN_SAMPLES", 200, "150", 150),
    ("GATE_MIN_POSITIVES", "GATE_MIN_POSITIVES", 20, "10", 10),
    ("MIN_LABEL_COVERAGE_PCT", "MIN_LABEL_COVERAGE_PCT", 30.0, "40", 40.0),
    ("MIN_LABELED_SAMPLES", "MIN_LABELED_SAMPLES", 200, "300", 300),
    ("MONITORING_MIN_SAMPLES", "MONITORING_MIN_SAMPLES", 200, "50", 50),
    ("DRIFT_AUTO_RETRAIN", "DRIFT_AUTO_RETRAIN", True, "false", False),
    ("DRIFT_TRIGGER_THRESHOLD", "DRIFT_TRIGGER_THRESHOLD", 0.3, "0.5", 0.5),
    ("DRIFT_TRIGGER_DEBOUNCE_MINUTES", "DRIFT_TRIGGER_DEBOUNCE_MINUTES", 60, "5", 5),
    (
        "AIRFLOW_API_URL",
        "AIRFLOW_API_URL",
        "http://airflow-webserver:8080/api/v1",
        "http://localhost:8081/api/v1/",
        "http://localhost:8081/api/v1",
    ),
    ("DRIFT_HTML_REPORTS", "DRIFT_HTML_REPORTS", "on_drift", "ALWAYS", "always"),
    ("DRIFT_REPORT_RETENTION", "DRIFT_REPORT_RETENTION", 50, "10", 10),
    ("MODEL_REFRESH_SECONDS", "MODEL_REFRESH_SECONDS", 30, "5", 5),
    ("MONITORING_INTERVAL", "MONITORING_INTERVAL", 300, "60", 60),
    ("MONITORING_LOOKBACK_HOURS", "MONITORING_LOOKBACK", 24, "12", 12),
    ("ALLOWED_ORIGINS", "ALLOWED_ORIGINS", "*", "http://a.example", "http://a.example"),
    ("TESTING", "TESTING", False, "TRUE", True),
    ("DATA_PATH", "DATA_PATH", "/app/data/cs-training.csv", "data/x.csv", "data/x.csv"),
    (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_URI",
        "http://mlflow:5000",
        "http://m:1",
        "http://m:1",
    ),
    ("POSTGRES_HOST", "POSTGRES_HOST", "postgres-mlops", "db.local", "db.local"),
    ("POSTGRES_PORT", "POSTGRES_PORT", 5432, "6543", 6543),
    ("MLOPS_DB_NAME", "MLOPS_DB_NAME", "mlops", "mlops_test", "mlops_test"),
]


@pytest.mark.unit
class TestConfig:
    """Test suite for configuration hardening."""

    def test_settings_module_environment_overrides(self, monkeypatch):
        """Test that settings reads environment variable overrides."""
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://custom-mlflow:5000")
        monkeypatch.setenv("POSTGRES_USER", "custom_user")
        monkeypatch.setenv("POSTGRES_PASSWORD", "custom_pass")

        custom_settings = Settings()
        assert custom_settings.MLFLOW_TRACKING_URI == "http://custom-mlflow:5000"
        assert custom_settings.POSTGRES_USER == "custom_user"
        assert custom_settings.POSTGRES_PASSWORD == "custom_pass"

    @pytest.mark.parametrize("name,env_var,default,raw,expected", TUNABLE_SETTINGS)
    def test_settings_defaults(self, monkeypatch, name, env_var, default, raw, expected):
        """Every setting falls back to its documented default when the variable is unset."""
        monkeypatch.delenv(env_var, raising=False)
        assert getattr(Settings(), name) == default

    @pytest.mark.parametrize("name,env_var,default,raw,expected", TUNABLE_SETTINGS)
    def test_settings_env_overrides(self, monkeypatch, name, env_var, default, raw, expected):
        """Every setting reads its environment variable at access time."""
        settings = Settings()
        monkeypatch.setenv(env_var, raw)
        value = getattr(settings, name)
        assert value == expected
        assert type(value) is type(default)

    def test_empty_value_means_default(self, monkeypatch):
        """docker-compose passes unset variables as empty strings; those mean the default."""
        monkeypatch.setenv("POSTGRES_HOST", "")
        monkeypatch.setenv("GATE_MIN_SAMPLES", "  ")
        assert Settings().POSTGRES_HOST == "postgres-mlops"
        assert Settings().GATE_MIN_SAMPLES == 200

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("true", True),
            ("TRUE", True),
            ("1", True),
            ("false", False),
            ("False", False),
            ("0", False),
        ],
    )
    def test_boolean_parsing(self, monkeypatch, raw, expected):
        monkeypatch.setenv("DRIFT_AUTO_RETRAIN", raw)
        assert Settings().DRIFT_AUTO_RETRAIN is expected

    def test_unrecognised_values_fall_back_to_default(self, monkeypatch):
        monkeypatch.setenv("DRIFT_AUTO_RETRAIN", "maybe")
        monkeypatch.setenv("DRIFT_HTML_REPORTS", "sometimes")
        assert Settings().DRIFT_AUTO_RETRAIN is True
        assert Settings().DRIFT_HTML_REPORTS == "on_drift"

    def test_env_example_contains_placeholders_only(self):
        """Verify .env.example contains only placeholders, no hardcoded production passwords."""
        env_example_path = Path(".env.example")
        assert env_example_path.exists()

        content = env_example_path.read_text(encoding="utf-8")
        assert "POSTGRES_PASSWORD=your_mlops_db_password" in content
        assert "AIRFLOW_DB_PASSWORD=your_airflow_db_password" in content
        assert "AIRFLOW_SECRET_KEY=your-airflow-secret-key" in content
        assert "AIRFLOW_FERNET_KEY=your-airflow-fernet-key" in content
        assert "AIRFLOW_PASSWORD=your_airflow_password" in content

    def test_airflow_expose_config_disabled(self):
        """Verify AIRFLOW__WEBSERVER__EXPOSE_CONFIG is set to False in docker-compose."""
        docker_compose_path = Path("docker-compose.yml")
        assert docker_compose_path.exists()

        content = docker_compose_path.read_text(encoding="utf-8")
        assert "AIRFLOW__WEBSERVER__EXPOSE_CONFIG=False" in content

    def test_mlflow_artifact_folder_writable_for_airflow(self):
        """
        On a fresh install the initial training creates ./mlflow/artifacts as root, and the
        Airflow tasks (uid 50000) must still be able to log the shadow model's artifacts there,
        so the mlflow service makes the folder writable before the server starts.
        """
        content = Path("docker-compose.yml").read_text(encoding="utf-8")
        assert "mkdir -p /mlflow/artifacts && chmod 777 /mlflow/artifacts" in content

"""
Centralized Configuration Settings for Self-Healing MLOps.

Single source of settings for every service. Each setting is a property that reads its
environment variable at access time, so containers (docker-compose.yml) and tests can
override values after import. An unset or empty variable falls back to the default.
"""

import os

DRIFT_HTML_REPORT_POLICIES = ("always", "on_drift", "never")

_TRUE_VALUES = {"true", "1"}
_FALSE_VALUES = {"false", "0"}


def _get_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _get_int(name: str, default: int) -> int:
    return int(_get_str(name, str(default)))


def _get_float(name: str, default: float) -> float:
    return float(_get_str(name, str(default)))


def _get_bool(name: str, default: bool) -> bool:
    """Accept true/false/1/0 (case-insensitive); anything else means the default."""
    value = _get_str(name, "").lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return default


class Settings:
    """Dynamic configuration settings loading directly from environment variables."""

    # ------------------------------------------------------------------
    # Services and credentials
    # ------------------------------------------------------------------
    @property
    def MLFLOW_TRACKING_URI(self) -> str:
        return _get_str("MLFLOW_TRACKING_URI", "http://mlflow:5000")

    @property
    def MODEL_NAME(self) -> str:
        return _get_str("MODEL_NAME", "credit-risk-model")

    @property
    def POSTGRES_HOST(self) -> str:
        """Host of the MLOps database (the postgres-mlops service), not Airflow's."""
        return _get_str("POSTGRES_HOST", "postgres-mlops")

    @property
    def POSTGRES_PORT(self) -> int:
        return _get_int("POSTGRES_PORT", 5432)

    @property
    def MLOPS_DB_NAME(self) -> str:
        return _get_str("MLOPS_DB_NAME", "mlops")

    @property
    def POSTGRES_USER(self) -> str:
        return _get_str("POSTGRES_USER", "airflow")

    @property
    def POSTGRES_PASSWORD(self) -> str:
        return _get_str("POSTGRES_PASSWORD", "airflow")

    @property
    def AIRFLOW_USERNAME(self) -> str:
        return _get_str("AIRFLOW_USERNAME", "admin")

    @property
    def AIRFLOW_PASSWORD(self) -> str:
        return _get_str("AIRFLOW_PASSWORD", "admin")

    @property
    def AIRFLOW_API_URL(self) -> str:
        """Airflow REST API base URL as seen from inside the Docker network."""
        return _get_str("AIRFLOW_API_URL", "http://airflow-webserver:8080/api/v1").rstrip("/")

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    @property
    def TESTING(self) -> bool:
        return _get_bool("TESTING", False)

    @property
    def ALLOWED_ORIGINS(self) -> str:
        """Comma-separated CORS origins ("*" allows all)."""
        return _get_str("ALLOWED_ORIGINS", "*")

    @property
    def MODEL_REFRESH_SECONDS(self) -> int:
        """How often the API checks the registry for a new Production version."""
        return _get_int("MODEL_REFRESH_SECONDS", 30)

    # ------------------------------------------------------------------
    # Data and monitoring
    # ------------------------------------------------------------------
    @property
    def DATA_PATH(self) -> str:
        return _get_str("DATA_PATH", "/app/data/cs-training.csv")

    @property
    def MONITORING_INTERVAL(self) -> int:
        """Seconds between scheduled monitoring runs."""
        return _get_int("MONITORING_INTERVAL", 300)

    @property
    def MONITORING_LOOKBACK_HOURS(self) -> int:
        return _get_int("MONITORING_LOOKBACK", 24)

    @property
    def MONITORING_MIN_SAMPLES(self) -> int:
        """Minimum predictions in the lookback window before drift is analysed."""
        return _get_int("MONITORING_MIN_SAMPLES", 200)

    @property
    def DRIFT_HTML_REPORTS(self) -> str:
        """When to write the Evidently HTML report: always, on_drift or never."""
        value = _get_str("DRIFT_HTML_REPORTS", "on_drift").lower()
        return value if value in DRIFT_HTML_REPORT_POLICIES else "on_drift"

    @property
    def DRIFT_REPORT_RETENTION(self) -> int:
        """Number of newest drift summaries (and their HTML reports) kept on disk."""
        return _get_int("DRIFT_REPORT_RETENTION", 50)

    # ------------------------------------------------------------------
    # Drift -> retraining trigger
    # ------------------------------------------------------------------
    @property
    def DRIFT_AUTO_RETRAIN(self) -> bool:
        """Trigger the retraining DAG automatically when drift exceeds the threshold."""
        return _get_bool("DRIFT_AUTO_RETRAIN", True)

    @property
    def DRIFT_TRIGGER_THRESHOLD(self) -> float:
        """Share of drifted features (0-1) at which retraining is triggered."""
        return _get_float("DRIFT_TRIGGER_THRESHOLD", 0.3)

    @property
    def DRIFT_TRIGGER_DEBOUNCE_MINUTES(self) -> int:
        """Minimum minutes between two automatic triggers."""
        return _get_int("DRIFT_TRIGGER_DEBOUNCE_MINUTES", 60)

    # ------------------------------------------------------------------
    # Retraining check and evaluation gate
    # ------------------------------------------------------------------
    @property
    def MIN_LABELED_SAMPLES(self) -> int:
        """Labelled predictions required before the DAG trains a shadow model."""
        return _get_int("MIN_LABELED_SAMPLES", 200)

    @property
    def MIN_LABEL_COVERAGE_PCT(self) -> float:
        """Label coverage (%) required by the DAG check and by the gate."""
        return _get_float("MIN_LABEL_COVERAGE_PCT", 30.0)

    @property
    def GATE_MIN_SAMPLES(self) -> int:
        return _get_int("GATE_MIN_SAMPLES", 200)

    @property
    def GATE_MIN_POSITIVES(self) -> int:
        return _get_int("GATE_MIN_POSITIVES", 20)

    @property
    def GATE_MIN_AUC_IMPROVEMENT_PCT(self) -> float:
        return _get_float("GATE_MIN_AUC_IMPROVEMENT_PCT", 2.0)

    @property
    def GATE_MAX_BRIER_DEGRADATION(self) -> float:
        return _get_float("GATE_MAX_BRIER_DEGRADATION", 0.01)

    @property
    def GATE_MAX_SEGMENT_REGRESSION_PCT(self) -> float:
        return _get_float("GATE_MAX_SEGMENT_REGRESSION_PCT", 5.0)

    @property
    def PROMOTION_COOLDOWN_DAYS(self) -> int:
        """Minimum days between promotions (0 disables the cooldown)."""
        return _get_int("PROMOTION_COOLDOWN_DAYS", 7)


settings = Settings()

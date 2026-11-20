"""
Drift -> retraining trigger (the self-healing loop).

The monitoring job calls maybe_trigger_retraining() after every drift check. When the
share of drifted features reaches DRIFT_TRIGGER_THRESHOLD, it starts the Airflow DAG
"retraining_pipeline" through the Airflow REST API (basic auth) with
conf.trigger_reason = "drift_alert". The DAG's evaluation gate still decides whether a
new model is promoted.

Rules, in order (the first one that applies decides):
1. DRIFT_AUTO_RETRAIN is off                         -> not triggered ("auto-retrain disabled")
2. feature_drift_ratio < DRIFT_TRIGGER_THRESHOLD     -> not triggered ("below threshold")
3. a monitoring run triggered retraining within the
   last DRIFT_TRIGGER_DEBOUNCE_MINUTES                -> not triggered ("debounced")
4. a retraining run is queued or running            -> not triggered ("active run")
5. otherwise a new DAG run is created               -> triggered
Any HTTP, network or database error means "not triggered" (logged as a warning); this
module never raises into the monitoring job.

The small REST helpers are reused by the end-to-end scenario script.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from src.config import settings

logger = logging.getLogger(__name__)

DAG_ID = "retraining_pipeline"
REQUEST_TIMEOUT_SECONDS = 10

# Reason prefixes (the scenario script explains each one)
REASON_DISABLED = "auto-retrain disabled"
REASON_BELOW_THRESHOLD = "below threshold"
REASON_DEBOUNCED = "debounced"
REASON_ACTIVE_RUN = "active run"
REASON_TRIGGERED = "triggered"
REASON_ERROR = "error"


# ============================================================
# Airflow REST API helpers
# ============================================================


def _auth():
    return (settings.AIRFLOW_USERNAME, settings.AIRFLOW_PASSWORD)


def _url(path: str) -> str:
    return f"{settings.AIRFLOW_API_URL}/{path.lstrip('/')}"


def _get(path: str, params=None) -> Dict[str, Any]:
    response = requests.get(
        _url(path), params=params, auth=_auth(), timeout=REQUEST_TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()


def get_dag(dag_id: str = DAG_ID) -> Dict[str, Any]:
    """DAG details (e.g. is_paused)."""
    return _get(f"dags/{dag_id}")


def list_active_runs(dag_id: str = DAG_ID) -> List[Dict[str, Any]]:
    """Queued or running DAG runs."""
    data = _get(f"dags/{dag_id}/dagRuns", params=[("state", "queued"), ("state", "running")])
    return data.get("dag_runs", [])


def trigger_dag_run(
    conf: Dict[str, Any], dag_run_id: Optional[str] = None, dag_id: str = DAG_ID
) -> Dict[str, Any]:
    """Create a DAG run with the given conf; returns the new run."""
    body: Dict[str, Any] = {"conf": conf}
    if dag_run_id:
        body["dag_run_id"] = dag_run_id
    response = requests.post(
        _url(f"dags/{dag_id}/dagRuns"), json=body, auth=_auth(), timeout=REQUEST_TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()


def get_dag_run(dag_run_id: str, dag_id: str = DAG_ID) -> Dict[str, Any]:
    """One DAG run (state, start_date, end_date, conf)."""
    return _get(f"dags/{dag_id}/dagRuns/{dag_run_id}")


def get_task_instances(dag_run_id: str, dag_id: str = DAG_ID) -> List[Dict[str, Any]]:
    """Task instances of a DAG run (task_id, state, start_date, end_date)."""
    return _get(f"dags/{dag_id}/dagRuns/{dag_run_id}/taskInstances").get("task_instances", [])


# ============================================================
# Trigger decision
# ============================================================


def _recently_triggered(minutes: int) -> bool:
    from src.storage.repositories import MonitoringMetricsRepository

    return MonitoringMetricsRepository().triggered_within(minutes)


def maybe_trigger_retraining(drift_summary: dict, drift_summary_ref: Optional[str]) -> dict:
    """
    Trigger the retraining DAG if the drift rules allow it (see module docstring).

    Args:
        drift_summary: Monitoring drift summary (uses feature_drift_ratio)
        drift_summary_ref: Path of the drift summary JSON (passed to the DAG run)

    Returns:
        {"triggered": bool, "reason": str, "dag_run_id": Optional[str]}
    """
    result: Dict[str, Any] = {"triggered": False, "reason": "", "dag_run_id": None}
    drift_ratio = float((drift_summary or {}).get("feature_drift_ratio") or 0.0)
    threshold = settings.DRIFT_TRIGGER_THRESHOLD

    if not settings.DRIFT_AUTO_RETRAIN:
        result["reason"] = f"{REASON_DISABLED} (DRIFT_AUTO_RETRAIN=false)"
        logger.info(f"Retraining trigger: {result['reason']}")
        return result

    if drift_ratio < threshold:
        result["reason"] = f"{REASON_BELOW_THRESHOLD} ({drift_ratio:.2f} < {threshold:.2f})"
        logger.info(f"Retraining trigger: {result['reason']}")
        return result

    debounce_minutes = settings.DRIFT_TRIGGER_DEBOUNCE_MINUTES
    try:
        if _recently_triggered(debounce_minutes):
            result["reason"] = (
                f"{REASON_DEBOUNCED} (retraining already triggered in the last "
                f"{debounce_minutes} min)"
            )
            logger.info(f"Retraining trigger: {result['reason']}")
            return result
    except Exception as e:
        result["reason"] = f"{REASON_ERROR}: could not read the trigger history ({e})"
        logger.warning(f"Retraining trigger: {result['reason']}")
        return result

    try:
        active = list_active_runs()
        if active:
            run_ids = ", ".join(str(run.get("dag_run_id")) for run in active)
            result["reason"] = f"{REASON_ACTIVE_RUN} ({run_ids})"
            logger.info(f"Retraining trigger: {result['reason']}")
            return result

        dag_run_id = f"drift_alert_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        trigger_dag_run(
            conf={
                "trigger_reason": "drift_alert",
                "feature_drift_ratio": drift_ratio,
                "drift_summary_ref": drift_summary_ref,
            },
            dag_run_id=dag_run_id,
        )
        result.update({"triggered": True, "reason": REASON_TRIGGERED, "dag_run_id": dag_run_id})
        logger.warning(
            f"🔔 Drift {drift_ratio:.2f} >= {threshold:.2f}: retraining triggered "
            f"(DAG run {dag_run_id})"
        )
    except Exception as e:
        result["reason"] = f"{REASON_ERROR}: Airflow API call failed ({e})"
        logger.warning(f"Retraining trigger: {result['reason']}")

    return result

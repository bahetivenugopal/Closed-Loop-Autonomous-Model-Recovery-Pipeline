"""
Drift signal checker.

Reads the drift summaries the monitoring job wrote in the last `lookback_hours` and reports
whether any reached the drift threshold, with the drifted features. The retraining DAG records
this as the drift context of its decision; the trigger that starts the DAG on drift is
src/orchestration/retraining_trigger.py.
"""

import json
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Dict, Tuple, List, Any, Optional
import logging

from src.config import settings

logger = logging.getLogger(__name__)


class DriftSignalChecker:
    """
    Summarise recent drift signals (drift share and drifted features).
    """

    def __init__(
        self,
        reports_path: str = "/app/monitoring/reports/drift_reports",
        drift_threshold: Optional[float] = None,
        lookback_hours: int = 24,
    ):
        self.reports_path = Path(reports_path)
        # Same threshold as the drift -> retraining trigger (DRIFT_TRIGGER_THRESHOLD)
        self.drift_threshold = (
            settings.DRIFT_TRIGGER_THRESHOLD if drift_threshold is None else drift_threshold
        )
        self.lookback_hours = lookback_hours

    def check_drift_signals(self) -> Tuple[bool, Dict[str, Any]]:
        logger.info("=" * 80)
        logger.info("CHECKING DRIFT SIGNALS")
        logger.info("=" * 80)

        if not self.reports_path.exists():
            return False, {"status": "no_reports"}

        recent_reports = self._get_recent_reports()

        if len(recent_reports) == 0:
            return False, {"status": "no_recent_reports"}

        drift_detected = False
        drift_details: Dict[str, Any] = {
            "num_reports_checked": len(recent_reports),
            "drift_threshold": self.drift_threshold,
            "drift_share": 0.0,
            "drifted_feature_names": [],
            "num_drifted_features": 0,
            "drift_timestamps": [],
        }

        for report in recent_reports:
            drift_score, drifted_features = self._parse_drift_report(report)

            if drift_score > drift_details["drift_share"]:
                drift_details["drift_share"] = drift_score

            if drift_score >= self.drift_threshold and len(drifted_features) > 0:
                drift_detected = True
                drift_details["drifted_feature_names"].extend(drifted_features)
                drift_details["drift_timestamps"].append(report["timestamp"])

        drift_details["drifted_feature_names"] = list(set(drift_details["drifted_feature_names"]))
        drift_details["num_drifted_features"] = len(drift_details["drifted_feature_names"])

        return drift_detected, drift_details

    def _get_recent_reports(self) -> List[Dict[str, Any]]:
        # Summary file names carry UTC timestamps (DriftDetector._save_outputs)
        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=self.lookback_hours)
        recent_reports: List[Dict[str, Any]] = []

        all_files = list(self.reports_path.glob("drift_summary_*.json"))

        for report_file in all_files:
            try:
                timestamp_str = report_file.stem.replace("drift_summary_", "")
                date_part = timestamp_str[:8]
                time_part = timestamp_str[9:]
                formatted_timestamp = (
                    f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} "
                    f"{time_part[:2]}:{time_part[2:4]}:{time_part[4:6]}"
                )
                report_time = datetime.strptime(formatted_timestamp, "%Y-%m-%d %H:%M:%S").replace(
                    tzinfo=timezone.utc
                )

                if report_time < cutoff_time:
                    continue

                with open(report_file, "r") as f:
                    report_data = json.load(f)

                recent_reports.append(
                    {
                        "timestamp": timestamp_str,
                        "report_time": report_time,
                        "filepath": str(report_file),
                        "data": report_data,
                    }
                )

            except Exception as e:
                logger.warning(f"Could not parse {report_file.name}: {e}")

        recent_reports = sorted(recent_reports, key=lambda x: x["report_time"], reverse=True)
        return recent_reports

    def _parse_drift_report(self, report: Dict[str, Any]) -> Tuple[float, List[str]]:
        try:
            report_data = report["data"]

            drift_score = 0.0
            drifted_features: List[str] = []

            if "drift_share" in report_data:
                drift_score = float(report_data.get("drift_share", 0.0))

                if "features" in report_data:
                    features_array = report_data["features"]
                    if isinstance(features_array, list):
                        drifted_features = [
                            feat["feature"]
                            for feat in features_array
                            if isinstance(feat, dict) and feat.get("drift_detected", False)
                        ]

            return drift_score, drifted_features

        except Exception:
            return 0.0, []

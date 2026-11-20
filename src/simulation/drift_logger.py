"""
Drift injection event logger.

Tracks all intentional drift injections for reproducibility and analysis.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class DriftLogger:
    """
    Log all drift injection events.

    Records what drift was injected and when, so a run can be reproduced and compared with
    the system's response (scripts/scenarios/evaluation_audit.py counts the events).
    """

    def __init__(self, log_path: str = "/app/monitoring/drift_injections/drift_log.json"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.log_path.exists():
            self._initialize_log()

    def _initialize_log(self):
        """Create empty drift log."""
        with open(self.log_path, "w") as f:
            json.dump({"drift_events": []}, f, indent=2)
        logger.info(f"Initialized drift log: {self.log_path}")

    def log_drift_event(
        self,
        drift_type: str,
        affected_features: List[str],
        magnitude: float,
        reason: str,
        metadata: Dict = None,
    ):
        """
        Log a drift injection event.

        Args:
            drift_type: covariate_shift_scaling, covariate_shift_location or population_shift
            affected_features: Features modified
            magnitude: Strength of drift (e.g., 1.3 for 30% increase)
            reason: Why this drift was injected (e.g., "Simulated economic improvement")
            metadata: Additional context
        """
        event = {
            "timestamp": datetime.now().isoformat(),
            "drift_type": drift_type,
            "affected_features": affected_features,
            "magnitude": magnitude,
            "reason": reason,
            "metadata": metadata or {},
        }

        # Load existing log
        with open(self.log_path, "r") as f:
            log_data = json.load(f)

        # Append event
        log_data["drift_events"].append(event)

        # Save
        with open(self.log_path, "w") as f:
            json.dump(log_data, f, indent=2)

        logger.info(f"Logged drift event: {drift_type} on {affected_features}")


# Singleton
_drift_logger_instance = None


def get_drift_logger() -> DriftLogger:
    """Get or create singleton drift logger."""
    global _drift_logger_instance
    if _drift_logger_instance is None:
        _drift_logger_instance = DriftLogger()
    return _drift_logger_instance

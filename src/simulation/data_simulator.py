"""
Data simulation service.

Feeds data row-by-row to the API, simulating real-time traffic.
Drift is injected beforehand (see drift_injector.py).
"""

import pandas as pd
import requests
import time
from typing import Dict, Any, Optional
from datetime import datetime
import logging

from src.features.schema import FEATURE_COLUMNS, FEATURE_TYPES, TARGET_COLUMN

logger = logging.getLogger(__name__)


class DataSimulator:
    """
    Simulate real-time data stream to API.

    Features:
    - Row-by-row prediction requests
    - Configurable delay between requests
    - (prediction_id, true_label) pairs taken from the row behind each successful response
    - Progress tracking
    """

    def __init__(self, api_url: str = "http://localhost:8000/predict", delay_seconds: float = 0.1):
        """
        Initialize data simulator.

        Args:
            api_url: API endpoint
            delay_seconds: Delay between requests (simulates traffic rate)
        """
        self.api_url = api_url
        self.delay_seconds = delay_seconds

    def simulate_traffic(
        self,
        data: pd.DataFrame,
        num_samples: int = None,
        log_progress_every: int = 50,
        target_column: str = TARGET_COLUMN,
    ) -> Dict:
        """
        Send data row-by-row to API.

        Args:
            data: DataFrame to simulate
            num_samples: Number of samples to send (None = all)
            log_progress_every: Log progress every N samples
            target_column: Ground-truth column of `data` (paired with each prediction)

        Returns:
            Simulation statistics, including "labelled_predictions": a list of
            (prediction_id, true_label) pairs, one per successful request, each taken
            from the row that produced that prediction (true_label is None without a
            target column)
        """
        if num_samples is None:
            num_samples = len(data)

        # Impute missing values with medians, the same preprocessing training and the
        # reference baseline use. Sending 0 for the ~20% of rows with missing MonthlyIncome
        # would otherwise register as drift on clean traffic.
        sample_data = data.fillna(data.median(numeric_only=True)).head(num_samples)

        stats: Dict[str, Any] = {
            "total_samples": len(sample_data),
            "successful_predictions": 0,
            "failed_predictions": 0,
            "flagged_predictions": 0,
            "model_versions": set(),
            "start_time": datetime.now().isoformat(),
            "prediction_ids": [],
            "labelled_predictions": [],
        }

        logger.info("=" * 80)
        logger.info(f"SIMULATING TRAFFIC: {len(sample_data)} samples")
        logger.info(f"API: {self.api_url}")
        logger.info(f"Delay: {self.delay_seconds}s between requests")
        logger.info("=" * 80)

        for idx, (_, row) in enumerate(sample_data.iterrows()):
            payload = self._row_to_payload(row)

            try:
                response = requests.post(self.api_url, json=payload, timeout=5)

                if response.status_code == 200:
                    result = response.json()
                    prediction_id = result.get("prediction_id")
                    true_label: Optional[int] = None
                    if target_column in row.index:
                        true_label = int(row[target_column])
                    stats["successful_predictions"] += 1
                    stats["flagged_predictions"] += int(result.get("prediction", 0) == 1)
                    stats["model_versions"].add(str(result.get("model_version")))
                    stats["prediction_ids"].append(prediction_id)
                    stats["labelled_predictions"].append((prediction_id, true_label))
                else:
                    stats["failed_predictions"] += 1
                    logger.warning(f"Request failed: HTTP {response.status_code}")

            except Exception as e:
                stats["failed_predictions"] += 1
                logger.error(f"Request error: {e}")

            # Progress logging
            if (idx + 1) % log_progress_every == 0:
                logger.info(
                    f"Progress: {idx + 1}/{len(sample_data)} "
                    f"({(idx + 1) / len(sample_data) * 100:.1f}%)"
                )

            # Rate limiting
            if self.delay_seconds:
                time.sleep(self.delay_seconds)

        stats["end_time"] = datetime.now().isoformat()
        stats["model_versions"] = sorted(stats["model_versions"])
        sent = stats["successful_predictions"]
        stats["positive_rate"] = stats["flagged_predictions"] / sent if sent else 0.0

        logger.info("=" * 80)
        logger.info("SIMULATION COMPLETE")
        logger.info(f"  Successful: {sent}")
        logger.info(f"  Failed: {stats['failed_predictions']}")
        if len(sample_data):
            logger.info(f"  Success rate: {sent / len(sample_data) * 100:.1f}%")
        logger.info("=" * 80)

        return stats

    def _row_to_payload(self, row: pd.Series) -> Dict:
        """
        Convert dataframe row to API payload (canonical feature names and types).
        """
        row_dict = row.to_dict()

        def safe_float(val):
            if val is None or pd.isna(val):
                return 0.0
            return float(val)

        def safe_int(val):
            if val is None or pd.isna(val):
                return 0
            return int(val)

        return {
            col: (safe_int if FEATURE_TYPES[col] is int else safe_float)(row_dict.get(col))
            for col in FEATURE_COLUMNS
        }

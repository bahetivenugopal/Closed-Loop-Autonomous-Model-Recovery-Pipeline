"""
Temporal window utilities.

Enforces time-based train/eval splits to prevent data leakage.
"""

import pandas as pd
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class TemporalWindows:
    """
    Temporal train/eval split: the evaluation window starts at or after the end of the
    training window, so no evaluation row is older than a training row (no leakage).
    """

    @staticmethod
    def create_temporal_split(
        df: pd.DataFrame,
        train_end_date: str,
        eval_start_date: str,
        eval_end_date: str,
        date_column: str = "application_date",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create temporal train/eval split.

        Train window: [earliest → train_end_date)
        Eval window:  [eval_start_date → eval_end_date)

        ENFORCED: eval_start_date >= train_end_date (no overlap)

        Args:
            df: Input dataframe with timestamps
            train_end_date: End of training window (exclusive)
            eval_start_date: Start of evaluation window (inclusive)
            eval_end_date: End of evaluation window (exclusive)
            date_column: Timestamp column name

        Returns:
            (train_df, eval_df)
        """
        df[date_column] = pd.to_datetime(df[date_column])

        train_end = pd.to_datetime(train_end_date)
        eval_start = pd.to_datetime(eval_start_date)
        eval_end = pd.to_datetime(eval_end_date)

        # Validate no overlap
        if eval_start < train_end:
            raise ValueError(
                f"Temporal leak detected: eval_start ({eval_start}) < train_end ({train_end})"
            )

        # Split
        train_df = df[df[date_column] < train_end].copy()
        eval_df = df[(df[date_column] >= eval_start) & (df[date_column] < eval_end)].copy()

        logger.info(f"Train window: {df[date_column].min()} → {train_end}")
        logger.info(f"  Samples: {len(train_df)}")
        logger.info(f"Eval window: {eval_start} → {eval_end}")
        logger.info(f"  Samples: {len(eval_df)}")

        if len(train_df) == 0:
            raise ValueError("Empty training window")
        if len(eval_df) == 0:
            raise ValueError("Empty evaluation window")

        return train_df, eval_df

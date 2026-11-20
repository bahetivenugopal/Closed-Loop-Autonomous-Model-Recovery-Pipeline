"""
Decision threshold per model.

The models output a probability of default. With a ~7% default rate a fixed 0.5 cut-off
labels almost nobody as risky, so every trained model stores the threshold that maximises
F1 on its own held-out data as the MLflow run param "decision_threshold". The API and the
replay evaluation turn probabilities into 0/1 predictions with that threshold.

Promotion decisions do not use it: the evaluation gate judges ROC-AUC and Brier score,
which are threshold-independent.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_DECISION_THRESHOLD = 0.5
THRESHOLD_PARAM = "decision_threshold"
CANDIDATE_THRESHOLDS = np.round(np.linspace(0.05, 0.95, 91), 2)


def select_decision_threshold(y_true, y_prob) -> float:
    """
    Return the candidate threshold (0.05, 0.06, ..., 0.95) with the highest F1.

    Ties go to the lower threshold. With a single class in y_true F1 is undefined,
    so the default 0.5 is returned.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if y_true_arr.size == 0 or len(np.unique(y_true_arr)) < 2:
        return DEFAULT_DECISION_THRESHOLD

    predicted = y_prob_arr[None, :] >= CANDIDATE_THRESHOLDS[:, None]
    actual = y_true_arr[None, :] == 1
    tp = (predicted & actual).sum(axis=1)
    fp = (predicted & ~actual).sum(axis=1)
    fn = (~predicted & actual).sum(axis=1)
    denominator = 2 * tp + fp + fn
    f1 = np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0)

    best = int(np.argmax(f1))  # argmax returns the first maximum = the lowest threshold
    return float(CANDIDATE_THRESHOLDS[best])


def get_decision_threshold(run_id: Optional[str], client=None) -> float:
    """Read a model run's "decision_threshold" param; 0.5 when the run has none."""
    if not run_id:
        return DEFAULT_DECISION_THRESHOLD
    try:
        if client is None:
            import mlflow

            client = mlflow.tracking.MlflowClient()
        value = client.get_run(run_id).data.params.get(THRESHOLD_PARAM)
        return float(value) if value is not None else DEFAULT_DECISION_THRESHOLD
    except Exception as e:
        logger.warning(f"Could not read the decision threshold of run {run_id}: {e}")
        return DEFAULT_DECISION_THRESHOLD

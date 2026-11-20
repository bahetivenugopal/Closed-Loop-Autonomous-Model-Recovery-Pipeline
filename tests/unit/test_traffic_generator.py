"""
Unit tests for the traffic generator (scripts/generate_fake_predictions.py).

The dataset, the API call and the label store are mocked.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import generate_fake_predictions as generator  # noqa: E402
from src.features.schema import FEATURE_COLUMNS  # noqa: E402


@pytest.fixture
def dataset():
    rows = []
    for i in range(10):
        row = {col: 1.0 for col in FEATURE_COLUMNS}
        row["age"] = 30 + i
        row["SeriousDlqin2yrs"] = i % 2
        rows.append(row)
    return pd.DataFrame(rows)


def test_generate_returns_summary_and_labels_use_api_timestamp(dataset, monkeypatch):
    monkeypatch.setattr(generator, "load_dataset", lambda: dataset)
    calls = {"n": 0}

    def fake_call_api(payload, api_url):
        calls["n"] += 1
        if calls["n"] == 3:
            return False, "HTTP 500"
        return True, {
            "prediction_id": f"pred_{calls['n']}",
            "prediction": 1 if payload["age"] >= 35 else 0,
            "model_version": "4",
            "timestamp": f"2026-11-19T10:00:{calls['n']:02d}",
        }

    monkeypatch.setattr(generator, "call_api", fake_call_api)
    store = MagicMock()
    monkeypatch.setattr("src.storage.label_store.get_label_store", lambda: store)

    summary = generator.generate(num_samples=10, coverage=50, drift_phase=0, delay=0, seed=7)

    assert summary["num_sent"] == 9
    assert summary["num_failed"] == 1
    assert summary["num_labels"] == 4  # int(9 * 50 / 100)
    assert summary["seed"] == 7
    assert summary["model_versions"] == ["4"]
    assert 0 < summary["positive_rate"] < 1

    assert store.store_label.call_count == 4
    for call in store.store_label.call_args_list:
        kwargs = call.kwargs
        n = int(kwargs["prediction_id"].split("_")[1])
        # the API's own timestamp, not the generator's clock
        assert kwargs["prediction_timestamp"] == f"2026-11-19T10:00:{n:02d}"
        assert kwargs["label_source"] == "simulation"


def test_same_seed_repeats_the_batch(dataset, monkeypatch):
    monkeypatch.setattr(generator, "load_dataset", lambda: dataset)
    sent = []

    def fake_call_api(payload, api_url):
        sent.append(payload["age"])
        return True, {"prediction_id": f"p{len(sent)}", "prediction": 0, "model_version": "1"}

    monkeypatch.setattr(generator, "call_api", fake_call_api)
    monkeypatch.setattr("src.storage.label_store.get_label_store", lambda: MagicMock())

    generator.generate(num_samples=5, coverage=0, drift_phase=3, delay=0, seed=11)
    first = list(sent)
    sent.clear()
    generator.generate(num_samples=5, coverage=0, drift_phase=3, delay=0, seed=11)

    assert sent == first

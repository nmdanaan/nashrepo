"""Tests for the training pipeline."""

from src.ml.train import train


def test_training_produces_accurate_model(tmp_path, monkeypatch):
    result = train()
    # Iris is an easy dataset; a healthy pipeline should reach high accuracy.
    assert result.accuracy >= 0.9
    assert "setosa" in result.report
    assert result.model_path.endswith("model.joblib")

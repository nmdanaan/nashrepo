"""Tests for model inference."""

import pytest

from src.ml.config import CLASS_NAMES
from src.ml.model import predict


def test_predict_setosa():
    # Small petals are the classic signature of Iris setosa.
    result = predict(
        {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        }
    )
    assert result["species"] == "setosa"
    assert set(result["probabilities"]) == set(CLASS_NAMES)
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6


def test_predict_missing_feature_raises():
    with pytest.raises(ValueError):
        predict({"sepal_length": 5.1})

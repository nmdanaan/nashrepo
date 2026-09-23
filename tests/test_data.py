"""Tests for dataset loading."""

from src.ml.config import FEATURE_NAMES
from src.ml.data import load_dataset


def test_load_dataset_shape():
    features, target = load_dataset()
    assert list(features.columns) == FEATURE_NAMES
    assert len(features) == len(target) == 150
    # Iris has three balanced classes.
    assert sorted(target.unique().tolist()) == [0, 1, 2]

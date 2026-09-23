"""Shared configuration and constants for the Iris ML project."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"

# The four input measurements (in centimetres) used to classify a flower.
FEATURE_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

# Human-readable Iris species, indexed by the model's integer class labels.
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

RANDOM_STATE = 42

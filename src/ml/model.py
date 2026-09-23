"""Model loading and inference helpers."""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import CLASS_NAMES, FEATURE_NAMES, MODEL_PATH


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is attempted before the model is trained."""


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    """Load the trained pipeline from disk (cached after first load)."""
    if not MODEL_PATH.exists():
        raise ModelNotTrainedError(
            f"No trained model found at {MODEL_PATH}. "
            "Run `python -m src.ml.train` first."
        )
    return joblib.load(MODEL_PATH)


def predict(features: dict[str, float]) -> dict[str, object]:
    """Predict the Iris species for a single set of measurements.

    ``features`` must contain the four keys defined in ``FEATURE_NAMES``.
    Returns the predicted species plus per-class probabilities.
    """
    missing = [name for name in FEATURE_NAMES if name not in features]
    if missing:
        raise ValueError(f"Missing feature(s): {', '.join(missing)}")

    model = load_model()
    # Use a DataFrame with named columns so the pipeline sees the same feature
    # names it was fitted with (avoids scikit-learn feature-name warnings).
    ordered = pd.DataFrame(
        [[float(features[name]) for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES,
    )

    label = int(model.predict(ordered)[0])
    probabilities = model.predict_proba(ordered)[0]

    return {
        "species": CLASS_NAMES[label],
        "label": label,
        "probabilities": {
            CLASS_NAMES[i]: float(prob) for i, prob in enumerate(probabilities)
        },
    }

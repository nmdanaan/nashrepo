"""Training pipeline for the Iris species classifier.

Run with::

    python -m src.ml.train

This trains a RandomForest classifier, prints evaluation metrics, and saves the
fitted model to ``models/model.joblib`` for the serving app to load.
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASS_NAMES, MODEL_PATH, MODELS_DIR, RANDOM_STATE
from .data import load_dataset


@dataclass
class TrainingResult:
    """Summary of a training run."""

    accuracy: float
    report: str
    model_path: str


def build_pipeline() -> Pipeline:
    """Create the scikit-learn pipeline (scaler + classifier)."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def train(test_size: float = 0.2) -> TrainingResult:
    """Train and persist the model, returning evaluation metrics."""
    features, target = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    accuracy = float(accuracy_score(y_test, predictions))
    report = classification_report(y_test, predictions, target_names=CLASS_NAMES)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    return TrainingResult(
        accuracy=accuracy,
        report=report,
        model_path=str(MODEL_PATH),
    )


def main() -> None:
    result = train()
    print("Iris classifier training complete")
    print(f"Test accuracy: {result.accuracy:.3f}")
    print()
    print(result.report)
    print(f"Model saved to: {result.model_path}")


if __name__ == "__main__":
    main()

"""Shared pytest fixtures.

Ensures a trained model exists before tests that need one run, so the suite is
self-contained and does not depend on a prior manual training step.
"""

from __future__ import annotations

import pytest

from src.ml.config import MODEL_PATH
from src.ml.train import train


@pytest.fixture(scope="session", autouse=True)
def trained_model():
    """Train the model once per test session if it is not already present."""
    if not MODEL_PATH.exists():
        train()
    return MODEL_PATH

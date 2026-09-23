"""Dataset loading utilities.

The Iris dataset ships with scikit-learn, so the project trains end-to-end
without any network access or external data files.
"""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_iris

from .config import FEATURE_NAMES


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Return the Iris features (X) and integer species labels (y)."""
    bunch = load_iris()
    features = pd.DataFrame(bunch.data, columns=FEATURE_NAMES)
    target = pd.Series(bunch.target, name="species")
    return features, target

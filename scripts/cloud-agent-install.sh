#!/usr/bin/env bash
#
# Idempotent install script for the Cloud Agent environment.
# Creates a virtual environment, installs pinned dependencies, and trains the
# model so the serving app has an artifact to load on first boot.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"

# Ensure the stdlib venv module is available (missing from some base images).
if ! "$PYTHON" -c "import ensurepip" >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1; then
    PY_MINOR="$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    sudo apt-get update -qq
    sudo apt-get install -y -qq "python${PY_MINOR}-venv"
  fi
fi

if [ ! -d ".venv" ]; then
  "$PYTHON" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Train the model if the artifact is missing so the app can serve predictions.
if [ ! -f "models/model.joblib" ]; then
  python -m src.ml.train
fi

echo "Cloud Agent install complete."

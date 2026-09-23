# nashrepo

A small, end-to-end **machine learning** project in Python: it trains an
[Iris](https://en.wikipedia.org/wiki/Iris_flower_data_set) species classifier
with scikit-learn and serves predictions through a FastAPI web app.

## Stack

- **scikit-learn** — `StandardScaler` + `RandomForestClassifier` pipeline
- **pandas / numpy** — data handling
- **FastAPI + Uvicorn** — model-serving web UI and JSON API
- **pytest** — unit and integration tests

## Project layout

```
src/ml/
  config.py     # shared constants (feature names, class names, paths)
  data.py       # loads the Iris dataset (bundled with scikit-learn)
  train.py      # training pipeline -> models/model.joblib
  model.py      # load model + single-sample inference
  app.py        # FastAPI app (web UI + JSON API)
  templates/    # HTML UI
tests/          # pytest suite
scripts/        # cloud-agent install script
```

## Quick start

```bash
# 1. Create a virtualenv and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Train the model (writes models/model.joblib)
python -m src.ml.train

# 3. Run the web app
uvicorn src.ml.app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

Or run everything through the install script used by the Cloud Agent
environment:

```bash
./scripts/cloud-agent-install.sh
```

## API

- `GET /` — interactive prediction UI
- `GET /api/health` — health check
- `POST /api/predict` — JSON prediction

```bash
curl -s http://localhost:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
# {"species":"setosa","label":0,"probabilities":{...}}
```

## Tests

```bash
pytest
```

## Cloud Agent environment

`.cursor/environment.json` configures the Cloud Agent environment:

- **install**: `scripts/cloud-agent-install.sh` creates `.venv`, installs pinned
  dependencies, and trains the model.
- **terminals**: starts the FastAPI app on port `8000`.

"""FastAPI app that serves the Iris classifier via a web UI and JSON API.

Run with::

    uvicorn src.ml.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from .config import CLASS_NAMES, FEATURE_NAMES
from .model import ModelNotTrainedError, predict

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(title="Iris Species Classifier", version="1.0.0")


class IrisFeatures(BaseModel):
    """Request body for a prediction."""

    sepal_length: float = Field(..., ge=0, le=15, examples=[5.1])
    sepal_width: float = Field(..., ge=0, le=15, examples=[3.5])
    petal_length: float = Field(..., ge=0, le=15, examples=[1.4])
    petal_width: float = Field(..., ge=0, le=15, examples=[0.2])


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Render the interactive prediction UI."""
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "feature_names": FEATURE_NAMES,
            "class_names": CLASS_NAMES,
        },
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    """Simple health check used by the environment startup validation."""
    return {"status": "ok"}


@app.post("/api/predict")
def api_predict(features: IrisFeatures) -> JSONResponse:
    """Return the predicted species and probabilities for the given features."""
    try:
        result = predict(features.model_dump())
    except ModelNotTrainedError as exc:
        return JSONResponse(status_code=503, content={"error": str(exc)})
    return JSONResponse(content=result)

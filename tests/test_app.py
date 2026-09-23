"""Integration tests for the FastAPI serving app."""

from fastapi.testclient import TestClient

from src.ml.app import app

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_index_page_renders():
    response = client.get("/")
    assert response.status_code == 200
    assert "Iris Species Classifier" in response.text


def test_api_predict_setosa():
    response = client.post(
        "/api/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["species"] == "setosa"
    assert "probabilities" in body


def test_api_predict_validation_error():
    response = client.post("/api/predict", json={"sepal_length": 5.1})
    assert response.status_code == 422

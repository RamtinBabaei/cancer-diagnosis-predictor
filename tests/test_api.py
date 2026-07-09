"""
Tests for api/main.py using FastAPI's TestClient (no running server needed).

Requires the model to already be trained:
    python src/train_model.py

Run with:
    pytest tests/test_api.py -v
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from src.schemas import PredictionRequest  # noqa: E402

client = TestClient(app)

SAMPLE_PAYLOAD = PredictionRequest.Config.json_schema_extra["example"]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_endpoint_returns_valid_response():
    response = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert response.status_code == 200

    body = response.json()
    assert body["diagnosis"] in {"benign", "malignant"}
    assert 0.0 <= body["malignant_probability"] <= 1.0
    assert 0.0 <= body["benign_probability"] <= 1.0
    assert round(body["malignant_probability"] + body["benign_probability"], 2) == 1.0


def test_predict_endpoint_rejects_missing_fields():
    incomplete_payload = {"mean_radius": 14.0}
    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422  # FastAPI/Pydantic validation error

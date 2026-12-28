from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pune_airpulse.api import app, create_app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["project"] == "Pune AirPulse"
    assert body["status"] == "operational"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_metadata_loaded"] is True
    assert body["selected_prediction_strategy"] == "Persistence"
    assert body["model_available"] is True


def test_successful_prediction():
    response = client.post("/predict", json={"current_pm25": 42.5})
    assert response.status_code == 200
    body = response.json()
    assert body["forecasted_pm25"] == 42.5
    assert body["unit"] == "µg/m³"
    assert body["forecast_horizon"] == "1 hour"
    assert body["prediction_strategy"] == "Persistence"
    assert body["forecast_type"] == "persistence"
    assert body["is_model_forecast"] is True
    assert body["is_sensor_measurement"] is False


def test_negative_prediction_input():
    response = client.post("/predict", json={"current_pm25": -1.0})
    assert 400 <= response.status_code < 500
    assert "negative" in response.text.lower()


def test_missing_prediction_input():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_invalid_numeric_prediction_input():
    response = client.post("/predict", json={"current_pm25": "not-a-number"})
    assert response.status_code == 422


def test_infinite_prediction_input():
    response = client.post("/predict", json={"current_pm25": "Infinity"})
    assert response.status_code == 422


def test_model_metadata_loading_failure(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Model metadata not found"):
        create_app(tmp_path)

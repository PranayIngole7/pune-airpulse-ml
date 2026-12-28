"""FastAPI application for Pune AirPulse next-hour PM2.5 forecasts."""

from __future__ import annotations

import math
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, field_validator

from .prediction import PuneAirPulsePredictor


class PredictionRequest(BaseModel):
    """Validated one-hour forecast request."""

    model_config = ConfigDict(extra="forbid")

    current_pm25: float

    @field_validator("current_pm25")
    @classmethod
    def validate_current_pm25(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("current_pm25 must be finite and not NaN or infinity")
        if value < 0:
            raise ValueError("current_pm25 cannot be negative")
        return value


def resolve_models_dir() -> Path:
    """Resolve the repository models directory regardless of working directory."""
    cwd = Path.cwd()
    candidates = [
        cwd / "models",
        cwd.parent / "models",
        Path(__file__).resolve().parents[2] / "models",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[-1]


def create_app(models_dir: str | Path | None = None) -> FastAPI:
    """Create the API and load saved model metadata without retraining."""
    resolved_models_dir = (
        Path(models_dir)
        if models_dir is not None
        else resolve_models_dir()
    )
    predictor = PuneAirPulsePredictor(resolved_models_dir)

    app = FastAPI(
        title="Pune AirPulse API",
        description="Next-hour PM2.5 forecasting API for the MIT-WPU Kothrud monitoring station.",
        version="1.0.0",
    )

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "project": "Pune AirPulse",
            "description": "Next-hour PM2.5 forecasting for MIT-WPU, Kothrud, Pune",
            "status": "operational",
        }

    @app.get("/health")
    def health() -> dict[str, object]:
        model_available = predictor.strategy == "Persistence" or predictor.model is not None
        return {
            "status": "healthy",
            "model_metadata_loaded": True,
            "selected_prediction_strategy": predictor.strategy,
            "model_available": model_available,
        }

    @app.post("/predict")
    def predict(request: PredictionRequest) -> dict[str, object]:
        forecast = float(predictor.predict({"current_pm25": request.current_pm25})[0])
        forecast_type = "persistence" if predictor.strategy == "Persistence" else "machine_learning"
        return {
            "forecasted_pm25": forecast,
            "unit": "µg/m³",
            "forecast_horizon": "1 hour",
            "prediction_strategy": predictor.strategy,
            "forecast_type": forecast_type,
            "is_model_forecast": True,
            "is_sensor_measurement": False,
            "message": "This value is a model forecast, not an observed sensor measurement.",
        }

    return app


app = create_app()

"""Prediction interface for saved Pune AirPulse strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, TARGET_COLUMN


class PuneAirPulsePredictor:
    """Load a persisted strategy and produce one-hour-ahead PM2.5 predictions."""

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self.metadata_path = self.models_dir / "model_metadata.json"
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"Model metadata not found: {self.metadata_path}")

        with self.metadata_path.open("r", encoding="utf-8") as handle:
            self.metadata: dict[str, Any] = json.load(handle)

        if "selected_strategy" not in self.metadata:
            raise ValueError("Model metadata is missing 'selected_strategy'")
        if "target_column" in self.metadata and self.metadata["target_column"] != TARGET_COLUMN:
            raise ValueError("Model metadata target_column does not match target_pm25_next_hour")

        self.strategy = str(self.metadata["selected_strategy"])
        valid_strategies = {"Persistence", "Linear Regression", "Ridge Regression", "Random Forest"}
        if self.strategy not in valid_strategies:
            raise ValueError(f"Unsupported selected strategy: {self.strategy}")

        metadata_features = self.metadata.get("feature_columns")
        if not isinstance(metadata_features, list) or not metadata_features:
            raise ValueError("Model metadata is missing a valid 'feature_columns' list")
        if self.strategy == "Persistence":
            self.feature_columns = ["current_pm25"]
        else:
            self.feature_columns = list(metadata_features)
            if set(self.feature_columns) != set(FEATURE_COLUMNS):
                raise ValueError("Model feature schema does not match the Pune AirPulse feature schema")

        self.model = None

        if self.strategy != "Persistence":
            artifact_name = self.metadata.get("model_artifact", "selected_model.joblib")
            if artifact_name != "selected_model.joblib":
                raise ValueError("Model metadata references an unsupported model artifact")
            model_path = self.models_dir / artifact_name
            if not model_path.is_file():
                raise FileNotFoundError(f"Selected ML model not found: {model_path}")
            self.model = joblib.load(model_path)

    def predict(self, inputs: pd.DataFrame | dict[str, float]) -> np.ndarray:
        """Predict next-hour PM2.5 from validated prediction-time inputs."""
        if isinstance(inputs, dict):
            input_df = pd.DataFrame([inputs])
        elif isinstance(inputs, pd.DataFrame):
            input_df = inputs.copy()
        else:
            raise TypeError("inputs must be a pandas DataFrame or a dictionary")

        if self.strategy == "Persistence":
            required = ["current_pm25"]
        else:
            required = self.feature_columns

        missing = [column for column in required if column not in input_df.columns]
        if missing:
            raise ValueError(f"Missing required prediction features: {missing}")

        values = input_df[required].apply(pd.to_numeric, errors="coerce")
        if values.isna().any().any():
            invalid = values.columns[values.isna().any()].tolist()
            raise ValueError(f"Required prediction features contain missing or invalid values: {invalid}")

        if np.isinf(values.to_numpy(dtype=float)).any():
            raise ValueError("Required prediction features must not contain infinite values")

        pm25_feature_columns = [
            column for column in required
            if column == "current_pm25"
            or column.startswith("lag_")
            or column.startswith("rolling_mean_")
            or column.startswith("rolling_std_")
        ]
        negative_columns = [
            column for column in pm25_feature_columns
            if (values[column] < 0).any()
        ]
        if negative_columns:
            raise ValueError(
                f"PM2.5-derived prediction features cannot be negative: {negative_columns}"
            )

        if self.strategy == "Persistence":
            return values["current_pm25"].to_numpy(dtype=float)

        model_input = input_df[self.feature_columns].apply(pd.to_numeric, errors="coerce")
        if model_input.isna().any().any():
            raise ValueError("ML model inputs contain missing or invalid values")
        return np.asarray(self.model.predict(model_input), dtype=float)

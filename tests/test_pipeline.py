from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pune_airpulse.features import FEATURE_COLUMNS, engineer_forecasting_features
from pune_airpulse.prediction import PuneAirPulsePredictor


def synthetic_df() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2024-01-01 10:00:00",
            "2024-01-01 11:00:00",
            "2024-01-01 12:00:00",
            "2024-01-01 13:00:00",
        ]),
        "PM2.5": [10.0, 20.0, 30.0, 40.0],
    })


def test_target_alignment():
    engineered = engineer_forecasting_features(synthetic_df())
    row = engineered.loc[engineered["timestamp"] == pd.Timestamp("2024-01-01 12:00:00")].iloc[0]
    assert row["target_timestamp"] == pd.Timestamp("2024-01-01 13:00:00")
    assert row["target_pm25_next_hour"] == 40.0


def test_exact_lag_alignment():
    engineered = engineer_forecasting_features(synthetic_df())
    row = engineered.loc[engineered["timestamp"] == pd.Timestamp("2024-01-01 13:00:00")].iloc[0]
    assert row["lag_1"] == 30.0
    assert row["lag_2"] == 20.0
    assert row["lag_3"] == 10.0


def test_rolling_window_has_no_current_or_future_leakage():
    engineered = engineer_forecasting_features(synthetic_df())
    row = engineered.loc[engineered["timestamp"] == pd.Timestamp("2024-01-01 13:00:00")].iloc[0]
    assert row["rolling_mean_3"] == 20.0


def test_missing_hour_does_not_bridge_adjacent_rows():
    source = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2024-01-01 10:00:00",
            "2024-01-01 12:00:00",
            "2024-01-01 13:00:00",
            "2024-01-01 14:00:00",
        ]),
        "PM2.5": [10.0, 20.0, np.nan, 40.0],
    })

    engineered = engineer_forecasting_features(source, require_hourly_continuity=False)
    row_12 = engineered.loc[engineered["timestamp"] == pd.Timestamp("2024-01-01 12:00:00")].iloc[0]
    row_13 = engineered.loc[engineered["timestamp"] == pd.Timestamp("2024-01-01 13:00:00")].iloc[0]

    assert pd.isna(row_12["lag_1"])
    assert pd.isna(row_13["lag_2"])
    assert pd.isna(row_13["rolling_mean_3"])


def test_persistence_prediction(tmp_path: Path):
    metadata = {
        "selected_strategy": "Persistence",
        "feature_columns": ["current_pm25"],
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    predictor = PuneAirPulsePredictor(tmp_path)
    predictions = predictor.predict({"current_pm25": 42.5})
    assert predictions.tolist() == [42.5]


def test_invalid_prediction_input(tmp_path: Path):
    metadata = {
        "selected_strategy": "Persistence",
        "feature_columns": ["current_pm25"],
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    predictor = PuneAirPulsePredictor(tmp_path)
    with pytest.raises(ValueError, match="Missing required"):
        predictor.predict({"hour": 10})

    with pytest.raises(ValueError, match="negative"):
        predictor.predict({"current_pm25": -1.0})

    with pytest.raises(ValueError, match="missing or invalid"):
        predictor.predict({"current_pm25": "not-a-number"})

    with pytest.raises(ValueError, match="infinite"):
        predictor.predict({"current_pm25": np.inf})


def test_ml_model_loading(tmp_path: Path):
    model = LinearRegression().fit(
        pd.DataFrame([[42.5] + [0.0] * (len(FEATURE_COLUMNS) - 1)], columns=FEATURE_COLUMNS),
        [43.0],
    )
    joblib.dump(model, tmp_path / "selected_model.joblib")

    metadata = {
        "selected_strategy": "Linear Regression",
        "feature_columns": FEATURE_COLUMNS,
        "target_column": "target_pm25_next_hour",
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    predictor = PuneAirPulsePredictor(tmp_path)
    inputs = {column: 42.5 if column == "current_pm25" else 0.0 for column in FEATURE_COLUMNS}
    predictions = predictor.predict(inputs)

    assert len(predictions) == 1
    assert np.isfinite(predictions).all()

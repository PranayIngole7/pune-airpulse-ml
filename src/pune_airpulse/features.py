"""Leakage-safe feature engineering for Pune AirPulse."""

from __future__ import annotations

import numpy as np
import pandas as pd

HOURLY_INTERVAL = pd.Timedelta(hours=1)
TIME_FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
]
LAG_COLUMNS = ["lag_1", "lag_2", "lag_3", "lag_6", "lag_12", "lag_24"]
ROLLING_COLUMNS = [
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12",
    "rolling_mean_24",
    "rolling_std_6",
    "rolling_std_24",
]
FEATURE_COLUMNS = ["current_pm25"] + TIME_FEATURE_COLUMNS + LAG_COLUMNS + ROLLING_COLUMNS
TARGET_COLUMN = "target_pm25_next_hour"


def validate_hourly_timestamps(df: pd.DataFrame) -> None:
    """Validate required timestamp coverage and exact one-hour continuity."""
    if "timestamp" not in df.columns:
        raise ValueError("Input dataset is missing the 'timestamp' column")
    if df["timestamp"].isna().any():
        raise ValueError("Timestamp column contains missing values")

    timestamps = pd.to_datetime(df["timestamp"], errors="raise")
    if timestamps.duplicated().any():
        raise ValueError("Duplicate timestamps are not allowed")

    ordered = timestamps.sort_values().reset_index(drop=True)
    differences = ordered.diff().dropna()
    if not differences.eq(HOURLY_INTERVAL).all():
        raise ValueError("Timestamps must be continuous and differ by exactly one hour")


def historical_rolling_feature(
    pm25_by_timestamp: pd.Series,
    feature_timestamp: pd.Timestamp,
    window: int,
    statistic: str,
) -> float:
    """Return a rolling statistic only when every exact historical hour is available."""
    if window < 1:
        raise ValueError("Rolling window must be positive")

    window_timestamps = pd.DatetimeIndex([
        feature_timestamp - pd.Timedelta(hours=hours_back)
        for hours_back in range(window, 0, -1)
    ])
    window_values = pm25_by_timestamp.reindex(window_timestamps)
    if window_values.isna().any():
        return np.nan

    if statistic == "mean":
        return float(window_values.mean())
    if statistic == "std":
        return float(window_values.std(ddof=1))
    raise ValueError(f"Unsupported rolling statistic: {statistic}")


def engineer_forecasting_features(
    source_df: pd.DataFrame,
    *,
    require_hourly_continuity: bool = True,
) -> pd.DataFrame:
    """Build exact-hour target, current PM2.5, time, lag, and rolling features.

    Missing PM2.5 values and missing timestamps remain missing. No value is
    interpolated or forward-filled.
    """
    if "timestamp" not in source_df.columns or "PM2.5" not in source_df.columns:
        raise ValueError("Input dataset must contain 'timestamp' and 'PM2.5' columns")

    engineered = source_df.copy()
    engineered["timestamp"] = pd.to_datetime(engineered["timestamp"], errors="raise")
    engineered = engineered.sort_values("timestamp").reset_index(drop=True)

    if engineered["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps are not allowed")

    if require_hourly_continuity:
        validate_hourly_timestamps(engineered)

    pm25_by_timestamp = engineered.set_index("timestamp")["PM2.5"]

    engineered["target_timestamp"] = engineered["timestamp"] + HOURLY_INTERVAL
    engineered[TARGET_COLUMN] = pm25_by_timestamp.reindex(
        engineered["target_timestamp"]
    ).to_numpy()
    engineered["current_pm25"] = pm25_by_timestamp.reindex(
        engineered["timestamp"]
    ).to_numpy()

    engineered["hour"] = engineered["timestamp"].dt.hour
    engineered["day_of_week"] = engineered["timestamp"].dt.dayofweek
    engineered["day_of_month"] = engineered["timestamp"].dt.day
    engineered["month"] = engineered["timestamp"].dt.month
    engineered["is_weekend"] = engineered["day_of_week"].isin([5, 6]).astype(int)

    for lag in (1, 2, 3, 6, 12, 24):
        lag_timestamps = engineered["timestamp"] - pd.Timedelta(hours=lag)
        engineered[f"lag_{lag}"] = pm25_by_timestamp.reindex(lag_timestamps).to_numpy()

    for window in (3, 6, 12, 24):
        engineered[f"rolling_mean_{window}"] = [
            historical_rolling_feature(pm25_by_timestamp, timestamp, window, "mean")
            for timestamp in engineered["timestamp"]
        ]

    for window in (6, 24):
        engineered[f"rolling_std_{window}"] = [
            historical_rolling_feature(pm25_by_timestamp, timestamp, window, "std")
            for timestamp in engineered["timestamp"]
        ]

    assembled_columns = [
        "timestamp", "target_timestamp", TARGET_COLUMN, "current_pm25"
    ] + TIME_FEATURE_COLUMNS + LAG_COLUMNS + ROLLING_COLUMNS
    missing_columns = [column for column in assembled_columns if column not in engineered.columns]
    if missing_columns:
        raise RuntimeError(f"Feature assembly omitted columns: {missing_columns}")

    return engineered[assembled_columns].copy()


def build_complete_case_dataset(engineered_df: pd.DataFrame) -> pd.DataFrame:
    """Return complete cases while preserving timestamps and target values."""
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in engineered_df.columns]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")

    return engineered_df.dropna(subset=required_columns).copy()

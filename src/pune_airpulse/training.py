"""Chronological model training and evaluation for Pune AirPulse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS, TARGET_COLUMN

RANDOM_SEED = 42


@dataclass
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


@dataclass
class TrainingResult:
    validation_metrics: pd.DataFrame
    test_metrics: pd.DataFrame
    selected_strategy: str
    fitted_model: Any | None
    split_metadata: dict[str, Any]
    best_parameters: dict[str, dict[str, Any]]
    feature_columns: list[str]


def chronological_split(
    forecast_df: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> ChronologicalSplit:
    """Create a 70/15/15-style chronological split without shuffling."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be strictly between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Training and validation fractions leave no test data")

    required = {"timestamp", "target_timestamp", TARGET_COLUMN, *FEATURE_COLUMNS}
    missing = required.difference(forecast_df.columns)
    if missing:
        raise ValueError(f"Forecast dataset is missing columns: {sorted(missing)}")

    ordered = forecast_df.sort_values("target_timestamp").reset_index(drop=True)
    if not ordered["target_timestamp"].is_monotonic_increasing:
        raise ValueError("Forecast dataset must be chronologically ordered")

    row_count = len(ordered)
    train_end = int(row_count * train_fraction)
    validation_end = train_end + int(row_count * validation_fraction)
    if train_end == 0 or validation_end <= train_end or validation_end >= row_count:
        raise ValueError("Split fractions produce an empty train, validation, or test partition")

    train = ordered.iloc[:train_end].copy()
    validation = ordered.iloc[train_end:validation_end].copy()
    test = ordered.iloc[validation_end:].copy()

    if train["target_timestamp"].max() >= validation["target_timestamp"].min():
        raise RuntimeError("Training and validation timestamps overlap")
    if validation["target_timestamp"].max() >= test["target_timestamp"].min():
        raise RuntimeError("Validation and test timestamps overlap")

    return ChronologicalSplit(train=train, validation=validation, test=test)


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and R-squared for a prediction set."""
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    if y_true_array.shape != y_pred_array.shape:
        raise ValueError("Actual and predicted values must have matching shapes")
    if np.isnan(y_true_array).any() or np.isnan(y_pred_array).any():
        raise ValueError("Metrics require complete actual and predicted values")

    return {
        "MAE": float(mean_absolute_error(y_true_array, y_pred_array)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true_array, y_pred_array))),
        "R2": float(r2_score(y_true_array, y_pred_array)),
    }


def build_and_evaluate_models(
    complete_forecast_df: pd.DataFrame,
    *,
    random_seed: int = RANDOM_SEED,
) -> TrainingResult:
    """Train the persistence, linear, Ridge, and Random Forest candidates."""
    split = chronological_split(complete_forecast_df)
    train, validation, test = split.train, split.validation, split.test

    x_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]
    x_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[TARGET_COLUMN]
    x_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN]

    validation_metrics = pd.DataFrame([
        {
            "Model": "Persistence",
            **regression_metrics(y_validation, validation["current_pm25"].to_numpy()),
        }
    ])

    linear_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])
    linear_pipeline.fit(x_train, y_train)
    validation_metrics = pd.concat([
        validation_metrics,
        pd.DataFrame([{
            "Model": "Linear Regression",
            **regression_metrics(y_validation, linear_pipeline.predict(x_validation)),
        }]),
    ], ignore_index=True)

    ridge_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge()),
    ])
    ridge_search = GridSearchCV(
        ridge_pipeline,
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        cv=TimeSeriesSplit(n_splits=3),
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )
    ridge_search.fit(x_train, y_train)
    validation_metrics = pd.concat([
        validation_metrics,
        pd.DataFrame([{
            "Model": "Ridge Regression",
            **regression_metrics(y_validation, ridge_search.predict(x_validation)),
        }]),
    ], ignore_index=True)

    random_forest_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(random_state=random_seed, n_jobs=1)),
    ])
    random_forest_search = RandomizedSearchCV(
        random_forest_pipeline,
        {
            "model__n_estimators": [60, 100],
            "model__max_depth": [8, 12, None],
            "model__min_samples_split": [2, 5],
            "model__max_features": ["sqrt", 0.7],
        },
        n_iter=6,
        cv=TimeSeriesSplit(n_splits=3),
        scoring="neg_mean_absolute_error",
        random_state=random_seed,
        n_jobs=1,
    )
    random_forest_search.fit(x_train, y_train)
    validation_metrics = pd.concat([
        validation_metrics,
        pd.DataFrame([{
            "Model": "Random Forest",
            **regression_metrics(y_validation, random_forest_search.predict(x_validation)),
        }]),
    ], ignore_index=True)

    validation_metrics = validation_metrics.sort_values("MAE").reset_index(drop=True)
    selected_strategy = str(validation_metrics.iloc[0]["Model"])

    train_validation = pd.concat([train, validation], ignore_index=True)
    x_train_validation = train_validation[FEATURE_COLUMNS]
    y_train_validation = train_validation[TARGET_COLUMN]

    fitted_model = None
    if selected_strategy == "Linear Regression":
        fitted_model = linear_pipeline.fit(x_train_validation, y_train_validation)
        selected_test_predictions = fitted_model.predict(x_test)
    elif selected_strategy == "Ridge Regression":
        fitted_model = ridge_search.best_estimator_.fit(x_train_validation, y_train_validation)
        selected_test_predictions = fitted_model.predict(x_test)
    elif selected_strategy == "Random Forest":
        fitted_model = random_forest_search.best_estimator_.fit(x_train_validation, y_train_validation)
        selected_test_predictions = fitted_model.predict(x_test)
    else:
        selected_test_predictions = test["current_pm25"].to_numpy()

    test_metrics_rows = [
        {"Model": "Persistence", **regression_metrics(y_test, test["current_pm25"].to_numpy())}
    ]
    if selected_strategy != "Persistence":
        test_metrics_rows.append({
            "Model": selected_strategy,
            **regression_metrics(y_test, selected_test_predictions),
        })

    split_metadata = {
        "complete_case_observations": int(len(complete_forecast_df)),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "train_boundary": [str(train["target_timestamp"].min()), str(train["target_timestamp"].max())],
        "validation_boundary": [str(validation["target_timestamp"].min()), str(validation["target_timestamp"].max())],
        "test_boundary": [str(test["target_timestamp"].min()), str(test["target_timestamp"].max())],
    }

    return TrainingResult(
        validation_metrics=validation_metrics,
        test_metrics=pd.DataFrame(test_metrics_rows),
        selected_strategy=selected_strategy,
        fitted_model=fitted_model,
        split_metadata=split_metadata,
        best_parameters={
            "Ridge": ridge_search.best_params_,
            "Random Forest": random_forest_search.best_params_,
        },
        feature_columns=list(FEATURE_COLUMNS),
    )

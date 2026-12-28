#!/usr/bin/env python3
"""Train and evaluate the Pune AirPulse next-hour PM2.5 pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pune_airpulse.features import (
    build_complete_case_dataset,
    engineer_forecasting_features,
)
from pune_airpulse.training import build_and_evaluate_models


def find_project_root() -> Path:
    """Locate the repository root from either repository or scripts working directories."""
    cwd = Path.cwd()
    if (cwd / "data" / "processed" / "observations.csv").exists():
        return cwd
    if (cwd.parent / "data" / "processed" / "observations.csv").exists():
        return cwd.parent
    if (PROJECT_ROOT / "data" / "processed" / "observations.csv").exists():
        return PROJECT_ROOT
    raise FileNotFoundError(f"Cannot locate data/processed/observations.csv from {cwd}")


def main() -> None:
    root = find_project_root()
    data_path = root / "data" / "processed" / "observations.csv"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.is_file():
        raise FileNotFoundError(f"Processed dataset not found: {data_path}")

    source_df = pd.read_csv(data_path, parse_dates=["timestamp"])
    engineered_df = engineer_forecasting_features(source_df)
    complete_df = build_complete_case_dataset(engineered_df)

    result = build_and_evaluate_models(complete_df)

    result.split_metadata["source_observations"] = int(len(source_df))
    result.split_metadata["valid_target_observations"] = int(
        engineered_df["target_pm25_next_hour"].notna().sum()
    )
    result.split_metadata["complete_case_observations"] = int(len(complete_df))
    result.split_metadata["rows_excluded"] = int(len(engineered_df) - len(complete_df))

    result.validation_metrics.to_csv(models_dir / "validation_metrics.csv", index=False)
    result.test_metrics.to_csv(models_dir / "test_metrics.csv", index=False)

    if result.selected_strategy != "Persistence":
        joblib.dump(result.fitted_model, models_dir / "selected_model.joblib")

    metadata = {
        "selected_strategy": result.selected_strategy,
        "feature_columns": result.feature_columns,
        "target_column": "target_pm25_next_hour",
        "random_seed": 42,
        "validation_metrics": result.validation_metrics.to_dict(orient="records"),
        "test_metrics": result.test_metrics.to_dict(orient="records"),
        "best_parameters": result.best_parameters,
        "split_metadata": result.split_metadata,
        "model_artifact": (
            "selected_model.joblib"
            if result.selected_strategy != "Persistence"
            else None
        ),
    }
    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    selected_row = result.validation_metrics.iloc[0]
    print("Pune AirPulse training summary")
    print(f"Source observations: {metadata['split_metadata']['source_observations']}")
    print(f"Valid target observations: {metadata['split_metadata']['valid_target_observations']}")
    print(f"Complete-case observations: {metadata['split_metadata']['complete_case_observations']}")
    print(f"Selected strategy: {result.selected_strategy}")
    print(
        "Validation metrics: "
        f"MAE={selected_row['MAE']:.4f}, "
        f"RMSE={selected_row['RMSE']:.4f}, "
        f"R2={selected_row['R2']:.4f}"
    )
    print(f"Artifacts: {models_dir}")


if __name__ == "__main__":
    main()

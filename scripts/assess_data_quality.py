from pathlib import Path

import numpy as np
import pandas as pd

FILE = Path(
    "data/raw/Air Pollutants Dataset of Pune City, India/"
    "MITWPU Kothrud AQMS Dataset_Air Pollutants.xlsx"
)

COLUMNS = [
    "timestamp",
    "PM10",
    "PM2.5",
    "PM1",
    "O3",
    "CO",
    "NO",
    "NO2",
    "NOx",
    "CO2",
]


def main():
    print("=" * 80)
    print("PUNE AIRPULSE: DATA QUALITY ASSESSMENT")
    print("=" * 80)

    # Read without assuming the first row contains column names.
    raw = pd.read_excel(FILE, header=None)

    # First four rows contain workbook metadata and headers.
    df = raw.iloc[4:].copy()
    df.columns = COLUMNS
    df = df.reset_index(drop=True)

    # Convert timestamps and measurements.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    for column in COLUMNS[1:]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    print("\n1. DATASET OVERVIEW")
    print("-" * 80)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    print("\n2. MISSING VALUES")
    print("-" * 80)

    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().mean() * 100
        ).round(2),
    })

    print(missing.to_string())

    print("\n3. TIMESTAMP QUALITY")
    print("-" * 80)

    valid = df.dropna(subset=["timestamp"]).copy()

    print("Total observation rows:", len(df))
    print("Valid timestamps:", len(valid))
    print("Invalid timestamps:", df["timestamp"].isna().sum())
    print("Unique timestamps:", valid["timestamp"].nunique())
    print("Duplicate timestamps:", valid["timestamp"].duplicated().sum())

    if not valid.empty:
        print("First timestamp:", valid["timestamp"].min())
        print("Last timestamp:", valid["timestamp"].max())

        sorted_times = (
            valid["timestamp"]
            .drop_duplicates()
            .sort_values()
        )

        differences = sorted_times.diff().dropna()

        print("\nTime difference distribution:")
        print(differences.value_counts().head(15).to_string())

        print("\nExpected hourly intervals:", (differences == pd.Timedelta(hours=1)).sum())
        print("Intervals longer than one hour:", (differences > pd.Timedelta(hours=1)).sum())
        print("Intervals shorter than one hour:", (differences < pd.Timedelta(hours=1)).sum())

        gaps = differences[differences > pd.Timedelta(hours=1)]

        print("\nLargest timestamp gaps:")
        print(gaps.sort_values(ascending=False).head(15).to_string())

    print("\n4. DUPLICATE TIMESTAMPS")
    print("-" * 80)

    duplicates = valid[
        valid["timestamp"].duplicated(keep=False)
    ].sort_values("timestamp")

    print("Duplicate timestamp rows:", len(duplicates))

    if not duplicates.empty:
        print(duplicates.head(20).to_string(index=False))

    print("\n5. NUMERIC FEATURE STATISTICS")
    print("-" * 80)
    print(valid[COLUMNS[1:]].describe().round(2).to_string())

    print("\n6. PM2.5 TARGET ANALYSIS")
    print("-" * 80)

    pm25 = valid["PM2.5"].dropna()

    print("Available PM2.5 measurements:", len(pm25))
    print("Missing PM2.5 measurements:", valid["PM2.5"].isna().sum())

    if not pm25.empty:
        print("\nPM2.5 statistics:")
        print(pm25.describe().round(2).to_string())

        print("\nPM2.5 quantiles:")
        print(
            pm25.quantile(
                [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
            ).round(2).to_string()
        )

        print("\nNegative PM2.5 measurements:", (pm25 < 0).sum())

    print("\n7. HOURLY COVERAGE")
    print("-" * 80)

    hourly = valid.dropna(subset=["timestamp"]).copy()
    hourly["hour"] = hourly["timestamp"].dt.hour

    print("Observations by hour:")
    print(hourly.groupby("hour").size().to_string())

    print("\n8. DATASET DUPLICATE ROWS")
    print("-" * 80)
    print("Exact duplicate rows:", df.duplicated().sum())

    print("\n9. CORRELATION WITH PM2.5")
    print("-" * 80)

    correlations = (
        valid[COLUMNS[1:]]
        .corr(numeric_only=True)["PM2.5"]
        .sort_values(ascending=False)
    )

    print(correlations.round(3).to_string())

    print("\n" + "=" * 80)
    print("DATA QUALITY ASSESSMENT COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()

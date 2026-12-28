from pathlib import Path

import pandas as pd

FILE = Path(
    "data/raw/Air Pollutants Dataset of Pune City, India/"
    "MITWPU Kothrud AQMS Dataset_Air Pollutants.xlsx"
)

COLUMNS = [
    "timestamp", "PM10", "PM2.5", "PM1",
    "O3", "CO", "NO", "NO2", "NOx", "CO2"
]


def main():
    raw = pd.read_excel(FILE, header=None)

    df = raw.iloc[4:].copy()
    df.columns = COLUMNS
    df = df.reset_index(drop=True)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    for col in COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("=" * 80)
    print("PUNE AIRPULSE: FORECASTING FEASIBILITY")
    print("=" * 80)

    # 1. Invalid timestamp rows
    print("\n1. INVALID TIMESTAMP ROWS")
    print("-" * 80)

    invalid = df[df["timestamp"].isna()]
    print(invalid.to_string(index=False))

    # 2. Sort observations
    df = (
        df.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # 3. Consecutive next-hour target availability
    print("\n2. NEXT-HOUR PM2.5 TARGET AVAILABILITY")
    print("-" * 80)

    df["target_next_hour"] = df["PM2.5"].shift(-1)

    valid_pairs = df[
        df["PM2.5"].notna()
        & df["target_next_hour"].notna()
    ]

    print("Total timestamped observations:", len(df))
    print("Valid current PM2.5:", df["PM2.5"].notna().sum())
    print("Valid next-hour PM2.5 pairs:", len(valid_pairs))
    print(
        "Percentage of timestamped rows with valid pairs:",
        round(len(valid_pairs) / len(df) * 100, 2)
    )

    # 4. Missing PM2.5 sequences
    print("\n3. MISSING PM2.5 SEQUENCES")
    print("-" * 80)

    missing = df["PM2.5"].isna()

    groups = missing.ne(missing.shift()).cumsum()

    missing_runs = (
        df[missing]
        .groupby(groups[missing])
        .agg(
            start=("timestamp", "min"),
            end=("timestamp", "max"),
            missing_hours=("timestamp", "size")
        )
        .sort_values("missing_hours", ascending=False)
    )

    print("Number of missing-value runs:", len(missing_runs))
    print("\nLargest missing-value runs:")
    print(missing_runs.head(20).to_string())

    # 5. Extreme PM2.5 observations
    print("\n4. EXTREME PM2.5 OBSERVATIONS")
    print("-" * 80)

    print("\nHighest 20 observations:")

    extremes = df.nlargest(20, "PM2.5")

    print(
        extremes[
            ["timestamp", "PM2.5", "PM10", "PM1", "NO", "NO2"]
        ].to_string(index=False)
    )

    # 6. Inspect observations around the maximum
    print("\n5. NEIGHBOURING OBSERVATIONS AROUND MAXIMUM")
    print("-" * 80)

    max_idx = df["PM2.5"].idxmax()

    start = max(0, max_idx - 5)
    end = min(len(df), max_idx + 6)

    print(
        df.iloc[start:end][
            ["timestamp", "PM2.5", "PM10", "PM1",
             "O3", "CO", "NO", "NO2", "NOx", "CO2"]
        ].to_string(index=False)
    )

    # 7. Feature availability
    print("\n6. FEATURE AVAILABILITY")
    print("-" * 80)

    availability = pd.DataFrame({
        "available": df[COLUMNS[1:]].notna().sum(),
        "missing": df[COLUMNS[1:]].isna().sum(),
        "availability_pct": (
            df[COLUMNS[1:]].notna().mean() * 100
        ).round(2)
    })

    print(availability.to_string())

    # 8. PM2.5 availability by year
    print("\n7. PM2.5 AVAILABILITY BY YEAR")
    print("-" * 80)

    yearly = df.groupby(df["timestamp"].dt.year)["PM2.5"].agg(
        total="size",
        available="count",
        mean="mean",
        median="median",
        maximum="max"
    )

    yearly["availability_pct"] = (
        yearly["available"] / yearly["total"] * 100
    ).round(2)

    print(yearly.round(2).to_string())

    # 9. Save clean raw-observation table
    output = Path("data/processed/observations.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    df.drop(columns=["target_next_hour"]).to_csv(
        output, index=False
    )

    print("\n8. EXPORTED OBSERVATIONS")
    print("-" * 80)
    print("Saved:", output)
    print("Shape:", df.drop(columns=["target_next_hour"]).shape)

    print("\n" + "=" * 80)
    print("FEASIBILITY INVESTIGATION COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()

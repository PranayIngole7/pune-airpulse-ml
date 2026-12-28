from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/raw")

files = list(DATA_DIR.rglob("*.xlsx"))

if not files:
    raise FileNotFoundError("No Excel workbook found in data/raw/")

for file in files:
    print("\n" + "=" * 80)
    print(f"FILE: {file}")
    print("=" * 80)

    excel = pd.ExcelFile(file)

    print("\nSHEETS:")
    print(excel.sheet_names)

    for sheet in excel.sheet_names:
        print("\n" + "-" * 80)
        print(f"SHEET: {sheet}")
        print("-" * 80)

        df = pd.read_excel(file, sheet_name=sheet)

        print("\nSHAPE:")
        print(df.shape)

        print("\nCOLUMNS:")
        print(df.columns.tolist())

        print("\nDATA TYPES:")
        print(df.dtypes)

        print("\nFIRST 10 ROWS:")
        print(df.head(10).to_string())

        print("\nLAST 5 ROWS:")
        print(df.tail().to_string())

        print("\nMISSING VALUES:")
        print(df.isnull().sum().to_string())

        print("\nDUPLICATE ROWS:")
        print(df.duplicated().sum())

        print("\nMEMORY USAGE:")
        print(f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

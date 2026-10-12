
from pathlib import Path
import pandas as pd

# Folder containing the original CSV files
DATA_DIR = Path("data/raw")

# Find all CSV files
csv_files = sorted(DATA_DIR.glob("*.csv"))

if not csv_files:
    print("No CSV files found. Check the data/raw folder.")
    raise SystemExit

print("=" * 70)
print("           QUERYSENSE - DATASET INSPECTION")
print("=" * 70)

for file_path in csv_files:
    print(f"\n\nFILE: {file_path.name}")
    print("-" * 70)

    # Read a small sample to inspect columns and data types
    sample = pd.read_csv(file_path, nrows=5)

    print("\nColumns:")
    print(sample.columns.tolist())

    print("\nSample data types:")
    print(sample.dtypes)

    print("\nFirst 5 rows:")
    print(sample.to_string(index=False))

    # Count all data rows without loading the whole file at once
    row_count = 0

    for chunk in pd.read_csv(file_path, chunksize=100_000):
        row_count += len(chunk)

    print(f"\nTotal rows: {row_count:,}")

print("\n" + "=" * 70)
print("DATASET INSPECTION COMPLETED")
print("=" * 70)

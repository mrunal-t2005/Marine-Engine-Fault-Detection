
import pandas as pd
from pathlib import Path

print("\nMARINE ENGINE CHRONOLOGICAL DATA SPLITTING")
print("=" * 60)

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

INPUT_PATH = Path("data/processed/feature_engineered_dataset.csv")
OUTPUT_DIR = Path("data/processed")
REPORT_PATH = Path("reports/time_series_split_report.txt")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "Feature-engineered dataset not found. "
        "Run feature_engineering.py first."
    )

# --------------------------------------------------
# 2. LOAD AND VALIDATE DATASET
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH, parse_dates=["Timestamp"])

print("Dataset loaded:", df.shape)

if len(df) != 10000:
    raise ValueError(f"Expected 10000 rows, found {len(df)}")

if df["Timestamp"].isna().any():
    raise ValueError("Missing or invalid timestamps detected.")

if df["Fault_Label"].isna().any():
    raise ValueError("Missing target labels detected.")

if not df["Timestamp"].is_monotonic_increasing:
    raise ValueError("Dataset is not in chronological order.")

if df["Timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

expected_classes = set(range(8))
actual_classes = set(df["Fault_Label"].unique())

if actual_classes != expected_classes:
    raise ValueError(
        f"Unexpected target classes: {sorted(actual_classes)}"
    )

print("Timestamp validation passed.")
print("All eight fault classes are present.")

# --------------------------------------------------
# 3. CHRONOLOGICAL SPLITTING
# --------------------------------------------------

print("\nPerforming chronological splitting...")

total_rows = len(df)

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.85)

train_df = df.iloc[:train_end].copy()

validation_df = df.iloc[
    train_end:validation_end
].copy()

test_df = df.iloc[validation_end:].copy()

# --------------------------------------------------
# 4. VERIFY SPLIT SIZES
# --------------------------------------------------

print("\nSPLIT SUMMARY")
print("-" * 60)

splits = {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}

for name, split in splits.items():
    percentage = len(split) / total_rows * 100

    print(
        f"{name}: {len(split)} observations "
        f"({percentage:.2f}%)"
    )

# --------------------------------------------------
# 5. VERIFY CHRONOLOGICAL BOUNDARIES
# --------------------------------------------------

print("\nCHRONOLOGICAL BOUNDARIES")
print("-" * 60)

for name, split in splits.items():
    print(
        f"{name}: "
        f"{split['Timestamp'].iloc[0]} "
        f"to {split['Timestamp'].iloc[-1]}"
    )

if not (
    train_df["Timestamp"].max()
    < validation_df["Timestamp"].min()
    and
    validation_df["Timestamp"].max()
    < test_df["Timestamp"].min()
):
    raise ValueError("Chronological split boundary validation failed.")

print("\nChronological boundary validation passed.")

# --------------------------------------------------
# 6. CLASS DISTRIBUTION ANALYSIS
# --------------------------------------------------

print("\nFAULT CLASS DISTRIBUTION")
print("-" * 60)

class_distribution = pd.DataFrame({
    name: split["Fault_Label"].value_counts().reindex(
        range(8), fill_value=0
    )
    for name, split in splits.items()
})

class_distribution.index.name = "Fault_Label"

print(class_distribution.to_string())

# --------------------------------------------------
# 7. SAVE SPLIT DATASETS
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

train_df.to_csv(
    OUTPUT_DIR / "train_dataset.csv",
    index=False
)

validation_df.to_csv(
    OUTPUT_DIR / "validation_dataset.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test_dataset.csv",
    index=False
)

class_distribution.to_csv(
    OUTPUT_DIR / "split_class_distribution.csv"
)

# --------------------------------------------------
# 8. GENERATE REPORT
# --------------------------------------------------

report_lines = [
    "MARINE ENGINE CHRONOLOGICAL SPLIT REPORT",
    "=" * 60,
    f"Total observations: {total_rows}",
    f"Total columns: {len(df.columns)}",
    "",
    "SPLIT CONFIGURATION",
    "Training: 70%",
    "Validation: 15%",
    "Testing: 15%",
    "",
    "SPLIT DETAILS"
]

for name, split in splits.items():
    report_lines.extend([
        "",
        f"{name}:",
        f"Observations: {len(split)}",
        f"Percentage: {len(split) / total_rows * 100:.2f}%",
        f"Start: {split['Timestamp'].iloc[0]}",
        f"End: {split['Timestamp'].iloc[-1]}",
        f"Fault classes present: {sorted(split['Fault_Label'].unique().tolist())}"
    ])

report_lines.extend([
    "",
    "CLASS DISTRIBUTION",
    class_distribution.to_string(),
    "",
    "VALIDATION RESULTS",
    "Chronological ordering: Passed",
    "Duplicate timestamp check: Passed",
    "Chronological boundary check: Passed",
    "Random shuffling: Not used",
    "",
    "DATA LEAKAGE PREVENTION",
    "Splitting performed before feature scaling.",
    "No future observations included in earlier splits.",
    "",
    "OUTPUT FILES",
    "train_dataset.csv",
    "validation_dataset.csv",
    "test_dataset.csv",
    "split_class_distribution.csv"
])

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# --------------------------------------------------
# 9. FINAL VERIFICATION
# --------------------------------------------------

assert len(train_df) + len(validation_df) + len(test_df) == total_rows

assert (
    train_df["Timestamp"].max()
    < validation_df["Timestamp"].min()
    < test_df["Timestamp"].min()
)

print("\nGenerated files:")
print("- data/processed/train_dataset.csv")
print("- data/processed/validation_dataset.csv")
print("- data/processed/test_dataset.csv")
print("- data/processed/split_class_distribution.csv")
print("- reports/time_series_split_report.txt")

print("\nSTEP 3.4 COMPLETED SUCCESSFULLY!")

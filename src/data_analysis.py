
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "marine_engine_fault_dataset.csv"

REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_overview.txt"

# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    return df


# ==========================================
# 3. BASIC DATASET INFORMATION
# ==========================================

def inspect_dataset(df):

    print("\n" + "=" * 60)
    print("MARINE ENGINE FAULT DETECTION")
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\n1. DATASET DIMENSIONS")

    print(f"Number of observations: {df.shape[0]}")
    print(f"Number of features: {df.shape[1]}")

    print("\n2. COLUMN NAMES")

    for column in df.columns:
        print(f"- {column}")

    print("\n3. DATA TYPES")

    print(df.dtypes)

    print("\n4. MISSING VALUES")

    missing = df.isnull().sum()

    print(missing)

    print(f"\nTotal missing values: {missing.sum()}")

    print("\n5. DUPLICATE RECORDS")

    duplicates = df.duplicated().sum()

    print(f"Duplicate rows: {duplicates}")

    print("\n6. STATISTICAL SUMMARY")

    print(df.describe().round(3))

    print("\n7. FAULT DISTRIBUTION")

    fault_counts = df["Fault_Label"].value_counts().sort_index()

    fault_percentages = (
        df["Fault_Label"].value_counts(normalize=True)
        .sort_index() * 100
    )

    fault_summary = pd.DataFrame({
        "Observations": fault_counts,
        "Percentage": fault_percentages.round(2)
    })

    print(fault_summary)

    print("\n8. TIMESTAMP ANALYSIS")

    timestamps = pd.to_datetime(
        df["Timestamp"],
        errors="coerce"
    )

    print(f"Invalid timestamps: {timestamps.isna().sum()}")

    print(f"Start time: {timestamps.min()}")
    print(f"End time: {timestamps.max()}")

    print(
        "Chronological order:",
        timestamps.is_monotonic_increasing
    )

    print(
        "Duplicate timestamps:",
        timestamps.duplicated().sum()
    )

    return fault_summary


# ==========================================
# 4. SAVE DATASET REPORT
# ==========================================

def save_report(df, fault_summary):

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        file.write("MARINE ENGINE FAULT DETECTION\n")
        file.write("DATASET INSPECTION REPORT\n")

        file.write("\n" + "=" * 50 + "\n")

        file.write(f"\nObservations: {df.shape[0]}")
        file.write(f"\nColumns: {df.shape[1]}")

        file.write("\n\nCOLUMN DATA TYPES\n")
        file.write(df.dtypes.to_string())

        file.write("\n\nMISSING VALUES\n")
        file.write(df.isnull().sum().to_string())

        file.write("\n\nDUPLICATE RECORDS\n")
        file.write(str(df.duplicated().sum()))

        file.write("\n\nFAULT DISTRIBUTION\n")
        file.write(fault_summary.to_string())

        file.write("\n\nSTATISTICAL SUMMARY\n")
        file.write(df.describe().round(3).to_string())

    print(f"\nReport saved successfully: {REPORT_PATH}")


# ==========================================
# 5. MAIN EXECUTION
# ==========================================

def main():

    df = load_dataset()

    fault_summary = inspect_dataset(df)

    save_report(df, fault_summary)

    print("\nEDA STEP 2.1 COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

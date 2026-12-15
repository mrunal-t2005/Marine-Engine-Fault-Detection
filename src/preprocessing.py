
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Fault_Label"
TIMESTAMP = "Timestamp"

EXPECTED_LABELS = set(range(8))


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    csv_files = list(RAW_DATA_DIR.glob("*.csv"))

    if len(csv_files) == 0:
        raise FileNotFoundError(
            f"No CSV file found in {RAW_DATA_DIR}"
        )

    if len(csv_files) > 1:
        raise ValueError(
            "Multiple CSV files found. Keep the intended "
            "marine engine dataset in data/raw or specify "
            "the dataset filename explicitly."
        )

    print(f"Loading: {csv_files[0].name}")

    return pd.read_csv(csv_files[0])


# ==========================================
# 3. VALIDATE REQUIRED COLUMNS
# ==========================================

def validate_columns(df):

    required_columns = {
        TIMESTAMP,
        TARGET,
        "Shaft_RPM",
        "Engine_Load",
        "Fuel_Flow",
        "Air_Pressure",
        "Ambient_Temp",
        "Oil_Temp",
        "Oil_Pressure",
        "Vibration_X",
        "Vibration_Y",
        "Vibration_Z",
    }

    for i in range(1, 5):

        required_columns.add(f"Cylinder{i}_Pressure")

        required_columns.add(
            f"Cylinder{i}_Exhaust_Temp"
        )

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    print("Required columns validation passed.")


# ==========================================
# 4. CONVERT TIMESTAMP
# ==========================================

def convert_timestamp(df):

    result = df.copy()

    result[TIMESTAMP] = pd.to_datetime(
        result[TIMESTAMP],
        errors="coerce"
    )

    invalid_count = result[TIMESTAMP].isna().sum()

    if invalid_count > 0:
        raise ValueError(
            f"Found {invalid_count} invalid timestamps."
        )

    return result


# ==========================================
# 5. NUMERICAL DATA VALIDATION
# ==========================================

def validate_numerical_data(df):

    result = df.copy()

    numerical_columns = [
        column for column in result.columns
        if column != TIMESTAMP
    ]

    for column in numerical_columns:

        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    invalid_counts = result[
        numerical_columns
    ].isna().sum()

    invalid_counts = invalid_counts[
        invalid_counts > 0
    ]

    if not invalid_counts.empty:

        raise ValueError(
            "Invalid or missing numerical values found:\n"
            + invalid_counts.to_string()
        )

    infinite_counts = np.isinf(
        result[numerical_columns].to_numpy()
    ).sum()

    if infinite_counts > 0:

        raise ValueError(
            f"Found {infinite_counts} infinite values."
        )

    print("Numerical data validation passed.")

    return result


# ==========================================
# 6. TARGET LABEL VALIDATION
# ==========================================

def validate_target(df):

    labels = set(
        df[TARGET].unique()
    )

    if not labels.issubset(EXPECTED_LABELS):

        raise ValueError(
            f"Unexpected fault labels: "
            f"{labels - EXPECTED_LABELS}"
        )

    if not labels == EXPECTED_LABELS:

        raise ValueError(
            f"Expected labels 0-7, found: {sorted(labels)}"
        )

    if not pd.api.types.is_integer_dtype(df[TARGET]):

        if not (df[TARGET] % 1 == 0).all():
            raise ValueError(
                "Fault_Label contains non-integer values."
            )

        df[TARGET] = df[TARGET].astype(int)

    print("All eight fault classes are present.")


# ==========================================
# 7. CHRONOLOGICAL VALIDATION
# ==========================================

def validate_timestamps(df):

    duplicate_timestamps = (
        df[TIMESTAMP].duplicated().sum()
    )

    if duplicate_timestamps > 0:

        raise ValueError(
            f"Found {duplicate_timestamps} duplicate timestamps."
        )

    result = df.sort_values(
        TIMESTAMP
    ).reset_index(drop=True)

    intervals = result[TIMESTAMP].diff().dropna()

    one_second_intervals = (
        intervals == pd.Timedelta(seconds=1)
    ).sum()

    non_one_second_intervals = (
        len(intervals) - one_second_intervals
    )

    print("\nTIMESTAMP VALIDATION")
    print("-" * 45)

    print("Start:", result[TIMESTAMP].min())
    print("End:", result[TIMESTAMP].max())

    print("Duplicate timestamps:", duplicate_timestamps)

    print(
        "One-second intervals:",
        one_second_intervals
    )

    print(
        "Other intervals:",
        non_one_second_intervals
    )

    return result


# ==========================================
# 8. GENERATE VALIDATION REPORT
# ==========================================

def generate_report(df):

    report_path = (
        REPORT_DIR / "preprocessing_validation.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "MARINE ENGINE FAULT DETECTION\n"
        )

        file.write(
            "PREPROCESSING VALIDATION REPORT\n"
        )

        file.write("\n" + "=" * 55 + "\n")

        file.write(
            f"\nObservations: {len(df)}"
        )

        file.write(
            f"\nFeatures: {len(df.columns)}"
        )

        file.write(
            f"\nMissing values: {df.isna().sum().sum()}"
        )

        file.write(
            f"\nDuplicate rows: {df.duplicated().sum()}"
        )

        file.write(
            f"\nDuplicate timestamps: "
            f"{df[TIMESTAMP].duplicated().sum()}"
        )

        file.write(
            "\n\nFAULT CLASS DISTRIBUTION\n"
        )

        file.write(
            df[TARGET].value_counts()
            .sort_index()
            .to_string()
        )

        file.write(
            "\n\nDATA TYPES\n"
        )

        file.write(
            df.dtypes.to_string()
        )

        file.write(
            "\n\nTIMESTAMP INTERVALS\n"
        )

        file.write(
            df[TIMESTAMP].diff()
            .value_counts()
            .to_string()
        )

    print(f"\nReport saved: {report_path}")


# ==========================================
# 9. MAIN EXECUTION
# ==========================================

def main():

    print("\nMARINE ENGINE DATA PREPROCESSING")
    print("=" * 55)

    df = load_dataset()

    print("\nOriginal dimensions:", df.shape)

    validate_columns(df)

    df = convert_timestamp(df)

    df = validate_numerical_data(df)

    validate_target(df)

    df = validate_timestamps(df)

    print("\nFinal dimensions:", df.shape)

    # Save validated dataset
    output_path = (
        PROCESSED_DIR / "validated_dataset.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    generate_report(df)

    print("\nValidated dataset saved:", output_path)

    print("\nSTEP 3.1 COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

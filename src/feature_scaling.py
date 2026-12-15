
"""
Step 3.5: Feature Scaling for Marine Engine Fault Detection

Method:
    StandardScaler (Z-score normalization)

Important:
    - Fit the scaler ONLY on training data.
    - Use the same fitted scaler for validation and test data.
    - Never scale Timestamp or Fault_Label.
    - Preserve the original split datasets.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

TRAIN_FILE = DATA_DIR / "train_dataset.csv"
VAL_FILE = DATA_DIR / "validation_dataset.csv"
TEST_FILE = DATA_DIR / "test_dataset.csv"

TRAIN_OUTPUT = DATA_DIR / "train_scaled.csv"
VAL_OUTPUT = DATA_DIR / "validation_scaled.csv"
TEST_OUTPUT = DATA_DIR / "test_scaled.csv"

SCALER_FILE = DATA_DIR / "standard_scaler.joblib"
REPORT_FILE = REPORT_DIR / "feature_scaling_report.txt"

TARGET_COLUMN = "Fault_Label"
TIME_COLUMN = "Timestamp"


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

def load_datasets():

    print("\nMARINE ENGINE FEATURE SCALING")
    print("=" * 60)

    for file in [TRAIN_FILE, VAL_FILE, TEST_FILE]:
        if not file.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {file}"
            )

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VAL_FILE)
    test = pd.read_csv(TEST_FILE)

    print(f"Training dataset:   {train.shape}")
    print(f"Validation dataset: {validation.shape}")
    print(f"Test dataset:       {test.shape}")

    return train, validation, test


# --------------------------------------------------
# 3. VALIDATE DATASETS
# --------------------------------------------------

def validate_datasets(train, validation, test):

    datasets = {
        "Training": train,
        "Validation": validation,
        "Test": test
    }

    reference_columns = list(train.columns)

    for name, df in datasets.items():

        if list(df.columns) != reference_columns:
            raise ValueError(
                f"{name} dataset columns/order do not match training data."
            )

        if TIME_COLUMN not in df.columns:
            raise ValueError(
                f"{TIME_COLUMN} column missing from {name} dataset."
            )

        if TARGET_COLUMN not in df.columns:
            raise ValueError(
                f"{TARGET_COLUMN} column missing from {name} dataset."
            )

        if df[TIME_COLUMN].isna().any():
            raise ValueError(
                f"Missing timestamps in {name} dataset."
            )

        if df[TARGET_COLUMN].isna().any():
            raise ValueError(
                f"Missing target labels in {name} dataset."
            )

    feature_columns = [
        col for col in reference_columns
        if col not in [TIME_COLUMN, TARGET_COLUMN]
    ]

    if not feature_columns:
        raise ValueError("No feature columns available for scaling.")

    for name, df in datasets.items():

        non_numeric = [
            col for col in feature_columns
            if not pd.api.types.is_numeric_dtype(df[col])
        ]

        if non_numeric:
            raise ValueError(
                f"Non-numeric features in {name}: {non_numeric}"
            )

        values = df[feature_columns].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Missing or infinite feature values in {name} dataset."
            )

    return feature_columns


# --------------------------------------------------
# 4. FIT SCALER ON TRAINING DATA ONLY
# --------------------------------------------------

def scale_datasets(train, validation, test, feature_columns):

    scaler = StandardScaler()

    X_train = train[feature_columns]
    X_validation = validation[feature_columns]
    X_test = test[feature_columns]

    # Fit ONLY on training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Apply the same training-fitted scaler
    X_validation_scaled = scaler.transform(X_validation)
    X_test_scaled = scaler.transform(X_test)

    train_scaled = train.copy()
    validation_scaled = validation.copy()
    test_scaled = test.copy()

    train_scaled.loc[:, feature_columns] = X_train_scaled
    validation_scaled.loc[:, feature_columns] = X_validation_scaled
    test_scaled.loc[:, feature_columns] = X_test_scaled

    return (
        train_scaled,
        validation_scaled,
        test_scaled,
        scaler
    )


# --------------------------------------------------
# 5. VERIFY SCALING RESULTS
# --------------------------------------------------

def verify_results(
    original_datasets,
    scaled_datasets,
    feature_columns,
    scaler
):

    dataset_names = [
        "Training",
        "Validation",
        "Test"
    ]

    for name, original, scaled in zip(
        dataset_names,
        original_datasets,
        scaled_datasets
    ):

        if len(original) != len(scaled):
            raise ValueError(
                f"{name}: Row count changed after scaling."
            )

        # Timestamp and target must remain unchanged
        if not original[TIME_COLUMN].equals(scaled[TIME_COLUMN]):
            raise ValueError(
                f"{name}: Timestamp values changed."
            )

        if not original[TARGET_COLUMN].equals(scaled[TARGET_COLUMN]):
            raise ValueError(
                f"{name}: Target labels changed."
            )

        # Verify scaled features are finite
        values = scaled[feature_columns].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"{name}: Scaled data contains invalid values."
            )

    # Verify training means and standard deviations
    train_values = scaled_datasets[0][feature_columns].to_numpy(
        dtype=float
    )

    means = train_values.mean(axis=0)
    stds = train_values.std(axis=0, ddof=0)

    non_constant = scaler.var_ > 0

    if not np.allclose(means, 0, atol=1e-7):
        raise ValueError(
            "Training feature means are not approximately zero."
        )

    if not np.allclose(stds[non_constant], 1, atol=1e-7):
        raise ValueError(
            "Training feature standard deviations are not approximately one."
        )

    return means, stds


# --------------------------------------------------
# 6. SAVE OUTPUTS AND SCALER
# --------------------------------------------------

def save_outputs(
    train_scaled,
    validation_scaled,
    test_scaled,
    scaler
):

    train_scaled.to_csv(TRAIN_OUTPUT, index=False)
    validation_scaled.to_csv(VAL_OUTPUT, index=False)
    test_scaled.to_csv(TEST_OUTPUT, index=False)

    # Save fitted scaler for future inference
    joblib.dump(scaler, SCALER_FILE)

    print("\nScaled datasets saved successfully.")
    print(f"Training:   {TRAIN_OUTPUT}")
    print(f"Validation: {VAL_OUTPUT}")
    print(f"Test:       {TEST_OUTPUT}")
    print(f"Scaler:     {SCALER_FILE}")


# --------------------------------------------------
# 7. GENERATE SCALING REPORT
# --------------------------------------------------

def generate_report(
    train,
    validation,
    test,
    feature_columns,
    scaler,
    means,
    stds
):

    constant_features = [
        feature_columns[i]
        for i, variance in enumerate(scaler.var_)
        if variance == 0
    ]

    lines = [
        "MARINE ENGINE FAULT DETECTION",
        "FEATURE SCALING REPORT",
        "=" * 60,
        "",
        "Scaling method: StandardScaler (Z-score normalization)",
        "Formula: z = (x - training_mean) / training_std",
        "",
        "DATASET SIZES",
        "-" * 40,
        f"Training rows: {len(train)}",
        f"Validation rows: {len(validation)}",
        f"Test rows: {len(test)}",
        "",
        f"Number of scaled features: {len(feature_columns)}",
        f"Excluded columns: {TIME_COLUMN}, {TARGET_COLUMN}",
        "",
        "SCALING PROCEDURE",
        "-" * 40,
        "1. Scaler fitted exclusively on training features.",
        "2. Training data transformed using fitted scaler.",
        "3. Validation data transformed using same scaler.",
        "4. Test data transformed using same scaler.",
        "5. Original split datasets were not modified.",
        "",
        "TRAINING DATA VERIFICATION",
        "-" * 40,
        f"Maximum absolute feature mean: {np.max(np.abs(means)):.12f}",
        f"Maximum absolute std deviation from 1 (non-constant): "
        f"{np.max(np.abs(stds[scaler.var_ > 0] - 1)) if np.any(scaler.var_ > 0) else 0:.12f}",
        "",
        "CONSTANT FEATURES",
        "-" * 40,
        str(constant_features) if constant_features else "None",
        "",
        "VALIDATION CHECKS",
        "-" * 40,
        "All scaled feature values are finite.",
        "All timestamps preserved.",
        "All target labels preserved.",
        "All dataset row counts preserved.",
        "Training means approximately zero.",
        "Training standard deviations approximately one for non-constant features.",
        "",
        "METHODOLOGICAL NOTE",
        "-" * 40,
        "Validation and test data were not used to fit the scaler.",
        "Their means and standard deviations are not expected to be zero and one.",
        "The saved scaler must be reused for future unseen observations.",
        "",
        "Scaled features:",
    ]

    lines.extend(feature_columns)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nReport saved: {REPORT_FILE}")


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train, validation, test = load_datasets()

    feature_columns = validate_datasets(
        train,
        validation,
        test
    )

    print(f"\nFeatures selected for scaling: {len(feature_columns)}")
    print("Excluded: Timestamp, Fault_Label")

    (
        train_scaled,
        validation_scaled,
        test_scaled,
        scaler
    ) = scale_datasets(
        train,
        validation,
        test,
        feature_columns
    )

    original_datasets = [
        train,
        validation,
        test
    ]

    scaled_datasets = [
        train_scaled,
        validation_scaled,
        test_scaled
    ]

    means, stds = verify_results(
        original_datasets,
        scaled_datasets,
        feature_columns,
        scaler
    )

    save_outputs(
        train_scaled,
        validation_scaled,
        test_scaled,
        scaler
    )

    generate_report(
        train,
        validation,
        test,
        feature_columns,
        scaler,
        means,
        stds
    )

    print("\nSCALING VERIFICATION")
    print("=" * 60)
    print(f"Features scaled: {len(feature_columns)}")
    print(f"Training rows: {len(train_scaled)}")
    print(f"Validation rows: {len(validation_scaled)}")
    print(f"Test rows: {len(test_scaled)}")
    print(f"Maximum absolute training mean: {np.max(np.abs(means)):.10f}")

    print("\nAll feature scaling checks passed.")
    print("No data leakage from validation or test sets.")


if __name__ == "__main__":
    main()


import numpy as np
import pandas as pd
from pathlib import Path

print("\nMARINE ENGINE FEATURE ENGINEERING")
print("=" * 55)

# --------------------------------------------------
# 1. LOAD VALIDATED DATASET
# --------------------------------------------------

INPUT_PATH = Path("data/processed/validated_dataset.csv")
OUTPUT_PATH = Path("data/processed/feature_engineered_dataset.csv")
REPORT_PATH = Path("reports/feature_engineering.txt")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "Validated dataset not found. Run preprocessing.py first."
    )

df = pd.read_csv(INPUT_PATH, parse_dates=["Timestamp"])

print("Dataset loaded:", df.shape)

required_columns = [
    "Timestamp", "Fault_Label",
    "Shaft_RPM", "Engine_Load", "Fuel_Flow",
    "Air_Pressure", "Ambient_Temp",
    "Oil_Temp", "Oil_Pressure",
    "Vibration_X", "Vibration_Y", "Vibration_Z",
    "Cylinder1_Pressure", "Cylinder2_Pressure",
    "Cylinder3_Pressure", "Cylinder4_Pressure",
    "Cylinder1_Exhaust_Temp", "Cylinder2_Exhaust_Temp",
    "Cylinder3_Exhaust_Temp", "Cylinder4_Exhaust_Temp"
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

if df["Timestamp"].isna().any():
    raise ValueError("Invalid timestamps detected.")

if df["Fault_Label"].isna().any():
    raise ValueError("Missing target labels detected.")

# Preserve chronological ordering
df = df.sort_values("Timestamp").reset_index(drop=True)

# Work on a separate feature dataset
features = df.copy()

# --------------------------------------------------
# 2. TIME-RELATED FEATURES
# --------------------------------------------------

print("\nGenerating time-related features...")

features["Elapsed_Seconds"] = (
    features["Timestamp"] - features["Timestamp"].iloc[0]
).dt.total_seconds()

features["Time_Difference_Seconds"] = (
    features["Timestamp"].diff().dt.total_seconds()
)

# First observation has no preceding timestamp
features["Time_Difference_Seconds"] = (
    features["Time_Difference_Seconds"].fillna(0)
)

# --------------------------------------------------
# 3. VIBRATION FEATURES
# --------------------------------------------------

print("Generating vibration features...")

vibration_columns = [
    "Vibration_X", "Vibration_Y", "Vibration_Z"
]

vibration_values = features[vibration_columns]

features["Vibration_Resultant"] = np.sqrt(
    (vibration_values ** 2).sum(axis=1)
)

features["Vibration_RMS"] = np.sqrt(
    (vibration_values ** 2).mean(axis=1)
)

features["Vibration_Axis_Mean"] = (
    vibration_values.mean(axis=1)
)

features["Vibration_Axis_Std"] = (
    vibration_values.std(axis=1)
)

features["Vibration_Max_Absolute"] = (
    vibration_values.abs().max(axis=1)
)

# --------------------------------------------------
# 4. CYLINDER PRESSURE FEATURES
# --------------------------------------------------

print("Generating cylinder pressure features...")

pressure_columns = [
    f"Cylinder{i}_Pressure" for i in range(1, 5)
]

pressure_values = features[pressure_columns]

features["Mean_Cylinder_Pressure"] = (
    pressure_values.mean(axis=1)
)

features["Std_Cylinder_Pressure"] = (
    pressure_values.std(axis=1)
)

features["Pressure_Range"] = (
    pressure_values.max(axis=1)
    - pressure_values.min(axis=1)
)

pressure_mean = features["Mean_Cylinder_Pressure"].replace(0, np.nan)

features["Pressure_CV"] = (
    features["Std_Cylinder_Pressure"]
    / pressure_mean.abs()
)

for i in range(1, 5):
    column = f"Cylinder{i}_Pressure"

    features[f"Cylinder{i}_Pressure_Deviation"] = (
        features[column] - features["Mean_Cylinder_Pressure"]
    )

    features[f"Cylinder{i}_Pressure_Relative_Deviation"] = (
        features[f"Cylinder{i}_Pressure_Deviation"]
        / pressure_mean.abs()
    )

# --------------------------------------------------
# 5. CYLINDER EXHAUST TEMPERATURE FEATURES
# --------------------------------------------------

print("Generating exhaust temperature features...")

temperature_columns = [
    f"Cylinder{i}_Exhaust_Temp" for i in range(1, 5)
]

temperature_values = features[temperature_columns]

features["Mean_Exhaust_Temp"] = (
    temperature_values.mean(axis=1)
)

features["Std_Exhaust_Temp"] = (
    temperature_values.std(axis=1)
)

features["Exhaust_Temp_Range"] = (
    temperature_values.max(axis=1)
    - temperature_values.min(axis=1)
)

temperature_mean = (
    features["Mean_Exhaust_Temp"].replace(0, np.nan)
)

features["Exhaust_Temp_CV"] = (
    features["Std_Exhaust_Temp"]
    / temperature_mean.abs()
)

for i in range(1, 5):
    column = f"Cylinder{i}_Exhaust_Temp"

    features[f"Cylinder{i}_Temp_Deviation"] = (
        features[column] - features["Mean_Exhaust_Temp"]
    )

    features[f"Cylinder{i}_Temp_Relative_Deviation"] = (
        features[f"Cylinder{i}_Temp_Deviation"]
        / temperature_mean.abs()
    )

# --------------------------------------------------
# 6. FEATURE VALIDATION
# --------------------------------------------------

print("\nValidating generated features...")

# Keep target separate from input features
target = features["Fault_Label"].copy()

feature_columns = [
    column for column in features.columns
    if column not in ["Timestamp", "Fault_Label"]
]

X = features[feature_columns].copy()

if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns):
    raise TypeError("Non-numeric feature detected.")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError(
        "NaN or infinite values detected. Investigate before proceeding."
    )

if len(X) != len(target):
    raise ValueError("Feature and target row counts do not match.")

# Final dataset: timestamp + engineered inputs + target
output = pd.concat(
    [
        features[["Timestamp"]],
        X,
        target.rename("Fault_Label")
    ],
    axis=1
)

# --------------------------------------------------
# 7. SAVE OUTPUTS
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

output.to_csv(OUTPUT_PATH, index=False)

report = [
    "MARINE ENGINE FEATURE ENGINEERING REPORT",
    "=" * 55,
    f"Original rows: {len(df)}",
    f"Original columns: {len(df.columns)}",
    f"Final rows: {len(output)}",
    f"Input feature count: {len(feature_columns)}",
    f"Target column: Fault_Label",
    "",
    "Generated feature groups:",
    "- Time-related features",
    "- Vibration features",
    "- Cylinder pressure features",
    "- Exhaust temperature features",
    "",
    f"Missing feature values: {int(X.isna().sum().sum())}",
    f"Infinite feature values: {int(np.isinf(X.to_numpy(dtype=float)).sum())}",
    f"Target classes: {sorted(target.unique().tolist())}",
    "",
    "Target excluded from all feature calculations: Yes",
    "Original sensor measurements preserved: Yes",
    f"Output file: {OUTPUT_PATH}"
]

REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

print("\nFEATURE ENGINEERING SUMMARY")
print("-" * 55)
print("Original dataset:", df.shape)
print("Final dataset:", output.shape)
print("Input feature count:", len(feature_columns))
print("Target classes:", sorted(target.unique()))
print("Missing feature values:", X.isna().sum().sum())
print("Output saved:", OUTPUT_PATH)
print("Report saved:", REPORT_PATH)

print("\nSTEP 3.3 COMPLETED SUCCESSFULLY!")

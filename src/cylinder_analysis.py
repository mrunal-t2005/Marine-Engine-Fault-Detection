
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "marine_engine_fault_dataset.csv"
)

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"

REPORT_PATH = PROJECT_ROOT / "reports"

FIGURE_PATH = REPORT_PATH / "figures"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CYLINDER SENSOR COLUMNS
# ==========================================

PRESSURE_COLUMNS = [
    "Cylinder1_Pressure",
    "Cylinder2_Pressure",
    "Cylinder3_Pressure",
    "Cylinder4_Pressure"
]

TEMPERATURE_COLUMNS = [
    "Cylinder1_Exhaust_Temp",
    "Cylinder2_Exhaust_Temp",
    "Cylinder3_Exhaust_Temp",
    "Cylinder4_Exhaust_Temp"
]


# ==========================================
# 3. LOAD DATASET
# ==========================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    return df


# ==========================================
# 4. CALCULATE CYLINDER BALANCE FEATURES
# ==========================================

def calculate_cylinder_features(df):

    result = df.copy()

    # --------------------------------------
    # A. Cylinder Pressure Analysis
    # --------------------------------------

    pressure_mean = result[PRESSURE_COLUMNS].mean(axis=1)

    result["Mean_Cylinder_Pressure"] = pressure_mean

    result["Pressure_Std"] = (
        result[PRESSURE_COLUMNS].std(axis=1, ddof=0)
    )

    result["Pressure_Range"] = (
        result[PRESSURE_COLUMNS].max(axis=1)
        - result[PRESSURE_COLUMNS].min(axis=1)
    )

    result["Pressure_Imbalance_CV"] = (
        result["Pressure_Std"]
        / pressure_mean.abs().replace(0, float("nan"))
    )

    for i, column in enumerate(PRESSURE_COLUMNS, start=1):

        result[f"Cylinder{i}_Pressure_Deviation"] = (
            result[column] - pressure_mean
        )

        result[f"Cylinder{i}_Pressure_Relative_Deviation"] = (
            (result[column] - pressure_mean)
            / pressure_mean.abs().replace(0, float("nan"))
        ) * 100

    pressure_deviations = result[
        [f"Cylinder{i}_Pressure_Deviation" for i in range(1, 5)]
    ]

    result["Max_Abs_Pressure_Deviation"] = (
        pressure_deviations.abs().max(axis=1)
    )

    result["Most_Deviating_Pressure_Cylinder"] = (
        pressure_deviations.abs().idxmax(axis=1)
        .str.extract(r"Cylinder(\d+)")
        .iloc[:, 0]
        .astype(int)
    )

    # --------------------------------------
    # B. Exhaust Temperature Analysis
    # --------------------------------------

    temperature_mean = result[TEMPERATURE_COLUMNS].mean(axis=1)

    result["Mean_Exhaust_Temperature"] = temperature_mean

    result["Temperature_Std"] = (
        result[TEMPERATURE_COLUMNS].std(axis=1, ddof=0)
    )

    result["Temperature_Range"] = (
        result[TEMPERATURE_COLUMNS].max(axis=1)
        - result[TEMPERATURE_COLUMNS].min(axis=1)
    )

    result["Temperature_Imbalance_CV"] = (
        result["Temperature_Std"]
        / temperature_mean.abs().replace(0, float("nan"))
    )

    for i, column in enumerate(TEMPERATURE_COLUMNS, start=1):

        result[f"Cylinder{i}_Temperature_Deviation"] = (
            result[column] - temperature_mean
        )

        result[f"Cylinder{i}_Temperature_Relative_Deviation"] = (
            (result[column] - temperature_mean)
            / temperature_mean.abs().replace(0, float("nan"))
        ) * 100

    temperature_deviations = result[
        [f"Cylinder{i}_Temperature_Deviation" for i in range(1, 5)]
    ]

    result["Max_Abs_Temperature_Deviation"] = (
        temperature_deviations.abs().max(axis=1)
    )

    result["Most_Deviating_Temperature_Cylinder"] = (
        temperature_deviations.abs().idxmax(axis=1)
        .str.extract(r"Cylinder(\d+)")
        .iloc[:, 0]
        .astype(int)
    )

    return result


# ==========================================
# 5. SUMMARIZE CYLINDER BEHAVIOUR BY FAULT
# ==========================================

def generate_fault_summary(df):

    summary = df.groupby("Fault_Label").agg(

        Observations=("Fault_Label", "size"),

        Mean_Pressure=("Mean_Cylinder_Pressure", "mean"),

        Mean_Pressure_Imbalance=("Pressure_Std", "mean"),

        Max_Pressure_Deviation=(
            "Max_Abs_Pressure_Deviation", "mean"
        ),

        Mean_Exhaust_Temperature=(
            "Mean_Exhaust_Temperature", "mean"
        ),

        Mean_Temperature_Imbalance=("Temperature_Std", "mean"),

        Max_Temperature_Deviation=(
            "Max_Abs_Temperature_Deviation", "mean"
        )

    ).round(4)

    return summary


# ==========================================
# 6. ANALYZE MOST DEVIATING CYLINDERS
# ==========================================

def generate_localization_summary(df):

    pressure_counts = pd.crosstab(
        df["Fault_Label"],
        df["Most_Deviating_Pressure_Cylinder"]
    )

    temperature_counts = pd.crosstab(
        df["Fault_Label"],
        df["Most_Deviating_Temperature_Cylinder"]
    )

    pressure_counts.columns = [
        f"Pressure_Cylinder_{column}"
        for column in pressure_counts.columns
    ]

    temperature_counts.columns = [
        f"Temperature_Cylinder_{column}"
        for column in temperature_counts.columns
    ]

    summary = pressure_counts.join(
        temperature_counts,
        how="outer"
    ).fillna(0).astype(int)

    return summary


# ==========================================
# 7. VISUALIZE PRESSURE IMBALANCE
# ==========================================

def plot_pressure_imbalance(df):

    columns = [
        f"Cylinder{i}_Pressure_Deviation"
        for i in range(1, 5)
    ]

    grouped = df.groupby("Fault_Label")[columns].mean()

    grouped.columns = [
        f"Cylinder {i}"
        for i in range(1, 5)
    ]

    ax = grouped.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title("Average Cylinder Pressure Deviation by Fault Class")
    ax.set_xlabel("Fault Label")
    ax.set_ylabel("Pressure Deviation from Four-Cylinder Mean")
    ax.axhline(0, linewidth=1, linestyle="--")
    ax.legend(title="Cylinder")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "cylinder_pressure_imbalance.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 8. VISUALIZE TEMPERATURE IMBALANCE
# ==========================================

def plot_temperature_imbalance(df):

    columns = [
        f"Cylinder{i}_Temperature_Deviation"
        for i in range(1, 5)
    ]

    grouped = df.groupby("Fault_Label")[columns].mean()

    grouped.columns = [
        f"Cylinder {i}"
        for i in range(1, 5)
    ]

    ax = grouped.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title("Average Cylinder Exhaust Temperature Deviation by Fault Class")
    ax.set_xlabel("Fault Label")
    ax.set_ylabel("Temperature Deviation from Four-Cylinder Mean")
    ax.axhline(0, linewidth=1, linestyle="--")
    ax.legend(title="Cylinder")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "cylinder_temperature_imbalance.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 9. MAIN EXECUTION
# ==========================================

def main():

    print("\nLoading marine engine dataset...")

    df = load_dataset()

    print("Dataset loaded successfully!")

    print("\nCalculating cylinder balance features...")

    featured_df = calculate_cylinder_features(df)

    print("Cylinder features calculated successfully!")

    # Save detailed features locally
    feature_path = (
        PROCESSED_PATH / "cylinder_balance_features.csv"
    )

    featured_df.to_csv(feature_path, index=False)

    # Generate fault summary
    fault_summary = generate_fault_summary(featured_df)

    fault_summary.to_csv(
        REPORT_PATH / "cylinder_fault_summary.csv"
    )

    # Generate localization evidence summary
    localization_summary = generate_localization_summary(
        featured_df
    )

    localization_summary.to_csv(
        REPORT_PATH / "cylinder_deviation_counts.csv"
    )

    # Generate figures
    plot_pressure_imbalance(featured_df)

    plot_temperature_imbalance(featured_df)

    print("\nCYLINDER FAULT ANALYSIS SUMMARY")
    print("=" * 65)

    print(fault_summary)

    print("\nMOST DEVIATING CYLINDER COUNTS")
    print("=" * 65)

    print(localization_summary)

    print("\nGenerated files:")
    print("- data/processed/cylinder_balance_features.csv")
    print("- reports/cylinder_fault_summary.csv")
    print("- reports/cylinder_deviation_counts.csv")
    print("- reports/figures/cylinder_pressure_imbalance.png")
    print("- reports/figures/cylinder_temperature_imbalance.png")

    print("\nCYLINDER ANALYSIS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

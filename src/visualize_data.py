
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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

FIGURE_PATH = PROJECT_ROOT / "reports" / "figures"

FIGURE_PATH.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    df = pd.read_csv(DATA_PATH)

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"]
    )

    return df


# ==========================================
# 3. FAULT DISTRIBUTION
# ==========================================

def plot_fault_distribution(df):

    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        x="Fault_Label",
        hue="Fault_Label",
        palette="viridis",
        legend=False
    )

    plt.title("Distribution of Marine Engine Fault Classes")
    plt.xlabel("Fault Label")
    plt.ylabel("Number of Observations")
    plt.xticks(range(8))

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "fault_distribution.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 4. SENSOR CORRELATION HEATMAP
# ==========================================

def plot_correlation_heatmap(df):

    numerical_data = df.select_dtypes(
        include="number"
    )

    correlation = numerical_data.corr()

    plt.figure(figsize=(16, 12))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Marine Engine Sensor Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "sensor_correlation.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 5. CYLINDER PRESSURE COMPARISON
# ==========================================

def plot_cylinder_pressure(df):

    pressure_columns = [
        "Cylinder1_Pressure",
        "Cylinder2_Pressure",
        "Cylinder3_Pressure",
        "Cylinder4_Pressure"
    ]

    pressure_data = df[
        ["Fault_Label"] + pressure_columns
    ].melt(
        id_vars="Fault_Label",
        var_name="Cylinder",
        value_name="Pressure"
    )

    plt.figure(figsize=(13, 7))

    sns.boxplot(
        data=pressure_data,
        x="Fault_Label",
        y="Pressure",
        hue="Cylinder"
    )

    plt.title("Cylinder Pressure Distribution Across Fault Classes")
    plt.xlabel("Fault Label")
    plt.ylabel("Cylinder Pressure")
    plt.legend(title="Cylinder")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "cylinder_pressure_by_fault.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 6. EXHAUST TEMPERATURE COMPARISON
# ==========================================

def plot_exhaust_temperature(df):

    temperature_columns = [
        "Cylinder1_Exhaust_Temp",
        "Cylinder2_Exhaust_Temp",
        "Cylinder3_Exhaust_Temp",
        "Cylinder4_Exhaust_Temp"
    ]

    temperature_data = df[
        ["Fault_Label"] + temperature_columns
    ].melt(
        id_vars="Fault_Label",
        var_name="Cylinder",
        value_name="Exhaust_Temperature"
    )

    plt.figure(figsize=(13, 7))

    sns.boxplot(
        data=temperature_data,
        x="Fault_Label",
        y="Exhaust_Temperature",
        hue="Cylinder"
    )

    plt.title("Exhaust Temperature Across Fault Classes")
    plt.xlabel("Fault Label")
    plt.ylabel("Exhaust Temperature")
    plt.legend(title="Cylinder")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "exhaust_temperature_by_fault.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 7. VIBRATION TIME-SERIES ANALYSIS
# ==========================================

def plot_vibration_timeseries(df):

    vibration_columns = [
        "Vibration_X",
        "Vibration_Y",
        "Vibration_Z"
    ]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 10),
        sharex=True
    )

    for axis, column in zip(
        axes,
        vibration_columns
    ):

        axis.plot(
            df["Timestamp"],
            df[column],
            linewidth=0.7
        )

        axis.set_title(column)
        axis.set_ylabel("Vibration")

    axes[-1].set_xlabel("Timestamp")

    fig.suptitle(
        "Marine Engine Vibration Time-Series Analysis",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "vibration_timeseries.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 8. MAIN EXECUTION
# ==========================================

def main():

    print("\nLoading marine engine dataset...")

    df = load_dataset()

    print("Dataset loaded successfully!")

    print("\nGenerating visualizations...")

    plot_fault_distribution(df)
    print("1. Fault distribution completed.")

    plot_correlation_heatmap(df)
    print("2. Sensor correlation completed.")

    plot_cylinder_pressure(df)
    print("3. Cylinder pressure analysis completed.")

    plot_exhaust_temperature(df)
    print("4. Exhaust temperature analysis completed.")

    plot_vibration_timeseries(df)
    print("5. Vibration analysis completed.")

    print("\nAll visualizations saved successfully!")

    print(f"Output directory: {FIGURE_PATH}")


if __name__ == "__main__":
    main()

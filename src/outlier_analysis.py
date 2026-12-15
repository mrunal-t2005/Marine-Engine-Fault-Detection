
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
    / "processed"
    / "validated_dataset.csv"
)

REPORT_PATH = PROJECT_ROOT / "reports"
FIGURE_PATH = REPORT_PATH / "figures"

REPORT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

TARGET = "Fault_Label"
TIMESTAMP = "Timestamp"


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Validated dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


# ==========================================
# 3. IDENTIFY SENSOR COLUMNS
# ==========================================

def get_sensor_columns(df):

    return [
        column
        for column in df.select_dtypes(include="number").columns
        if column != TARGET
    ]


# ==========================================
# 4. IQR OUTLIER DETECTION
# ==========================================

def detect_outliers(df):

    sensor_columns = get_sensor_columns(df)

    results = []

    for column in sensor_columns:

        q1 = df[column].quantile(0.25)

        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr

        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (
            (df[column] < lower_bound)
            | (df[column] > upper_bound)
        )

        results.append({

            "Sensor": column,

            "Q1": q1,

            "Q3": q3,

            "IQR": iqr,

            "Lower_Bound": lower_bound,

            "Upper_Bound": upper_bound,

            "Outlier_Count": int(outlier_mask.sum()),

            "Outlier_Percentage": (
                outlier_mask.mean() * 100
            )

        })

    return pd.DataFrame(results)


# ==========================================
# 5. CLASS-WISE OUTLIER INVESTIGATION
# ==========================================

def classwise_outlier_analysis(df):

    sensor_columns = get_sensor_columns(df)

    results = []

    for label, group in df.groupby(TARGET):

        for column in sensor_columns:

            q1 = group[column].quantile(0.25)

            q3 = group[column].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr

            upper = q3 + 1.5 * iqr

            count = (
                (group[column] < lower)
                | (group[column] > upper)
            ).sum()

            results.append({

                "Fault_Label": label,

                "Sensor": column,

                "Observations": len(group),

                "Outlier_Count": int(count),

                "Outlier_Percentage": (
                    count / len(group)
                ) * 100

            })

    return pd.DataFrame(results)


# ==========================================
# 6. VISUALIZE OUTLIER DISTRIBUTION
# ==========================================

def plot_outlier_counts(summary):

    plot_data = summary.sort_values(
        "Outlier_Percentage",
        ascending=False
    )

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=plot_data,
        x="Outlier_Percentage",
        y="Sensor"
    )

    plt.title(
        "Outlier Percentage Across Marine Engine Sensors"
    )

    plt.xlabel("Outlier Percentage (%)")

    plt.ylabel("Sensor Parameters")

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "sensor_outlier_distribution.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 7. SAVE REPORTS
# ==========================================

def save_reports(summary, classwise_summary):

    summary.to_csv(
        REPORT_PATH / "sensor_outlier_summary.csv",
        index=False
    )

    classwise_summary.to_csv(
        REPORT_PATH / "classwise_outlier_summary.csv",
        index=False
    )

    report_path = (
        REPORT_PATH / "outlier_analysis.txt"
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
            "OUTLIER INVESTIGATION REPORT\n"
        )

        file.write("\n" + "=" * 60 + "\n")

        file.write(
            "\nOVERALL SENSOR OUTLIER ANALYSIS\n\n"
        )

        file.write(
            summary.round(4).to_string(index=False)
        )

        file.write(
            "\n\nCLASS-WISE OUTLIER ANALYSIS\n\n"
        )

        file.write(
            classwise_summary.round(4).to_string(index=False)
        )

        file.write(
            "\n\nNote: Outliers have been identified, "
            "not removed."
        )


# ==========================================
# 8. MAIN EXECUTION
# ==========================================

def main():

    print("\nMARINE ENGINE OUTLIER INVESTIGATION")

    print("=" * 60)

    df = load_dataset()

    print("\nDataset loaded:", df.shape)

    print("\nDetecting sensor outliers...")

    summary = detect_outliers(df)

    print("\nOVERALL OUTLIER SUMMARY")

    print(
        summary[
            [
                "Sensor",
                "Outlier_Count",
                "Outlier_Percentage"
            ]
        ].round(3).to_string(index=False)
    )

    print("\nPerforming class-wise analysis...")

    classwise_summary = classwise_outlier_analysis(df)

    print("\nGenerating visualization...")

    plot_outlier_counts(summary)

    print("\nSaving reports...")

    save_reports(summary, classwise_summary)

    print("\nOUTLIER ANALYSIS COMPLETED!")

    print("\nGenerated files:")

    print("- reports/sensor_outlier_summary.csv")

    print("- reports/classwise_outlier_summary.csv")

    print("- reports/outlier_analysis.txt")

    print(
        "- reports/figures/sensor_outlier_distribution.png"
    )


if __name__ == "__main__":
    main()

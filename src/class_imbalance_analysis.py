
"""
Step 3.6: Class Imbalance Analysis
Marine Engine Fault Detection

Analyzes class distribution across chronological
training, validation and test datasets.

No resampling is performed in this step.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FILES = {
    "Training": DATA_DIR / "train_dataset.csv",
    "Validation": DATA_DIR / "validation_dataset.csv",
    "Test": DATA_DIR / "test_dataset.csv"
}

TARGET = "Fault_Label"


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

def load_datasets():

    print("\nMARINE ENGINE CLASS IMBALANCE ANALYSIS")
    print("=" * 65)

    datasets = {}

    for name, file_path in FILES.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        df = pd.read_csv(file_path)

        if TARGET not in df.columns:
            raise ValueError(
                f"{TARGET} missing from {name} dataset."
            )

        if df[TARGET].isna().any():
            raise ValueError(
                f"Missing target labels in {name} dataset."
            )

        datasets[name] = df

        print(f"{name}: {df.shape}")

    return datasets


# --------------------------------------------------
# 3. CLASS DISTRIBUTION
# --------------------------------------------------

def calculate_class_distribution(datasets):

    distribution_records = []

    for dataset_name, df in datasets.items():

        counts = df[TARGET].value_counts().sort_index()

        percentages = (
            counts / len(df) * 100
        )

        for class_label in counts.index:

            distribution_records.append({
                "Dataset": dataset_name,
                "Fault_Class": int(class_label),
                "Count": int(counts[class_label]),
                "Percentage": round(
                    percentages[class_label], 4
                )
            })

    distribution_df = pd.DataFrame(
        distribution_records
    )

    return distribution_df


# --------------------------------------------------
# 4. IMBALANCE METRICS
# --------------------------------------------------

def calculate_imbalance_metrics(datasets):

    records = []

    for dataset_name, df in datasets.items():

        counts = df[TARGET].value_counts()

        if len(counts) < 2:
            raise ValueError(
                f"{dataset_name} contains fewer than two classes."
            )

        majority_count = counts.max()
        minority_count = counts.min()

        imbalance_ratio = (
            majority_count / minority_count
        )

        class_mean = counts.mean()

        class_std = counts.std(ddof=0)

        coefficient_variation = (
            class_std / class_mean
            if class_mean != 0 else 0
        )

        records.append({
            "Dataset": dataset_name,
            "Number_of_Classes": len(counts),
            "Majority_Class_Count": int(majority_count),
            "Minority_Class_Count": int(minority_count),
            "Imbalance_Ratio": round(
                imbalance_ratio, 4
            ),
            "Class_Count_CV": round(
                coefficient_variation, 4
            )
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# 5. CLASS WEIGHT ANALYSIS
# --------------------------------------------------

def calculate_class_weights(datasets):

    records = []

    for dataset_name, df in datasets.items():

        counts = df[TARGET].value_counts().sort_index()

        total_samples = len(df)
        number_of_classes = len(counts)

        for class_label, count in counts.items():

            weight = (
                total_samples /
                (number_of_classes * count)
            )

            records.append({
                "Dataset": dataset_name,
                "Fault_Class": int(class_label),
                "Sample_Count": int(count),
                "Suggested_Class_Weight": round(
                    weight, 6
                )
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# 6. VISUALIZE CLASS DISTRIBUTION
# --------------------------------------------------

def generate_plot(distribution_df):

    import matplotlib.pyplot as plt

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pivot_df = distribution_df.pivot(
        index="Fault_Class",
        columns="Dataset",
        values="Count"
    )

    ax = pivot_df.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.8
    )

    ax.set_title(
        "Fault Class Distribution Across Dataset Splits"
    )

    ax.set_xlabel("Fault Class")
    ax.set_ylabel("Number of Observations")

    ax.set_xticklabels(
        [str(x) for x in pivot_df.index],
        rotation=0
    )

    ax.legend(title="Dataset")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_file = (
        FIGURE_DIR / "class_imbalance_distribution.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nDistribution plot saved: {output_file}")


# --------------------------------------------------
# 7. GENERATE REPORT
# --------------------------------------------------

def generate_report(
    distribution_df,
    metrics_df,
    weights_df
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    lines = [
        "MARINE ENGINE FAULT DETECTION",
        "CLASS IMBALANCE ANALYSIS REPORT",
        "=" * 65,
        "",
        "1. CLASS DISTRIBUTION",
        "-" * 45,
        distribution_df.to_string(index=False),
        "",
        "2. IMBALANCE METRICS",
        "-" * 45,
        metrics_df.to_string(index=False),
        "",
        "3. INVERSE-FREQUENCY CLASS WEIGHTS",
        "-" * 45,
        weights_df.to_string(index=False),
        "",
        "4. METHODOLOGICAL OBSERVATIONS",
        "-" * 45,
        "Class weights are calculated independently for each split.",
        "Training class weights are the only weights to consider",
        "for model fitting.",
        "Validation and test weights are reported for analysis only.",
        "",
        "No SMOTE, oversampling, undersampling or other resampling",
        "has been applied.",
        "",
        "The chronological train/validation/test split is preserved.",
        "",
        "Class weights are preliminary candidates and must be",
        "evaluated using validation performance.",
        "",
        "5. RECOMMENDATION",
        "-" * 45,
        "Compare an unweighted baseline against a training-weighted",
        "model in the modeling stage.",
        "Use macro F1-score and per-class recall alongside accuracy.",
        "Do not use test performance to select class weights."
    ]

    report_file = (
        REPORT_DIR / "class_imbalance_report.txt"
    )

    report_file.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"Report saved: {report_file}")


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    datasets = load_datasets()

    print("\nCLASS DISTRIBUTION")
    print("=" * 65)

    distribution_df = calculate_class_distribution(
        datasets
    )

    print(
        distribution_df.to_string(index=False)
    )

    print("\nIMBALANCE METRICS")
    print("=" * 65)

    metrics_df = calculate_imbalance_metrics(
        datasets
    )

    print(
        metrics_df.to_string(index=False)
    )

    print("\nSUGGESTED CLASS WEIGHTS")
    print("=" * 65)

    weights_df = calculate_class_weights(
        datasets
    )

    print(
        weights_df.to_string(index=False)
    )

    # Save structured analysis outputs
    distribution_df.to_csv(
        REPORT_DIR / "class_distribution.csv",
        index=False
    )

    metrics_df.to_csv(
        REPORT_DIR / "class_imbalance_metrics.csv",
        index=False
    )

    weights_df.to_csv(
        REPORT_DIR / "suggested_class_weights.csv",
        index=False
    )

    generate_plot(distribution_df)

    generate_report(
        distribution_df,
        metrics_df,
        weights_df
    )

    print("\nCLASS IMBALANCE ANALYSIS COMPLETED")
    print("=" * 65)
    print("No resampling was performed.")
    print("Chronological datasets remain unchanged.")


if __name__ == "__main__":
    main()

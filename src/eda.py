
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
REPORT_DIR = ROOT_DIR / "reports" / "eda"
FIGURE_DIR = ROOT_DIR / "reports" / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

DATASETS = {
    "Heart Disease": "heart.csv",
    "Diabetes": "diabetes.csv",
    "Breast Cancer": "breast_cancer.csv",
}


def load_dataset(filename):
    """Load a dataset from the raw data directory."""
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def analyze_dataset(name, df):
    """Generate descriptive statistics and data quality reports."""

    print(f"\n{'=' * 60}")
    print(f"EDA: {name}")
    print("=" * 60)

    print("\nDataset shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum())
    print("\nDuplicate records:", df.duplicated().sum())
    print("\nDescriptive statistics:\n", df.describe(include="all").T)

    print("\nTarget distribution:")
    print(df["target"].value_counts().sort_index())

    # Save descriptive statistics
    df.describe(include="all").T.to_csv(
        REPORT_DIR / f"{name.lower().replace(' ', '_')}_statistics.csv"
    )

    # Save missing-value report
    missing = df.isna().sum().rename("missing_count").to_frame()
    missing.to_csv(
        REPORT_DIR / f"{name.lower().replace(' ', '_')}_missing_values.csv"
    )

    # Save target distribution
    target_counts = df["target"].value_counts().sort_index()
    target_counts.to_csv(
        REPORT_DIR / f"{name.lower().replace(' ', '_')}_target_distribution.csv"
    )


def plot_target_distribution(name, df):
    """Visualize positive and negative target classes."""

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="target",
        hue="target",
        palette="Set2",
        legend=False,
    )

    plt.title(f"{name} - Target Distribution")
    plt.xlabel("Target (0 = Negative, 1 = Positive)")
    plt.ylabel("Number of records")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{name.lower().replace(' ', '_')}_target.png",
        dpi=300,
    )
    plt.close()


def plot_numeric_distributions(name, df):
    """Plot distributions of numerical features."""

    numeric = df.select_dtypes(include="number").drop(
        columns=["target"], errors="ignore"
    )

    for column in numeric.columns[:12]:

        plt.figure(figsize=(7, 4))

        sns.histplot(
            data=df,
            x=column,
            kde=True,
            color="steelblue",
        )

        plt.title(f"{name} - {column} Distribution")
        plt.tight_layout()

        filename = (
            f"{name.lower().replace(' ', '_')}_"
            f"{column}_distribution.png"
        )

        plt.savefig(FIGURE_DIR / filename, dpi=200)
        plt.close()


def plot_correlation(name, df):
    """Generate a correlation heatmap for numerical features."""

    numeric = df.select_dtypes(include="number")

    if numeric.shape[1] < 2:
        return

    correlation = numeric.corr()

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        annot=False,
        linewidths=0.3,
    )

    plt.title(f"{name} - Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{name.lower().replace(' ', '_')}_correlation.png",
        dpi=250,
    )
    plt.close()


def plot_categorical_features(name, df):
    """Plot categorical feature distributions."""

    categorical = df.select_dtypes(
        include=["object", "category", "bool" , "str"]
    )

    for column in categorical.columns:

        plt.figure(figsize=(8, 4))

        sns.countplot(
            data=df,
            x=column,
            hue=column,
            palette="Set2",
            legend=False,
        )

        plt.title(f"{name} - {column} Distribution")
        plt.xticks(rotation=30)
        plt.tight_layout()

        filename = (
            f"{name.lower().replace(' ', '_')}_"
            f"{column}_categorical.png"
        )

        plt.savefig(FIGURE_DIR / filename, dpi=200)
        plt.close()


def analyze_outliers(name, df):
    """Identify potential numerical outliers using the IQR method."""

    numeric = df.select_dtypes(include="number").drop(
        columns=["target"], errors="ignore"
    )

    results = []

    for column in numeric.columns:

        values = numeric[column].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = ((values < lower) | (values > upper)).sum()

        results.append({
            "feature": column,
            "lower_bound": lower,
            "upper_bound": upper,
            "potential_outliers": int(count),
        })

    report = pd.DataFrame(results)

    report.to_csv(
        REPORT_DIR / f"{name.lower().replace(' ', '_')}_outliers.csv",
        index=False,
    )

    print("\nPotential outliers:")
    print(report.to_string(index=False))

def run_eda():

    for name, filename in DATASETS.items():

        print(f"\nAnalyzing {filename}...")

        df = load_dataset(filename)

        analyze_dataset(name, df)
        analyze_outliers(name, df)
        plot_target_distribution(name, df)
        plot_numeric_distributions(name, df)
        plot_correlation(name, df)
        plot_categorical_features(name, df)

    print("\nEDA COMPLETED SUCCESSFULLY!")
    print(f"Reports saved in: {REPORT_DIR}")
    print(f"Figures saved in: {FIGURE_DIR}")


if __name__ == "__main__":
    run_eda()

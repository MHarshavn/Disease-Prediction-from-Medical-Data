
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def clean_columns(df):
    """Standardize feature names."""
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def prepare_target(target, disease):
    """Convert original dataset labels into binary targets."""

    if disease == "heart":
        numeric = pd.to_numeric(target, errors="coerce")
        return numeric.where(numeric.isna(), (numeric > 0).astype(int))

    if disease == "diabetes":
        labels = target.astype("string").str.strip().str.lower()
        return labels.map({"positive": 1, "negative": 0})

    if disease == "breast_cancer":
        labels = target.astype("string").str.strip().str.upper()
        return labels.map({"M": 1, "B": 0})

    raise ValueError(f"Unknown disease: {disease}")


def download_dataset(dataset_id, filename, disease):
    """Download, validate and save one UCI dataset."""

    print(f"\nDownloading {disease} dataset...")

    dataset = fetch_ucirepo(id=dataset_id)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    if X is None or y is None or X.empty or y.empty:
        raise ValueError(f"Empty dataset: {disease}")

    X = clean_columns(X)

    # Remove identifier columns, not clinical measurements.
    id_columns = [
        col for col in X.columns
        if col in ("id", "patient_id")
    ]
    X = X.drop(columns=id_columns, errors="ignore")

    # Convert common missing-value markers.
    X = X.replace(r"^\s*\?\s*$", pd.NA, regex=True)

    # Convert original labels into binary classes.
    target = prepare_target(y.iloc[:, 0], disease)

    # Align features and target, then remove missing labels.
    result = X.copy()
    result["target"] = target

    result = result.dropna(subset=["target"]).copy()
    result["target"] = result["target"].astype(int)

    # Verify binary classification labels.
    if not set(result["target"].unique()).issubset({0, 1}):
        raise ValueError(f"Invalid target labels: {disease}")

    if result["target"].nunique() != 2:
        raise ValueError(f"Expected two classes: {disease}")

    # Save CSV.
    output_path = RAW_DIR / filename
    result.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Records: {len(result)}")
    print(f"Features: {len(result.columns) - 1}")
    print(f"Missing feature values: {result.drop(columns='target').isna().sum().sum()}")
    print(f"Target distribution:\n{result['target'].value_counts().sort_index()}")

    return result


def main():

    datasets = [
        (45, "heart.csv", "heart"),
        (529, "diabetes.csv", "diabetes"),
        (17, "breast_cancer.csv", "breast_cancer"),
    ]

    for dataset_id, filename, disease in datasets:
        download_dataset(dataset_id, filename, disease)

    print("\nAll datasets downloaded and validated!")


if __name__ == "__main__":
    main()

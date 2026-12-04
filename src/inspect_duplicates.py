
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "diabetes.csv"
REPORT_DIR = ROOT / "reports" / "eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

feature_columns = [
    column for column in df.columns
    if column != "target"
]

print("=" * 55)
print("DIABETES DUPLICATE INVESTIGATION")
print("=" * 55)

# Exact duplicate rows, including target
exact_duplicates = df.duplicated().sum()

# Repeated feature combinations, excluding target
feature_duplicates = df.duplicated(
    subset=feature_columns
).sum()

# Find feature combinations associated with multiple labels
groups = (
    df.groupby(feature_columns, dropna=False)
    .agg(
        occurrences=("target", "size"),
        distinct_targets=("target", "nunique"),
        target_values=(
            "target",
            lambda x: ",".join(
                map(str, sorted(x.unique()))
            )
        ),
    )
    .reset_index()
)

repeated_groups = groups[groups["occurrences"] > 1]

conflicting_groups = repeated_groups[
    repeated_groups["distinct_targets"] > 1
]

print("\nTotal records:", len(df))
print("Exact duplicate rows:", exact_duplicates)
print("Repeated feature rows:", feature_duplicates)
print("Repeated feature groups:", len(repeated_groups))
print("Groups with conflicting targets:", len(conflicting_groups))

# Save detailed reports
repeated_groups.to_csv(
    REPORT_DIR / "diabetes_repeated_feature_groups.csv",
    index=False,
)

conflicting_groups.to_csv(
    REPORT_DIR / "diabetes_conflicting_target_groups.csv",
    index=False,
)

print("\nSample repeated feature groups:")
print(repeated_groups.head(10).to_string(index=False))

print("\nInvestigation reports saved successfully.")

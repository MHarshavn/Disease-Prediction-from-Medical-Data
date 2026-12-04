
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")

files = [
    "heart.csv",
    "diabetes.csv",
    "breast_cancer.csv",
]

for filename in files:

    path = DATA_DIR / filename

    print(f"\n{'=' * 45}")
    print(f"DATASET: {filename}")
    print("=" * 45)

    if not path.exists():
        print("ERROR: File not found")
        continue

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Target distribution:")
    print(df["target"].value_counts().sort_index())

    assert not df.empty
    assert "target" in df.columns
    assert df["target"].isin([0, 1]).all()
    assert df["target"].nunique() == 2

    print("Dataset validation: PASSED")

print("\nDATASET VERIFICATION COMPLETED")

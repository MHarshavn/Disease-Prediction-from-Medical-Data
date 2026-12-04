
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedGroupKFold


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"


DATASET_CONFIG = {
    "heart": {
        "filename": "heart.csv",
        "numeric": [
            "age",
            "trestbps",
            "chol",
            "thalach",
            "oldpeak",
        ],
        "categorical": [
            "sex",
            "cp",
            "fbs",
            "restecg",
            "exang",
            "slope",
            "ca",
            "thal",
        ],
    },

    "diabetes": {
        "filename": "diabetes.csv",
        "numeric": ["age"],
        "categorical": [
            "gender",
            "polyuria",
            "polydipsia",
            "sudden_weight_loss",
            "weakness",
            "polyphagia",
            "genital_thrush",
            "visual_blurring",
            "itching",
            "irritability",
            "delayed_healing",
            "partial_paresis",
            "muscle_stiffness",
            "alopecia",
            "obesity",
        ],
    },

    "breast_cancer": {
        "filename": "breast_cancer.csv",
        "numeric": [
            # All 30 diagnostic measurements are numerical.
            "radius1",
            "texture1",
            "perimeter1",
            "area1",
            "smoothness1",
            "compactness1",
            "concavity1",
            "concave_points1",
            "symmetry1",
            "fractal_dimension1",
            "radius2",
            "texture2",
            "perimeter2",
            "area2",
            "smoothness2",
            "compactness2",
            "concavity2",
            "concave_points2",
            "symmetry2",
            "fractal_dimension2",
            "radius3",
            "texture3",
            "perimeter3",
            "area3",
            "smoothness3",
            "compactness3",
            "concavity3",
            "concave_points3",
            "symmetry3",
            "fractal_dimension3",
        ],
        "categorical": [],
    },
}


def load_data(dataset_name):
    """Load features and target for a selected dataset."""

    if dataset_name not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    filename = DATASET_CONFIG[dataset_name]["filename"]
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    X = df.drop(columns=["target"])
    y = df["target"].astype(int)

    return X, y


def build_preprocessor(dataset_name, X):
    """Build dataset-specific preprocessing pipeline."""

    if dataset_name not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    config = DATASET_CONFIG[dataset_name]

    numeric_features = config["numeric"]
    categorical_features = config["categorical"]

    expected = set(numeric_features + categorical_features)

    if set(X.columns) != expected:
        raise ValueError(
            f"Feature mismatch for {dataset_name}. "
            f"Missing: {expected - set(X.columns)}. "
            f"Unexpected: {set(X.columns) - expected}."
        )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    transformers = [
        ("numeric", numeric_pipeline, numeric_features),
    ]

    if categorical_features:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return preprocessor


def split_data(dataset_name, X, y, test_size=0.20, random_state=42):
    """Split data without allowing repeated diabetes feature groups
    to cross the train/test boundary.
    """

    if dataset_name == "diabetes":

        # Identical feature rows receive the same group identifier.
        groups = pd.util.hash_pandas_object(
            X,
            index=False,
        )

        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=random_state,
        )

        train_indices, test_indices = next(
            splitter.split(X, y, groups=groups)
        )

        X_train = X.iloc[train_indices]
        X_test = X.iloc[test_indices]

        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        train_groups = set(groups.iloc[train_indices])
        test_groups = set(groups.iloc[test_indices])

        assert train_groups.isdisjoint(test_groups), (
            "Diabetes group leakage detected!"
        )

    else:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

    return X_train, X_test, y_train, y_test

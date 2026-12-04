
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import (
    load_data,
    build_preprocessor,
    split_data,
)


def test_all_datasets():

    datasets = ["heart", "diabetes", "breast_cancer"]

    for name in datasets:

        print(f"\nTesting: {name}")

        X, y = load_data(name)

        X_train, X_test, y_train, y_test = split_data(
            name, X, y
        )

        preprocessor = build_preprocessor(name, X_train)

        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        # Check dimensions
        assert X_train_processed.shape[0] == len(y_train)
        assert X_test_processed.shape[0] == len(y_test)

        # Check feature consistency
        assert X_train_processed.shape[1] == X_test_processed.shape[1]

        # Check missing values after preprocessing
        assert not np.isnan(X_train_processed).any()
        assert not np.isnan(X_test_processed).any()

        # Check binary labels
        assert set(y_train.unique()).issubset({0, 1})
        assert set(y_test.unique()).issubset({0, 1})

        print("Training records:", len(X_train))
        print("Testing records:", len(X_test))
        print("Processed features:", X_train_processed.shape[1])
        print("Preprocessing: PASSED")

    print("\nALL PREPROCESSING TESTS PASSED!")


if __name__ == "__main__":
    test_all_datasets()

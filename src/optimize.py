
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    StratifiedGroupKFold,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from xgboost import XGBClassifier

from preprocessing import (
    load_data,
    build_preprocessor,
    split_data,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
METRIC_DIR = ROOT_DIR / "reports" / "metrics"

RANDOM_STATE = 42
N_SPLITS = 5
N_ITER = 10

DATASETS = [
    "heart",
    "diabetes",
    "breast_cancer",
]


def get_model_and_parameters():
    """Return classifiers and their hyperparameter search spaces."""

    models = {
        "logistic_regression": (
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            {
                "classifier__C": [
                    0.01, 0.1, 1, 10, 100
                ],
            },
        ),

        "svm": (
            SVC(
                kernel="rbf",
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            {
                "classifier__C": [
                    0.1, 1, 10, 50, 100
                ],
                "classifier__gamma": [
                    "scale", "auto", 0.001, 0.01, 0.1, 1
                ],
            },
        ),

        "random_forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "classifier__n_estimators": [
                    200, 400, 600
                ],
                "classifier__max_depth": [
                    None, 5, 10, 20
                ],
                "classifier__min_samples_split": [
                    2, 5, 10
                ],
                "classifier__min_samples_leaf": [
                    1, 2, 4
                ],
                "classifier__max_features": [
                    "sqrt", "log2", None
                ],
            },
        ),

        "xgboost": (
            XGBClassifier(
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "classifier__n_estimators": [
                    100, 200, 300, 500
                ],
                "classifier__max_depth": [
                    2, 3, 4, 5
                ],
                "classifier__learning_rate": [
                    0.01, 0.03, 0.05, 0.1
                ],
                "classifier__subsample": [
                    0.7, 0.8, 1.0
                ],
                "classifier__colsample_bytree": [
                    0.7, 0.8, 1.0
                ],
                "classifier__min_child_weight": [
                    1, 3, 5
                ],
                "classifier__reg_lambda": [
                    1, 5, 10
                ],
            },
        ),
    }

    return models


def get_positive_scores(model, X):
    """Return probabilities or decision scores for the positive class."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)


def optimize_model(dataset_name, model_name, classifier,
                   parameters, X_train, y_train,
                   X_test, y_test, cv, groups):

    print("\n" + "-" * 65)
    print(f"Optimizing: {dataset_name} - {model_name}")
    print("-" * 65)

    pipeline = Pipeline([
        (
            "preprocessor",
            build_preprocessor(dataset_name, X_train),
        ),
        ("classifier", classifier),
    ])

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv,
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        return_train_score=True,
        error_score="raise",
    )

    # Diabetes receives group IDs to prevent group leakage.
    # Other datasets use ordinary stratified cross-validation.
    if groups is not None:
        search.fit(X_train, y_train, groups=groups)
    else:
        search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # Evaluate the selected model on the held-out test partition.
    predictions = best_model.predict(X_test)
    scores = get_positive_scores(best_model, X_test)

    metrics = {
        "dataset": dataset_name,
        "model": model_name,
        "best_cv_roc_auc": search.best_score_,
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "test_recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "test_f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "test_roc_auc": roc_auc_score(y_test, scores),
        "test_average_precision": average_precision_score(
            y_test, scores
        ),
    }

    # Save optimized model separately from baseline model.
    model_path = MODEL_DIR / (
        f"{dataset_name}_{model_name}_optimized.joblib"
    )

    joblib.dump(best_model, model_path)

    # Save all search combinations and their CV results.
    search_results = pd.DataFrame(search.cv_results_)

    search_results.to_csv(
        METRIC_DIR / (
            f"{dataset_name}_{model_name}_search_results.csv"
        ),
        index=False,
    )

    print("\nBest parameters:")
    print(search.best_params_)

    print(f"\nBest CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Test precision: {metrics['test_precision']:.4f}")
    print(f"Test recall: {metrics['test_recall']:.4f}")
    print(f"Test F1-score: {metrics['test_f1_score']:.4f}")
    print(f"Test ROC-AUC: {metrics['test_roc_auc']:.4f}")

    return metrics, search.best_params_


def optimize_dataset(dataset_name):

    print("\n" + "=" * 70)
    print(f"HYPERPARAMETER OPTIMIZATION: {dataset_name.upper()}")
    print("=" * 70)

    X, y = load_data(dataset_name)

    X_train, X_test, y_train, y_test = split_data(
        dataset_name,
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    # Select the appropriate cross-validation strategy.
    if dataset_name == "diabetes":

        groups = pd.util.hash_pandas_object(
            X_train,
            index=False,
        ).to_numpy()

        cv = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

    else:

        groups = None

        cv = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

    all_metrics = []
    all_best_parameters = {}

    models = get_model_and_parameters()

    for model_name, (classifier, parameters) in models.items():

        metrics, best_parameters = optimize_model(
            dataset_name,
            model_name,
            classifier,
            parameters,
            X_train,
            y_train,
            X_test,
            y_test,
            cv,
            groups,
        )

        all_metrics.append(metrics)

        all_best_parameters[model_name] = best_parameters

    return all_metrics, all_best_parameters


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    final_metrics = []
    final_parameters = {}

    for dataset_name in DATASETS:

        metrics, parameters = optimize_dataset(dataset_name)

        final_metrics.extend(metrics)

        final_parameters[dataset_name] = parameters

    results_df = pd.DataFrame(final_metrics)

    results_df.to_csv(
        METRIC_DIR / "optimized_model_results.csv",
        index=False,
    )

    with open(
        METRIC_DIR / "optimized_best_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_parameters,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("HYPERPARAMETER OPTIMIZATION COMPLETED")
    print("=" * 70)

    print(
        results_df.to_string(index=False)
    )


if __name__ == "__main__":
    main()

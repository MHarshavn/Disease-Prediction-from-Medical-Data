
from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold,
    cross_validate,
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
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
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
FIGURE_DIR = ROOT_DIR / "reports" / "figures"

for directory in [MODEL_DIR, METRIC_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5


def get_models(dataset_name):
    """Return the four classification algorithms."""

    if dataset_name == "diabetes":
        svm_model = SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    else:
        svm_model = CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                C=1.0,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            method="sigmoid",
            ensemble=False,
        )

    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "svm": svm_model,

        "random_forest": RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

def evaluate_model(model, X_test, y_test):
    """Calculate classification metrics."""

    predictions = model.predict(X_test)
    scores = get_positive_scores(model, X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, scores),
    }

def get_positive_scores(model, X):
    """Return positive-class probabilities or decision scores."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)


def save_evaluation_plots(
    dataset_name,
    model_name,
    model,
    X_test,
    y_test,
):
    """Save confusion matrix and ROC curve."""

    predictions = model.predict(X_test)
    scores = get_positive_scores(model, X_test)

    prefix = f"{dataset_name}_{model_name}"

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(
            y_test, predictions
        ),
        display_labels=["Negative", "Positive"],
    ).plot(ax=ax, cmap="Blues", colorbar=False)

    ax.set_title(f"{dataset_name} - {model_name}")
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{prefix}_confusion_matrix.png",
        dpi=200,
    )
    plt.close(fig)

    # ROC curve
    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        y_test,
        scores,
        ax=ax,
        name=model_name,
    )

    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_title(f"{dataset_name} - ROC Curve")
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{prefix}_roc_curve.png",
        dpi=200,
    )
    plt.close(fig)


def train_dataset(dataset_name):
    """Train and evaluate all four models for one dataset."""

    print("\n" + "=" * 65)
    print(f"TRAINING DATASET: {dataset_name.upper()}")
    print("=" * 65)

    X, y = load_data(dataset_name)

    X_train, X_test, y_train, y_test = split_data(
        dataset_name,
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    # Select cross-validation strategy.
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

    results = []
    trained_models = {}

    for model_name, classifier in get_models(dataset_name).items():

        print(f"\nTraining: {model_name}")

        pipeline = Pipeline([
            (
                "preprocessor",
                build_preprocessor(dataset_name, X_train),
            ),
            ("classifier", clone(classifier)),
        ])

        # Cross-validation only on the training partition.
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            groups=groups,
            scoring="roc_auc",
            n_jobs=1,
            error_score="raise",
        )

        cv_mean = cv_results["test_score"].mean()
        cv_std = cv_results["test_score"].std()

        # Fit on the complete training partition.
        pipeline.fit(X_train, y_train)

        # Evaluate on held-out test partition.
        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test,
        )

        metrics["dataset"] = dataset_name
        metrics["model"] = model_name
        metrics["cv_roc_auc_mean"] = cv_mean
        metrics["cv_roc_auc_std"] = cv_std

        results.append(metrics)

        trained_models[model_name] = {
            "pipeline": pipeline,
            "cv_roc_auc_mean": cv_mean,
        }

        # Save individual model.
        model_path = MODEL_DIR / (
            f"{dataset_name}_{model_name}.joblib"
        )

        joblib.dump(pipeline, model_path)

        # Save evaluation visualizations.
        save_evaluation_plots(
            dataset_name,
            model_name,
            pipeline,
            X_test,
            y_test,
        )

        print(f"CV ROC-AUC: {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"Test accuracy: {metrics['accuracy']:.4f}")
        print(f"Test precision: {metrics['precision']:.4f}")
        print(f"Test recall: {metrics['recall']:.4f}")
        print(f"Test F1: {metrics['f1_score']:.4f}")
        print(f"Test ROC-AUC: {metrics['roc_auc']:.4f}")

    # Compare using training-only CV performance.
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="cv_roc_auc_mean",
        ascending=False,
    )

    results_df.to_csv(
        METRIC_DIR / f"{dataset_name}_model_comparison.csv",
        index=False,
    )

    # Select best model using CV, not test performance.
    best_name = results_df.iloc[0]["model"]
    best_pipeline = trained_models[best_name]["pipeline"]

    joblib.dump(
        best_pipeline,
        MODEL_DIR / f"{dataset_name}_best_model.joblib",
    )

    print("\nBEST MODEL:", best_name)
    print(
        "Cross-validation ROC-AUC:",
        f"{results_df.iloc[0]['cv_roc_auc_mean']:.4f}",
    )

    return results_df


def main():

    all_results = []

    datasets = [
        "heart",
        "diabetes",
        "breast_cancer",
    ]

    for dataset_name in datasets:

        result = train_dataset(dataset_name)
        all_results.append(result)

    final_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    final_results.to_csv(
        METRIC_DIR / "all_model_results.csv",
        index=False,
    )

    # Save a reproducible summary of the experiment.
    metadata = {
        "random_state": RANDOM_STATE,
        "cross_validation_folds": N_SPLITS,
        "selection_metric": "cv_roc_auc_mean",
        "test_size": 0.20,
        "models_per_dataset": 4,
        "datasets": [
            "heart",
            "diabetes",
            "breast_cancer",
        ],
    }

    with open(
        METRIC_DIR / "training_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 65)
    print("ALL MODEL TRAINING COMPLETED")
    print("=" * 65)

    print(
        final_results[
            [
                "dataset",
                "model",
                "cv_roc_auc_mean",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

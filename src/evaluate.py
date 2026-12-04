
from pathlib import Path

import json
import joblib
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from preprocessing import load_data, split_data


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
METRIC_DIR = ROOT_DIR / "reports" / "metrics"
FIGURE_DIR = ROOT_DIR / "reports" / "figures"

RANDOM_STATE = 42

DATASETS = [
    "heart",
    "diabetes",
    "breast_cancer",
]

MODELS = [
    "logistic_regression",
    "svm",
    "random_forest",
    "xgboost",
]


def get_positive_scores(model, X):
    """Return probabilities or decision scores for the positive class."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)


def evaluate_saved_model(dataset_name, model_name):
    """Evaluate one saved model on the reproducible test split."""

    print(f"\nEvaluating {dataset_name} - {model_name}")

    X, y = load_data(dataset_name)

    _, X_test, _, y_test = split_data(
        dataset_name,
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    model_path = MODEL_DIR / f"{dataset_name}_{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = joblib.load(model_path)

    predictions = model.predict(X_test)
    scores = get_positive_scores(model, X_test)

    metrics = {
        "dataset": dataset_name,
        "model": model_name,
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
        "average_precision": average_precision_score(
            y_test, scores
        ),
    }

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        target_names=["Negative", "Positive"],
        zero_division=0,
        output_dict=True,
    )

    report_path = METRIC_DIR / (
        f"{dataset_name}_{model_name}_classification_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(
            y_test, predictions
        ),
        display_labels=["Negative", "Positive"],
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(f"{dataset_name} - {model_name}")
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / (
            f"{dataset_name}_{model_name}_evaluation_confusion_matrix.png"
        ),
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
    ax.set_title(f"{dataset_name} - {model_name} ROC Curve")
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / (
            f"{dataset_name}_{model_name}_evaluation_roc_curve.png"
        ),
        dpi=200,
    )

    plt.close(fig)

    # Precision-Recall curve
    fig, ax = plt.subplots(figsize=(6, 5))

    PrecisionRecallDisplay.from_predictions(
        y_test,
        scores,
        ax=ax,
        name=model_name,
    )

    ax.set_title(
        f"{dataset_name} - {model_name} Precision-Recall Curve"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / (
            f"{dataset_name}_{model_name}_precision_recall_curve.png"
        ),
        dpi=200,
    )

    plt.close(fig)

    # False positive and false negative analysis
    cm = confusion_matrix(y_test, predictions)

    tn, fp, fn, tp = cm.ravel()

    metrics["true_negative"] = int(tn)
    metrics["false_positive"] = int(fp)
    metrics["false_negative"] = int(fn)
    metrics["true_positive"] = int(tp)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-score: {metrics['f1_score']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"Average precision: {metrics['average_precision']:.4f}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")

    return metrics


def main():

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for dataset_name in DATASETS:

        print("\n" + "=" * 65)
        print(f"INDEPENDENT EVALUATION: {dataset_name.upper()}")
        print("=" * 65)

        for model_name in MODELS:

            metrics = evaluate_saved_model(
                dataset_name,
                model_name,
            )

            all_results.append(metrics)

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        METRIC_DIR / "independent_evaluation_results.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("INDEPENDENT EVALUATION COMPLETED")
    print("=" * 65)

    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()

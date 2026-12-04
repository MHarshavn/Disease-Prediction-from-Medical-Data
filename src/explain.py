
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from preprocessing import load_data, split_data


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"

SHAP_DIR = ROOT_DIR / "reports" / "shap"
FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "shap"

RANDOM_STATE = 42

# Best optimized models selected using training CV ROC-AUC.
BEST_MODELS = {
    "heart": "logistic_regression",
    "diabetes": "svm",
    "breast_cancer": "svm",
}

BACKGROUND_SIZE = 20
EXPLAIN_SIZE = 30
NSAMPLES = 100


def get_model_path(dataset_name, model_name):
    return MODEL_DIR / (
        f"{dataset_name}_{model_name}_optimized.joblib"
    )


def get_prediction_function(model, feature_names):
    """Return the model output SHAP should explain."""

    if hasattr(model, "predict_proba"):
        def predict_function(data):
            frame = pd.DataFrame(
                data,
                columns=feature_names,
            )
            return model.predict_proba(frame)[:, 1]

        output_type = "positive_class_probability"

    else:
        def predict_function(data):
            frame = pd.DataFrame(
                data,
                columns=feature_names,
            )
            return model.decision_function(frame)

        output_type = "decision_score"

    return predict_function, output_type


def normalize_shap_values(values):
    """Convert SHAP output to a two-dimensional array."""

    if isinstance(values, list):
        values = values[0]

    values = np.asarray(values)

    if values.ndim == 3:
        values = values[:, :, 0]

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    return values


def explain_dataset(dataset_name, model_name):

    print("\n" + "=" * 65)
    print(f"SHAP EXPLAINABILITY: {dataset_name.upper()}")
    print("=" * 65)

    model_path = get_model_path(
        dataset_name,
        model_name,
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    # Load the optimized pipeline.
    model = joblib.load(model_path)

    # Use the training partition for SHAP background
    # and explanation samples.
    X, y = load_data(dataset_name)

    X_train, _, _, _ = split_data(
        dataset_name,
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    # Select background rows.
    background = X_train.sample(
        n=min(BACKGROUND_SIZE, len(X_train)),
        random_state=RANDOM_STATE,
    )

    # Select separate rows to explain.
    remaining = X_train.drop(
        index=background.index
    )

    X_explain = remaining.sample(
        n=min(EXPLAIN_SIZE, len(remaining)),
        random_state=RANDOM_STATE,
    )

    feature_names = list(X_train.columns)

    predict_function, output_type = (
        get_prediction_function(
            model,
            feature_names,
        )
    )

    print(f"Model: {model_name}")
    print(f"Output explained: {output_type}")
    print(f"Background samples: {len(background)}")
    print(f"Samples explained: {len(X_explain)}")
    print(f"Input features: {len(feature_names)}")

    # Kernel SHAP explains the complete pipeline,
    # including preprocessing.
    explainer = shap.KernelExplainer(
        predict_function,
        background,
    )

    print("\nCalculating SHAP values...")

    raw_values = explainer.shap_values(
        X_explain,
        nsamples=NSAMPLES,
    )

    shap_values = normalize_shap_values(
        raw_values
    )

    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    # Create output directories.
    dataset_shap_dir = SHAP_DIR / dataset_name
    dataset_figure_dir = FIGURE_DIR / dataset_name

    dataset_shap_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_figure_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Global feature importance.
    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": np.abs(
            shap_values
        ).mean(axis=0),
    })

    importance = importance.sort_values(
        by="mean_absolute_shap",
        ascending=False,
    )

    importance.to_csv(
        dataset_shap_dir / "feature_importance.csv",
        index=False,
    )

    # 2. SHAP bar summary plot.
    plt.figure()

    shap.summary_plot(
        shap_values,
        X_explain,
        plot_type="bar",
        show=False,
        max_display=20,
    )

    plt.title(
        f"{dataset_name} - SHAP Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        dataset_figure_dir / "shap_bar_summary.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # 3. SHAP beeswarm summary plot.
    plt.figure()

    shap.summary_plot(
        shap_values,
        X_explain,
        show=False,
        max_display=20,
    )

    plt.title(
        f"{dataset_name} - SHAP Summary"
    )

    plt.tight_layout()

    plt.savefig(
        dataset_figure_dir / "shap_beeswarm_summary.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # 4. Individual prediction explanation.
    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=base_value,
        data=X_explain.iloc[0].to_numpy(),
        feature_names=feature_names,
    )

    plt.figure()

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False,
    )

    plt.title(
        f"{dataset_name} - Individual SHAP Explanation"
    )

    plt.tight_layout()

    plt.savefig(
        dataset_figure_dir / "shap_waterfall.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # Save the first explained sample and its SHAP values.
    individual_results = pd.DataFrame({
        "feature": feature_names,
        "feature_value": X_explain.iloc[0].to_numpy(),
        "shap_value": shap_values[0],
    })

    individual_results.to_csv(
        dataset_shap_dir / "individual_explanation.csv",
        index=False,
    )

    print("\nTop 10 important features:")

    print(
        importance.head(10).to_string(index=False)
    )

    print("\nSaved SHAP outputs:")
    print(dataset_shap_dir)
    print(dataset_figure_dir)


def main():

    for dataset_name, model_name in BEST_MODELS.items():

        explain_dataset(
            dataset_name,
            model_name,
        )

    print("\n" + "=" * 65)
    print("SHAP EXPLAINABILITY COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()


import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path
import sqlite3

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT_DIR = Path(__file__).resolve().parent
from datetime import datetime

# --------------------------------------------------
# PERSISTENT PREDICTION HISTORY - SQLITE
# --------------------------------------------------

DATABASE_PATH = ROOT_DIR / "data" / "prediction_history.db"


def initialize_prediction_database():
    """Create the prediction history database and table."""

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date_time TEXT NOT NULL,
                disease TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                input_values TEXT NOT NULL
            )
        """)

        connection.commit()


def save_prediction_history(
    disease,
    prediction,
    input_data
):
    """Save a prediction permanently in SQLite."""

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            INSERT INTO prediction_history (
                date_time,
                disease,
                predicted_class,
                input_values
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                disease,
                prediction,
                str(input_data)
            )
        )

        connection.commit()


def get_prediction_history():
    """Retrieve all saved prediction records."""

    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.execute(
            """
            SELECT
                id,
                date_time,
                disease,
                predicted_class,
                input_values
            FROM prediction_history
            ORDER BY id DESC
            """
        )

        columns = [
            "ID",
            "Date and Time",
            "Disease",
            "Predicted Class",
            "Input Values"
        ]

        records = cursor.fetchall()

    return pd.DataFrame(records, columns=columns)


def clear_prediction_history():
    """Delete all saved prediction records."""

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            "DELETE FROM prediction_history"
        )

        connection.commit()


# Initialize database when the dashboard starts.
initialize_prediction_database()

   
@st.cache_resource
def load_heart_model():
    model_path = ROOT_DIR / "models" / "heart_logistic_regression_optimized.joblib"
    return joblib.load(model_path)


@st.cache_data
def load_heart_data():
    data_path = ROOT_DIR / "data" / "raw" / "heart.csv"
    return pd.read_csv(data_path)

@st.cache_resource
def load_diabetes_model():
    model_path = ROOT_DIR / "models" / "diabetes_svm_optimized.joblib"
    return joblib.load(model_path)


@st.cache_data
def load_diabetes_data():
    data_path = ROOT_DIR / "data" / "raw" / "diabetes.csv"
    return pd.read_csv(data_path)

@st.cache_resource
def load_breast_cancer_model():
    model_path = ROOT_DIR / "models" / "breast_cancer_svm_optimized.joblib"
    return joblib.load(model_path)


@st.cache_data
def load_breast_cancer_data():
    data_path = ROOT_DIR / "data" / "raw" / "breast_cancer.csv"
    return pd.read_csv(data_path)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🏥 Disease Prediction")
st.sidebar.caption("Machine Learning Based Health Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Heart Disease Prediction",
        "Diabetes Prediction",
        "Breast Cancer Prediction",
        "Prediction History",
        "Model Performance",
        "Explainable AI (SHAP)"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Educational and research project. "
    "Not intended for clinical diagnosis or treatment."
)

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.title("Disease Prediction from Medical Data")
    st.subheader("An Explainable Machine Learning Approach")

    st.markdown(
        """
        This project uses machine learning algorithms to explore
        patterns in three medical datasets and generate research
        predictions.

        ### Project Objectives

        - Develop machine learning models for disease prediction.
        - Compare Logistic Regression, SVM, Random Forest and XGBoost.
        - Optimize model hyperparameters.
        - Evaluate models using classification metrics.
        - Explain model behavior using SHAP.
        - Provide an interactive dashboard using Streamlit.
        """
    )

    st.divider()

    st.subheader("Available Datasets")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Heart Disease", "303", "Records")
        st.caption("13 input features")

    with col2:
        st.metric("Diabetes", "520", "Records")
        st.caption("16 input features")

    with col3:
        st.metric("Breast Cancer", "569", "Records")
        st.caption("30 input features")

    st.divider()

    st.subheader("Machine Learning Algorithms")

    st.write(
        "Logistic Regression | Support Vector Machine (SVM) | "
        "Random Forest | XGBoost"
    )

    st.subheader("Project Workflow")

    st.write(
        "Data Collection → Exploratory Data Analysis → "
        "Preprocessing → Model Training → Evaluation → "
        "Hyperparameter Optimization → SHAP Explainability"
    )

    st.success("Phase 7: Interactive Dashboard Development")

# --------------------------------------------------
# PLACEHOLDER PAGES
# --------------------------------------------------



elif page == "Heart Disease Prediction":

    st.title("❤️ Heart Disease Prediction")
    st.write(
        "Enter the medical attributes below to generate a "
        "machine learning prediction."
    )

    st.warning(
        "This tool is for educational and research purposes only. "
        "It is not a medical diagnosis."
    )

    try:
        model = load_heart_model()
        heart_data = load_heart_data()

        # Keep the exact feature order used by the dataset.
        feature_columns = [
            "age", "sex", "cp", "trestbps", "chol",
            "fbs", "restecg", "thalach", "exang",
            "oldpeak", "slope", "ca", "thal"
        ]

        numeric_columns = [
            "age", "trestbps", "chol", "thalach", "oldpeak"
        ]

        categorical_columns = [
            "sex", "cp", "fbs", "restecg",
            "exang", "slope", "ca", "thal"
        ]

        st.subheader("Enter Patient Information")

        input_data = {}

        with st.form("heart_prediction_form"):

            st.markdown("#### Numerical Features")

            col1, col2 = st.columns(2)

            for index, feature in enumerate(numeric_columns):
                column = col1 if index % 2 == 0 else col2

                with column:
                    minimum = float(heart_data[feature].min())
                    maximum = float(heart_data[feature].max())
                    default = float(heart_data[feature].median())

                    step = 0.1 if feature == "oldpeak" else 1.0

                    input_data[feature] = st.number_input(
                        feature.upper(),
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=step
                    )

            st.divider()
            st.markdown("#### Categorical Features")

            col1, col2 = st.columns(2)

            for index, feature in enumerate(categorical_columns):
                column = col1 if index % 2 == 0 else col2

                with column:
                    options = sorted(
                        heart_data[feature].dropna().unique().tolist()
                    )

                    input_data[feature] = st.selectbox(
                        feature.upper(),
                        options=options,
                        help=f"Select a value from the dataset categories for {feature}."
                    )

            submitted = st.form_submit_button(
                "Predict Heart Disease",
                use_container_width=True
            )

        if submitted:

            # Reorder inputs to match the original training features.
            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            prediction = int(model.predict(input_df)[0])
            save_prediction_history(
                disease="Heart Disease",
                prediction="Positive" if prediction == 1 else "Negative",
                input_data=input_data
            )

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:
                st.error(
                    "The model predicts the presence of heart disease."
                )
            else:
                st.success(
                    "The model predicts the absence of heart disease."
                )

            # Logistic Regression supports predict_proba.
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                positive_probability = float(probabilities[1])

                st.metric(
                    "Model-estimated positive-class probability",
                    f"{positive_probability:.2%}"
                )

                st.caption(
                    "This is a model output, not a clinical risk estimate."
                )

            st.info(
                "This prediction is generated by a machine learning "
                "model and must not be used to make medical decisions."
            )

    except FileNotFoundError as error:
        st.error(f"Required model or dataset file not found: {error}")

    except Exception as error:
        st.error(f"An error occurred during prediction: {error}")



elif page == "Diabetes Prediction":

    st.title("🩸 Diabetes Prediction")

    st.write(
        "Enter the requested attributes to generate a "
        "machine learning prediction."
    )

    st.warning(
        "This tool is for educational and research purposes only. "
        "It is not a medical diagnosis."
    )

    try:
        model = load_diabetes_model()
        diabetes_data = load_diabetes_data()

        feature_columns = [
            "age",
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
            "obesity"
        ]

        categorical_columns = [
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
            "obesity"
        ]

        st.subheader("Enter Patient Information")

        input_data = {}

        with st.form("diabetes_prediction_form"):

            st.markdown("#### Numerical Feature")

            age_min = int(diabetes_data["age"].min())
            age_max = int(diabetes_data["age"].max())
            age_default = int(diabetes_data["age"].median())

            input_data["age"] = st.number_input(
                "AGE",
                min_value=age_min,
                max_value=age_max,
                value=age_default,
                step=1
            )

            st.divider()
            st.markdown("#### Categorical Features")

            col1, col2 = st.columns(2)

            for index, feature in enumerate(categorical_columns):

                column = col1 if index % 2 == 0 else col2

                with column:

                    options = sorted(
                        diabetes_data[feature].dropna().unique().tolist()
                    )

                    input_data[feature] = st.selectbox(
                        feature.replace("_", " ").upper(),
                        options=options
                    )

            submitted = st.form_submit_button(
                "Predict Diabetes",
                use_container_width=True
            )

        if submitted:

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            prediction = int(model.predict(input_df)[0])
            save_prediction_history(
                disease="Diabetes",
                prediction="Positive" if prediction == 1 else "Negative",
                input_data=input_data
            )

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:
                st.error(
                    "The model predicts a positive diabetes classification."
                )
            else:
                st.success(
                    "The model predicts a negative diabetes classification."
                )

            # The selected SVM uses decision_function,
            # not predict_proba. Do not label this as probability.
            if hasattr(model, "decision_function"):

                decision_score = float(
                    model.decision_function(input_df)[0]
                )

                st.metric(
                    "SVM Decision Score",
                    f"{decision_score:.4f}"
                )

                st.caption(
                    "This is the model's decision score, not a probability "
                    "or a measure of clinical risk."
                )

            st.info(
                "This prediction is generated by a machine learning "
                "model and must not be used for medical decisions."
            )

    except FileNotFoundError as error:
        st.error(f"Required model or dataset file not found: {error}")

    except Exception as error:
        st.error(f"An error occurred during prediction: {error}")



elif page == "Breast Cancer Prediction":

    st.title("🎗️ Breast Cancer Prediction")

    st.write(
        "Enter the 30 numerical features to generate a "
        "machine learning classification."
    )

    st.warning(
        "Educational and research use only. "
        "This system is not a diagnostic tool."
    )

    try:
        model = load_breast_cancer_model()
        cancer_data = load_breast_cancer_data()

        feature_columns = [
            "radius1", "texture1", "perimeter1", "area1",
            "smoothness1", "compactness1", "concavity1",
            "concave_points1", "symmetry1", "fractal_dimension1",

            "radius2", "texture2", "perimeter2", "area2",
            "smoothness2", "compactness2", "concavity2",
            "concave_points2", "symmetry2", "fractal_dimension2",

            "radius3", "texture3", "perimeter3", "area3",
            "smoothness3", "compactness3", "concavity3",
            "concave_points3", "symmetry3", "fractal_dimension3"
        ]

        st.subheader("Enter Tumor Measurements")

        st.caption(
            "The input fields are organized into three groups "
            "to make the 30-feature form easier to navigate."
        )

        input_data = {}

        with st.form("breast_cancer_prediction_form"):

            for group_number in [1, 2, 3]:

                st.markdown(
                    f"### Feature Group {group_number}"
                )

                group_features = [
                    feature for feature in feature_columns
                    if feature.endswith(str(group_number))
                ]

                columns = st.columns(2)

                for index, feature in enumerate(group_features):

                    minimum = float(cancer_data[feature].min())
                    maximum = float(cancer_data[feature].max())
                    default = float(cancer_data[feature].median())

                    step = max(
                        (maximum - minimum) / 1000,
                        0.00001
                    )

                    with columns[index % 2]:

                        input_data[feature] = st.number_input(
                            feature.replace("_", " ").upper(),
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            step=step,
                            format="%.5f",
                            key=f"cancer_{feature}"
                        )

                if group_number != 3:
                    st.divider()

            submitted = st.form_submit_button(
                "Predict Breast Cancer",
                use_container_width=True
            )

        if submitted:

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            prediction = int(model.predict(input_df)[0])
            save_prediction_history(
                disease="Breast Cancer",
                prediction="Malignant" if prediction == 1 else "Benign",
                input_data=input_data
            )

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:
                st.error(
                    "The model predicts the Malignant class."
                )
            else:
                st.success(
                    "The model predicts the Benign class."
                )

            # The selected SVM uses a decision score,
            # not a calibrated probability.
            if hasattr(model, "decision_function"):

                decision_score = float(
                    model.decision_function(input_df)[0]
                )

                st.metric(
                    "SVM Decision Score",
                    f"{decision_score:.4f}"
                )

                st.caption(
                    "This is a model decision score, not a probability "
                    "or a clinical assessment."
                )

            st.info(
                "This experimental model is not clinically validated. "
                "Its output must not be used to diagnose or exclude cancer. "
                "Consult a qualified healthcare professional for medical "
                "assessment."
            )

    except FileNotFoundError as error:
        st.error(
            f"Required model or dataset file not found: {error}"
        )

    except Exception as error:
        st.error(
            f"An error occurred during prediction: {error}"
        )




elif page == "Prediction History":
    st.title("🗂️ Prediction History")
    st.caption(
        "View and download prediction records permanently saved in SQLite."
    )

    history_df = get_prediction_history()

    if not history_df.empty:
        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download History as CSV",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):
            clear_prediction_history()
            st.success("Prediction history cleared successfully.")
            st.rerun()

    else:
        st.info(
            "No predictions recorded yet. "
            "Make a prediction to see it here."
        )


elif page == "Model Performance":

    st.title("📊 Model Performance")
    st.write(
        "Compare baseline and hyperparameter-optimized models "
        "across the three medical datasets."
    )

    st.warning(
        "Metrics are experimental results from held-out test data. "
        "They do not establish clinical validity."
    )

    baseline_path = (
        ROOT_DIR / "reports" / "metrics" /
        "independent_evaluation_results.csv"
    )

    optimized_path = (
        ROOT_DIR / "reports" / "metrics" /
        "optimized_model_results.csv"
    )

    try:
        if not baseline_path.exists() or not optimized_path.exists():
            raise FileNotFoundError(
                "One or both model evaluation CSV files are missing."
            )

        baseline_df = pd.read_csv(baseline_path)
        optimized_df = pd.read_csv(optimized_path)

        dataset_options = {
            "Heart Disease": "heart",
            "Diabetes": "diabetes",
            "Breast Cancer": "breast_cancer"
        }

        selected_dataset = st.selectbox(
            "Select Dataset",
            list(dataset_options.keys())
        )

        dataset_key = dataset_options[selected_dataset]

        baseline = baseline_df[
            baseline_df["dataset"] == dataset_key
        ].copy()

        optimized = optimized_df[
            optimized_df["dataset"] == dataset_key
        ].copy()

        model_names = {
            "logistic_regression": "Logistic Regression",
            "svm": "SVM",
            "random_forest": "Random Forest",
            "xgboost": "XGBoost"
        }

        baseline["model"] = baseline["model"].map(model_names)
        optimized["model"] = optimized["model"].map(model_names)

        # Identify the best model using training cross-validation.
        best_model = optimized.loc[
            optimized["best_cv_roc_auc"].idxmax()
        ]

        st.divider()
        st.subheader("Best Optimized Model")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Selected Model", best_model["model"])

        with col2:
            st.metric(
                "Cross-Validation ROC-AUC",
                f"{best_model['best_cv_roc_auc']:.4f}"
            )

        with col3:
            st.metric(
                "Test ROC-AUC",
                f"{best_model['test_roc_auc']:.4f}"
            )

        st.caption(
            "The selected model is determined using training "
            "cross-validation ROC-AUC, not test-set performance."
        )

        st.divider()
        st.subheader("Baseline Model Evaluation")

        baseline_display = baseline[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "average_precision"
            ]
        ].rename(columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1 Score",
            "roc_auc": "ROC-AUC",
            "average_precision": "Average Precision"
        })

        st.dataframe(
            baseline_display.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.subheader("Optimized Model Evaluation")

        optimized_display = optimized[
            [
                "model",
                "best_cv_roc_auc",
                "test_accuracy",
                "test_precision",
                "test_recall",
                "test_f1_score",
                "test_roc_auc",
                "test_average_precision"
            ]
        ].rename(columns={
            "model": "Model",
            "best_cv_roc_auc": "CV ROC-AUC",
            "test_accuracy": "Test Accuracy",
            "test_precision": "Test Precision",
            "test_recall": "Test Recall",
            "test_f1_score": "Test F1",
            "test_roc_auc": "Test ROC-AUC",
            "test_average_precision": "Test Average Precision"
        })

        st.dataframe(
            optimized_display.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.subheader("Model Comparison Chart")

        metric_options = {
            "Accuracy": ("accuracy", "test_accuracy"),
            "Precision": ("precision", "test_precision"),
            "Recall": ("recall", "test_recall"),
            "F1 Score": ("f1_score", "test_f1_score"),
            "ROC-AUC": ("roc_auc", "test_roc_auc")
        }

        selected_metric = st.selectbox(
            "Select Evaluation Metric",
            list(metric_options.keys())
        )

        baseline_metric, optimized_metric = (
            metric_options[selected_metric]
        )

        comparison = pd.DataFrame({
            "Model": baseline["model"].values,
            "Baseline": baseline[baseline_metric].values,
            "Optimized": optimized[optimized_metric].values
        })

        comparison = comparison.set_index("Model")

        
        comparison_long = comparison.reset_index().melt(
            id_vars="Model",
            value_vars=["Baseline", "Optimized"],
            var_name="Model Version",
            value_name="Score"
    )

        fig = px.bar(
            comparison_long,
            x="Model",
            y="Score",
            color="Model Version",
            barmode="group",
            title=f"{selected_metric}: Baseline vs Optimized",
            text_auto=".3f"
        )

        fig.update_layout(
            yaxis_range=[0, 1],
            yaxis_title=selected_metric,
            xaxis_title="Machine Learning Algorithm"
        )

        st.plotly_chart(fig, use_container_width=True)
        

        st.caption(
            "Both versions are evaluated on the same held-out test split. "
            "The optimized models were tuned using training data."
        )

        st.divider()
        st.subheader("Confusion Matrix Counts — Baseline Models")

        confusion_display = baseline[
            [
                "model",
                "true_negative",
                "false_positive",
                "false_negative",
                "true_positive"
            ]
        ].rename(columns={
            "model": "Model",
            "true_negative": "True Negatives",
            "false_positive": "False Positives",
            "false_negative": "False Negatives",
            "true_positive": "True Positives"
        })

        st.dataframe(
            confusion_display,
            use_container_width=True,
            hide_index=True
        )

    except FileNotFoundError as error:
        st.error(str(error))

    except Exception as error:
        st.error(f"Unable to display model performance: {error}")



elif page == "Explainable AI (SHAP)":

    from pathlib import Path
    import pandas as pd
    import plotly.express as px

    st.title("🔍 Explainable AI — SHAP")

    st.markdown(
        "Understand which input features influenced the predictions "
        "of the trained machine learning models."
    )

    st.warning(
        "SHAP explains model behavior. It does not establish medical "
        "causation or clinical importance. This project is not clinically "
        "validated and must not be used for diagnosis or treatment."
    )

    # Project directories
    ROOT_DIR = Path(__file__).resolve().parent
    SHAP_DIR = ROOT_DIR / "reports" / "shap"
    SHAP_FIGURES_DIR = ROOT_DIR / "reports" / "figures" / "shap"

    # Dataset selection
    dataset_options = {
        "Heart Disease": "heart",
        "Diabetes": "diabetes",
        "Breast Cancer": "breast_cancer"
    }

    selected_dataset = st.selectbox(
        "Select Dataset",
        list(dataset_options.keys())
    )

    dataset_key = dataset_options[selected_dataset]

    importance_file = (
        SHAP_DIR / dataset_key / "feature_importance.csv"
    )

    individual_file = (
        SHAP_DIR / dataset_key / "individual_explanation.csv"
    )

    if importance_file.exists() and individual_file.exists():

        importance_df = pd.read_csv(importance_file)
        individual_df = pd.read_csv(individual_file)

        st.divider()

        # ------------------------------------------
        # GLOBAL FEATURE IMPORTANCE
        # ------------------------------------------

        st.header("1. Global Feature Importance")

        st.write(
            "These features have the largest average absolute SHAP "
            "values in the explained sample."
        )

        top_features = (
            importance_df
            .sort_values("mean_absolute_shap", ascending=False)
            .head(10)
            .sort_values("mean_absolute_shap", ascending=True)
        )

        fig = px.bar(
            top_features,
            x="mean_absolute_shap",
            y="feature",
            orientation="h",
            title=f"Top 10 Important Features — {selected_dataset}",
            labels={
                "mean_absolute_shap": "Mean Absolute SHAP Value",
                "feature": "Feature"
            },
            text_auto=".4f"
        )

        fig.update_layout(
            height=500,
            yaxis_title="Feature",
            xaxis_title="Mean Absolute SHAP Value"
        )

        st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Feature Importance Data"):
            st.dataframe(
                importance_df,
                use_container_width=True
            )

        # ------------------------------------------
        # INDIVIDUAL EXPLANATION
        # ------------------------------------------

        st.divider()

        st.header("2. Individual Prediction Explanation")

        st.write(
            "The following table shows feature values and their "
            "SHAP contributions for the individual sample saved "
            "during model explanation."
        )

        individual_df["absolute_shap"] = (
            individual_df["shap_value"].abs()
        )

        individual_display = (
            individual_df
            .sort_values("absolute_shap", ascending=False)
            .head(10)
        )

        st.dataframe(
            individual_display[
                ["feature", "feature_value", "shap_value"]
            ],
            use_container_width=True
        )

        st.caption(
            "Positive and negative SHAP values indicate the direction "
            "of contribution relative to the model output. Their exact "
            "interpretation depends on the model and its output scale."
        )

        # ------------------------------------------
        # SHAP VISUALIZATIONS
        # ------------------------------------------

        st.divider()

        st.header("3. SHAP Visualization Reports")

        figure_folder = SHAP_FIGURES_DIR / dataset_key

        figure_files = {
            "SHAP Bar Summary": "shap_bar_summary.png",
            "SHAP Beeswarm Summary": "shap_beeswarm_summary.png",
            "SHAP Waterfall Explanation": "shap_waterfall.png"
        }

        for title, filename in figure_files.items():

            image_path = figure_folder / filename

            st.subheader(title)

            if image_path.exists():
                st.image(
                    str(image_path),
                    use_container_width=True
                )
            else:
                st.warning(
                    f"Visualization not found: {filename}"
                )

    else:
        st.error(
            "SHAP CSV reports are missing for this dataset. "
            "Please run src/explain.py first."
        )


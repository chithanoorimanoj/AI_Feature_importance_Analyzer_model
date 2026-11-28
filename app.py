
import os
import hashlib

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from feature_engine import analyze_features, infer_task
from llm_explainer import explain_importance

load_dotenv()

try:
    for secret_key in [
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL"
    ]:
        if secret_key in st.secrets:
            os.environ[secret_key] = str(st.secrets[secret_key])

except Exception:
    # Allows local execution without Streamlit Cloud secrets.
    pass


st.set_page_config(
    page_title="AI Feature Importance Analyzer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Feature Importance Analyzer")

st.caption(
    "Upload a CSV dataset, select a target variable, "
    "and discover the most important features for Machine Learning."
)



with st.sidebar:

    st.header("Analysis Settings")

    task_choice = st.selectbox(
        "Prediction Task",
        ["Auto-detect", "Classification", "Regression"],
        help="You can automatically detect or manually select the prediction task."
    )

    test_size = st.slider(
        "Test Data (%)",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    repeats = st.slider(
        "Permutation Repeats",
        min_value=3,
        max_value=20,
        value=8
    )

    st.divider()

    st.subheader("AI Explanation")

    provider = st.selectbox(
        "Select LLM Provider",
        ["Groq", "Gemini"]
    )

    st.caption(
        "Machine Learning calculates feature importance. "
        "The selected LLM explains the results."
    )


uploaded = st.file_uploader(
    "Upload your CSV Dataset",
    type=["csv"]
)

if uploaded is None:

    st.info("Please upload a CSV dataset to get started.")

    with st.expander("About this application"):

        st.markdown("""
        This application helps identify important features
        for Machine Learning model development.

        **Main functionalities:**

        - Upload CSV datasets.
        - Select the target variable.
        - Automatic classification and regression detection.
        - Missing value handling.
        - Categorical feature encoding.
        - Random Forest model training.
        - Permutation feature importance.
        - AI-powered explanations using Groq or Gemini.
        - Download feature importance results.
        """)

    st.stop()

try:

    file_content = uploaded.getvalue()

    file_hash = hashlib.sha256(file_content).hexdigest()

    data = pd.read_csv(uploaded)

except Exception as exc:

    st.error(f"Unable to read CSV file: {exc}")
    st.stop()


if data.empty or len(data.columns) < 2:

    st.error(
        "Your dataset must contain at least two columns "
        "and one data row."
    )

    st.stop()


st.subheader("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Rows",
    f"{len(data):,}"
)

col2.metric(
    "Total Columns",
    len(data.columns)
)

col3.metric(
    "Missing Values",
    f"{int(data.isna().sum().sum()):,}"
)

st.subheader("Dataset Preview")

st.dataframe(
    data.head(10),
    width="stretch"
)


target = st.selectbox(
    "2. Select Target Variable",
    data.columns
)


if target:

    suggested_task = infer_task(data[target])

    st.caption(
        f"Suggested prediction task: **{suggested_task.title()}**"
    )

    if task_choice == "Auto-detect":

        task = suggested_task

    else:

        task = task_choice.lower()


    feature_candidates = [
        column
        for column in data.columns
        if column != target
    ]

    excluded_features = st.multiselect(
        "Optional: Exclude Unwanted Features",
        feature_candidates,
        help="Exclude ID columns, leakage columns, or unwanted inputs."
    )

    features = [
        column
        for column in feature_candidates
        if column not in excluded_features
    ]

    if not features:

        st.warning("Please select at least one input feature.")

        st.stop()


    st.write(
        f"Prediction Task: **{task.title()}** | "
        f"Selected Features: **{len(features)}**"
    )


    analysis_key = (
        file_hash,
        target,
        task,
        tuple(features),
        test_size,
        repeats
    )


    if st.button(
        "🚀 Analyze Feature Importance",
        type="primary",
        width="stretch"
    ):

        with st.spinner(
            "Preprocessing data, training the ML model, "
            "and calculating feature importance..."
        ):

            try:

                result = analyze_features(
                    data=data,
                    target=target,
                    feature_columns=features,
                    task=task,
                    test_size=test_size / 100,
                    n_repeats=repeats
                )

                st.session_state["analysis_result"] = result

                st.session_state["analysis_key"] = analysis_key

                # Clear an old explanation after a new analysis.
                st.session_state.pop("ai_explanation", None)
                st.session_state.pop("ai_explanation_key", None)

                st.success(
                    "Machine Learning analysis completed successfully!"
                )

            except Exception as exc:

                st.error(f"Analysis failed: {exc}")

                st.exception(exc)


    result = st.session_state.get("analysis_result")

    saved_key = st.session_state.get("analysis_key")

    if result is not None and saved_key == analysis_key:

        st.divider()

        st.subheader("3. Model Performance")

        metric_cols = st.columns(len(result["metrics"]))

        for col, (metric_name, metric_value) in zip(
            metric_cols,
            result["metrics"].items()
        ):

            col.metric(
                metric_name,
                metric_value
            )


        st.caption(
            f"Model: {result['model_name']} | "
            f"Task: {task.title()} | "
            f"Training Rows: {result['train_rows']:,} | "
            f"Testing Rows: {result['test_rows']:,}"
        )

        if result.get("dropped_empty_features"):

            st.warning(
                "The following completely empty columns were removed: "
                + ", ".join(map(str, result["dropped_empty_features"]))
            )


        st.subheader("4. Feature Importance Ranking")

        importance = result["importance"]

        st.dataframe(
            importance.style.format({
                "Importance (mean)": "{:.5f}",
                "Importance (std)": "{:.5f}"
            }),
            width="stretch",
            hide_index=True
        )


        st.subheader("5. Feature Importance Visualization")

        fig, ax = plt.subplots(
            figsize=(
                10,
                max(4, min(0.48 * len(importance), 10))
            )
        )

        plot_data = importance.sort_values(
            "Importance (mean)",
            ascending=True
        )

        ax.barh(
            plot_data["Feature"].astype(str),
            plot_data["Importance (mean)"],
            xerr=plot_data["Importance (std)"]
        )

        ax.set_xlabel(
            "Decrease in model score when feature is shuffled"
        )

        ax.set_ylabel("Features")

        ax.set_title("Permutation Feature Importance")

        ax.grid(
            axis="x",
            alpha=0.25
        )

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)



        st.subheader("6. Download Results")

        csv_bytes = importance.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Feature Importance CSV",
            data=csv_bytes,
            file_name="feature_importance.csv",
            mime="text/csv",
            width="stretch"
        )


        st.divider()

        st.subheader("7. AI-Powered Feature Explanation")

        st.caption(
            "Only feature names, importance scores, task type, "
            "and model metrics are sent to the LLM. "
            "The raw dataset is not sent."
        )

        if st.button(
            f"✨ Explain Results Using {provider}",
            width="stretch"
        ):

            with st.spinner(
                f"Generating explanation using {provider}..."
            ):

                try:

                    explanation = explain_importance(
                        provider=provider,
                        task=task,
                        target=target,
                        importance=importance,
                        metrics=result["metrics"],
                        model_name=result["model_name"]
                    )

                    st.session_state["ai_explanation"] = explanation

                    st.session_state["ai_explanation_key"] = (
                        analysis_key,
                        provider
                    )

                except Exception as exc:

                    st.error(
                        f"Unable to generate AI explanation: {exc}"
                    )


        # Display explanation only for the current analysis/provider.

        explanation_key = (
            analysis_key,
            provider
        )

        if (
            st.session_state.get("ai_explanation_key")
            == explanation_key
        ):

            explanation = st.session_state.get("ai_explanation")

            if explanation:

                st.markdown(explanation)


        with st.expander("How to Interpret Feature Importance"):

            st.markdown("""
            **Positive importance:**

            Shuffling the feature reduced model performance.
            The model relies on this feature.

            **Near-zero importance:**

            Shuffling the feature had very little effect
            on model performance.

            **Negative importance:**

            Shuffling the feature slightly improved performance.
            The feature may be noisy or unstable.

            **Important Notes:**

            - Importance scores are not percentages.
            - Feature importance does not prove causation.
            - Correlated features may share importance.
            - Results may change with different data splits.
            - Low importance does not automatically mean
              a feature should be removed.
            """)


    elif result is not None:

        st.info(
            "Your dataset or analysis settings have changed. "
            "Please click Analyze Feature Importance again "
            "to generate updated results."
        )

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
import pandas as pd
import matplotlib.pyplot as plt

from feature_engine import analyze_features, infer_task
from llm_explainer import explain_importance

try:
    for _secret_key in ["GROQ_API_KEY", "GROQ_MODEL", "GEMINI_API_KEY", "GEMINI_MODEL"]:
        if _secret_key in st.secrets:
            os.environ[_secret_key] = str(st.secrets[_secret_key])
except Exception:
    # Local development can use a .env file without a Streamlit secrets file.
    pass

st.set_page_config(page_title="AI Feature Importance Analyzer", page_icon="📊", layout="wide")

st.title("📊 AI Feature Importance Analyzer")
st.caption("Upload a CSV, select a target column, and discover which features contribute most to a predictive model.")

with st.sidebar:
    st.header("Analysis settings")
    task_choice = st.selectbox(
        "Prediction task",
        ["Auto-detect", "Classification", "Regression"],
        help="Auto-detect uses the target column's data type and number of unique values. You can override it."
    )
    test_size = st.slider("Test data (%)", 10, 40, 20, 5)
    repeats = st.slider("Permutation repeats", 3, 20, 8, 1)
    st.divider()
    st.subheader("AI explanation")
    provider = st.selectbox("LLM provider", ["Groq", "Gemini"])
    st.caption("The ML model calculates importance. The selected LLM explains the results.")

uploaded = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if uploaded is None:
    st.info("Upload a CSV file to get started.")
    with st.expander("What does this app do?"):
        st.markdown(
            "- Detects classification or regression tasks.\n"
            "- Preprocesses missing and categorical values.\n"
            "- Trains a Random Forest model.\n"
            "- Measures feature importance with permutation importance on held-out test data.\n"
            "- Provides a ranked table, chart, model score, and optional AI explanation."
        )
    st.stop()

try:
    data = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Could not read this CSV: {exc}")
    st.stop()

if data.empty or len(data.columns) < 2:
    st.error("The CSV must contain at least two columns and one data row.")
    st.stop()

st.subheader("1. Preview your dataset")
m1, m2, m3 = st.columns(3)
m1.metric("Rows", f"{len(data):,}")
m2.metric("Columns", len(data.columns))
m3.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
st.dataframe(data.head(10), width="stretch")

target = st.selectbox("2. Select the target variable (the column to predict)", data.columns)
if target:
    suggested = infer_task(data[target])
    st.caption(f"Suggested task: **{suggested.title()}**")
    if task_choice == "Auto-detect":
        task = suggested
    else:
        task = task_choice.lower()

    feature_candidates = [c for c in data.columns if c != target]
    excluded = st.multiselect(
        "Optional: exclude columns from the model",
        feature_candidates,
        help="Exclude IDs, leakage columns, free-text fields, or columns you do not want the model to use."
    )
    features = [c for c in feature_candidates if c not in excluded]

    if not features:
        st.warning("Keep at least one feature column.")
        st.stop()

    st.write(f"Selected task: **{task.title()}** · Input features: **{len(features)}**")

    if st.button("🚀 Analyze feature importance", type="primary", width="stretch"):
        with st.spinner("Preprocessing data, training the model, and calculating permutation importance..."):
            try:
                result = analyze_features(
                    data=data,
                    target=target,
                    feature_columns=features,
                    task=task,
                    test_size=test_size / 100,
                    n_repeats=repeats,
                )
                st.session_state["analysis_result"] = result
                st.session_state["analysis_target"] = target
                st.session_state["analysis_task"] = task
                st.session_state["analysis_provider"] = provider
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                st.exception(exc)

result = st.session_state.get("analysis_result")
if result is not None and st.session_state.get("analysis_target") == target:
    st.divider()
    st.subheader("3. Model performance")
    metric_cols = st.columns(len(result["metrics"]))
    for col, (name, value) in zip(metric_cols, result["metrics"].items()):
        col.metric(name, value)

    st.caption(
        f"Model: {result['model_name']} · Task: {task.title()} · "
        f"Training rows: {result['train_rows']:,} · Test rows: {result['test_rows']:,}"
    )

    st.subheader("4. Feature importance ranking")
    importance = result["importance"]
    st.dataframe(
        importance.style.format({
            "Importance (mean)": "{:.5f}",
            "Importance (std)": "{:.5f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    fig, ax = plt.subplots(figsize=(10, max(4, min(0.48 * len(importance), 10))))
    plot_data = importance.sort_values("Importance (mean)", ascending=True)
    ax.barh(plot_data["Feature"], plot_data["Importance (mean)"], xerr=plot_data["Importance (std)"])
    ax.set_xlabel("Decrease in model score when feature is shuffled")
    ax.set_ylabel("Original dataset feature")
    ax.set_title("Permutation Feature Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    csv_bytes = importance.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download feature importance CSV",
        data=csv_bytes,
        file_name="feature_importance.csv",
        mime="text/csv",
    )

    st.subheader("5. AI explanation")
    st.caption("Only feature names, importance values, task type, and model metrics are sent to the selected LLM—not the uploaded dataset.")
    if st.button("✨ Explain results with " + provider, use_container_width=True):
        with st.spinner(f"Getting an explanation from {provider}..."):
            try:
                explanation = explain_importance(
                    provider=provider,
                    task=task,
                    target=target,
                    importance=importance,
                    metrics=result["metrics"],
                    model_name=result["model_name"],
                )
                st.session_state["ai_explanation"] = explanation
                st.session_state["ai_for_target"] = target
            except Exception as exc:
                st.error(str(exc))
    if st.session_state.get("ai_for_target") == target and st.session_state.get("ai_explanation"):
        st.markdown(st.session_state["ai_explanation"])

    with st.expander("How to interpret these scores"):
        st.markdown(
            """
            - **Higher positive importance:** shuffling that column made the model perform worse, so the model relied on it.
            - **Near zero:** shuffling had little measurable effect on this test set.
            - **Negative:** shuffling slightly improved the score; the feature may be noise or unstable.
            - The values are score changes, not percentages and do not prove causation.
            - Correlated features can share or mask importance. Results can vary with the train/test split.
            """
        )

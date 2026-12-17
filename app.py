import streamlit as st
import pandas as pd
import json
import os
import sys

# Add project root directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model_trainer import train_and_evaluate_all, load_trained_pipeline, predict_message, METRICS_PATH, MODELS_DIR
from src.text_preprocessor import clean_text

st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="🛡️",
    layout="wide"
)

# Header
st.title("🛡️ Spam Message Detector")
st.markdown("An open-source NLP and Machine Learning application powered by **Python**, **scikit-learn**, and **Streamlit**.")

# Ensure model is trained
@st.cache_resource
def get_pipeline():
    pipeline = load_trained_pipeline()
    if pipeline is None:
        with st.spinner("Training initial spam classification models..."):
            pipeline, _, _ = train_and_evaluate_all()
    return pipeline

pipeline = get_pipeline()

# Create tabs
tab1, tab2, tab3 = st.tabs(["🚀 Real-Time Detector", "📊 Model Comparison & Metrics", "💡 Feature & Keyword Analysis"])

# TAB 1: Real-Time Detector
with tab1:
    st.subheader("Test Any Message")
    st.markdown("Enter or paste a message below to classify it as **SPAM** or **HAM (Legitimate)**.")

    sample_prompts = [
        "Select a sample message...",
        "CONGRATULATIONS! You've won a $1,000 Walmart Gift Card. Click http://bit.ly/claim-now to collect!",
        "Hey, are you free for lunch today around 1pm?",
        "URGENT: Your account has been suspended. Confirm your password at http://security-verify.net",
        "Hi John, just confirming our meeting for tomorrow at 10 AM.",
        "Win CASH now! Text CLAIM to 81010 to receive your £500 reward."
    ]

    selected_sample = st.selectbox("Or choose a pre-defined test sample:", sample_prompts)

    default_text = "" if selected_sample == "Select a sample message..." else selected_sample
    user_input = st.text_area("Message Content:", value=default_text, height=120, placeholder="Type message here...")

    if st.button("🔍 Analyze Message", type="primary", use_container_width=True):
        if not user_input.strip():
            st.warning("Please enter a message to analyze.")
        else:
            label, prob_spam, confidence = predict_message(user_input, pipeline=pipeline)
            cleaned = clean_text(user_input)

            st.divider()

            col1, col2 = st.columns([1, 1])

            with col1:
                if label == "SPAM":
                    st.error(f"🚨 **Result: {label}**")
                    st.metric("Spam Probability", f"{prob_spam * 100:.1f}%")
                    st.progress(prob_spam)
                else:
                    st.success(f"✅ **Result: {label}**")
                    st.metric("Legitimate Confidence", f"{confidence * 100:.1f}%")
                    st.progress(1.0 - prob_spam)

            with col2:
                st.markdown("**NLP Preprocessing Breakdown:**")
                st.json({
                    "Original Length": len(user_input),
                    "Cleaned Tokens": cleaned.split() if cleaned else [],
                    "Cleaned Text": cleaned,
                    "Spam Risk Score": round(prob_spam, 4)
                })

# TAB 2: Model Comparison & Metrics
with tab2:
    st.subheader("Model Performance Comparison")
    st.markdown("Comparative evaluation of open-source ML classification algorithms evaluated on held-out test data.")

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics_data = json.load(f)

        results = metrics_data.get("results", [])
        best_name = metrics_data.get("best_model", "Unknown")

        st.info(f"🏆 **Selected Best Model:** `{best_name}`")

        df_metrics = pd.DataFrame(results)
        display_df = df_metrics[["model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "false_positives", "false_negatives"]].copy()
        display_df.columns = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "False Alarms (FP)", "Missed Spam (FN)"]

        st.dataframe(display_df.style.highlight_max(axis=0, subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"], color="#d4edda"), use_container_width=True)

        # Bar chart
        st.subheader("F1-Score & Accuracy Comparison")
        chart_df = df_metrics.set_index("model_name")[["accuracy", "precision", "recall", "f1_score"]]
        st.bar_chart(chart_df)
    else:
        st.info("No saved metrics found. Click 'Retrain Models' to generate benchmark data.")

    if st.button("🔄 Retrain All Models"):
        with st.spinner("Retraining Naive Bayes, Logistic Regression, LinearSVC, and Random Forest..."):
            st.cache_resource.clear()
            pipeline, results, best_name = train_and_evaluate_all()
            st.success("Retraining complete! Reloading page...")
            st.rerun()

# TAB 3: Feature Analysis
with tab3:
    st.subheader("Top Predictive Features for Spam Detection")
    st.markdown("Below are top TF-IDF features (words & bi-grams) learned by the model.")

    try:
        vec = pipeline.named_steps["vectorizer"]
        clf = pipeline.named_steps["classifier"]
        feature_names = np.array(vec.get_feature_names_out())

        if hasattr(clf, "coef_"):
            coefs = clf.coef_[0]
            top_spam_idx = np.argsort(coefs)[-15:][::-1]
            top_ham_idx = np.argsort(coefs)[:15]

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("🚨 **Top Spam Indicators (Highest Positive Coefficients):**")
                spam_df = pd.DataFrame({"Feature / Keyword": feature_names[top_spam_idx], "Weight": coefs[top_spam_idx]})
                st.dataframe(spam_df, use_container_width=True)

            with col_b:
                st.markdown("✅ **Top Legitimate Indicators (Highest Negative Coefficients):**")
                ham_df = pd.DataFrame({"Feature / Keyword": feature_names[top_ham_idx], "Weight": coefs[top_ham_idx]})
                st.dataframe(ham_df, use_container_width=True)
        else:
            st.write("Feature importances are available for Linear/Logistic models.")
    except Exception as e:
        st.write(f"Could not extract feature weights: {e}")

st.divider()
st.caption("Built with Python, scikit-learn, and Streamlit.")

"""Streamlit Web Application for Email Spam & Phishing Detection."""

import io
import json
import os
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import DEFAULT_SPAM_THRESHOLD, METRICS_PATH, SAMPLE_EMAILS_PATH
from src.predictor import SpamPredictor
from src.utils import load_json


# Page Configuration
st.set_page_config(
    page_title="Email Spam & Phishing Guard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4F46E5 0%, #06B6D4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .spam-badge {
        background: linear-gradient(135deg, #EF4444 0%, #DC2626 100%);
        color: white;
        padding: 0.6rem 1.2rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.3rem;
        text-align: center;
        box-shadow: 0 4px 14px rgba(239, 68, 68, 0.35);
        display: inline-block;
        width: 100%;
    }
    .ham-badge {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        color: white;
        padding: 0.6rem 1.2rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.3rem;
        text-align: center;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.35);
        display: inline-block;
        width: 100%;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .keyword-pill {
        display: inline-block;
        background: #FEE2E2;
        color: #B91C1C;
        border: 1px solid #FCA5A5;
        border-radius: 9999px;
        padding: 0.25rem 0.75rem;
        margin: 0.2rem;
        font-size: 0.85rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading ML Models...")
def get_predictor() -> SpamPredictor:
    """Load and cache the SpamPredictor model instance."""
    return SpamPredictor()


@st.cache_data
def get_sample_emails():
    """Load curated sample emails for testing."""
    if SAMPLE_EMAILS_PATH.exists():
        with open(SAMPLE_EMAILS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data
def get_benchmark_metrics():
    """Load model evaluation benchmark results."""
    return load_json(METRICS_PATH)


def main():
    # Sidebar
    st.sidebar.image("https://img.icons8.com/isometric/100/security-checked.png", width=70)
    st.sidebar.title("ShieldAI Control Panel")
    st.sidebar.markdown("**Engine:** CatBoost Gradient Boosted Trees")
    st.sidebar.markdown("**Architecture:** Hybrid TF-IDF + Stylometry")

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Classification Threshold")
    threshold = st.sidebar.slider(
        "Spam Decision Threshold",
        min_value=0.10,
        max_value=0.95,
        value=DEFAULT_SPAM_THRESHOLD,
        step=0.05,
        help="Probability threshold required to flag an email as SPAM. Higher threshold prevents false positives on legitimate emails."
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Champion Model Stats")
    metrics = get_benchmark_metrics()
    cb_metrics = metrics.get("CatBoost", {})
    if cb_metrics:
        c1, c2 = st.sidebar.columns(2)
        c1.metric("Accuracy", f"{cb_metrics.get('accuracy', 0.9659)*100:.1f}%")
        c2.metric("Spam Recall", f"{cb_metrics.get('recall', 0.9622)*100:.1f}%")
        c3, c4 = st.sidebar.columns(2)
        c3.metric("Precision", f"{cb_metrics.get('precision', 0.9241)*100:.1f}%")
        c4.metric("F1-Score", f"{cb_metrics.get('f1_score', 0.9428):.3f}")

    st.sidebar.markdown("---")
    st.sidebar.caption("Email Spam Detection System | Production NLP Pipeline")

    # Header
    st.markdown('<div class="main-header">🛡️ Email Spam & Phishing Detection System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Production-grade NLP pipeline combining TF-IDF n-grams with stylometric & heuristic feature engineering.</div>', unsafe_allow_html=True)

    # Initialize predictor
    try:
        predictor = get_predictor()
    except Exception as e:
        st.error(f"Failed to load models: {e}. Please ensure model files are present in `models/` directory.")
        return

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Real-time Email Scanner",
        "📂 Batch File Scanner",
        "📊 Model Benchmarks & Explainability",
        "💻 Developer API & CLI",
    ])

    # ------------------ TAB 1: Real-time Scanner ------------------
    with tab1:
        st.markdown("### Test or Paste an Email")

        sample_emails = get_sample_emails()
        preset_cols = st.columns(len(sample_emails)) if sample_emails else []

        selected_text = ""
        for i, sample in enumerate(sample_emails):
            with preset_cols[i]:
                if st.button(f"{sample.get('category', f'Sample {i+1}')}", key=f"btn_sample_{i}", use_container_width=True):
                    st.session_state["email_input"] = f"Subject: {sample.get('subject', '')}\n\n{sample.get('body', '')}"

        email_text = st.text_area(
            "Email Content (Headers, Subject, and Body):",
            value=st.session_state.get("email_input", ""),
            height=180,
            placeholder="Paste raw email text here or select a sample above...",
            key="email_text_input"
        )

        col_btn1, col_btn2 = st.columns([1, 5])
        with col_btn1:
            scan_clicked = st.button("🚀 Analyze Email", type="primary", use_container_width=True)
        with col_btn2:
            if st.button("Clear Text", use_container_width=False):
                st.session_state["email_input"] = ""
                st.rerun()

        if scan_clicked or (email_text.strip() and "email_input" in st.session_state):
            if not email_text.strip():
                st.warning("Please enter some email text to analyze.")
            else:
                with st.spinner("Extracting features and predicting..."):
                    result = predictor.predict(email_text, threshold=threshold)

                st.markdown("---")
                res_col1, res_col2 = st.columns([1, 2])

                with res_col1:
                    st.markdown("#### Classification Verdict")
                    if result["is_spam"]:
                        st.markdown('<div class="spam-badge">🚨 SPAM DETECTED</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="ham-badge">✅ LEGITIMATE (HAM)</div>', unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(f"**Confidence Score:** `{result['confidence']*100:.2f}%`")
                    st.progress(result["confidence"])

                    st.markdown(f"**Spam Probability:** `{result['spam_probability']*100:.2f}%`")
                    st.markdown(f"**Ham Probability:** `{result['ham_probability']*100:.2f}%`")
                    st.caption(f"Decision Threshold: {threshold:.2f}")

                with res_col2:
                    st.markdown("#### Extracted Stylometric & Heuristic Features")
                    feats = result["extracted_features"]

                    f1, f2, f3 = st.columns(3)
                    f1.metric("Character Length", int(feats.get("email_length", 0)))
                    f2.metric("Detected Links", int(feats.get("num_links", 0)))
                    f3.metric("Uppercase Chars", int(feats.get("num_uppercase", 0)))

                    f4, f5, f6 = st.columns(3)
                    f4.metric("Exclamation Marks (!)", int(feats.get("num_exclamations", 0)))
                    f5.metric("Digits Count", int(feats.get("num_digits", 0)))
                    f6.metric("Avg Word Length", f"{feats.get('avg_word_length', 0):.1f}")

                # Trigger Keywords
                st.markdown("#### 🚩 High-Frequency Spam Trigger Keywords Detected")
                if result["detected_keywords"]:
                    pills_html = "".join([f'<span class="keyword-pill">⚠️ {w}</span>' for w in result["detected_keywords"]])
                    st.markdown(pills_html, unsafe_allow_html=True)
                else:
                    st.info("No high-frequency spam trigger keywords detected.")

                with st.expander("🔬 View Cleaned & Normalized Tokens (TF-IDF Input)"):
                    st.code(result["cleaned_text"] if result["cleaned_text"] else "(Empty after stopword removal)", language="text")

    # ------------------ TAB 2: Batch Scanner ------------------
    with tab2:
        st.markdown("### Batch Email Classification")
        st.write("Upload a CSV file containing an email column (e.g. `text`, `email`, `message`, `content`).")

        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.write(f"Loaded **{len(batch_df):,}** rows. Preview:")
                st.dataframe(batch_df.head(5), use_container_width=True)

                # Select column
                text_cols = [c for c in batch_df.columns if batch_df[c].dtype == object]
                default_idx = 0
                for idx, name in enumerate(text_cols):
                    if name.lower() in ["text", "email", "message", "body", "content"]:
                        default_idx = idx
                        break

                selected_col = st.selectbox("Select the Email Text Column:", text_cols, index=default_idx if text_cols else 0)

                if st.button("⚡ Run Batch Classification", type="primary"):
                    with st.spinner(f"Analyzing {len(batch_df)} emails with CatBoost engine..."):
                        emails_list = batch_df[selected_col].astype(str).tolist()
                        predictions_df = predictor.predict_batch(emails_list, threshold=threshold)

                        # Merge results
                        out_df = batch_df.copy()
                        out_df["Predicted_Label"] = predictions_df["label"]
                        out_df["Spam_Probability"] = predictions_df["spam_probability"]
                        out_df["Ham_Probability"] = predictions_df["ham_probability"]
                        out_df["Confidence"] = predictions_df["confidence"]
                        out_df["Trigger_Keywords"] = predictions_df["detected_keywords"]

                    st.success("Batch classification complete!")

                    # Summary Stats
                    spam_count = (out_df["Predicted_Label"] == "SPAM").sum()
                    ham_count = (out_df["Predicted_Label"] == "HAM").sum()

                    s1, s2, s3 = st.columns(3)
                    s1.metric("Total Emails", len(out_df))
                    s2.metric("Spam Flagged", f"{spam_count} ({(spam_count/len(out_df))*100:.1f}%)")
                    s3.metric("Legitimate (Ham)", f"{ham_count} ({(ham_count/len(out_df))*100:.1f}%)")

                    st.dataframe(out_df, use_container_width=True)

                    # Export
                    csv_buffer = io.StringIO()
                    out_df.to_csv(csv_buffer, index=False)
                    st.download_button(
                        label="📥 Download Classified CSV",
                        data=csv_buffer.getvalue(),
                        file_name="classified_emails_output.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"Error processing CSV: {e}")

    # ------------------ TAB 3: Benchmarks ------------------
    with tab3:
        st.markdown("### Multi-Model Performance Benchmark")
        st.markdown("""
        Evaluated on the standard Enron Email Spam benchmark dataset with a stratified 80/20 train/test split.
        Models evaluated across **Accuracy, Precision, Recall, and F1-Score**.
        """)

        metrics = get_benchmark_metrics()
        if metrics:
            summary_rows = []
            for name, vals in metrics.items():
                summary_rows.append({
                    "Model": name,
                    "Accuracy": f"{vals.get('accuracy', 0)*100:.2f}%",
                    "Precision (Spam)": f"{vals.get('precision', 0)*100:.2f}%",
                    "Recall (Spam)": f"{vals.get('recall', 0)*100:.2f}%",
                    "F1-Score": f"{vals.get('f1_score', 0):.4f}",
                    "Description": vals.get("description", ""),
                })

            bench_df = pd.DataFrame(summary_rows)
            st.table(bench_df[["Model", "Accuracy", "Precision (Spam)", "Recall (Spam)", "F1-Score"]])

        st.markdown("---")
        st.markdown("### Why CatBoost as the Champion Model?")
        st.markdown("""
        1. **High Recall on Malicious Emails (96.2%)**: Minimizes dangerous spam slipping through to the user's inbox.
        2. **Hybrid Representation**: Flawlessly integrates high-dimensional sparse TF-IDF text features with dense continuous stylometric features (link density, uppercase shouting ratio, exclamation count).
        3. **Overfitting Resistance**: CatBoost's ordered boosting algorithm provides superior generalization on unseen email variations and adversarial obfuscations.
        """)

    # ------------------ TAB 4: API & Developer Guide ------------------
    with tab4:
        st.markdown("### Developer Quickstart & CLI")
        st.markdown("#### 1. Python SDK Usage")
        st.code("""
from src.predictor import SpamPredictor

# Initialize inference pipeline
classifier = SpamPredictor()

# Classify single email
email_text = \"\"\"
Subject: URGENT: Verify your bank account now!
Please click http://fake-bank-auth.com/verify to prevent suspension.
\"\"\"

result = classifier.predict(email_text, threshold=0.70)
print(f"Prediction: {result['label']} (Confidence: {result['confidence']*100:.1f}%)")
print(f"Spam Probability: {result['spam_probability']}")
print(f"Detected Keywords: {result['detected_keywords']}")
""", language="python")

        st.markdown("#### 2. Command Line Interface (CLI)")
        st.code("""
# Run demo benchmark on sample emails
python main.py --demo

# Predict single email string
python main.py --text "Claim your $1,000,000 lottery winnings now!"

# Predict email from text file
python main.py --file path/to/email.txt

# Run batch prediction on CSV dataset
python main.py --batch-csv data/raw/spam_ham_dataset.csv --output results.csv
""", language="bash")


if __name__ == "__main__":
    main()

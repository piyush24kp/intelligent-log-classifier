"""Streamlit frontend for the hybrid log classifier."""
from __future__ import annotations
import os
import sys
import io

import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import CLASSES
from pipeline.hybrid_classifier import HybridClassifier

st.set_page_config(
    page_title="Log Classifier",
    page_icon="🔍",
    layout="wide",
)

METHOD_COLORS = {
    "regex": "#2ecc71",
    "ml": "#3498db",
    "llm": "#e74c3c",
}
LABEL_COLORS = {
    "Security Alert": "#e74c3c",
    "Resource Usage": "#3498db",
    "Workflow Error": "#f39c12",
}


@st.cache_resource
def load_classifier():
    return HybridClassifier()


clf = load_classifier()

st.title("🔍 Hybrid Log Classifier")
st.caption("Classifies programming logs via Regex → ML → LLM cascade")

tab1, tab2, tab3 = st.tabs(["Single Log", "Batch Classification", "Evaluation"])

# ── Tab 1: Single log ─────────────────────────────────────────────────────────
with tab1:
    st.subheader("Classify a Single Log Message")
    example_logs = [
        "Multiple login failures occurred on user 9052 account",
        "[instance: bf8a4] Total memory: 64172 MB, used: 512.00 MB phys_disk=15GB",
        "Escalation rule execution failed for ticket ID 9807 - undefined escalation level",
        "CPU utilization at 95.3% on server-42",
        "Deployment pipeline-3 rolled back due to health check failure on host-7",
    ]
    selected = st.selectbox("Or pick an example:", ["(type your own)"] + example_logs)
    default_text = "" if selected == "(type your own)" else selected
    log_text = st.text_area("Log message:", value=default_text, height=100)

    if st.button("Classify", type="primary"):
        if not log_text.strip():
            st.warning("Please enter a log message.")
        else:
            with st.spinner("Classifying..."):
                result = clf.classify(log_text)

            col1, col2, col3 = st.columns(3)
            label_color = LABEL_COLORS.get(result.label, "#888")
            method_color = METHOD_COLORS.get(result.method, "#888")

            with col1:
                st.markdown(
                    f"<div style='background:{label_color};padding:16px;border-radius:8px;color:white;text-align:center'>"
                    f"<b style='font-size:1.1em'>Label</b><br><span style='font-size:1.4em'>{result.label}</span></div>",
                    unsafe_allow_html=True,
                )
            with col2:
                st.markdown(
                    f"<div style='background:{method_color};padding:16px;border-radius:8px;color:white;text-align:center'>"
                    f"<b style='font-size:1.1em'>Method</b><br><span style='font-size:1.4em'>{result.method.upper()}</span></div>",
                    unsafe_allow_html=True,
                )
            with col3:
                conf_pct = result.confidence * 100
                st.markdown(
                    f"<div style='background:#555;padding:16px;border-radius:8px;color:white;text-align:center'>"
                    f"<b style='font-size:1.1em'>Confidence</b><br><span style='font-size:1.4em'>{conf_pct:.1f}%</span></div>",
                    unsafe_allow_html=True,
                )

# ── Tab 2: Batch ──────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Batch Classification")
    st.markdown("Upload a CSV with a **`text`** column, or paste log lines (one per line).")

    col_upload, col_paste = st.columns(2)

    with col_upload:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])

    with col_paste:
        pasted = st.text_area("Or paste logs (one per line):", height=150)

    if st.button("Run Batch Classification", type="primary"):
        texts = []
        labels_true = None

        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            if "text" not in df_in.columns:
                st.error("CSV must have a 'text' column.")
                st.stop()
            texts = df_in["text"].tolist()
            if "label" in df_in.columns:
                labels_true = df_in["label"].tolist()
        elif pasted.strip():
            texts = [line.strip() for line in pasted.strip().splitlines() if line.strip()]
        else:
            st.warning("Please upload a CSV or paste log lines.")
            st.stop()

        with st.spinner(f"Classifying {len(texts)} logs..."):
            results = clf.classify_batch(texts)

        df_out = pd.DataFrame({
            "text": texts,
            "label": [r.label for r in results],
            "confidence": [round(r.confidence, 4) for r in results],
            "method": [r.method for r in results],
        })
        if labels_true:
            df_out.insert(2, "true_label", labels_true)

        st.dataframe(df_out, use_container_width=True)

        # Download button
        csv_bytes = df_out.to_csv(index=False).encode()
        st.download_button("Download Results CSV", csv_bytes, "classified_logs.csv", "text/csv")

        # Tier breakdown
        st.subheader("Tier Breakdown")
        tier_counts = df_out["method"].value_counts()
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.bar_chart(tier_counts)
        with col_b:
            fig, ax = plt.subplots(figsize=(4, 4))
            tier_counts.plot.pie(ax=ax, autopct="%1.1f%%", startangle=90,
                                 colors=[METHOD_COLORS.get(m, "#888") for m in tier_counts.index])
            ax.set_ylabel("")
            st.pyplot(fig)

# ── Tab 3: Evaluation ─────────────────────────────────────────────────────────
with tab3:
    st.subheader("Evaluate on Test Set")
    st.markdown("Runs the hybrid classifier against the held-out test set and shows metrics.")

    test_csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed", "test.csv")

    if not os.path.exists(test_csv_path):
        st.error(f"Test set not found at `{test_csv_path}`. Run `python data/generate_dataset.py` first.")
    else:
        if st.button("Run Evaluation", type="primary"):
            df_test = pd.read_csv(test_csv_path)
            with st.spinner(f"Classifying {len(df_test)} test samples..."):
                results = clf.classify_batch(df_test["text"].tolist())

            df_test["predicted"] = [r.label for r in results]
            df_test["confidence"] = [r.confidence for r in results]
            df_test["method"] = [r.method for r in results]

            # Metrics
            report_dict = classification_report(
                df_test["label"], df_test["predicted"],
                target_names=CLASSES, output_dict=True
            )
            df_report = pd.DataFrame(report_dict).T.round(3)
            st.subheader("Classification Report")
            st.dataframe(df_report, use_container_width=True)

            # Accuracy
            accuracy = (df_test["label"] == df_test["predicted"]).mean()
            st.metric("Overall Accuracy", f"{accuracy:.2%}")

            col_cm, col_pie = st.columns(2)

            with col_cm:
                st.subheader("Confusion Matrix")
                cm = confusion_matrix(df_test["label"], df_test["predicted"], labels=CLASSES)
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                            xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)

            with col_pie:
                st.subheader("Tier Breakdown")
                tier_counts = df_test["method"].value_counts()
                fig2, ax2 = plt.subplots(figsize=(5, 4))
                tier_counts.plot.pie(
                    ax=ax2, autopct="%1.1f%%", startangle=90,
                    colors=[METHOD_COLORS.get(m, "#888") for m in tier_counts.index]
                )
                ax2.set_ylabel("")
                st.pyplot(fig2)

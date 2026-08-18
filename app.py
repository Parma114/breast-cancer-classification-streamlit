"""
Streamlit app: Breast Cancer Diagnosis Classifier Comparison

Lets a user upload a CSV of test data (features + a `target` column), pick one
of five trained classification models, and see the model's predictions scored
against the true labels — accuracy/AUC/precision/recall/F1/MCC, a confusion
matrix, and the full classification report.
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "kNN": "knn.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest (Ensemble)": "random_forest.joblib",
}

st.set_page_config(page_title="Breast Cancer Classifier Comparison", layout="wide")


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))
    target_names = joblib.load(os.path.join(MODEL_DIR, "target_names.joblib"))
    models = {
        label: joblib.load(os.path.join(MODEL_DIR, fname))
        for label, fname in MODEL_FILES.items()
    }
    return scaler, feature_names, target_names, models


scaler, feature_names, target_names, models = load_artifacts()

st.title("Breast Cancer Diagnosis: Classification Model Comparison")
st.markdown(
    """
This app evaluates trained classification models on the **UCI Breast Cancer
Wisconsin (Diagnostic)** dataset. Upload a test CSV (must contain the 30
numeric feature columns plus a `target` column: `0` = malignant, `1` =
benign), pick a model, and inspect its performance.
"""
)

with st.sidebar:
    st.header("1. Upload test data")
    uploaded_file = st.file_uploader("Upload test_data.csv", type=["csv"])
    st.caption("A ready-made `test_data.csv` is included in the repository root.")

    st.header("2. Select a model")
    model_choice = st.selectbox("Model", list(MODEL_FILES.keys()))

if uploaded_file is None:
    st.info("Upload `test_data.csv` from the sidebar to see results.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the uploaded file: {exc}")
    st.stop()

missing_cols = [c for c in feature_names if c not in df.columns]
if missing_cols or "target" not in df.columns:
    st.error(
        "Uploaded CSV is missing required columns.\n\n"
        f"Missing feature columns: {missing_cols if missing_cols else 'none'}\n\n"
        f"`target` column present: {'target' in df.columns}"
    )
    st.stop()

X = df[feature_names]
y_true = df["target"].astype(int)

X_scaled = scaler.transform(X)
model = models[model_choice]
y_pred = model.predict(X_scaled)
y_proba = model.predict_proba(X_scaled)[:, 1]

st.subheader(f"Results — {model_choice}")

col1, col2, col3, col4, col5, col6 = st.columns(6)
acc = accuracy_score(y_true, y_pred)
auc = roc_auc_score(y_true, y_proba)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
mcc = matthews_corrcoef(y_true, y_pred)

col1.metric("Accuracy", f"{acc:.4f}")
col2.metric("AUC", f"{auc:.4f}")
col3.metric("Precision", f"{prec:.4f}")
col4.metric("Recall", f"{rec:.4f}")
col5.metric("F1 Score", f"{f1:.4f}")
col6.metric("MCC", f"{mcc:.4f}")

left, right = st.columns(2)

with left:
    st.markdown("**Confusion Matrix**")
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

with right:
    st.markdown("**Classification Report**")
    report = classification_report(
        y_true, y_pred, target_names=[str(t) for t in target_names], output_dict=True
    )
    report_df = pd.DataFrame(report).transpose().round(4)
    st.dataframe(report_df, use_container_width=True)

st.subheader("Compare all models on this uploaded data")
comparison_rows = []
for label, mdl in models.items():
    preds = mdl.predict(X_scaled)
    proba = mdl.predict_proba(X_scaled)[:, 1]
    comparison_rows.append(
        {
            "Model": label,
            "Accuracy": accuracy_score(y_true, preds),
            "AUC": roc_auc_score(y_true, proba),
            "Precision": precision_score(y_true, preds),
            "Recall": recall_score(y_true, preds),
            "F1": f1_score(y_true, preds),
            "MCC": matthews_corrcoef(y_true, preds),
        }
    )
comparison_df = pd.DataFrame(comparison_rows).set_index("Model").round(4)
st.dataframe(comparison_df, use_container_width=True)
st.bar_chart(comparison_df[["Accuracy", "AUC", "F1"]])

st.caption(
    "Dataset: UCI Breast Cancer Wisconsin (Diagnostic), 569 instances, 30 numeric features, "
    "binary target (0 = malignant, 1 = benign)."
)

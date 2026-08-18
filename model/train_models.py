"""
Trains 5 classification models on the UCI Breast Cancer Wisconsin (Diagnostic) dataset
and saves:
  - trained model pipelines (model/*.joblib)
  - a shared StandardScaler (model/scaler.joblib)
  - the metrics comparison table (model/metrics.csv)
  - the held-out test split used for evaluation (test_data.csv, at repo root)

Run:
    python model/train_models.py
"""

import os

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)


def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target  # 0 = malignant, 1 = benign
    return X, y, data.target_names


def build_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "knn": KNeighborsClassifier(n_neighbors=7),
        "naive_bayes": GaussianNB(),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE
        ),
    }


def evaluate(name, model, X_test_scaled, y_test):
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred),
    }


def main():
    X, y, target_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs(THIS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(THIS_DIR, "scaler.joblib"))
    joblib.dump(list(X.columns), os.path.join(THIS_DIR, "feature_names.joblib"))
    joblib.dump(list(target_names), os.path.join(THIS_DIR, "target_names.joblib"))

    display_names = {
        "logistic_regression": "Logistic Regression",
        "decision_tree": "Decision Tree",
        "knn": "kNN",
        "naive_bayes": "Naive Bayes",
        "random_forest": "Random Forest (Ensemble)",
    }

    results = []
    for key, model in build_models().items():
        model.fit(X_train_scaled, y_train)
        joblib.dump(model, os.path.join(THIS_DIR, f"{key}.joblib"))
        metrics = evaluate(display_names[key], model, X_test_scaled, y_test)
        results.append(metrics)
        print(f"Trained {display_names[key]}: {metrics}")

    metrics_df = pd.DataFrame(results).set_index("Model").round(4)
    metrics_df.to_csv(os.path.join(THIS_DIR, "metrics.csv"))
    print("\nComparison table:\n", metrics_df)

    # Test split (features + true label) is what the Streamlit app accepts as
    # the uploaded CSV, and is the file required at the repo root.
    test_data = X_test.copy()
    test_data["target"] = y_test.values
    test_data.to_csv(os.path.join(REPO_ROOT, "test_data.csv"), index=False)
    print(f"\nSaved test_data.csv with {len(test_data)} rows to {REPO_ROOT}")


if __name__ == "__main__":
    main()

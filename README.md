# Breast Cancer Diagnosis — Classification Model Comparison

## a. Problem Statement

Breast cancer diagnosis relies on interpreting measurements taken from digitized images of fine needle aspirate (FNA) biopsies of breast masses. The goal of this project is to build and compare multiple supervised classification models that predict whether a breast mass is **malignant** or **benign** from a set of numeric cell-nuclei measurements, and to expose the trained models through an interactive Streamlit web application so predictions and evaluation metrics can be inspected on demand.

This is a **binary classification** problem.

## b. Dataset Description

**Dataset:** UCI Breast Cancer Wisconsin (Diagnostic) Data Set
**Source:** UCI Machine Learning Repository / built into `scikit-learn` as `sklearn.datasets.load_breast_cancer` (originally from UCI: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

| Property | Value |
|---|---|
| Instances | 569 |
| Features | 30 numeric features (mean, standard error, and "worst" value of 10 base measurements: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) |
| Target | Binary — `0 = malignant`, `1 = benign` |
| Class balance | 212 malignant, 357 benign |
| Missing values | None |

This comfortably exceeds the assignment's minimum requirements of **≥12 features** and **≥500 instances**.

A stratified 80/20 train-test split was used (`random_state=42`). All 30 features were standardized with `StandardScaler` (fit on the training split only). The held-out 20% test split (114 rows, features + true `target` label) is saved as [`test_data.csv`](./test_data.csv) at the repository root and is the file meant to be uploaded to the Streamlit app.

## c. GitHub Repository Link

> **https://github.com/Parma114/breast-cancer-classification-streamlit**

Repository contents:
```
project-folder/
│-- app.py                 # Streamlit application
│-- requirements.txt
│-- README.md
│-- test_data.csv          # held-out test split (114 rows)
│-- model/
    │-- train_models.py    # trains all 5 models, saves artifacts + metrics.csv
    │-- *.joblib            # saved trained models, scaler, feature/target names
    │-- metrics.csv         # generated comparison table
```

## d. Models Used

All 5 models below were trained on the **same** train/test split of the same dataset (`model/train_models.py`). Metrics were computed on the held-out 20% test set (114 samples).

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9211 | 0.9163 | 0.9565 | 0.9167 | 0.9362 | 0.8341 |
| kNN | 0.9737 | 0.9884 | 0.9600 | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9298 | 0.9868 | 0.9444 | 0.9444 | 0.9444 | 0.8492 |
| Random Forest (Ensemble) | 0.9561 | 0.9937 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |

*(Positive class = `1` / benign. Values also available in [`model/metrics.csv`](./model/metrics.csv).)*

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Best overall performer on this dataset. The 30 features are largely linearly separable after standardization, so a linear decision boundary already captures the malignant/benign distinction almost perfectly (Accuracy 0.9825, MCC 0.9623 — highest of all 5 models). |
| Decision Tree | Weakest model here. A single tree (depth-limited to 5 to control overfitting) partitions the feature space with axis-aligned splits, which is a poor fit for this dataset's smooth, correlated features — it has the lowest AUC (0.9163) and MCC (0.8341), i.e. it makes proportionally more confident wrong classifications than the other models. |
| kNN | Very strong, second only to Logistic Regression. Recall is a perfect 1.0 — every benign case in the test set was correctly identified — because standardized measurements of malignant vs. benign nuclei form well-separated, dense neighborhoods, which is exactly the structure kNN exploits. Precision (0.96) is slightly lower, meaning it produced a few more false positives (malignant predicted as benign) than Logistic Regression. |
| Naive Bayes | Middling performance. Gaussian Naive Bayes assumes features are conditionally independent given the class, but many of these 30 features are highly correlated by construction (mean/SE/worst of the same 10 measurements), which violates that assumption and caps its accuracy (0.9298) below the top 3 models — though its AUC (0.9868) shows the underlying probability ranking is still fairly good even when the hard decision boundary is not. |
| Random Forest (Ensemble) | Strong and robust — second-highest AUC (0.9937) after Logistic Regression, and clearly better than the single Decision Tree it is built from (Accuracy 0.9561 vs. 0.9211, MCC 0.9054 vs. 0.8341). Bagging many trees over feature/row subsets smooths out the overfitting and instability that hurt the single Decision Tree. |
| **Overall Winner for your dataset?** | **Logistic Regression.** It achieves the highest score on every single metric (Accuracy, AUC, Precision, Recall, F1, MCC), which is consistent with the dataset's features being an almost linearly separable representation of malignant vs. benign cell nuclei once standardized. |

## Streamlit App Features

The deployed app (`app.py`) supports:
- **CSV upload** of test data (sidebar) — accepts the provided `test_data.csv`
- **Model selection dropdown** — choose any of the 5 trained models
- **Evaluation metrics display** — Accuracy, AUC, Precision, Recall, F1, MCC for the selected model on the uploaded data
- **Confusion matrix** (heatmap) and full **classification report** for the selected model
- A **side-by-side comparison table + bar chart** of all 5 models evaluated on the same uploaded data

## How to Run Locally

```bash
pip install -r requirements.txt
python model/train_models.py   # regenerates model artifacts + test_data.csv (optional — already included)
streamlit run app.py
```

## Live Links

- **GitHub Repository:** https://github.com/Parma114/breast-cancer-classification-streamlit
- **Live Streamlit App:** https://njmkoh8jwknsydvp3xak26.streamlit.app/

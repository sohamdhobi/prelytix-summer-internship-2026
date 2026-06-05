# Project 4 — Loan Approval Prediction (Classification)

## Problem
Predict whether a loan application is approved (`Loan_Status` = Y/N).

## Dataset
- Source: Analytics Vidhya *Loan Prediction* problem (Kaggle mirror: `altruistdelhite04/loan-prediction-problem-dataset`).
- File: `data/train_u6lujuX_CVtuZ9i.csv` — 614 applicants, 13 columns.
- Target: `Loan_Status` (≈69% approved → imbalanced).

## What I did (maps to the 9-step rubric)
1. **Data types** — printed dtypes; flagged `Credit_History` (0/1 flag read as float → categorical).
2. **Descriptive statistics** — `describe()` + value counts; confirmed the ~69% approval imbalance.
3. **Missing values** — counted (count + %); numeric → median, categorical → mode (small dataset, so impute not drop).
4. **Duplicates** — detected and dropped.
5. **Outliers** — boxplots + IQR for `ApplicantIncome`/`CoapplicantIncome`/`LoanAmount`; **capped (winsorized)** the right-skewed tails.
6. **Visualizations (4) + insights** — approval balance, approval rate by credit history, approval by property area, income by status.
7. **Scaling + encoding (leakage-safe)** — `ColumnTransformer` (StandardScaler numeric + dense OneHot categorical), fit on train only; **stratified** 80/20 split.
8. **Models (3) + imbalance handling** — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, each in an **imblearn Pipeline with SMOTE** (applied to training folds only).
9. **Comparison** — Accuracy/Precision/Recall/F1/ROC-AUC table + a confusion matrix per model + metric bar chart.

**Project-specific tasks done:** dropped `Loan_ID`; handled missing values; addressed class imbalance with **SMOTE** and reported Precision/Recall/F1 (not just accuracy).

## Results (real numbers from the executed notebook)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **LogisticRegression** | **0.8455** | **0.8667** | **0.9176** | **0.8914** | **0.8743** |
| RandomForest | 0.7967 | 0.8333 | 0.8824 | 0.8571 | 0.7862 |
| DecisionTree | 0.7642 | 0.8415 | 0.8118 | 0.8263 | 0.7348 |

## Best model & why
**Logistic Regression** — best on every metric (F1 0.891, ROC-AUC 0.874). On this small, imbalanced
dataset the linear model paired with SMOTE generalizes better than the tree models and stays
interpretable. Saved to `models/best_model.joblib`; metrics in `models/results.csv`.

**Dominant driver:** `Credit_History` — a clean credit history dramatically raises approval odds.

## How to run
```bash
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 4-loan-approval-prediction/notebook.ipynb
```

# Project 2 — Customer Churn Prediction (Classification)

## Problem
Predict whether a telecom customer will **churn** (`Churn` = Yes/No).

## Dataset
- Source: IBM sample *Telco Customer Churn* dataset (Kaggle: `blastchar/telco-customer-churn`).
- File: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — 7,043 customers, 21 columns.
- Target: `Churn` (≈27% Yes → imbalanced).

## What I did (maps to the 9-step rubric)
1. **Data types** — printed dtypes; flagged `TotalCharges` (text, should be numeric) and `SeniorCitizen` (0/1 flag).
2. **Descriptive statistics** — `describe()` + value counts; confirmed the ~27% churn imbalance.
3. **Missing values** — `TotalCharges` blanks (11 rows, tenure-0 customers) coerced to NaN then median-imputed.
4. **Duplicates** — detected and dropped exact duplicates.
5. **Outliers** — boxplots + IQR fence for `tenure`/`MonthlyCharges`/`TotalCharges`; values are legitimate, so kept (no capping).
6. **Visualizations (4) + insights** — churn balance, churn rate by contract, tenure by churn, monthly charges by churn.
7. **Scaling + encoding (leakage-safe)** — `ColumnTransformer` (StandardScaler numeric + OneHot categoricals) in each `Pipeline`, fit on train only; **stratified** 80/20 split.
8. **Models (3)** — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier.
9. **Comparison** — Accuracy/Precision/Recall/F1/ROC-AUC table + a confusion matrix per model + metric bar chart.

**Project-specific tasks done:** dropped `customerID`; converted `TotalCharges` from text (with blanks) to numeric.

## Results (real numbers from the executed notebook)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **LogisticRegression** | **0.8028** | **0.6610** | 0.5242 | **0.5847** | **0.8403** |
| RandomForest | 0.7815 | 0.6140 | 0.4704 | 0.5327 | 0.8170 |
| DecisionTree | 0.7153 | 0.4646 | 0.4946 | 0.4792 | 0.6458 |

## Best model & why
**Logistic Regression** — highest ROC-AUC (0.840) and F1, with the best precision. On imbalanced churn data,
ROC-AUC and F1 matter more than raw accuracy, and the linear model both generalizes best and stays interpretable.
Saved to `models/best_model.joblib`; metrics in `models/results.csv`.

**Churn drivers (from EDA):** month-to-month contracts, low tenure, and high monthly charges.

## How to run
```bash
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 2-customer-churn-prediction/notebook.ipynb
```

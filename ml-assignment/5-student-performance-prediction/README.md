# Project 5 — Student Performance (Regression + Classification)

## Problem
Two tasks on the same data:
- **(a) Regression:** predict `average_score` (mean of math/reading/writing).
- **(b) Classification:** predict `pass_fail` (Pass if `average_score ≥ 40`, else Fail).

## Dataset
- Source: Kaggle *Students Performance in Exams* (`spscientist/students-performance-in-exams`).
- File: `data/StudentsPerformance.csv` — 1,000 students, 8 columns (5 demographic categoricals + 3 exam scores).

## What I did (maps to the 9-step rubric)
1. **Data types** — 3 numeric exam scores + 5 categorical demographics.
2. **Descriptive statistics** — `describe()` for scores + value counts for the categoricals.
3. **Missing values** — detected (count + %); dataset is clean (none to impute).
4. **Duplicates** — detected and dropped.
5. **Outliers** — boxplot + IQR on `average_score`; the few low outliers are genuine Fail students, kept (target not capped).
6. **Visualizations (4) + insights** — score distribution, score by test-prep, score by lunch, score by parental education.
7. **Scaling + encoding (leakage-safe)** — parental education **ordinal-encoded** then **StandardScaler**; other
   demographics **OneHot** — all in one shared `ColumnTransformer` fit on train only. Stratified split for classification.
8. **Models** — *Regression:* LinearRegression, RandomForestRegressor, GradientBoostingRegressor.
   *Classification:* LogisticRegression, DecisionTreeClassifier, RandomForestClassifier (`class_weight='balanced'`).
9. **Comparison** — separate tables per task: MAE/RMSE/R² (regression) and Accuracy/Precision/Recall/F1/ROC-AUC + confusion matrices (classification).

**Project-specific tasks done:** created `average_score` and `pass_fail`; **dropped the three raw score
columns before training** to prevent leakage (so models learn from demographics only).

## Results (real numbers from the executed notebook)
### (a) Regression — target `average_score`
| Model | MAE | RMSE | R² |
|---|---|---|---|
| **LinearRegression** | **9.680** | **12.528** | **0.2543** |
| GradientBoosting | 10.285 | 13.448 | 0.1408 |
| RandomForest | 11.564 | 15.029 | -0.0731 |

### (b) Classification — target `pass_fail`
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **LogisticRegression** | 0.7513 | 0.9931 | 0.7487 | 0.8537 | **0.8896** |
| RandomForest | 0.8477 | 0.9763 | 0.8639 | 0.9167 | 0.6837 |
| DecisionTree | 0.8426 | 0.9762 | 0.8586 | 0.9136 | 0.5969 |

## Best models & why
- **Regression → LinearRegression** (lowest RMSE / highest R²). R² is modest (~0.25) *by design*: the
  predictive score columns were removed to avoid leakage, so only demographics remain and they explain
  just part of performance. The tree models overfit this small, purely-categorical feature set
  (RandomForest even goes slightly negative R²).
- **Classification → LogisticRegression** (highest **ROC-AUC**, 0.890). With `class_weight='balanced'` it
  ranks the rare Fail cases best — the right objective on a heavily imbalanced target — whereas the tree
  models score higher raw accuracy/F1 by leaning toward the majority Pass class (ROC-AUC ≈ 0.6–0.7).

Saved to `models/best_model_regression.joblib` and `models/best_model_classification.joblib`
(metrics in `models/results_regression.csv` and `models/results_classification.csv`).

**Key factors (from EDA):** test-prep completion, lunch type, and parental education.

## How to run
```bash
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 5-student-performance-prediction/notebook.ipynb
```

# ML Assignment — Five Machine-Learning Projects

Five self-contained ML projects, each in its own folder with `data/`, `notebook.ipynb`, `README.md`,
and `models/`. Every notebook follows the same **9-step grading rubric** and was **executed end-to-end**,
so all outputs (tables, plots, metrics) are real — no fabricated numbers. `random_state=42` throughout.

## Projects & best results

| # | Project | Type | Best model | Headline metric |
|---|---------|------|-----------|-----------------|
| 1 | [Taxi Fare](1-taxi-fare-prediction) | Regression | **LightGBM** | R² 0.864 · RMSE 2.02 |
| 2 | [Customer Churn](2-customer-churn-prediction) | Classification | **LogisticRegression** | ROC-AUC 0.840 · F1 0.585 |
| 3 | [House Price](3-house-price-prediction) | Regression | **LinearRegression** | R² 0.884 · RMSE 24,658 |
| 4 | [Loan Approval](4-loan-approval-prediction) | Classification | **LogisticRegression** | F1 0.891 · ROC-AUC 0.874 |
| 5 | [Student Performance](5-student-performance-prediction) | Regression + Classification | **LinearRegression** / **LogisticRegression** | R² 0.254 · ROC-AUC 0.890 |

## The 9-step rubric (every notebook, with a clear heading per step)
1. Identify data types · 2. Descriptive statistics · 3. Missing values · 4. Duplicates · 5. Outliers ·
6. ≥3 visualizations + insights · 7. Scale numeric + encode categorical (leakage-safe `ColumnTransformer`
+ `Pipeline`, fit on train only) · 8. Train ≥3 models · 9. Compare models + pick best.
- Regression → MAE, RMSE, R² (+ bar chart). Classification → Accuracy, Precision, Recall, F1, ROC-AUC (+ confusion matrix per model).

## Environment
A shared virtual environment lives at `ml-assignment/.venv` (Python 3.14). Packages are in `requirements.txt`
(pandas 3.0, numpy 2.4, scikit-learn 1.8, matplotlib, seaborn, lightgbm, xgboost, imbalanced-learn, joblib, jupyter).
A Jupyter kernel **"Python (ml-assignment)"** is registered.

### Run a notebook
```bash
# from this ml-assignment/ folder
.venv/bin/jupyter lab          # then open any notebook, kernel: "Python (ml-assignment)", Run All
# or execute headless:
.venv/bin/jupyter nbconvert --to notebook --execute --inplace 1-taxi-fare-prediction/notebook.ipynb
```

### Recreate the environment from scratch
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name ml-assignment --display-name "Python (ml-assignment)"
```

## Data provenance
The CSVs were fetched from public mirrors of the original Kaggle datasets (the Kaggle pages require login).
The **schemas and contents match the official datasets**:
- Taxi: first 250k rows of the NYC Taxi Fare `train.csv` (notebook reads 200k) — Hugging Face `JosephFeig/NYC-Taxi`.
- Churn: IBM Telco sample (`IBM/telco-customer-churn-on-icp4d`).
- House: Ames `train.csv`/`test.csv` (`manavkapadnis/House-prices-Advanced-regression-techniques`).
- Loan: Analytics Vidhya 614-row `train_u6lujuX_CVtuZ9i.csv` (`souravroy0708/ML_LoanPrediction`).
- Student: `StudentsPerformance.csv` (`rashida048/Datasets`).

If you prefer the official files, download them from Kaggle and drop them into each project's `data/` folder
(same filenames) — the notebooks will run unchanged.

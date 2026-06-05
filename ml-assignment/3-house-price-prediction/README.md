# Project 3 — House Price Prediction (Regression)

## Problem
Predict a home's sale price (`SalePrice`, USD) for houses in Ames, Iowa.

## Dataset
- Source: Kaggle *House Prices: Advanced Regression Techniques*.
- File: `data/train.csv` — 1,460 homes, 79 explanatory features + `SalePrice`. (`data/test.csv` is the
  unlabeled competition test set, included for reference; modeling uses `train.csv`.)

## What I did (maps to the 9-step rubric)
1. **Data types** — ~36 numeric / ~43 categorical; noted many categoricals use `NA` to mean "absent".
2. **Descriptive statistics** — `describe()` for key columns; confirmed `SalePrice` right-skew (skew ≈ 1.9).
3. **Missing values** — counted (count + %); handled **semantically**: `NA → "None"` for absent-feature
   columns (Garage*, Bsmt*, PoolQC, Alley, Fence, …); `GarageYrBlt`/`MasVnrArea → 0`;
   `LotFrontage → neighborhood median`; residual numerics → median, categoricals → mode.
4. **Duplicates** — detected and dropped.
5. **Outliers** — boxplots + IQR for `SalePrice`/`GrLivArea`; the target is **not** capped; removed the
   well-known high-leverage rows (`GrLivArea > 4000` sold cheaply).
6. **Visualizations (4) + insights** — SalePrice distribution, price vs living area, price by overall quality, correlation heatmap.
7. **Scaling + encoding (leakage-safe)** — `ColumnTransformer` with per-type sub-pipelines
   (median-impute + StandardScaler for numeric; mode-impute + OneHot for categorical), fit on train only; 80/20 split.
8. **Models (3)** — LinearRegression, Ridge, RandomForestRegressor.
9. **Comparison** — MAE/RMSE/R² table + bar charts; best model saved.

**Project-specific tasks done:** semantic missing-value handling (NA = None); feature engineering
(`TotalSF`, `HouseAge`, `TotalBath`); **feature selection** — dropped near-constant columns and kept
the 12 numerics most correlated with `SalePrice` plus a curated set of informative categoricals.

## Results (real numbers from the executed notebook)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| **LinearRegression** | 18,366.10 | **24,658.10** | **0.8842** |
| Ridge | 18,475.21 | 24,874.19 | 0.8821 |
| RandomForest | **17,932.23** | 25,655.32 | 0.8746 |

## Best model & why
**LinearRegression** — selected on **lowest RMSE / highest R²** (≈0.884, ~88% of price variance explained).
The three models are very close: RandomForest has the best MAE, but after careful feature selection the
relationship between the curated features and `SalePrice` is largely linear, so the linear model edges
ahead on RMSE/R². Saved to `models/best_model.joblib`; metrics in `models/results.csv`.

## How to run
```bash
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 3-house-price-prediction/notebook.ipynb
```

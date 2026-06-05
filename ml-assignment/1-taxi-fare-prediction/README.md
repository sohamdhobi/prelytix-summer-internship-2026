# Project 1 — NYC Taxi Fare Prediction (Regression)

## Problem
Predict the **total fare** of a New York City taxi trip (`fare_amount`, in USD) from the
pickup/dropoff coordinates, the pickup timestamp, and the passenger count.

## Dataset
- Source: Kaggle *New York City Taxi Fare Prediction* competition.
- File: `data/train.csv` — a 250,000-row sample of the original training set. The notebook reads the
  **first 200,000 rows** (`nrows=200000`); the full competition file is ~5.5 GB / 55M rows.
- Columns: `key`, `fare_amount` (target), `pickup_datetime`, `pickup_longitude`, `pickup_latitude`,
  `dropoff_longitude`, `dropoff_latitude`, `passenger_count`.

## What I did (maps to the 9-step rubric)
1. **Data types** — printed dtypes; classified numeric vs categorical (`pickup_datetime`/`key` are text).
2. **Descriptive statistics** — `describe()` for numeric columns + `passenger_count` value counts; exposed dirty values (negative fares, 0 passengers, off-map coordinates).
3. **Missing values** — counted (count + %); dropped the <1% of rows missing essential timestamp/coordinate/target values.
4. **Duplicates** — detected and dropped exact duplicate rows.
5. **Outliers** — boxplots for `fare_amount` and `distance_km`; **IQR capping (winsorize)** so sample size is preserved.
6. **Visualizations (4) + insights** — fare distribution, fare vs distance, average fare by hour, correlation heatmap.
7. **Scaling + encoding (leakage-safe)** — `ColumnTransformer` (StandardScaler on numeric, OneHot on the engineered `time_of_day` category) inside each model `Pipeline`, fit on **train only**; 80/20 split.
8. **Models (4)** — LinearRegression, RandomForestRegressor, GradientBoostingRegressor, LGBMRegressor.
9. **Comparison** — MAE / RMSE / R² table + bar charts; best model saved.

**Feature engineering:** extracted `hour`, `weekday`, `month`, `year` from the pickup timestamp;
computed `distance_km` with the **haversine** formula; bucketed hour into a `time_of_day` category.
Dropped physically impossible rows (fare ≤ 0, passengers ∉ [1,6], coordinates outside a NYC bounding box, zero distance).

## Results (real numbers from the executed notebook)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| **LightGBM** | **1.2612** | **2.0182** | **0.8635** |
| RandomForest | 1.3607 | 2.1305 | 0.8479 |
| GradientBoosting | 1.4701 | 2.2354 | 0.8326 |
| LinearRegression | 1.6252 | 2.4484 | 0.7991 |

## Best model & why
**LightGBM** — lowest MAE and RMSE and highest R² (≈0.86, i.e. it explains ~86% of fare variance).
Gradient-boosted trees model the non-linear interaction between trip distance, time of day, and
location far better than linear regression, while training quickly. Saved to `models/best_model.joblib`
(the full pipeline, including preprocessing). Metrics table saved to `models/results.csv`.

## How to run
```bash
# from the ml-assignment/ folder (shared venv)
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 1-taxi-fare-prediction/notebook.ipynb
# or open notebook.ipynb in Jupyter and Run All (kernel: "Python (ml-assignment)")
```

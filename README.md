# Agricultural Yield Analysis & Prediction

An end-to-end, leakage-free regression workflow predicting crop yield (`Yield`) across 345,336 Indian agricultural records (`APY.csv`), comparing Ridge Regression against `HistGradientBoostingRegressor`.

## Problem Statement

Predict agricultural crop yield from geographic, temporal, seasonal, cultivation area, and production data while handling heavy right-skew and high-cardinality categorical features at scale.

## Dataset Overview

* **File:** `data/APY.csv`
* **Shape:** 345,336 rows × 8 columns (`State`, `District`, `Crop`, `Crop_Year`, `Season`, `Area`, `Production`, `Yield`)
* **Missingness:** Minor missing values (<1.5%) in `Crop` (9 rows) and `Production` (4,948 rows)
* **Target Distribution:** Heavily right-skewed (`Yield` ranges from `0` to `43,958.33`)

## Approach & Pipeline

1. **Data Cleaning & EDA:** Stripped whitespace from column headers, audited missingness, and visualized target skewness.
2. **Preprocessing (`ColumnTransformer`):**
   * **Numerical features:** Median imputation + `StandardScaler`
   * **Categorical features:** Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`
3. **Model Comparison:** Benchmarked Ridge Regression against `HistGradientBoostingRegressor` on an 80/20 train-test split.
4. **Diagnostics:** Evaluated actual vs. predicted alignment and zoomed residual error distributions (`[-100, 100]`).

## Key Results

| Model | $R^2$ Score | MAE | RMSE |
| :--- | :---: | :---: | :---: |
| Ridge Regression | 0.7750 | 62.2311 | 439.4165 |
| **Hist Gradient Boosting (Best)** | **0.9325** | **17.0715** | **240.6451** |

## Domain Insights

* **Mainstream Crops:** Tight residual clustering around zero (IQR: `-1.85` to `-0.46`) confirms high predictability for standard seasonal crops.
* **Non-Linear Interactions:** The large performance jump over Ridge Regression highlights strong non-linear interactions across districts, crops, and seasons.
* **Specialty Cash Crops:** Upper-tail outliers reflect intensive cash crops where soil, irrigation, and fertilizer features would further tighten accuracy.

## Repository Structure

```text
agricultural-yield-prediction/
├── data/
│   └── APY.csv
├── Agricultural_Yield_Prediction_Improved.ipynb
└── README.md
```

## How to Run

1. Install dependencies:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
2. Place `APY.csv` inside the `data/` folder and run `Agricultural_Yield_Prediction_Improved.ipynb`.

---

**Author:** Created by **Shivam Sharma**
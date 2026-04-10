# MSE 433 — Retail Shelf Optimization

End-to-end pipeline: **EDA → feature engineering → regression (Linear / RF / XGBoost) → MILP front-aisle assignment → Streamlit dashboard → optional random-layout baseline.**

## What’s included

| Path | Purpose |
|------|---------|
| `retail_data.csv` | Raw assortment (~43,750 rows → ~43,400 SKUs after cleaning) |
| `src/data_preprocessing.py` | Load, validate, engineer revenue, return-adjusted metrics, `shelf_value_score` |
| `src/eda.py` | Write exploratory figures to `report/figures/` |
| `src/regression_models.py` | Nested CV for **Optimal Discount**, final XGBoost, SHAP, sensitivity; saves `discount_model.joblib` |
| `src/optimization.py` | Per-season MILP for **32** shelf slots; uses XGBoost-predicted discount for profit when `discount_model.joblib` exists |
| `src/random_baseline.py` | Compare MILP layouts vs. 1,000 random layouts; `random_baseline.json` + `milp_vs_random.png` |
| `dashboard/app.py` | Streamlit app (4 tabs: Overview, Product explorer, Shelf layout, Optimization controls) |
| `artifacts/` | `retail_processed.csv`, `layouts_greedy.json`, `regression_report.json`, `discount_model.joblib`, `random_baseline.json`, etc. |

## Quickstart

From the project root (Windows example):

```powershell
cd C:\path\to\MSE433_Final
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/data_preprocessing.py
python src/eda.py
python src/regression_models.py    # ~1–5 min; trains XGBoost used by optimization
python src/optimization.py         # builds seasonal layouts (needs joblib from prior step)
python src/random_baseline.py      # optional: MILP vs random comparison chart
streamlit run dashboard/app.py
```

Use `python -m streamlit run dashboard/app.py` if `streamlit` is not on your PATH.

## Reproducing outputs

| Step | Command | Main outputs |
|------|---------|----------------|
| 1 | `python src/data_preprocessing.py` | `artifacts/retail_processed.csv`, `cleaning_report.json` |
| 2 | `python src/eda.py` | `report/figures/eda_*.png` |
| 3 | `python src/regression_models.py` | `report/figures/shap_summary_xgb.png`, `residuals_oof_xgb.png`, `artifacts/regression_report.json`, `artifacts/discount_model.joblib` |
| 4 | `python src/optimization.py` | `artifacts/layouts_greedy.json` |
| 5 | `python src/random_baseline.py` | `artifacts/random_baseline.json`, `report/figures/milp_vs_random.png` |

Run steps **1 → 3** before **4** so the MILP can load the trained discount model for profit scoring.

## Store geometry

- **One** front-aisle fixture: **4** shelves × **8** facings = **32** slots.  
- Shelves **2–3** use visibility multiplier **1.0**; shelves **1** and **4** use **0.60**.

## Modeling & optimization (short)

- **Regression:** `Optimal Discount` is the target; Linear Regression, Random Forest, and tuned XGBoost are compared with nested cross-validation; the fitted XGBoost pipeline is saved for reuse.  
- **Shelf MILP:** Maximizes visibility-weighted profit subject to markdown share cap, brand cap, at least one SKU per category in the candidate set, and one product per slot. Candidate pools are **season-prioritised** (~70% exact-season SKUs) so Spring/Summer/Rainy/Winter layouts differ.  
- **Dashboard:** Data are cached by file modification time; use **Clear Streamlit cache & reload** in the sidebar after regenerating artifacts. **Optimization controls** can re-solve and overwrite one season in `layouts_greedy.json`.

## Random baseline

`random_baseline.py` draws **1,000** random 32-product layouts per season from in-stock, same-season products (same visibility weights as the MILP) and compares the distribution to the saved MILP objective. See `report/figures/milp_vs_random.png`.

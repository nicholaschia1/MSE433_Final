"""
Regression models with nested CV, SHAP, and sensitivity analysis (Optimal Discount).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)

import sys

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data_preprocessing import PROCESSED_PATH, build_processed_dataset

PROJECT_ROOT = _SRC.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIG_DIR = PROJECT_ROOT / "report" / "figures"

NUM_FEATURES = [
    "Original_Price",
    "Competitor_Price",
    "Seasonality_Factor",
    "Markdown_1",
    "Markdown_2",
    "Markdown_3",
    "Markdown_4",
    "Historical_Sales",
    "Stock_Level",
    "Customer Ratings",
    "Return Rate",
    "price_ratio",
]
CAT_FEATURES = ["Category", "Brand", "Season", "Promotion_Type"]
TARGET = "Optimal Discount"


def load_xy(max_rows: int | None = None, random_state: int = 42):
    if not PROCESSED_PATH.exists():
        build_processed_dataset()
    df = pd.read_csv(PROCESSED_PATH)
    df = df.dropna(subset=NUM_FEATURES + CAT_FEATURES + [TARGET])
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state)
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    y = df[TARGET].values
    cols = ["Category", "Season", "Original_Price"]
    if "Product_ID" in df.columns:
        cols.insert(2, "Product_ID")
    meta = df[cols].copy()
    meta["price_tier"] = pd.qcut(
        meta["Original_Price"], q=3, labels=["low", "mid", "high"], duplicates="drop"
    )
    return X, y, meta


def _make_preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )


def nested_cv_evaluation(X: pd.DataFrame, y: np.ndarray, outer_splits: int = 3, random_state: int = 0):
    """Outer CV report; inner grid for XGBoost only (RF/light tunings fixed)."""
    outer = KFold(n_splits=outer_splits, shuffle=True, random_state=random_state)
    rows = []
    oof_pred = np.zeros(len(y))

    for fold, (tr_idx, te_idx) in enumerate(outer.split(X)):
        Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        pre = _make_preprocessor()
        Xtr_t = pre.fit_transform(Xtr)
        Xte_t = pre.transform(Xte)

        models = {
            "LinearRegression": LinearRegression(),
            "RandomForest": RandomForestRegressor(
                n_estimators=120, max_depth=18, random_state=random_state, n_jobs=-1
            ),
        }
        inner = KFold(n_splits=2, shuffle=True, random_state=random_state + fold)
        xgb = GridSearchCV(
            XGBRegressor(
                random_state=random_state,
                objective="reg:squarederror",
                n_jobs=-1,
                tree_method="hist",
            ),
            param_grid={
                "max_depth": [4, 6],
                "learning_rate": [0.05, 0.1],
                "n_estimators": [100, 200],
                "subsample": [0.9],
            },
            cv=inner,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        models["XGBoost"] = xgb

        fold_metrics = {}
        for name, est in models.items():
            est.fit(Xtr_t, ytr)
            pred = est.predict(Xte_t)
            fold_metrics[name] = {
                "rmse": float(np.sqrt(mean_squared_error(yte, pred))),
                "mae": float(mean_absolute_error(yte, pred)),
                "r2": float(r2_score(yte, pred)),
            }
        # keep best model for this fold by MAE (XGB usually)
        best_name = min(fold_metrics, key=lambda k: fold_metrics[k]["mae"])
        best = models[best_name]
        oof_pred[te_idx] = best.predict(Xte_t)
        row: dict = {"fold": fold, "best_model": best_name}
        for name, fm in fold_metrics.items():
            for metric_name, val in fm.items():
                row[f"{name}_{metric_name}"] = val
        rows.append(row)

    overall = {
        "rmse": float(np.sqrt(mean_squared_error(y, oof_pred))),
        "mae": float(mean_absolute_error(y, oof_pred)),
        "r2": float(r2_score(y, oof_pred)),
    }
    return rows, overall, oof_pred


def error_by_stratum(y_true: np.ndarray, y_pred: np.ndarray, meta: pd.DataFrame) -> dict:
    out = {}
    for col in ["Category", "Season"]:
        if col not in meta.columns:
            continue
        mae_by = {}
        for val in meta[col].unique():
            mask = (meta[col] == val).values
            if mask.sum() > 20:
                mae_by[str(val)] = float(mean_absolute_error(y_true[mask], y_pred[mask]))
        out[col] = mae_by
    if "price_tier" in meta.columns:
        mae_by = {}
        for val in meta["price_tier"].astype(str).unique():
            mask = (meta["price_tier"].astype(str) == val).values
            if mask.sum() > 20:
                mae_by[val] = float(mean_absolute_error(y_true[mask], y_pred[mask]))
        out["price_tier"] = mae_by
    return out


def sensitivity_seasonality(
    preprocessor: ColumnTransformer,
    model,
    X_sample: pd.DataFrame,
    perturb: float = 0.2,
) -> dict:
    base = model.predict(preprocessor.transform(X_sample))
    X_up = X_sample.copy()
    X_down = X_sample.copy()
    X_up["Seasonality_Factor"] *= 1 + perturb
    X_down["Seasonality_Factor"] *= 1 - perturb
    p_up = model.predict(preprocessor.transform(X_up))
    p_down = model.predict(preprocessor.transform(X_down))
    return {
        "mean_abs_delta_up": float(np.mean(np.abs(p_up - base))),
        "mean_abs_delta_down": float(np.mean(np.abs(p_down - base))),
    }


def train_final_xgb(X: pd.DataFrame, y: np.ndarray, random_state: int = 0):
    pre = _make_preprocessor()
    Xt = pre.fit_transform(X)
    inner = KFold(n_splits=3, shuffle=True, random_state=random_state)
    gs = GridSearchCV(
        XGBRegressor(random_state=random_state, objective="reg:squarederror", n_jobs=-1, tree_method="hist"),
        param_grid={
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "n_estimators": [150, 250],
        },
        cv=inner,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    gs.fit(Xt, y)
    return pre, gs.best_estimator_, gs.best_params_


def shap_summary(pre: ColumnTransformer, model: XGBRegressor, X: pd.DataFrame, sample_n: int = 2000):
    Xt = pre.transform(X.sample(n=min(sample_n, len(X)), random_state=0))
    feature_names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(Xt)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, Xt, feature_names=feature_names, show=False)
    plt.tight_layout()
    path_shap = FIG_DIR / "shap_summary_xgb.png"
    plt.savefig(path_shap, dpi=150, bbox_inches="tight")
    plt.close()
    return str(path_shap)


def residual_plots(y_true: np.ndarray, y_pred: np.ndarray, meta: pd.DataFrame):
    res = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_pred, res, alpha=0.15, s=8)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xlabel("Predicted Optimal Discount")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs predicted")
    if "Category" in meta.columns:
        for cat in meta["Category"].unique():
            m = meta["Category"].values == cat
            axes[1].scatter(y_pred[m], res[m], alpha=0.2, s=8, label=str(cat))
        axes[1].legend(markerscale=2)
        axes[1].set_xlabel("Predicted")
        axes[1].set_title("Residuals by category")
    plt.tight_layout()
    p = FIG_DIR / "residuals_oof_xgb.png"
    plt.savefig(p, dpi=150)
    plt.close()
    return str(p)


def main(sample_size: int = 18_000):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y, meta = load_xy(max_rows=sample_size)
    print("Nested CV (outer=3)...")
    fold_rows, overall_oof, oof_pred = nested_cv_evaluation(X, y, outer_splits=3)
    print("Train final XGBoost + SHAP...")
    pre, model, best_params = train_final_xgb(X, y)
    shap_path = shap_summary(pre, model, X)
    sens = sensitivity_seasonality(pre, model, X.sample(n=min(3000, len(X)), random_state=1))
    strat = error_by_stratum(y, oof_pred, meta)
    residual_plots(y, oof_pred, meta)

    report = {
        "nested_cv_fold_summary": fold_rows,
        "oof_stacking_overall": overall_oof,
        "final_xgb_best_params": best_params,
        "sensitivity_seasonality_perturb_20pct": sens,
        "stratified_mae_oof": strat,
        "shap_plot": shap_path,
        "n_samples": len(X),
    }
    out_json = ARTIFACTS_DIR / "regression_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    # Save fitted bundle for dashboard
    import joblib

    bundle = {"preprocessor": pre, "xgb_model": model, "feature_columns": NUM_FEATURES + CAT_FEATURES}
    joblib.dump(bundle, ARTIFACTS_DIR / "discount_model.joblib")
    print(f"Saved {out_json}")
    return report


if __name__ == "__main__":
    main()

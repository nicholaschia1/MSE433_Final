"""
Data loading, cleaning, validation, and feature engineering for retail_data.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "retail_data.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROCESSED_PATH = ARTIFACTS_DIR / "retail_processed.csv"
CLEANING_REPORT_PATH = ARTIFACTS_DIR / "cleaning_report.json"


def load_raw_data(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or DATA_PATH
    return pd.read_csv(path)


def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report: dict = {
        "rows_in": int(len(df)),
        "duplicates_removed": 0,
        "nulls_dropped": 0,
        "outliers_clipped": 0,
    }
    df = df.copy()
    if df.duplicated().any():
        report["duplicates_removed"] = int(df.duplicated().sum())
        df = df.drop_duplicates()

    # Numeric columns
    price_cols = ["Original_Price", "Competitor_Price"]
    markdown_cols = ["Markdown_1", "Markdown_2", "Markdown_3", "Markdown_4"]
    sales_cols = [
        "Historical_Sales",
        "Sales_After_M1",
        "Sales_After_M2",
        "Sales_After_M3",
        "Sales_After_M4",
    ]
    for c in price_cols + markdown_cols + sales_cols + [
        "Seasonality_Factor",
        "Stock_Level",
        "Customer Ratings",
        "Return Rate",
        "Optimal Discount",
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    null_before = df.isna().sum().sum()
    df = df.dropna()
    report["nulls_dropped"] = int(null_before)  # approximate

    # Range validation: clamp markdowns and ratings to plausible ranges
    for mc in markdown_cols:
        if mc in df.columns:
            bad = (df[mc] < 0) | (df[mc] > 1)
            report["outliers_clipped"] += int(bad.sum())
            df.loc[df[mc] < 0, mc] = 0
            df.loc[df[mc] > 1, mc] = 1

    if "Customer Ratings" in df.columns:
        df.loc[df["Customer Ratings"] < 1, "Customer Ratings"] = 1
        df.loc[df["Customer Ratings"] > 5, "Customer Ratings"] = 5

    df = df[df["Original_Price"] > 0]
    df = df[df["Competitor_Price"] > 0]

    report["rows_out"] = int(len(df))
    return df, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    md = ["Markdown_1", "Markdown_2", "Markdown_3", "Markdown_4"]
    sf = [
        "Sales_After_M1",
        "Sales_After_M2",
        "Sales_After_M3",
        "Sales_After_M4",
    ]

    df["revenue_base"] = df["Original_Price"] * df["Historical_Sales"]
    for i, (mcol, scol) in enumerate(zip(md, sf), start=1):
        df[f"revenue_m{i}"] = df["Original_Price"] * (1 - df[mcol]) * df[scol]

    for i in range(1, 5):
        df[f"profit_delta_m{i}"] = df[f"revenue_m{i}"] - df["revenue_base"]

    eps = 1e-6
    for mcol, scol, i in zip(md, sf, range(1, 5)):
        denom = (df[mcol] * df["Historical_Sales"]).replace(0, np.nan)
        df[f"elasticity_m{i}"] = (df[scol] - df["Historical_Sales"]) / (denom + eps)
        df[f"elasticity_m{i}"] = df[f"elasticity_m{i}"].replace([np.inf, -np.inf], np.nan)

    df["price_ratio"] = df["Original_Price"] / df["Competitor_Price"]

    # Best markdown level by profit lift
    delta_cols = [f"profit_delta_m{i}" for i in range(1, 5)]
    idx = df[delta_cols].values.argmax(axis=1)
    df["best_markdown_level"] = idx + 1

    # Return-adjusted best revenue among markdowns
    rev_cols = [f"revenue_m{i}" for i in range(1, 5)]
    rr = df["Return Rate"] / 100.0
    best_rev = df[rev_cols].max(axis=1)
    df["return_adjusted_revenue_base"] = df["revenue_base"] * (1 - rr)
    df["return_adjusted_best_revenue"] = best_rev * (1 - rr)

    # Composite shelf value for ranking candidates (normalize components)
    def _norm(s: pd.Series) -> pd.Series:
        return (s - s.min()) / (s.max() - s.min() + eps)

    df["shelf_value_score"] = (
        0.35 * _norm(df["return_adjusted_best_revenue"])
        + 0.25 * _norm(df["Seasonality_Factor"].fillna(1))
        + 0.2 * _norm(df["Customer Ratings"].fillna(df["Customer Ratings"].median()))
        + 0.2 * _norm(df["Historical_Sales"])
    )
    return df


def build_processed_dataset(
    csv_path: Path | None = None,
    out_path: Path | None = None,
) -> pd.DataFrame:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data(csv_path)
    clean, rep = validate_and_clean(raw)
    engineered = engineer_features(clean)
    out = out_path or PROCESSED_PATH
    engineered.to_csv(out, index=False)
    with open(CLEANING_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return engineered


if __name__ == "__main__":
    df = build_processed_dataset()
    print(f"Processed {len(df)} rows -> {PROCESSED_PATH}")

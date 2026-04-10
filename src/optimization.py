"""
Shelf layout optimization for a single front-store aisle:
4 shelves x 8 products = 32 slots.
With only 32 slots, the PuLP MILP solver finds the provably optimal assignment.

When the trained XGBoost model (discount_model.joblib) is available, each
candidate's profit is computed from the model-predicted optimal discount
interpolated against known markdown/sales tiers, rather than from the
simple best-tier heuristic.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pulp

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data_preprocessing import PROCESSED_PATH, build_processed_dataset

PROJECT_ROOT = _SRC.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

NUM_SHELVES = 4
SLOTS_PER_SHELF = 8
TOTAL_SLOTS = NUM_SHELVES * SLOTS_PER_SHELF  # 32

_XGB_FEATURES = [
    "Original_Price", "Competitor_Price", "Seasonality_Factor",
    "Markdown_1", "Markdown_2", "Markdown_3", "Markdown_4",
    "Historical_Sales", "Stock_Level", "Customer Ratings", "Return Rate",
    "price_ratio", "Category", "Brand", "Season", "Promotion_Type",
]

_xgb_bundle_mtime: float | None = None
_xgb_bundle: dict | None = None


def _get_xgb_bundle() -> dict | None:
    """Load discount_model.joblib once per process (or after file is replaced)."""
    global _xgb_bundle_mtime, _xgb_bundle
    model_path = ARTIFACTS_DIR / "discount_model.joblib"
    if not model_path.exists():
        return None
    mtime = model_path.stat().st_mtime
    if _xgb_bundle is None or _xgb_bundle_mtime != mtime:
        import joblib
        _xgb_bundle = joblib.load(model_path)
        _xgb_bundle_mtime = mtime
    return _xgb_bundle


def shelf_visibility(shelf_1based: int) -> float:
    """Visibility multiplier for a 4-shelf front aisle (bottom=1, top=4).
    Shelves 2-3 are at eye level and get full value."""
    if shelf_1based in (2, 3):
        return 1.0
    return 0.60


def build_slots() -> list[dict[str, Any]]:
    slots = []
    sid = 0
    for sh in range(1, NUM_SHELVES + 1):
        vis = shelf_visibility(sh)
        for pos in range(SLOTS_PER_SHELF):
            slots.append(
                {
                    "slot_id": sid,
                    "shelf": sh,
                    "position": pos,
                    "visibility": vis,
                }
            )
            sid += 1
    return slots


def _attach_xgb_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """If the trained XGBoost model exists, predict optimal discount per row,
    interpolate sales at that discount using the four known markdown/sales
    pairs, and compute return-adjusted revenue.  Adds column ``xgb_revenue``."""
    bundle = _get_xgb_bundle()
    if bundle is None:
        return df

    missing = [c for c in _XGB_FEATURES if c not in df.columns]
    if missing:
        return df

    pre = bundle["preprocessor"]
    model = bundle["xgb_model"]

    Xt = pre.transform(df[_XGB_FEATURES])
    pred_discount = np.clip(model.predict(Xt), 0.0, 1.0)

    discounts_base = np.zeros(len(df))
    sales_base = df["Historical_Sales"].values
    discount_tiers = np.column_stack([
        discounts_base,
        df["Markdown_1"].values,
        df["Markdown_2"].values,
        df["Markdown_3"].values,
        df["Markdown_4"].values,
    ])
    sales_tiers = np.column_stack([
        sales_base,
        df["Sales_After_M1"].values,
        df["Sales_After_M2"].values,
        df["Sales_After_M3"].values,
        df["Sales_After_M4"].values,
    ])

    interp_sales = np.empty(len(df))
    for i in range(len(df)):
        xs = discount_tiers[i]
        ys = sales_tiers[i]
        order = np.argsort(xs)
        interp_sales[i] = np.interp(pred_discount[i], xs[order], ys[order])

    price = df["Original_Price"].values
    rr = df["Return Rate"].values / 100.0
    df = df.copy()
    df["xgb_predicted_discount"] = pred_discount
    df["xgb_revenue"] = price * (1 - pred_discount) * interp_sales * (1 - rr)
    return df


def product_profit_row(row: pd.Series) -> float:
    """Prefer XGBoost-derived revenue when available, fall back to data-driven best."""
    if "xgb_revenue" in row.index and pd.notna(row["xgb_revenue"]):
        return float(row["xgb_revenue"])
    return float(row.get("return_adjusted_best_revenue", row["revenue_base"] * (1 - row["Return Rate"] / 100)))


def is_markdown_display(row: pd.Series) -> bool:
    return int(row.get("best_markdown_level", 1)) >= 2


def filter_candidates(
    df: pd.DataFrame,
    season: str,
    seasonality_threshold: float,
    markdown_cap: float = 0.30,
    max_candidates: int = 200,
) -> pd.DataFrame:
    """Season-prioritised stratified selection.
    At least 70% of candidates come from the exact season; the remainder
    are the highest-scoring cross-season products above the seasonality
    threshold.  Within each group, markdown/non-markdown quotas ensure the
    MILP can satisfy the cap."""
    df = df[df["Stock_Level"] > 0].copy()

    in_season = df[df["Season"] == season].sort_values("shelf_value_score", ascending=False)
    cross_season = df[
        (df["Season"] != season) & (df["Seasonality_Factor"] >= seasonality_threshold)
    ].sort_values("shelf_value_score", ascending=False)

    n_season = int(max_candidates * 0.70)
    n_cross = max_candidates - n_season

    def _stratify(pool: pd.DataFrame, n: int) -> pd.DataFrame:
        md_mask = pool["best_markdown_level"] >= 2
        n_md = int(n * markdown_cap)
        n_non = n - n_md
        return pd.concat([
            pool[md_mask].head(n_md),
            pool[~md_mask].head(n_non),
        ], ignore_index=True)

    selected = pd.concat([
        _stratify(in_season, min(n_season, len(in_season))),
        _stratify(cross_season, min(n_cross, len(cross_season))),
    ], ignore_index=True).drop_duplicates(subset="Product_ID")

    selected = _attach_xgb_revenue(selected)
    return selected.sort_values("shelf_value_score", ascending=False).reset_index(drop=True)


def solve_milp(
    df_candidates: pd.DataFrame,
    slots: list[dict],
    markdown_cap: float = 0.30,
    brand_cap: float = 0.40,
    time_limit: int = 60,
) -> tuple[list[dict | None], dict]:
    """Exact MILP for 32 slots -- fast enough to solve optimally."""
    n_p = min(len(df_candidates), 200)
    products = df_candidates.iloc[:n_p].reset_index(drop=True)
    m = len(slots)
    n = len(products)

    prob = pulp.LpProblem("FrontAisle", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", ((i, j) for i in range(n) for j in range(m)), cat="Binary")

    profit = [product_profit_row(products.iloc[i]) for i in range(n)]
    vis = [slots[j]["visibility"] for j in range(m)]

    prob += pulp.lpSum(x[i, j] * profit[i] * vis[j] for i in range(n) for j in range(m))

    for j in range(m):
        prob += pulp.lpSum(x[i, j] for i in range(n)) <= 1
    for i in range(n):
        prob += pulp.lpSum(x[i, j] for j in range(m)) <= 1

    md = [1 if is_markdown_display(products.iloc[i]) else 0 for i in range(n)]
    prob += pulp.lpSum((md[i] - markdown_cap) * x[i, j] for i in range(n) for j in range(m)) <= 0

    brands = products["Brand"].tolist()
    unique_brands = list(set(brands))
    for b in unique_brands:
        brand_idx = [i for i in range(n) if brands[i] == b]
        prob += pulp.lpSum(x[i, j] for i in brand_idx for j in range(m)) <= brand_cap * m

    cats = products["Category"].tolist()
    unique_cats = list(set(cats))
    if len(unique_cats) >= 2:
        for c in unique_cats:
            cat_idx = [i for i in range(n) if cats[i] == c]
            prob += pulp.lpSum(x[i, j] for i in cat_idx for j in range(m)) >= 1

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
    prob.solve(solver)

    assignments: list[dict | None] = [None] * m
    obj = float(pulp.value(prob.objective) or 0)
    for i in range(n):
        for j in range(m):
            if x[i, j].value() and x[i, j].value() > 0.5:
                slot = slots[j]
                row = products.iloc[i]
                assignments[j] = {
                    "Product_ID": int(row["Product_ID"]),
                    "Product_Name": row["Product_Name"],
                    "Category": row["Category"],
                    "Brand": row["Brand"],
                    "Original_Price": float(row["Original_Price"]),
                    "visibility": slot["visibility"],
                    "slot": slot,
                    "on_markdown_display": bool(md[i]),
                    "profit_contrib": profit[i] * vis[j],
                    "shelf_value_score": float(row["shelf_value_score"]),
                }

    meta = {
        "filled_slots": sum(a is not None for a in assignments),
        "total_slots": m,
        "objective_milp": obj,
        "method": "milp_exact",
        "markdown_cap": markdown_cap,
        "brand_cap": brand_cap,
        "n_candidates": n,
        "solver_status": pulp.LpStatus[prob.status],
    }
    return assignments, meta


def assign_greedy(
    df_candidates: pd.DataFrame,
    slots: list[dict],
    markdown_cap: float = 0.30,
    brand_cap: float = 0.40,
) -> tuple[list[dict | None], dict]:
    """Fallback greedy for the dashboard re-optimize button (instant)."""
    sorted_slots = sorted(slots, key=lambda s: -s["visibility"])
    pool = df_candidates.copy()
    pool["_profit"] = pool.apply(product_profit_row, axis=1)
    pool = pool.sort_values("_profit", ascending=False).reset_index(drop=True)

    assignments: list[dict | None] = [None] * len(slots)
    used: set[int] = set()
    profits = []
    md_count = 0
    brand_counts: dict[str, int] = {}
    placed_total = 0

    for slot in sorted_slots:
        for idx in range(len(pool)):
            row = pool.iloc[idx]
            pid = int(row["Product_ID"])
            if pid in used:
                continue
            md = is_markdown_display(row)
            br = row["Brand"]
            next_total = placed_total + 1
            if next_total >= 8:
                if (md_count + (1 if md else 0)) / next_total > markdown_cap + 1e-9:
                    continue
                if (brand_counts.get(br, 0) + 1) / next_total > brand_cap + 1e-9:
                    continue

            used.add(pid)
            placed_total += 1
            if md:
                md_count += 1
            brand_counts[br] = brand_counts.get(br, 0) + 1
            pval = product_profit_row(row) * slot["visibility"]
            profits.append(pval)
            assignments[slot["slot_id"]] = {
                "Product_ID": pid,
                "Product_Name": row["Product_Name"],
                "Category": row["Category"],
                "Brand": row["Brand"],
                "Original_Price": float(row["Original_Price"]),
                "visibility": slot["visibility"],
                "slot": slot,
                "on_markdown_display": md,
                "profit_contrib": pval,
                "shelf_value_score": float(row["shelf_value_score"]),
            }
            break

    meta = {
        "filled_slots": sum(a is not None for a in assignments),
        "total_slots": len(slots),
        "objective_greedy": float(sum(profits)),
        "markdown_cap": markdown_cap,
        "brand_cap": brand_cap,
    }
    return assignments, meta


def run_season_layouts(
    seasonality_threshold: float = 0.85,
    markdown_cap: float = 0.30,
    brand_cap: float = 0.40,
) -> dict:
    if not PROCESSED_PATH.exists():
        build_processed_dataset()
    print("Building seasonal layouts (4 seasons)…", flush=True)
    df = pd.read_csv(PROCESSED_PATH)
    slots = build_slots()
    out = {}
    for season in ["Spring", "Summer", "Rainy", "Winter"]:
        cand = filter_candidates(df, season, seasonality_threshold, markdown_cap=markdown_cap)
        assign, meta = solve_milp(cand, slots, markdown_cap=markdown_cap, brand_cap=brand_cap)
        out[season] = {"meta": meta, "assignments": assign}
        print(
            f"  {season}: {meta['filled_slots']}/{meta['total_slots']} filled, "
            f"obj={meta['objective_milp']:,.0f}, status={meta['solver_status']}",
            flush=True,
        )

    path = ARTIFACTS_DIR / "layouts_greedy.json"
    serial = {}
    for s, payload in out.items():
        slim = []
        for a in payload["assignments"]:
            if a is None:
                slim.append(None)
            else:
                slim.append(
                    {
                        "slot_id": int(a["slot"]["slot_id"]),
                        "shelf": int(a["slot"]["shelf"]),
                        "position": int(a["slot"]["position"]),
                        "Product_ID": int(a["Product_ID"]),
                        "Product_Name": a["Product_Name"],
                        "Category": a["Category"],
                        "Brand": a["Brand"],
                        "Original_Price": float(a["Original_Price"]),
                        "on_markdown_display": bool(a["on_markdown_display"]),
                        "profit_contrib": float(a["profit_contrib"]),
                        "visibility": float(a["visibility"]),
                    }
                )
        serial[s] = {"meta": payload["meta"], "assignments": slim}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serial, f, default=str)
    print(f"Saved {path}", flush=True)
    return out


if __name__ == "__main__":
    run_season_layouts()

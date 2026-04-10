"""
Streamlit decision-support dashboard for retail shelf optimization.
Front-store aisle: 4 shelves x 8 products = 32 slots.
Run from repo root:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Store geometry (must match src/optimization.py)
NUM_SHELVES = 4
SLOTS_PER_SHELF = 8
TOTAL_SLOTS = NUM_SHELVES * SLOTS_PER_SHELF

from data_preprocessing import PROCESSED_PATH, build_processed_dataset  # noqa: E402
from optimization import (  # noqa: E402
    assign_greedy,
    build_slots,
    filter_candidates,
    run_season_layouts,
    solve_milp,
)

ARTIFACTS = ROOT / "artifacts"

SHELF_LABELS = {1: "Bottom (low visibility)", 2: "Lower-mid (eye level)",
                3: "Upper-mid (eye level)", 4: "Top (low visibility)"}


def _file_mtime_ns(path: Path) -> int:
    """Cache-busting token: changes when the file is rewritten."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def _assignments_to_slim(assign: list) -> list:
    """Match artifacts/layouts_greedy.json slim schema (see optimization.py)."""
    slim = []
    for a in assign:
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
    return slim


def _persist_season_layout(season: str, assign: list, meta: dict) -> None:
    path = ARTIFACTS / "layouts_greedy.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            all_layouts = json.load(f)
    else:
        all_layouts = {}
    all_layouts[season] = {"meta": meta, "assignments": _assignments_to_slim(assign)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(all_layouts, f, default=str)


@st.cache_data
def load_processed(_mtime_token: int):
    _ = _mtime_token
    return pd.read_csv(PROCESSED_PATH)


@st.cache_data
def load_layouts(_mtime_token: int):
    _ = _mtime_token
    p = ARTIFACTS / "layouts_greedy.json"
    with open(p, encoding="utf-8") as f:
        return json.load(f)



def tab_overview(df: pd.DataFrame, layouts: dict):
    st.subheader("KPIs (full processed assortment)")
    c1, c2, c3, c4 = st.columns(4)
    rev_base = (df["Original_Price"] * df["Historical_Sales"]).sum()
    best_rev = df[[f"revenue_m{i}" for i in range(1, 5)]].max(axis=1).sum()
    c1.metric("Total baseline revenue", f"${rev_base:,.0f}")
    c2.metric("Total best-tier revenue", f"${best_rev:,.0f}")
    c3.metric("Total SKUs", f"{len(df):,}")
    season = st.selectbox("Season for layout KPI", list(layouts.keys()))
    meta = layouts[season]["meta"]
    obj_key = "objective_milp" if "objective_milp" in meta else "objective_greedy"
    c4.metric("Layout profit index (32 slots)", f"${meta.get(obj_key, 0):,.0f}")

    st.markdown("---")
    g = df.groupby("Category", as_index=False).agg(
        skus=("Product_ID", "count"),
        mean_price=("Original_Price", "mean"),
        mean_markdown_opt=("Optimal Discount", "mean"),
    )
    fig = px.bar(g, x="Category", y="skus", color="Category", title="SKUs by category")
    st.plotly_chart(fig, use_container_width=True)


def tab_explorer(df: pd.DataFrame):
    st.subheader("Product explorer")
    q = st.text_input("Search name / brand", "")
    cat = st.multiselect("Category", sorted(df["Category"].unique()), default=list(df["Category"].unique()))
    dff = df[df["Category"].isin(cat)]
    if q:
        m = dff["Product_Name"].str.contains(q, case=False, na=False) | dff["Brand"].str.contains(
            q, case=False, na=False
        )
        dff = dff[m]
    st.dataframe(
        dff[
            [
                "Product_ID",
                "Product_Name",
                "Category",
                "Brand",
                "Season",
                "Original_Price",
                "Optimal Discount",
                "Historical_Sales",
            ]
        ].head(500),
        use_container_width=True,
        height=400,
    )
    ids = dff["Product_ID"].drop_duplicates().head(200).tolist()
    if not ids:
        st.warning("No rows after filters.")
        return
    pid = st.selectbox("Pick Product_ID for curves", ids)
    row = df[df["Product_ID"] == pid].iloc[0]
    tiers = list(range(1, 5))
    sales = [row["Historical_Sales"]] + [row[f"Sales_After_M{i}"] for i in tiers]
    prices = [row["Original_Price"]] + [row["Original_Price"] * (1 - row[f"Markdown_{i}"]) for i in tiers]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=["Base"] + [f"M{i}" for i in tiers], y=sales, name="Units"))
    fig.add_trace(
        go.Scatter(
            x=["Base"] + [f"M{i}" for i in tiers],
            y=prices,
            yaxis="y2",
            name="Eff. price",
            mode="lines+markers",
        )
    )
    fig.update_layout(
        title=f"Sales ladder — {row['Product_Name']}",
        yaxis=dict(title="Units"),
        yaxis2=dict(title="Price after discount", overlaying="y", side="right"),
    )
    st.plotly_chart(fig, use_container_width=True)
    rev = [row["Original_Price"] * row["Historical_Sales"]] + [
        row["Original_Price"] * (1 - row[f"Markdown_{i}"]) * row[f"Sales_After_M{i}"] for i in tiers
    ]
    fig2 = px.bar(
        x=["Base"] + [f"M{i}" for i in tiers],
        y=rev,
        labels={"x": "Tier", "y": "Revenue"},
        title="Revenue waterfall",
    )
    st.plotly_chart(fig2, use_container_width=True)


def tab_layout(df: pd.DataFrame, layouts: dict):
    st.subheader(f"Front Aisle Layout ({NUM_SHELVES} shelves x {SLOTS_PER_SHELF} products)")
    season = st.selectbox("Season", list(layouts.keys()), key="layout_season")
    assign = layouts[season]["assignments"]
    rows = [a for a in assign if a is not None]
    if not rows:
        st.warning("No assignments in layout file. Run optimization first.")
        return

    meta = layouts[season]["meta"]
    obj_key = "objective_milp" if "objective_milp" in meta else "objective_greedy"
    filled = meta.get("filled_slots", 0)
    total = meta.get("total_slots", TOTAL_SLOTS)
    md_items = sum(1 for r in rows if r.get("on_markdown_display"))
    st.markdown(
        f"**{filled}/{total} slots filled** | "
        f"Profit index: **${meta.get(obj_key, 0):,.0f}** | "
        f"Markdown items: **{md_items}** ({md_items / max(filled, 1) * 100:.0f}%) | "
        f"Method: {meta.get('method', 'greedy')}"
    )

    for sh in range(NUM_SHELVES, 0, -1):
        shelf_items = [r for r in rows if r.get("shelf") == sh]
        shelf_items.sort(key=lambda r: r.get("position", r.get("slot_id", 0)))
        label = SHELF_LABELS.get(sh, f"Shelf {sh}")
        vis = shelf_items[0]["visibility"] if shelf_items else "—"
        st.markdown(f"#### Shelf {sh} — {label} (visibility: {vis})")
        if shelf_items:
            sdf = pd.DataFrame(shelf_items)
            cols_show = ["position", "Product_Name", "Category", "Brand",
                         "Original_Price", "on_markdown_display", "profit_contrib"]
            cols_avail = [c for c in cols_show if c in sdf.columns]
            st.dataframe(sdf[cols_avail], use_container_width=True, hide_index=True)
        else:
            st.info("No products assigned to this shelf.")

    pdf = pd.DataFrame(rows)
    cat_counts = pdf["Category"].value_counts().reset_index()
    cat_counts.columns = ["Category", "count"]
    fig = px.pie(cat_counts, names="Category", values="count",
                 title="Category mix on the front aisle")
    st.plotly_chart(fig, use_container_width=True)


def tab_optimization(df: pd.DataFrame, layouts: dict):
    if "_layout_saved_msg" in st.session_state:
        st.success(st.session_state.pop("_layout_saved_msg"))
    st.subheader("Re-optimize front aisle (MILP exact solver)")
    season = st.selectbox("Assortment season filter", ["Spring", "Summer", "Rainy", "Winter"])
    cap = st.slider("Markdown cap (max fraction on sale)", 0.10, 0.50, 0.30, step=0.05)
    thr = st.slider("Seasonality threshold (OR with season match)", 0.5, 1.5, 0.85, step=0.05)
    brand_cap = st.slider("Brand share cap", 0.20, 0.60, 0.40, step=0.05)

    col1, col2 = st.columns(2)
    use_milp = col1.radio("Solver", ["MILP (optimal)", "Greedy (instant)"], index=0)

    if col2.button("Run optimizer"):
        slots = build_slots()
        cand = filter_candidates(df, season, thr, markdown_cap=cap)
        if use_milp == "MILP (optimal)":
            assign, meta = solve_milp(cand, slots, markdown_cap=cap, brand_cap=brand_cap)
            obj_key = "objective_milp"
        else:
            assign, meta = assign_greedy(cand, slots, markdown_cap=cap, brand_cap=brand_cap)
            obj_key = "objective_greedy"

        filled = meta["filled_slots"]
        obj = meta.get(obj_key, 0)
        st.success(f"Filled {filled}/{TOTAL_SLOTS} slots | profit index ${obj:,.0f}")

        baseline_meta = layouts.get(season, {}).get("meta", {})
        b_key = "objective_milp" if "objective_milp" in baseline_meta else "objective_greedy"
        b_obj = baseline_meta.get(b_key, 0)
        if b_obj:
            delta = (obj - b_obj) / (abs(b_obj) + 1) * 100
            st.metric("Vs saved layout", f"{delta:+.2f}%", delta=f"${obj - b_obj:,.0f}")

        placed = [a for a in assign if a is not None]
        if placed:
            st.markdown("### Resulting layout")
            for sh in range(NUM_SHELVES, 0, -1):
                shelf_items = [a for a in placed if a["slot"]["shelf"] == sh]
                shelf_items.sort(key=lambda a: a["slot"]["position"])
                label = SHELF_LABELS.get(sh, f"Shelf {sh}")
                st.markdown(f"**Shelf {sh} — {label}**")
                if shelf_items:
                    sdf = pd.DataFrame([{
                        "Pos": a["slot"]["position"],
                        "Product": a["Product_Name"],
                        "Category": a["Category"],
                        "Brand": a["Brand"],
                        "Price": f"${a['Original_Price']:.2f}",
                        "Sale?": "Yes" if a["on_markdown_display"] else "",
                        "Profit": f"${a['profit_contrib']:,.0f}",
                    } for a in shelf_items])
                    st.dataframe(sdf, use_container_width=True, hide_index=True)

        _persist_season_layout(season, assign, meta)
        st.session_state["_layout_saved_msg"] = (
            f"Saved **{season}** to `artifacts/layouts_greedy.json`. Open **Shelf layout** to see the update."
        )
        st.rerun()


def main():
    st.set_page_config(page_title="Retail Shelf DSS", layout="wide")
    with st.sidebar:
        st.markdown("### Data")
        if st.button("Clear Streamlit cache & reload", help="Use after running scripts from the terminal"):
            st.cache_data.clear()
            st.rerun()
        st.caption("Layouts and CSV are cached by file date. If the **Shelf layout** tab looks stale, click here or re-run **Optimization controls**.")

    st.title("Front Aisle Shelf Optimization — Dashboard")
    st.caption(f"Store model: 1 front aisle · {NUM_SHELVES} shelves · "
               f"{SLOTS_PER_SHELF} products/shelf · {TOTAL_SLOTS} total slots")

    if not PROCESSED_PATH.exists():
        build_processed_dataset()
    proc_mtime = _file_mtime_ns(PROCESSED_PATH)
    df = load_processed(proc_mtime)

    layout_path = ARTIFACTS / "layouts_greedy.json"
    if not layout_path.exists():
        run_season_layouts()
    layouts = load_layouts(_file_mtime_ns(layout_path))

    t1, t2, t3, t4 = st.tabs(
        ["Overview", "Product explorer", "Shelf layout", "Optimization controls"]
    )
    with t1:
        tab_overview(df, layouts)
    with t2:
        tab_explorer(df)
    with t3:
        tab_layout(df, layouts)
    with t4:
        tab_optimization(df, layouts)


if __name__ == "__main__":
    main()

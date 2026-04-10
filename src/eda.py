"""
Exploratory data analysis: figures saved under report/figures/.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data_preprocessing import PROCESSED_PATH, build_processed_dataset

PROJECT_ROOT = _SRC.parent
FIG_DIR = PROJECT_ROOT / "report" / "figures"


def _ensure_data() -> pd.DataFrame:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if not PROCESSED_PATH.exists():
        build_processed_dataset()
    return pd.read_csv(PROCESSED_PATH)


def plot_distributions_by_category(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    sns.histplot(data=df, x="Original_Price", hue="Category", element="step", stat="density", common_norm=False, ax=axes[0, 0])
    axes[0, 0].set_title("Price by category")
    sns.histplot(data=df, x="Historical_Sales", hue="Category", element="step", stat="density", common_norm=False, ax=axes[0, 1])
    axes[0, 1].set_title("Historical sales by category")
    sns.boxplot(data=df, x="Category", y="Customer Ratings", ax=axes[1, 0])
    axes[1, 0].set_title("Customer ratings by category")
    sns.boxplot(data=df, x="Category", y="Return Rate", ax=axes[1, 1])
    axes[1, 1].set_title("Return rate (%) by category")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_distributions_by_category.png", dpi=150)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    num = df.select_dtypes(include=[np.number])
    num = num.drop(columns=["Product_ID"], errors="ignore")
    if num.shape[1] > 25:
        num = num.iloc[:, :25]
    corr = num.corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, square=False)
    plt.title("Numeric feature correlation")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close()


def plot_revenue_category_season(df: pd.DataFrame) -> None:
    g = df.groupby(["Category", "Season"], as_index=False)["revenue_base"].mean()
    plt.figure(figsize=(10, 5))
    sns.barplot(data=g, x="Season", y="revenue_base", hue="Category")
    plt.ylabel("Mean revenue_base")
    plt.title("Mean baseline revenue by category and season")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_revenue_category_season.png", dpi=150)
    plt.close()


def plot_markdown_effectiveness(df: pd.DataFrame) -> None:
    rows = []
    for i in range(1, 5):
        rows.append(
            df.assign(
                depth=i,
                avg_sales_lift=df[f"Sales_After_M{i}"] / df["Historical_Sales"].replace(0, np.nan),
                category=df["Category"],
            )[["Category", "depth", "avg_sales_lift"]]
        )
    long = pd.concat(rows, ignore_index=True)
    agg = long.groupby(["Category", "depth"], as_index=False)["avg_sales_lift"].median()
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=agg, x="depth", y="avg_sales_lift", hue="Category", marker="o")
    plt.xlabel("Markdown tier (M1 shallow → M4 deep)")
    plt.ylabel("Median sales / historical sales")
    plt.title("Markdown effectiveness (median lift) by category")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_markdown_effectiveness.png", dpi=150)
    plt.close()


def plot_seasonality_by_season(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Season", y="Seasonality_Factor", order=["Spring", "Summer", "Rainy", "Winter"])
    plt.title("Seasonality factor distribution by nominal season")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_seasonality_by_season.png", dpi=150)
    plt.close()


def plot_price_vs_competitor(df: pd.DataFrame) -> None:
    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=df.sample(min(4000, len(df)), random_state=0), x="Competitor_Price", y="Original_Price", hue="Category", alpha=0.35, s=12)
    mx = max(df["Competitor_Price"].max(), df["Original_Price"].max())
    plt.plot([0, mx], [0, mx], "k--", alpha=0.4, label="parity")
    plt.title("Our price vs competitor price")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_price_vs_competitor.png", dpi=150)
    plt.close()


def plot_ratings_brand_promo(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    sns.violinplot(data=df, x="Brand", y="Customer Ratings", hue="Promotion_Type", split=False, cut=0)
    plt.title("Customer ratings by brand and promotion type")
    plt.xticks(rotation=45)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_ratings_brand_promo.png", dpi=150)
    plt.close()


def run_all() -> None:
    sns.set_theme(style="whitegrid")
    df = _ensure_data()
    plot_distributions_by_category(df)
    plot_correlation_heatmap(df)
    plot_revenue_category_season(df)
    plot_markdown_effectiveness(df)
    plot_seasonality_by_season(df)
    plot_price_vs_competitor(df)
    plot_ratings_brand_promo(df)
    print(f"EDA figures written to {FIG_DIR}")


if __name__ == "__main__":
    run_all()

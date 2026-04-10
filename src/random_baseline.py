"""
Compare MILP-optimized front-aisle layouts against random baselines.
Generates artifacts/random_baseline.json and report/figures/milp_vs_random.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data_preprocessing import PROCESSED_PATH, build_processed_dataset

PROJECT_ROOT = _SRC.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIG_DIR = PROJECT_ROOT / "report" / "figures"

NUM_SHELVES = 4
SLOTS_PER_SHELF = 8
VIS_MAP = {1: 0.60, 2: 1.0, 3: 1.0, 4: 0.60}
SLOTS_VIS = [VIS_MAP[sh] for sh in range(1, NUM_SHELVES + 1) for _ in range(SLOTS_PER_SHELF)]
SEASONS = ["Spring", "Summer", "Rainy", "Winter"]


def random_layout_profit(best_rev: np.ndarray, n_trials: int, rng: np.random.Generator) -> np.ndarray:
    profits = np.empty(n_trials)
    n_pool = len(best_rev)
    for t in range(n_trials):
        idx = rng.choice(n_pool, size=32, replace=False)
        profits[t] = sum(best_rev[idx[j]] * SLOTS_VIS[j] for j in range(32))
    return profits


def run(n_trials: int = 1000, seed: int = 42) -> dict:
    if not PROCESSED_PATH.exists():
        build_processed_dataset()
    df = pd.read_csv(PROCESSED_PATH)
    layout_path = ARTIFACTS_DIR / "layouts_greedy.json"
    layouts = json.load(open(layout_path, encoding="utf-8"))
    rng = np.random.default_rng(seed)

    results = {}
    for season in SEASONS:
        pool = df[(df["Stock_Level"] > 0) & (df["Season"] == season)]
        rr = pool["Return Rate"].values / 100.0
        best_rev = pool[[f"revenue_m{i}" for i in range(1, 5)]].max(axis=1).values * (1 - rr)

        rand_profits = random_layout_profit(best_rev, n_trials, rng)
        meta = layouts[season]["meta"]
        obj_key = "objective_milp" if "objective_milp" in meta else "objective_greedy"
        milp_val = meta[obj_key]

        results[season] = {
            "milp": milp_val,
            "random_mean": float(np.mean(rand_profits)),
            "random_median": float(np.median(rand_profits)),
            "random_p5": float(np.percentile(rand_profits, 5)),
            "random_p25": float(np.percentile(rand_profits, 25)),
            "random_p75": float(np.percentile(rand_profits, 75)),
            "random_p95": float(np.percentile(rand_profits, 95)),
            "random_min": float(np.min(rand_profits)),
            "random_max": float(np.max(rand_profits)),
            "uplift_pct": float((milp_val - np.mean(rand_profits)) / np.mean(rand_profits) * 100),
            "n_trials": n_trials,
            "distribution": rand_profits.tolist(),
        }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / "random_baseline.json"
    serial = {s: {k: v for k, v in d.items() if k != "distribution"} for s, d in results.items()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(serial, f, indent=2)
    print(f"Saved {out_path}", flush=True)

    _plot(results)
    return results


def _plot(results: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(SEASONS), figsize=(16, 5), sharey=True)

    colors = {"Spring": "#4CAF50", "Summer": "#FF9800", "Rainy": "#2196F3", "Winter": "#9C27B0"}

    for ax, season in zip(axes, SEASONS):
        r = results[season]
        dist = np.array(r["distribution"])
        milp = r["milp"]
        color = colors[season]

        ax.hist(dist / 1000, bins=40, color=color, alpha=0.55, edgecolor="white", linewidth=0.5)
        ax.axvline(milp / 1000, color="#D32F2F", linewidth=2.5, linestyle="-", label="MILP optimal")
        ax.axvline(r["random_mean"] / 1000, color="black", linewidth=1.5, linestyle="--", label="Random mean")
        ax.axvline(r["random_p95"] / 1000, color="gray", linewidth=1, linestyle=":", label="Random 95th pct")

        ax.set_title(f"{season}\n+{r['uplift_pct']:.0f}% vs random", fontsize=11, fontweight="bold")
        ax.set_xlabel("Profit index ($K)")
        ax.tick_params(labelsize=9)

    axes[0].set_ylabel(f"Frequency (of {r['n_trials']:,} random layouts)")
    axes[0].legend(fontsize=8, loc="upper left")

    fig.suptitle("MILP-Optimized vs. Random Shelf Layouts", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "milp_vs_random.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    run()

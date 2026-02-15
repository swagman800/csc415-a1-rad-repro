#!/usr/bin/env python3
"""Plot RAD learning curves from exported CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    project_root = here.parents[1]
    default_results = project_root / "results"

    parser = argparse.ArgumentParser(description="Plot learning curves by condition.")
    parser.add_argument(
        "--in-long-csv",
        type=Path,
        default=default_results / "pack_a_eval_long.csv",
        help="Input CSV from export_eval_csv.py.",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=default_results / "pack_a_learning_curves.png",
        help="Path to output PNG plot.",
    )
    parser.add_argument(
        "--title",
        default="RAD Reproduction: Walker Walk (100k steps)",
        help="Plot title.",
    )
    return parser.parse_args()


def condition_order_key(name: str) -> tuple[int, str]:
    rank = {
        "walker_no_aug": 0,
        "walker_rad_crop": 1,
        "walker_rad_translate": 2,
    }
    return (rank.get(name, 999), name)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.in_long_csv)
    if df.empty:
        raise SystemExit(f"Input CSV is empty: {args.in_long_csv}")

    needed = {"condition", "env_step", "mean_ep_reward"}
    missing = needed.difference(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))

    colors = {
        "walker_no_aug": "#d62728",
        "walker_rad_crop": "#1f77b4",
        "walker_rad_translate": "#2ca02c",
    }

    for cond in sorted(df["condition"].dropna().unique(), key=condition_order_key):
        cond_df = df[df["condition"] == cond].copy()
        grouped = cond_df.groupby("env_step", as_index=False).agg(
            mean_reward=("mean_ep_reward", "mean"),
            std_reward=("mean_ep_reward", "std"),
            n=("mean_ep_reward", "count"),
        )
        x = grouped["env_step"]
        y = grouped["mean_reward"]
        y_std = grouped["std_reward"].fillna(0.0)

        label = cond
        color = colors.get(cond, None)
        ax.plot(x, y, label=label, linewidth=2.2, color=color)
        if grouped["n"].max() > 1:
            ax.fill_between(x, y - y_std, y + y_std, alpha=0.2, color=color)

    ax.set_title(args.title)
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Mean Evaluation Return")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=220)
    print(f"Wrote plot: {args.out_png}")


if __name__ == "__main__":
    main()

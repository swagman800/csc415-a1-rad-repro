#!/usr/bin/env python3
"""Build Part-II main figure:
Left: reproduction vs original baseline (with no-aug reference)
Right: ablation study results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    project_root = here.parents[1]
    default_analysis = project_root / "results" / "analysis_current"

    parser = argparse.ArgumentParser(description="Generate Part-II main figure.")
    parser.add_argument(
        "--curve-csv",
        type=Path,
        default=default_analysis / "pack_a_all_runs_curve_by_aug.csv",
        help="CSV with per-step aggregated eval curves by augmentation.",
    )
    parser.add_argument(
        "--final-csv",
        type=Path,
        default=default_analysis / "pack_a_all_runs_final.csv",
        help="CSV with final-per-run metrics.",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=default_analysis / "fig_part2_main.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--paper-baseline",
        type=float,
        default=504.0,
        help="Paper baseline mean for Walker-Walk 100k crop.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    curve_df = pd.read_csv(args.curve_csv)
    final_df = pd.read_csv(args.final_csv)

    curve_df = curve_df[curve_df["augmentation"].isin(["crop", "no_aug"])].copy()
    if curve_df[curve_df["augmentation"] == "crop"].empty:
        raise SystemExit("No crop rows found in curve CSV.")

    final_df = final_df[final_df["augmentation"].isin(["no_aug", "crop", "translate"])].copy()
    if final_df.empty:
        raise SystemExit("No no_aug/crop/translate rows found in final CSV.")

    agg = (
        final_df.groupby("augmentation", as_index=False)
        .agg(
            mean=("mean_ep_reward", "mean"),
            std=("mean_ep_reward", "std"),
            n=("mean_ep_reward", "count"),
        )
        .sort_values("augmentation")
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.8))

    # ---- Left panel: reproduction vs paper baseline + no-aug reference
    x_col = "step" if "step" in curve_df.columns else "env_step"
    crop_df = curve_df[curve_df["augmentation"] == "crop"].sort_values(x_col)
    x = crop_df[x_col]
    y = crop_df["mean_reward"]
    s = crop_df["std_reward"].fillna(0.0)
    n_crop = int(crop_df["n"].max()) if "n" in crop_df.columns else int(
        (final_df["augmentation"] == "crop").sum()
    )

    ax1.plot(x, y, color="#1f77b4", linewidth=2.8, marker="o", markersize=5, label=f"Our RAD-crop mean (n={n_crop})")
    if n_crop > 1:
        ax1.fill_between(x, y - s, y + s, color="#1f77b4", alpha=0.18)

    no_aug_df = curve_df[curve_df["augmentation"] == "no_aug"].sort_values(x_col)
    if not no_aug_df.empty:
        n_no_aug = int(no_aug_df["n"].max()) if "n" in no_aug_df.columns else int(
            (final_df["augmentation"] == "no_aug").sum()
        )
        ax1.plot(
            no_aug_df[x_col],
            no_aug_df["mean_reward"],
            color="#7f7f7f",
            linewidth=2.0,
            marker="s",
            markersize=4.5,
            linestyle="--",
            label=f"No-aug baseline (n={n_no_aug})",
        )
    ax1.axhline(
        args.paper_baseline,
        color="black",
        linestyle=":",
        linewidth=2.4,
        label=f"Paper baseline @100k: {args.paper_baseline:.0f}",
    )
    ax1.set_title("Reproduction vs. Original Baseline")
    ax1.set_xlabel("Train Steps")
    ax1.set_ylabel("Mean Evaluation Return")
    ax1.set_xlim(0, int(crop_df[x_col].max()))
    ax1.legend(loc="upper left", frameon=True)
    ax1.xaxis.set_major_formatter(
        FuncFormatter(lambda v, pos: f"{int(v/1000)}k" if v >= 1000 else str(int(v)))
    )

    # ---- Right panel: ablation bars + seed points
    order = ["no_aug", "crop", "translate"]
    colors = {"no_aug": "#7f7f7f", "crop": "#1f77b4", "translate": "#2ca02c"}
    xpos = np.arange(len(order))

    means = []
    errs = []
    labels = []
    for aug in order:
        row = agg[agg["augmentation"] == aug]
        if row.empty:
            means.append(np.nan)
            errs.append(0.0)
            labels.append(f"{aug} (n=0)")
            continue
        mean = float(row["mean"].iloc[0])
        std = float(row["std"].iloc[0]) if pd.notna(row["std"].iloc[0]) else 0.0
        n = int(row["n"].iloc[0])
        means.append(mean)
        errs.append(std)
        labels.append(f"{aug} (n={n})")

    bar_colors = [colors[a] for a in order]
    ax2.bar(
        xpos,
        means,
        yerr=errs,
        capsize=5,
        color=bar_colors,
        alpha=0.78,
        edgecolor="black",
        linewidth=0.8,
    )

    rng = np.random.default_rng(7)
    for i, aug in enumerate(order):
        vals = final_df[final_df["augmentation"] == aug]["mean_ep_reward"].to_numpy()
        if len(vals) == 0:
            continue
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax2.scatter(
            np.full_like(vals, xpos[i], dtype=float) + jitter,
            vals,
            color="black",
            s=22,
            alpha=0.85,
            zorder=3,
        )

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Final Mean Evaluation Return (last checkpoint)")
    ax2.set_title("Ablation Study Results")
    ax2.set_ylim(bottom=0)

    fig.tight_layout()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=260)
    print(f"Wrote figure: {args.out_png}")


if __name__ == "__main__":
    main()

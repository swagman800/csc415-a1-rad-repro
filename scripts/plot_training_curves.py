#!/usr/bin/env python3
"""Export and plot RAD training curves from train.log files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    project_root = here.parents[1]
    default_results = project_root / "results"
    default_out_dir = default_results / "analysis_current"

    parser = argparse.ArgumentParser(description="Plot high-resolution train curves.")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=default_results,
        help="Root results directory.",
    )
    parser.add_argument(
        "--run-prefix",
        default="pack_a_",
        help="Only include run roots whose folder name starts with this prefix.",
    )
    parser.add_argument(
        "--augmentations",
        default="crop,translate",
        help="Comma-separated augmentations to include. Empty means all.",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=25,
        help="Rolling window size (in train points) for smoothing.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out_dir,
        help="Directory for CSV and PNG outputs.",
    )
    parser.add_argument(
        "--title",
        default="Walker Walk: Training Curves (Train Log)",
        help="Title for aggregate training plot.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if no train logs are found.",
    )
    return parser.parse_args()


def _read_args_json(run_dir: Path) -> dict[str, Any]:
    args_path = run_dir / "args.json"
    if not args_path.exists():
        return {}
    try:
        return json.loads(args_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _infer_condition(results_root: Path, train_log: Path) -> str:
    rel = train_log.relative_to(results_root)
    parts = rel.parts
    # pack_a_* / <condition> / <exp> / train.log
    if len(parts) >= 4 and parts[0].startswith("pack_a_"):
        return parts[1]
    if len(parts) >= 3:
        return parts[0]
    return train_log.parent.name


def collect_train_rows(results_root: Path, run_prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for train_log in sorted(results_root.rglob("train.log")):
        rel = train_log.relative_to(results_root)
        if not rel.parts:
            continue
        run_root = rel.parts[0]
        if run_prefix and not run_root.startswith(run_prefix):
            continue

        run_dir = train_log.parent
        args_data = _read_args_json(run_dir)
        condition = _infer_condition(results_root, train_log)
        run_id = str(run_dir.relative_to(results_root))
        action_repeat = args_data.get("action_repeat")

        with train_log.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                step = payload.get("step")
                ep_rew = payload.get("episode_reward")
                if step is None or ep_rew is None:
                    continue

                try:
                    step_i = int(step)
                    ep_rew_f = float(ep_rew)
                except Exception:
                    continue

                env_step = None
                if isinstance(action_repeat, int):
                    env_step = step_i * action_repeat

                rows.append(
                    {
                        "run_root": run_root,
                        "run_id": run_id,
                        "condition": condition,
                        "augmentation": args_data.get("data_augs"),
                        "seed": args_data.get("seed"),
                        "step": step_i,
                        "env_step": env_step,
                        "episode": payload.get("episode"),
                        "episode_reward": ep_rew_f,
                        "batch_reward": payload.get("batch_reward"),
                        "critic_loss": payload.get("critic_loss"),
                        "actor_loss": payload.get("actor_loss"),
                        "duration": payload.get("duration"),
                    }
                )
    return rows


def _condition_order_key(name: str) -> tuple[int, str]:
    rank = {
        "walker_no_aug": 0,
        "walker_rad_crop": 1,
        "walker_rad_translate": 2,
    }
    return (rank.get(name, 999), name)


def main() -> None:
    args = parse_args()
    args.results_root = args.results_root.resolve()
    args.out_dir = args.out_dir.resolve()

    rows = collect_train_rows(args.results_root, args.run_prefix)
    if not rows:
        msg = f"No train.log files found under {args.results_root} with prefix '{args.run_prefix}'."
        if args.strict:
            raise SystemExit(msg)
        print(msg)
        return

    df = pd.DataFrame(rows).sort_values(["augmentation", "seed", "run_id", "step"])
    if args.augmentations.strip():
        wanted = {x.strip() for x in args.augmentations.split(",") if x.strip()}
        df = df[df["augmentation"].isin(wanted)].copy()
    if df.empty:
        raise SystemExit("No rows left after augmentation filtering.")

    # Smooth per run to make the dense train signal readable.
    smooth_window = max(1, args.smoothing_window)
    df["episode_reward_smooth"] = (
        df.groupby("run_id")["episode_reward"]
        .transform(lambda s: s.rolling(window=smooth_window, min_periods=1).mean())
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_long_csv = args.out_dir / "train_long_current.csv"
    df.to_csv(out_long_csv, index=False)

    # Aggregate smoothed curves by augmentation/step.
    agg = (
        df.groupby(["augmentation", "step"], as_index=False)
        .agg(
            mean_reward=("episode_reward_smooth", "mean"),
            std_reward=("episode_reward_smooth", "std"),
            n=("run_id", "nunique"),
        )
        .sort_values(["augmentation", "step"])
    )
    out_agg_csv = args.out_dir / "train_curve_by_aug_current.csv"
    agg.to_csv(out_agg_csv, index=False)

    # Aggregate figure.
    colors = {
        "no_aug": "#d62728",
        "crop": "#1f77b4",
        "translate": "#2ca02c",
    }
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    for aug in sorted(agg["augmentation"].dropna().unique()):
        g = agg[agg["augmentation"] == aug].copy()
        x = g["step"]
        y = g["mean_reward"]
        y_std = g["std_reward"].fillna(0.0)
        n_runs = int(g["n"].max())
        label = f"{aug} (n={n_runs})"
        color = colors.get(aug, None)
        ax.plot(x, y, label=label, linewidth=2.0, color=color)
        if n_runs > 1:
            ax.fill_between(x, y - y_std, y + y_std, alpha=0.2, color=color)
    ax.set_title(args.title)
    ax.set_xlabel("Train Step")
    ax.set_ylabel(f"Episode Reward (rolling mean, window={smooth_window})")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    out_main_png = args.out_dir / "fig_train_curve_current.png"
    fig.savefig(out_main_png, dpi=220)
    plt.close(fig)

    # Per-seed crop figure (useful for instability analysis).
    crop_df = df[df["augmentation"] == "crop"].copy()
    if not crop_df.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        for seed in sorted(crop_df["seed"].dropna().unique()):
            g = crop_df[crop_df["seed"] == seed].sort_values("step")
            ax.plot(
                g["step"],
                g["episode_reward_smooth"],
                linewidth=1.7,
                label=f"crop s{int(seed)}",
            )
        mean_crop = (
            crop_df.groupby("step", as_index=False)
            .agg(mean_reward=("episode_reward_smooth", "mean"))
            .sort_values("step")
        )
        ax.plot(
            mean_crop["step"],
            mean_crop["mean_reward"],
            color="black",
            linewidth=2.6,
            label="crop mean",
        )
        ax.set_title("Walker Walk: Crop Training Curves by Seed")
        ax.set_xlabel("Train Step")
        ax.set_ylabel(f"Episode Reward (rolling mean, window={smooth_window})")
        ax.legend(loc="best", ncol=2, frameon=True)
        fig.tight_layout()
        out_crop_png = args.out_dir / "fig_train_crop_per_seed_current.png"
        fig.savefig(out_crop_png, dpi=220)
        plt.close(fig)

    print(f"Wrote train long CSV: {out_long_csv}")
    print(f"Wrote aggregate CSV:  {out_agg_csv}")
    print(f"Wrote plot:           {out_main_png}")
    if not crop_df.empty:
        print(f"Wrote plot:           {args.out_dir / 'fig_train_crop_per_seed_current.png'}")


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""Build CSV + Markdown table for final Pack-A comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    project_root = here.parents[1]
    default_results = project_root / "results"

    parser = argparse.ArgumentParser(description="Create final comparison table.")
    parser.add_argument(
        "--in-final-csv",
        type=Path,
        default=default_results / "pack_a_eval_final.csv",
        help="Final-per-run CSV from export_eval_csv.py.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=default_results / "pack_a_final_table.csv",
        help="Output aggregated CSV table.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=default_results / "pack_a_final_table.md",
        help="Output Markdown table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.in_final_csv)
    if df.empty:
        raise SystemExit(f"Input CSV is empty: {args.in_final_csv}")

    needed = {"condition", "augmentation", "mean_ep_reward", "env_step"}
    missing = needed.difference(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    agg = (
        df.groupby(["condition", "augmentation"], as_index=False)
        .agg(
            runs=("run_id", "count"),
            final_return_mean=("mean_ep_reward", "mean"),
            final_return_std=("mean_ep_reward", "std"),
            final_env_step_mean=("env_step", "mean"),
        )
        .sort_values("condition")
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(args.out_csv, index=False)

    md = agg.to_markdown(index=False, floatfmt=".3f")
    args.out_md.write_text(md + "\n", encoding="utf-8")

    print(f"Wrote table CSV: {args.out_csv}")
    print(f"Wrote table MD:  {args.out_md}")
    print("\n" + md)


if __name__ == "__main__":
    main()

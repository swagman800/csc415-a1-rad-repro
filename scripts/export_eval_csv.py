#!/usr/bin/env python3
"""Extract RAD eval_scores.npy files into report-friendly CSV files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    project_root = here.parents[1]
    default_results = project_root / "results"
    parser = argparse.ArgumentParser(
        description="Export RAD eval npy files into long/final/summary CSVs."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=default_results,
        help="Root directory containing run result folders.",
    )
    parser.add_argument(
        "--out-long-csv",
        type=Path,
        default=default_results / "pack_a_eval_long.csv",
        help="Output CSV for per-step eval rows.",
    )
    parser.add_argument(
        "--out-final-csv",
        type=Path,
        default=default_results / "pack_a_eval_final.csv",
        help="Output CSV containing final eval row per run.",
    )
    parser.add_argument(
        "--out-summary-csv",
        type=Path,
        default=default_results / "pack_a_eval_summary.csv",
        help="Output CSV with condition-level summary from final rows.",
    )
    parser.add_argument(
        "--glob",
        default="*--eval_scores.npy",
        help="Glob pattern used under results root.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if no eval files are found.",
    )
    return parser.parse_args()


def _parse_stem(stem: str) -> dict[str, Any]:
    # Expected format: domain--task-aug--sSEED--eval_scores
    match = re.match(r"(.+?)--(.+?)-(.+?)--s(\d+)--eval_scores$", stem)
    if not match:
        return {}
    domain, task, aug, seed = match.groups()
    return {
        "domain_name": domain,
        "task_name": task,
        "augmentation": aug,
        "seed": int(seed),
    }


def _read_args_json(run_dir: Path) -> dict[str, Any]:
    args_path = run_dir / "args.json"
    if not args_path.exists():
        return {}
    with args_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _infer_condition(results_root: Path, npy_path: Path) -> str:
    rel = npy_path.relative_to(results_root)
    parts = rel.parts
    # Expected: <condition>/<exp_name>/<npy file>
    if len(parts) >= 3:
        return parts[0]
    return npy_path.parent.name


def _normalize_step_key(key: Any) -> int:
    if isinstance(key, (int, np.integer)):
        return int(key)
    return int(str(key))


def collect_rows(results_root: Path, glob_pat: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for npy_path in sorted(results_root.rglob(glob_pat)):
        run_dir = npy_path.parent
        args_data = _read_args_json(run_dir)
        stem_data = _parse_stem(npy_path.stem)
        condition = _infer_condition(results_root, npy_path)
        run_id = str(run_dir.relative_to(results_root))

        payload = np.load(npy_path, allow_pickle=True).item()
        if not isinstance(payload, dict):
            continue

        for key_name, key_data in payload.items():
            if not isinstance(key_data, dict):
                continue
            for step_key, step_data in key_data.items():
                if not isinstance(step_data, dict):
                    continue
                step = _normalize_step_key(step_key)
                rows.append(
                    {
                        "run_id": run_id,
                        "condition": condition,
                        "domain_name": args_data.get(
                            "domain_name", stem_data.get("domain_name")
                        ),
                        "task_name": args_data.get(
                            "task_name", stem_data.get("task_name")
                        ),
                        "augmentation": args_data.get(
                            "data_augs", stem_data.get("augmentation")
                        ),
                        "seed": args_data.get("seed", stem_data.get("seed")),
                        "action_repeat": args_data.get("action_repeat"),
                        "batch_size": args_data.get("batch_size"),
                        "eval_key": key_name,
                        "step": step,
                        "env_step": step_data.get("env_step"),
                        "mean_ep_reward": step_data.get("mean_ep_reward"),
                        "max_ep_reward": step_data.get("max_ep_reward"),
                        "std_ep_reward": step_data.get("std_ep_reward"),
                        "npy_file": str(npy_path),
                    }
                )
    return rows


def main() -> None:
    args = parse_args()
    args.results_root = args.results_root.resolve()
    rows = collect_rows(args.results_root, args.glob)

    if not rows:
        msg = f"No eval files found under {args.results_root} using glob '{args.glob}'."
        if args.strict:
            raise SystemExit(msg)
        print(msg)
        return

    long_df = pd.DataFrame(rows).sort_values(["condition", "seed", "step", "run_id"])
    args.out_long_csv.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(args.out_long_csv, index=False)

    final_df = (
        long_df.sort_values(["run_id", "step"])
        .groupby("run_id", as_index=False)
        .tail(1)
        .sort_values(["condition", "seed", "run_id"])
    )
    final_df.to_csv(args.out_final_csv, index=False)

    summary_df = (
        final_df.groupby("condition", as_index=False)
        .agg(
            runs=("run_id", "count"),
            mean_final_reward=("mean_ep_reward", "mean"),
            std_final_reward=("mean_ep_reward", "std"),
            mean_final_env_step=("env_step", "mean"),
            augmentation=("augmentation", "first"),
        )
        .sort_values("condition")
    )
    summary_df.to_csv(args.out_summary_csv, index=False)

    print(f"Wrote long CSV:    {args.out_long_csv}")
    print(f"Wrote final CSV:   {args.out_final_csv}")
    print(f"Wrote summary CSV: {args.out_summary_csv}")
    print("\nCondition summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run one quick RAD smoke training job to validate setup."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    project_root = here.parents[1]

    parser = argparse.ArgumentParser(description="Quick single-run sanity check.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root,
        help="Path to A1_rad_repro root.",
    )
    parser.add_argument(
        "--cuda-device",
        default="0",
        help="CUDA device id to use.",
    )
    parser.add_argument(
        "--augmentation",
        default="no_aug",
        choices=["no_aug", "crop", "translate"],
        help="Augmentation to test in smoke run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for smoke run.",
    )
    parser.add_argument(
        "--num-train-steps",
        type=int,
        default=5000,
        help="Total train steps for smoke run.",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=1000,
        help="Eval frequency during smoke run.",
    )
    parser.add_argument(
        "--num-eval-episodes",
        type=int,
        default=3,
        help="Eval episodes per smoke eval.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for smoke run.",
    )
    parser.add_argument(
        "--init-steps",
        type=int,
        default=1000,
        help="Random action warmup steps before updates.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Enable RAD video recording during eval.",
    )
    return parser.parse_args()


def run_cmd(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    rad_dir = project_root / "vendor" / "rad"
    if not (rad_dir / "train.py").exists():
        raise SystemExit(f"RAD repo not found at {rad_dir}. Run scripts/setup_gpu.sh first.")

    smoke_root = project_root / "results" / "smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)

    if args.augmentation == "translate":
        image_size = 108
        pre_transform_image_size = 100
    else:
        image_size = 84
        pre_transform_image_size = 100

    env = os.environ.copy()
    env["MUJOCO_GL"] = env.get("MUJOCO_GL", "egl")
    env["PYOPENGL_PLATFORM"] = env.get("PYOPENGL_PLATFORM", "egl")
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_device

    label = f"walker_smoke_{args.augmentation}"
    work_dir = smoke_root / label
    work_dir.mkdir(parents=True, exist_ok=True)

    train_cmd = [
        sys.executable,
        "train.py",
        "--domain_name",
        "walker",
        "--task_name",
        "walk",
        "--encoder_type",
        "pixel",
        "--work_dir",
        str(work_dir),
        "--action_repeat",
        "2",
        "--num_eval_episodes",
        str(args.num_eval_episodes),
        "--pre_transform_image_size",
        str(pre_transform_image_size),
        "--image_size",
        str(image_size),
        "--agent",
        "rad_sac",
        "--frame_stack",
        "3",
        "--data_augs",
        args.augmentation,
        "--seed",
        str(args.seed),
        "--critic_lr",
        "1e-3",
        "--actor_lr",
        "1e-3",
        "--eval_freq",
        str(args.eval_freq),
        "--batch_size",
        str(args.batch_size),
        "--init_steps",
        str(args.init_steps),
        "--num_train_steps",
        str(args.num_train_steps),
    ]
    if args.save_video:
        train_cmd.append("--save_video")
    run_cmd(train_cmd, cwd=rad_dir, env=env)

    scripts_dir = project_root / "scripts"
    run_cmd(
        [
            sys.executable,
            str(scripts_dir / "export_eval_csv.py"),
            "--results-root",
            str(smoke_root),
            "--out-long-csv",
            str(smoke_root / "smoke_eval_long.csv"),
            "--out-final-csv",
            str(smoke_root / "smoke_eval_final.csv"),
            "--out-summary-csv",
            str(smoke_root / "smoke_eval_summary.csv"),
            "--strict",
        ]
    )
    run_cmd(
        [
            sys.executable,
            str(scripts_dir / "plot_learning_curves.py"),
            "--in-long-csv",
            str(smoke_root / "smoke_eval_long.csv"),
            "--out-png",
            str(smoke_root / "smoke_learning_curve.png"),
            "--title",
            f"RAD Smoke Run: walker_walk ({args.augmentation})",
        ]
    )

    print("\nSmoke run complete.")
    print(f"Artifacts: {smoke_root}")
    print("If this looks good, run full study with:")
    print("python scripts/run_pack_a.py")


if __name__ == "__main__":
    main()

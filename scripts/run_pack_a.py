#!/usr/bin/env python3
"""Run Pack-A RAD experiments and postprocess outputs in one command."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    project_root = here.parents[1]
    parser = argparse.ArgumentParser(
        description="Train walker_walk Pack-A (no_aug, crop, translate) and build outputs."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root,
        help="Path to A1_rad_repro root.",
    )
    parser.add_argument(
        "--cuda-device",
        default="0",
        help="CUDA device id to use, e.g. 0.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and only run postprocessing.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for all Pack-A runs.",
    )
    parser.add_argument(
        "--num-train-steps",
        type=int,
        default=100000,
        help="Training steps per run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Batch size per training update.",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=10000,
        help="Eval frequency in training steps.",
    )
    parser.add_argument(
        "--num-eval-episodes",
        type=int,
        default=10,
        help="Evaluation episodes per eval event.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Enable RAD video recording during eval.",
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Save model checkpoints at eval points.",
    )
    parser.add_argument(
        "--skip-no-aug",
        action="store_true",
        help="Skip the baseline no-augmentation run.",
    )
    parser.add_argument(
        "--skip-rad-crop",
        action="store_true",
        help="Skip the RAD crop run (second run).",
    )
    parser.add_argument(
        "--skip-rad-translate",
        action="store_true",
        help="Skip the RAD translate run (third run).",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional run tag. If empty, current timestamp is used.",
    )
    return parser.parse_args()


def run_cmd(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def ensure_layout(project_root: Path) -> tuple[Path, Path]:
    rad_dir = project_root / "vendor" / "rad"
    if not (rad_dir / "train.py").exists():
        raise SystemExit(
            f"RAD repo not found at {rad_dir}. Run scripts/setup_gpu.sh first."
        )
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return rad_dir, results_dir


def train_pack_a(
    *,
    python_exec: str,
    rad_dir: Path,
    run_root: Path,
    cuda_device: str,
    seed: int,
    num_train_steps: int,
    batch_size: int,
    eval_freq: int,
    num_eval_episodes: int,
    save_video: bool,
    save_model: bool,
    skip_no_aug: bool,
    skip_rad_crop: bool,
    skip_rad_translate: bool,
) -> None:
    env = os.environ.copy()
    env["MUJOCO_GL"] = env.get("MUJOCO_GL", "egl")
    env["PYOPENGL_PLATFORM"] = env.get("PYOPENGL_PLATFORM", "egl")
    env["CUDA_VISIBLE_DEVICES"] = cuda_device

    runs = [
        ("walker_no_aug", "no_aug", 84, 100),
        ("walker_rad_crop", "crop", 84, 100),
        ("walker_rad_translate", "translate", 108, 100),
    ]
    if skip_no_aug:
        runs = [r for r in runs if r[0] != "walker_no_aug"]
    if skip_rad_crop:
        runs = [r for r in runs if r[0] != "walker_rad_crop"]
    if skip_rad_translate:
        runs = [r for r in runs if r[0] != "walker_rad_translate"]

    for label, aug, image_size, pre_size in runs:
        work_dir = run_root / label
        work_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            python_exec,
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
            str(num_eval_episodes),
            "--pre_transform_image_size",
            str(pre_size),
            "--image_size",
            str(image_size),
            "--agent",
            "rad_sac",
            "--frame_stack",
            "3",
            "--data_augs",
            aug,
            "--seed",
            str(seed),
            "--critic_lr",
            "1e-3",
            "--actor_lr",
            "1e-3",
            "--eval_freq",
            str(eval_freq),
            "--batch_size",
            str(batch_size),
            "--init_steps",
            "1000",
            "--num_train_steps",
            str(num_train_steps),
        ]
        if save_video:
            cmd.append("--save_video")
        if save_model:
            cmd.append("--save_model")
        run_cmd(cmd, cwd=rad_dir, env=env)


def postprocess(
    *,
    python_exec: str,
    project_root: Path,
    results_dir: Path,
    plot_title: str,
) -> None:
    scripts_dir = project_root / "scripts"
    run_cmd(
        [
            python_exec,
            str(scripts_dir / "export_eval_csv.py"),
            "--results-root",
            str(results_dir),
            "--out-long-csv",
            str(results_dir / "pack_a_eval_long.csv"),
            "--out-final-csv",
            str(results_dir / "pack_a_eval_final.csv"),
            "--out-summary-csv",
            str(results_dir / "pack_a_eval_summary.csv"),
        ]
    )
    run_cmd(
        [
            python_exec,
            str(scripts_dir / "plot_learning_curves.py"),
            "--in-long-csv",
            str(results_dir / "pack_a_eval_long.csv"),
            "--out-png",
            str(results_dir / "pack_a_learning_curves.png"),
            "--title",
            plot_title,
        ]
    )
    run_cmd(
        [
            python_exec,
            str(scripts_dir / "make_results_table.py"),
            "--in-final-csv",
            str(results_dir / "pack_a_eval_final.csv"),
            "--out-csv",
            str(results_dir / "pack_a_final_table.csv"),
            "--out-md",
            str(results_dir / "pack_a_final_table.md"),
        ]
    )


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    rad_dir, results_dir = ensure_layout(project_root)
    python_exec = sys.executable
    run_tag = args.run_tag.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = results_dir / f"pack_a_{run_tag}_s{args.seed}"
    run_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_train:
        train_pack_a(
            python_exec=python_exec,
            rad_dir=rad_dir,
            run_root=run_root,
            cuda_device=args.cuda_device,
            seed=args.seed,
            num_train_steps=args.num_train_steps,
            batch_size=args.batch_size,
            eval_freq=args.eval_freq,
            num_eval_episodes=args.num_eval_episodes,
            save_video=args.save_video,
            save_model=args.save_model,
            skip_no_aug=args.skip_no_aug,
            skip_rad_crop=args.skip_rad_crop,
            skip_rad_translate=args.skip_rad_translate,
        )

    postprocess(
        python_exec=python_exec,
        project_root=project_root,
        results_dir=run_root,
        plot_title=f"RAD Reproduction: Walker Walk ({args.num_train_steps} steps, seed={args.seed})",
    )
    print("\nDone. Final artifacts are in:", run_root)


if __name__ == "__main__":
    main()

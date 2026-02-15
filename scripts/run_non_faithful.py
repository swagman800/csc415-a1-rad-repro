#!/usr/bin/env python3
"""Run a non-faithful, performance-oriented RAD sweep on walker_walk.

This script intentionally prioritizes score/speed over strict paper-faithful
reproduction settings.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


VALID_AUGS = {"no_aug", "crop", "translate"}


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    project_root = here.parents[1]

    parser = argparse.ArgumentParser(
        description="Non-faithful RAD runs (score-oriented) with auto batch sizing."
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
        help="CUDA device id, e.g. 0.",
    )
    parser.add_argument(
        "--augmentations",
        default="crop,translate",
        help="Comma-separated list from {no_aug,crop,translate}.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for all runs.",
    )
    parser.add_argument(
        "--num-train-steps",
        type=int,
        default=300001,
        help="Training steps per run.",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=20000,
        help="Eval frequency.",
    )
    parser.add_argument(
        "--num-eval-episodes",
        type=int,
        default=5,
        help="Eval episodes per checkpoint.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Set >0 to force batch size. 0 means auto-select from GPU memory.",
    )
    parser.add_argument(
        "--aggressive-batch",
        action="store_true",
        help="Use a more aggressive auto batch-size mapping.",
    )
    parser.add_argument(
        "--critic-lr",
        type=float,
        default=1e-3,
        help="Critic LR.",
    )
    parser.add_argument(
        "--actor-lr",
        type=float,
        default=1e-3,
        help="Actor LR.",
    )
    parser.add_argument(
        "--init-steps",
        type=int,
        default=1000,
        help="Random warmup steps.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Enable eval video saves.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and only run postprocess on existing results.",
    )
    parser.add_argument(
        "--results-subdir",
        default="results_non_faithful",
        help="Relative results folder name under project root.",
    )
    return parser.parse_args()


def run_cmd(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def parse_aug_list(raw: str) -> list[str]:
    augs = [a.strip() for a in raw.split(",") if a.strip()]
    if not augs:
        raise SystemExit("No augmentations provided.")
    bad = [a for a in augs if a not in VALID_AUGS]
    if bad:
        raise SystemExit(f"Invalid augmentations: {bad}. Valid: {sorted(VALID_AUGS)}")
    return augs


def infer_batch_size(cuda_device: str, aggressive: bool) -> int:
    try:
        import torch
    except Exception:
        return 512

    if not torch.cuda.is_available():
        return 512

    idx = 0
    try:
        idx = int(cuda_device.split(",")[0].strip())
    except Exception:
        idx = 0

    props = torch.cuda.get_device_properties(idx)
    mem_gib = props.total_memory / (1024**3)

    if aggressive:
        if mem_gib >= 80:
            return 1536
        if mem_gib >= 48:
            return 1024
        if mem_gib >= 24:
            return 768
        return 512

    if mem_gib >= 80:
        return 1024
    if mem_gib >= 48:
        return 768
    if mem_gib >= 24:
        return 512
    return 256


def image_size_for_aug(aug: str) -> int:
    return 108 if aug == "translate" else 84


def ensure_layout(project_root: Path) -> tuple[Path, Path]:
    rad_dir = project_root / "vendor" / "rad"
    if not (rad_dir / "train.py").exists():
        raise SystemExit(f"RAD repo not found at {rad_dir}. Run scripts/setup_gpu.sh first.")
    scripts_dir = project_root / "scripts"
    if not (scripts_dir / "export_eval_csv.py").exists():
        raise SystemExit(f"Missing helper scripts under {scripts_dir}.")
    return rad_dir, scripts_dir


def train_runs(
    *,
    python_exec: str,
    rad_dir: Path,
    results_root: Path,
    cuda_device: str,
    augs: list[str],
    seed: int,
    num_train_steps: int,
    eval_freq: int,
    num_eval_episodes: int,
    batch_size: int,
    actor_lr: float,
    critic_lr: float,
    init_steps: int,
    save_video: bool,
) -> None:
    env = os.environ.copy()
    env["MUJOCO_GL"] = env.get("MUJOCO_GL", "egl")
    env["PYOPENGL_PLATFORM"] = env.get("PYOPENGL_PLATFORM", "egl")
    env["CUDA_VISIBLE_DEVICES"] = cuda_device

    for aug in augs:
        label = f"walker_nonfaithful_{aug}"
        work_dir = results_root / label
        work_dir.mkdir(parents=True, exist_ok=True)
        img_size = image_size_for_aug(aug)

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
            "100",
            "--image_size",
            str(img_size),
            "--agent",
            "rad_sac",
            "--frame_stack",
            "3",
            "--data_augs",
            aug,
            "--seed",
            str(seed),
            "--critic_lr",
            str(critic_lr),
            "--actor_lr",
            str(actor_lr),
            "--eval_freq",
            str(eval_freq),
            "--batch_size",
            str(batch_size),
            "--init_steps",
            str(init_steps),
            "--num_train_steps",
            str(num_train_steps),
        ]
        if save_video:
            cmd.append("--save_video")
        run_cmd(cmd, cwd=rad_dir, env=env)


def postprocess(*, python_exec: str, scripts_dir: Path, results_root: Path) -> None:
    run_cmd(
        [
            python_exec,
            str(scripts_dir / "export_eval_csv.py"),
            "--results-root",
            str(results_root),
            "--out-long-csv",
            str(results_root / "non_faithful_eval_long.csv"),
            "--out-final-csv",
            str(results_root / "non_faithful_eval_final.csv"),
            "--out-summary-csv",
            str(results_root / "non_faithful_eval_summary.csv"),
        ]
    )
    run_cmd(
        [
            python_exec,
            str(scripts_dir / "plot_learning_curves.py"),
            "--in-long-csv",
            str(results_root / "non_faithful_eval_long.csv"),
            "--out-png",
            str(results_root / "non_faithful_learning_curves.png"),
            "--title",
            "Non-faithful RAD: Walker Walk",
        ]
    )
    run_cmd(
        [
            python_exec,
            str(scripts_dir / "make_results_table.py"),
            "--in-final-csv",
            str(results_root / "non_faithful_eval_final.csv"),
            "--out-csv",
            str(results_root / "non_faithful_final_table.csv"),
            "--out-md",
            str(results_root / "non_faithful_final_table.md"),
        ]
    )


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    rad_dir, scripts_dir = ensure_layout(project_root)
    results_root = (project_root / args.results_subdir).resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    python_exec = sys.executable

    augs = parse_aug_list(args.augmentations)
    batch_size = args.batch_size if args.batch_size > 0 else infer_batch_size(
        args.cuda_device, args.aggressive_batch
    )

    print("=== Non-faithful config ===")
    print(f"augmentations      : {augs}")
    print(f"num_train_steps    : {args.num_train_steps}")
    print(f"eval_freq          : {args.eval_freq}")
    print(f"num_eval_episodes  : {args.num_eval_episodes}")
    print(f"batch_size         : {batch_size}")
    print(f"results_root       : {results_root}")

    if not args.skip_train:
        train_runs(
            python_exec=python_exec,
            rad_dir=rad_dir,
            results_root=results_root,
            cuda_device=args.cuda_device,
            augs=augs,
            seed=args.seed,
            num_train_steps=args.num_train_steps,
            eval_freq=args.eval_freq,
            num_eval_episodes=args.num_eval_episodes,
            batch_size=batch_size,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            init_steps=args.init_steps,
            save_video=args.save_video,
        )

    postprocess(python_exec=python_exec, scripts_dir=scripts_dir, results_root=results_root)
    print("\nDone. Non-faithful artifacts in:", results_root)


if __name__ == "__main__":
    main()

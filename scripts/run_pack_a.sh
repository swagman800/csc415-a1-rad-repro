#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAD_DIR="${PROJECT_ROOT}/vendor/rad"

source "${PROJECT_ROOT}/.venv/bin/activate"
cd "${RAD_DIR}"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_one () {
  local label="$1"
  local aug="$2"
  local image_size="$3"
  local pre_size="$4"

  python train.py \
    --domain_name walker \
    --task_name walk \
    --encoder_type pixel \
    --work_dir "${PROJECT_ROOT}/results/${label}" \
    --action_repeat 2 \
    --num_eval_episodes 10 \
    --pre_transform_image_size "${pre_size}" \
    --image_size "${image_size}" \
    --agent rad_sac \
    --frame_stack 3 \
    --data_augs "${aug}" \
    --seed 0 \
    --critic_lr 1e-3 \
    --actor_lr 1e-3 \
    --eval_freq 10000 \
    --batch_size 512 \
    --init_steps 1000 \
    --num_train_steps 100000
}

run_one "walker_no_aug" "no_aug" 84 100
run_one "walker_rad_crop" "crop" 84 100
run_one "walker_rad_translate" "translate" 108 100

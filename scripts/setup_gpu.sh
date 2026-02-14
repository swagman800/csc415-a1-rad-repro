#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAD_DIR="${PROJECT_ROOT}/vendor/rad"
RAD_COMMIT="18d079e677398c70ff2eefefcc81d5a99662103d"

sudo apt update
sudo apt install -y git python3-venv python3-pip ffmpeg libgl1 libosmesa6 libglfw3 patchelf

mkdir -p "${PROJECT_ROOT}/vendor" "${PROJECT_ROOT}/results"

python3 -m venv "${PROJECT_ROOT}/.venv"
source "${PROJECT_ROOT}/.venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# Install CUDA-enabled torch separately (don't leave this to requirements file).
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio

pip install -r "${PROJECT_ROOT}/requirements-gpu.txt"

if [ ! -d "${RAD_DIR}/.git" ]; then
  git clone https://github.com/MishaLaskin/rad.git "${RAD_DIR}"
fi

cd "${RAD_DIR}"
git fetch --all
git checkout "${RAD_COMMIT}"

python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
python -c "import dm_control, dmc2gym; print('dm_control + dmc2gym import ok')"

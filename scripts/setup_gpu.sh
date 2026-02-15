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
# Blackwell GPUs (sm_120) require CUDA 12.8+ wheels.
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio

pip install -r "${PROJECT_ROOT}/requirements-gpu.txt"

# dmc2gym still uses deprecated np.int in wrappers.py; patch for NumPy>=1.24.
python - <<'PY'
import inspect
from pathlib import Path
import dmc2gym

wrappers = Path(inspect.getfile(dmc2gym)).with_name("wrappers.py")
src = wrappers.read_text(encoding="utf-8")
patched = src.replace("np.int(np.prod(s.shape))", "int(np.prod(s.shape))")
if src != patched:
    wrappers.write_text(patched, encoding="utf-8")
    print(f"Patched dmc2gym np.int usage in {wrappers}")
else:
    print(f"dmc2gym already patched: {wrappers}")
PY

if [ ! -d "${RAD_DIR}/.git" ]; then
  git clone https://github.com/MishaLaskin/rad.git "${RAD_DIR}"
fi

cd "${RAD_DIR}"
git fetch --all
git checkout "${RAD_COMMIT}"

# RAD upstream uses `agent.save_curl(...)` behind --save_model, which only stores
# CURL projection weights (not actor/critic policy weights). Patch to save both.
python - <<'PY'
from pathlib import Path

path = Path("train.py")
src = path.read_text(encoding="utf-8")
old = "            if args.save_model:\n                agent.save_curl(model_dir, step)\n"
new = (
    "            if args.save_model:\n"
    "                agent.save(model_dir, step)\n"
    "                agent.save_curl(model_dir, step)\n"
)
if old in src:
    path.write_text(src.replace(old, new), encoding="utf-8")
    print(f"Patched checkpoint saving in {path}")
elif "agent.save(model_dir, step)" in src:
    print(f"Checkpoint patch already present in {path}")
else:
    print(f"WARNING: expected save block not found in {path}; check manually")
PY

python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
python - <<'PY'
import dm_control
import dmc2gym
import mujoco
from dm_control import suite

print("dm_control", dm_control.__version__)
print("mujoco", mujoco.__version__)
print("dmc2gym import ok")

# Fail fast on known dm_control<->mujoco ABI/API mismatches.
env = suite.load("walker", "walk", task_kwargs={"random": 0})
_ = env.reset()
print("dm_control suite.load walker/walk ok")
PY

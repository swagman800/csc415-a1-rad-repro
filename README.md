# CSC415 A1 - RAD Focused Reproduction (Walker Walk, Pack A)

## Scope
- Paper: RAD (Laskin et al. 2020)
- Environment: DMControl walker_walk
- Runs:
  - Pixel SAC + no augmentation
  - RAD + crop
  - RAD + translate
- Budget: 100k environment steps per run, seed=0, eval every 10k, 10 eval episodes

## Setup on GPU
```bash
cd A1_rad_repro
chmod +x scripts/setup_gpu.sh scripts/run_pack_a.sh
bash scripts/setup_gpu.sh
bash scripts/run_pack_a.sh

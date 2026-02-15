# CSC415 A1 - RAD Focused Reproduction (Walker Walk, Pack A)

## Minimal GPU Workflow
1. Transfer `A1_rad_repro` to your SSH instance.
2. Setup environment and dependencies.
3. Run one quick smoke Python script first.
4. Run full study only after smoke passes.

```bash
cd A1_rad_repro
chmod +x scripts/setup_gpu.sh
bash scripts/setup_gpu.sh
source .venv/bin/activate
python scripts/run_smoke.py
```

If smoke run succeeds, run full Pack A (Expected 3-4 hours to run on an RTX PRO 6000):

```bash
source .venv/bin/activate
python scripts/run_pack_a.py
```

If you see a PyTorch warning about unsupported `sm_120` (Blackwell), reinstall torch wheels:
```bash
source .venv/bin/activate
pip uninstall -y torch torchvision torchaudio
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio
```

## Expected Artifacts
- Smoke check:
  - `results/smoke/smoke_learning_curve.png`
  - `results/smoke/smoke_eval_summary.csv`
- `results/pack_a_learning_curves.png`
- `results/pack_a_final_table.csv`
- `results/pack_a_final_table.md`
- `results/pack_a_eval_long.csv`
- `results/pack_a_eval_final.csv`
- `results/pack_a_eval_summary.csv`

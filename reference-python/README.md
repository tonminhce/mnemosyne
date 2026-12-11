# Reference Python Oracle (`mnemosyne-ref`)

`reference-python/` exists **solely as a numerical correctness oracle and fixture generator**
for Project Mnemosyne. Python and PyTorch are **never** part of the production inference runtime.

## Rules

1. Always execute CPU deterministic mode (`torch.use_deterministic_algorithms(True)` and fixed seeds).
2. Prefer `torch.float64` or `torch.float32` as the ground-truth reference when computing tolerances.
3. Never hardcode or fake passing tolerances; record exact `max_abs_diff` and `max_rel_diff`.

## Reproducible Environment Setup

Verified dependency pins live in `reference-python/requirements.lock.txt` (`numpy==2.5.4`, `torch==2.14.1`).

```powershell
# Windows / Linux (CPU-only PyTorch wheel)
python -m pip install -r reference-python/requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

```zsh
# macOS ARM64
python3 -m pip install -r reference-python/requirements.lock.txt
```

## Quick Verification

```powershell
python reference-python/mnemosyne_ref/verify_env.py
python reference-python/mnemosyne_ref/phase1_oracle.py --check
python reference-python/mnemosyne_ref/phase2_oracle.py --check
```

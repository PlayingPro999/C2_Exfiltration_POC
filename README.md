# C2 and Exfiltration Detection PoC

## Environment & Dependencies
- Tested on Windows PowerShell with Python 3.14 (`numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `matplotlib`).
- Optional: install `torch` for the PyTorch 1D-CNN sequence model in Experiment 2 (otherwise a timing-CV fallback is used).

## Re-run Commands
```powershell
python "$HOME\c2-poc\src\week1_xgb_baseline.py"
python "$HOME\c2-poc\src\week2_check.py"
python "$HOME\c2-poc\src\exp1_xgb_audit.py"
python "$HOME\c2-poc\src\exp2_full_baseline.py"
python "$HOME\c2-poc\src\exp2_jitter.py"
python "$HOME\c2-poc\src\exp3_checks.py"
```

## Handover Requirements
- Archive raw PCAPs, Zeek `conn.log`, and UTC `ground_truth.csv` together per run.
- Clean and attach the lab notebook alongside `reports/poc_summary.md` and `reports/figures/`.

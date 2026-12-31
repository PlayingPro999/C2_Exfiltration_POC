import json
from pathlib import Path

base = Path.home() / "c2-poc"
reports = base / "reports"

exp1 = json.loads((reports / "exp1_xgb_summary.json").read_text(encoding="utf-8"))
exp2_full = json.loads((reports / "exp2_full_baseline.json").read_text(encoding="utf-8"))
w1 = json.loads((reports / "week1_xgb_baseline.json").read_text(encoding="utf-8"))
w2 = json.loads((reports / "week2_alignment_check.json").read_text(encoding="utf-8"))
jitter = json.loads((reports / "exp2_jitter.json").read_text(encoding="utf-8"))

readme = "\n".join([
    "# C2 and Exfiltration Detection PoC",
    "",
    "## Environment & Dependencies",
    "- Tested on Windows PowerShell with Python 3.14 (`numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `matplotlib`).",
    "- Optional: install `torch` for the PyTorch 1D-CNN sequence model in Experiment 2 (otherwise a timing-CV fallback is used).",
    "",
    "## Re-run Commands",
    "```powershell",
    'python "$HOME\\c2-poc\\src\\week1_xgb_baseline.py"',
    'python "$HOME\\c2-poc\\src\\week2_check.py"',
    'python "$HOME\\c2-poc\\src\\exp1_xgb_audit.py"',
    'python "$HOME\\c2-poc\\src\\exp2_full_baseline.py"',
    'python "$HOME\\c2-poc\\src\\exp2_jitter.py"',
    'python "$HOME\\c2-poc\\src\\exp3_checks.py"',
    "```",
    "",
    "## Handover Requirements",
    "- Archive raw PCAPs, Zeek `conn.log`, and UTC `ground_truth.csv` together per run.",
    "- Clean and attach the lab notebook alongside `reports/poc_summary.md` and `reports/figures/`.",
])
(base / "README.md").write_text(readme + "\n", encoding="utf-8")

report = "\n".join([
    "# PoC Report: Detecting C2 and Exfiltration Traffic",
    "",
    "## Week 1-2 Baselines & Alignment",
    f"- **XGBoost random 80/20:** ROC-AUC `{w1['random_split']['roc_auc']}`, F1 `{w1['random_split']['f1']}`",
    f"- **XGBoost time-based 80/20:** ROC-AUC `{w1['time_based_split']['roc_auc']}`, F1 `{w1['time_based_split']['f1']}`",
    f"- **Alignment check:** columns_match=`{w2['columns_match']}`, dtypes_match=`{w2['dtypes_match']}`, public_rows=`{w2['public_rows']}`, lab_rows=`{w2['lab_rows']}`",
    "",
    "## Experiment 1 (XGBoost Unified)",
    f"- **Cross-environment:** Holdout F1 `{exp1['cicids_shared_holdout']['f1']}` -> Zero-shot `run_w2_02` ROC-AUC `{exp1['w2_02_zeroshot']['roc_auc']}`, F1 `{exp1['w2_02_zeroshot']['f1']}`.",
    f"- **Port-only shortcut:** `Destination Port` ROC-AUC `{exp1['port_only_shortcut']['roc_auc']}` (vs. 0.50 no-information baseline).",
    f"- **Base-rate reality:** Balanced precision `{exp1['cicids_shared_holdout']['precision']}` -> Simulated 100/1M precision `{exp1['cicids_shared_holdout']['sim_precision_100_per_1m']}`.",
    f"- **Full CIC-IDS2017 baseline:** Supervised ROC-AUC `{exp2_full['supervised_roc_auc']}` vs. IsolationForest ROC-AUC `{exp2_full['isolation_forest_roc_auc']}`.",
    "",
    "## Experiment 2 (Beacons Under Jitter)",
    f"- Evaluated `{len(jitter)}` jitter levels (`0%, 10%, 30%, 50%`) with recall and FPR logged in `reports/exp2_jitter.json` and plotted in `reports/figures/exp2_jitter.png`.",
    "",
    "## Limitations & Threats to Validity",
    "- **Small local sample:** `w2_02_aligned.csv` has 24 rows (12 `c2-beacon` positives; 0 in-window `http-exfil`).",
    "- **Capture-window gap:** The port 9002 flow fell outside the `ground_truth.csv` windows and remained `benign` under strict UTC matching.",
    "- **Feature-bridge approximation:** The 5-feature Zeek-to-CICFlowMeter mapping is a bridge, not a single identical extractor run on both datasets.",
    "- **Synthetic Experiment 2 runs:** Jitter curves are currently synthetic OOD benchmarks until replaced with real VM captures from `0%-50%` jitter runs.",
])
(reports / "poc_summary.md").write_text(report + "\n", encoding="utf-8")
print("Wrote README.md and reports/poc_summary.md")

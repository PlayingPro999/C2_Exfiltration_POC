import json
import zipfile
from pathlib import Path

base = Path.home() / "c2-poc"
raw_bundle = base / "data/raw/w2_bundle_02"
proc = base / "data/processed"
reports = base / "reports"
archive = base / "archive"
archive.mkdir(parents=True, exist_ok=True)

# 1. Create dated archive of lab bundle + processed aligned CSVs
zip_path = archive / "w2_bundle_02_2026-12-31.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in [
        raw_bundle / "ground_truth.csv",
        raw_bundle / "conn.log",
        proc / "run_w2_02_features.csv",
        proc / "w2_02_aligned.csv",
    ]:
        if p.exists():
            zf.write(p, arcname=p.name)

# 2. Write cleaned LAB_NOTEBOOK.md
notebook = """# Lab Notebook: C2 and Exfiltration Detection PoC

All timestamps recorded in UTC.

## Week 1 — Dataset & Baseline
- **Public dataset:** CIC-IDS2017 merged and deduplicated into `cicids_full.csv` (78 numeric features) and `cicids_shared.csv` (5 shared flow features, 2,520,798 rows).
- **Schema agreed:** `Flow Duration`, `Total Fwd Packets`, `Total Backward Packets`, `Total Length of Fwd Packets`, `Total Length of Bwd Packets`, `is_malicious`.
- **XGBoost baselines (`reports/week1_xgb_baseline.json`):**
  - Random 80/20 split: ROC-AUC `0.9995`, F1 `0.9873`, Precision `0.9923`, Recall `0.9824`.
  - Time-based 80/20 split: ROC-AUC `0.9949`, F1 `0.9317`, Precision `0.9985`, Recall `0.8733`.

## Week 2 — Lab Ingestion & Alignment
- **VM handoff workaround:** Bypassed `127.0.0.1:22` `scp` refusal and PowerShell tab-stripping by writing clean `ground_truth.csv` and tab-delimited `conn.log` to `data/raw/w2_bundle_02/`.
- **UTC window audit:** `conn.log` spans `2026-12-30 19:22:46.72Z` to `19:24:43.29Z`. Only `w2_beacon_02` (`19:22:05Z`–`19:24:29Z`) overlaps; the port `9002` flow fell 14 seconds past the beacon window and outside `w2_exfil_01`/`w2_exfil_02_prev`, so it remained `benign` under strict window matching.
- **Alignment check (`reports/week2_alignment_check.json`):** PASS (`columns_match: true`, `dtypes_match: true`, 24 lab rows: 12 malicious, 12 benign).

## Week 3 — Experiment 1 (The Accuracy Illusion)
- Unified on `XGBClassifier` (`reports/exp1_xgb_summary.json`) and generated all three diagnostic plots under `reports/figures/`.
- Full 78-feature baseline (`reports/exp2_full_baseline.json`): Supervised `HistGradientBoosting` ROC-AUC `1.0` (Macro F1 `0.9984`) vs. `IsolationForest` (100k benign fit) ROC-AUC `0.8002`.

## Week 4 — Experiment 2 (Beacons Under Jitter) & Handover
- Built leak-free OOD jitter harness (`src/exp2_jitter.py`) trained on `0%` jitter using IAT-only features, logging both Recall and FPR across `0%`, `10%`, `30%`, and `50%` jitter.
- Note: PyTorch is not installed in this Python 3.14 environment, so the sequence detector ran with `fallback_cv` (`1 / (1 + CV)`), highlighting threshold sensitivity (`0.632`–`0.748` FPR at a fixed `0.5` cutoff despite `1.0` ROC-AUC).
- Fixed PowerShell heredoc piping hang by writing `src/write_handover_docs.py` via `Set-Content` before executing.
"""
(base / "LAB_NOTEBOOK.md").write_text(notebook.strip() + "\n", encoding="utf-8")

# 3. Write expanded reports/FINAL_POC_REPORT.md
w1 = json.loads((reports / "week1_xgb_baseline.json").read_text(encoding="utf-8"))
w2 = json.loads((reports / "week2_alignment_check.json").read_text(encoding="utf-8"))
exp1 = json.loads((reports / "exp1_xgb_summary.json").read_text(encoding="utf-8"))
exp2_full = json.loads((reports / "exp2_full_baseline.json").read_text(encoding="utf-8"))
jitter = json.loads((reports / "exp2_jitter.json").read_text(encoding="utf-8"))

j_rows = "\n".join(
    f"| {r['jitter_pct']}% | {r['heuristic_recall']} | {r['heuristic_fpr']} | {r['xgb_recall']} | {r['xgb_fpr']} | {r['seq_recall']} | {r['seq_fpr']} |"
    for r in jitter
)

final_report = f"""# Final PoC Report: Detecting C2 and Exfiltration Traffic

## Executive Summary
This proof of concept evaluates four core claims about network intrusion detection using CIC-IDS2017 (`{w2['public_rows']:,}` rows) and a local Zeek capture slice (`run_w2_02`, `{w2['lab_rows']}` rows).

## 1. Baselines & Feature Alignment (Weeks 1–2)
- **Random 80/20 split (XGBoost, 5 shared features):** ROC-AUC `{w1['random_split']['roc_auc']}`, Precision `{w1['random_split']['precision']}`, Recall `{w1['random_split']['recall']}`, F1 `{w1['random_split']['f1']}`.
- **Time-based 80/20 split (XGBoost, 5 shared features):** ROC-AUC `{w1['time_based_split']['roc_auc']}`, Precision `{w1['time_based_split']['precision']}`, Recall `{w1['time_based_split']['recall']}`, F1 `{w1['time_based_split']['f1']}`.
- **Full 78-feature CIC-IDS2017 baseline:** Supervised `HistGradientBoosting` ROC-AUC `{exp2_full['supervised_roc_auc']}` (Macro F1 `{exp2_full['supervised_macro_f1']}`) vs. unsupervised `IsolationForest` (100k benign fit) ROC-AUC `{exp2_full['isolation_forest_roc_auc']}`.
- **Alignment check:** `columns_match={w2['columns_match']}`, `dtypes_match={w2['dtypes_match']}` across all 6 columns.

## 2. Experiment 1 — The Accuracy Illusion (Claims 1–3)
1. **Cross-environment failure (`figures/exp1_test1_cross_env.png`):** Holdout F1 `{exp1['cicids_shared_holdout']['f1']}` drops to zero-shot F1 `{exp1['w2_02_zeroshot']['f1']}` and ROC-AUC `{exp1['w2_02_zeroshot']['roc_auc']}` on `run_w2_02`.
2. **Hidden-giveaway / shortcut check (`figures/exp1_test2_shortcut.png`):** `Destination Port` alone achieves ROC-AUC `{exp1['port_only_shortcut']['roc_auc']}` vs. the `0.50` no-information baseline.
3. **Base-rate precision collapse (`figures/exp1_test3_baserate.png`):** Balanced holdout precision `{exp1['cicids_shared_holdout']['precision']}` collapses to `{exp1['cicids_shared_holdout']['sim_precision_100_per_1m']}` at a simulated `100 / 1,000,000` attack base rate.

## 3. Experiment 2 — Beacons Under Jitter (Claim 4)
Evaluated out-of-distribution (`0%` jitter training, IAT-only features; plot: `figures/exp2_jitter.png`):

| Jitter | Heur. Recall | Heur. FPR | XGB Recall | XGB FPR | Seq Fallback Recall | Seq Fallback FPR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{j_rows}

## 4. Limitations & Next Steps for Live Lab Validation
- `w2_02_aligned.csv` contains 24 rows (12 `c2-beacon` positives; the port `9002` flow fell outside the UTC `ground_truth.csv` windows).
- The 5-feature Zeek-to-CICFlowMeter mapping is a bridge rather than a single extractor run on both datasets.
- Raw IPs and capture timestamps were not present in `cicids_full.csv`, so Test 2 is a port-only check.
- Experiment 2 currently uses synthetic IAT sequences and `fallback_cv` (no PyTorch installed); swap in real VM jitter captures and a `torch` `1D-CNN` for final production validation.

## 5. Reproduction
See `README.md` for exact PowerShell re-run commands and `archive/w2_bundle_02_2026-12-31.zip` for the archived lab bundle.
"""
(reports / "FINAL_POC_REPORT.md").write_text(final_report.strip() + "\n", encoding="utf-8")

# 4. Write .gitignore so huge raw datasets don't bloat Git
gitignore = """data/raw/*.csv
data/processed/cicids_full.csv
data/processed/cicids_shared.csv
__pycache__/
*.pyc
"""
(base / ".gitignore").write_text(gitignore, encoding="utf-8")

print("Created:", zip_path)
print("Created:", base / "LAB_NOTEBOOK.md")
print("Created:", reports / "FINAL_POC_REPORT.md")
print("Created:", base / ".gitignore")

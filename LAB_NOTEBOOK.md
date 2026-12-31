# Lab Notebook: C2 and Exfiltration Detection PoC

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

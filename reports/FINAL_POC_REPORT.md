# Final PoC Report: Detecting C2 and Exfiltration Traffic

## Executive Summary
This proof of concept evaluates four core claims about network intrusion detection using CIC-IDS2017 (`2,520,798` rows) and a local Zeek capture slice (`run_w2_02`, `24` rows).

## 1. Baselines & Feature Alignment (Weeks 1–2)
- **Random 80/20 split (XGBoost, 5 shared features):** ROC-AUC `0.9995`, Precision `0.9923`, Recall `0.9824`, F1 `0.9873`.
- **Time-based 80/20 split (XGBoost, 5 shared features):** ROC-AUC `0.9949`, Precision `0.9985`, Recall `0.8733`, F1 `0.9317`.
- **Full 78-feature CIC-IDS2017 baseline:** Supervised `HistGradientBoosting` ROC-AUC `1.0` (Macro F1 `0.9984`) vs. unsupervised `IsolationForest` (100k benign fit) ROC-AUC `0.8002`.
- **Alignment check:** `columns_match=True`, `dtypes_match=True` across all 6 columns.

## 2. Experiment 1 — The Accuracy Illusion (Claims 1–3)
1. **Cross-environment failure (`figures/exp1_test1_cross_env.png`):** Holdout F1 `0.9873` drops to zero-shot F1 `0.0` and ROC-AUC `0.2361` on `run_w2_02`.
2. **Hidden-giveaway / shortcut check (`figures/exp1_test2_shortcut.png`):** `Destination Port` alone achieves ROC-AUC `0.9317` vs. the `0.50` no-information baseline.
3. **Base-rate precision collapse (`figures/exp1_test3_baserate.png`):** Balanced holdout precision `0.9923` collapses to `0.059728` at a simulated `100 / 1,000,000` attack base rate.

## 3. Experiment 2 — Beacons Under Jitter (Claim 4)
Evaluated out-of-distribution (`0%` jitter training, IAT-only features; plot: `figures/exp2_jitter.png`):

| Jitter | Heur. Recall | Heur. FPR | XGB Recall | XGB FPR | Seq Fallback Recall | Seq Fallback FPR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0.9967 | 0.0667 | 0.9733 | 0.0167 | 1.0 | 0.7667 |
| 10% | 0.96 | 0.06 | 0.9533 | 0.0333 | 1.0 | 0.8 |
| 30% | 0.7433 | 0.07 | 0.6633 | 0.0133 | 1.0 | 0.77 |
| 50% | 0.2433 | 0.05 | 0.2233 | 0.0167 | 1.0 | 0.81 |

## 4. Limitations & Next Steps for Live Lab Validation
- `w2_02_aligned.csv` contains 24 rows (12 `c2-beacon` positives; the port `9002` flow fell outside the UTC `ground_truth.csv` windows).
- The 5-feature Zeek-to-CICFlowMeter mapping is a bridge rather than a single extractor run on both datasets.
- Raw IPs and capture timestamps were not present in `cicids_full.csv`, so Test 2 is a port-only check.
- Experiment 2 currently uses synthetic IAT sequences and `fallback_cv` (no PyTorch installed); swap in real VM jitter captures and a `torch` `1D-CNN` for final production validation.

## 5. Reproduction
See `README.md` for exact PowerShell re-run commands and `archive/w2_bundle_02_2026-12-31.zip` for the archived lab bundle.

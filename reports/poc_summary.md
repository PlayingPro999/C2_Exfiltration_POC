# PoC Report: Detecting C2 and Exfiltration Traffic

## Week 1-2 Baselines & Alignment
- **XGBoost random 80/20:** ROC-AUC `0.9995`, F1 `0.9873`
- **XGBoost time-based 80/20:** ROC-AUC `0.9949`, F1 `0.9317`
- **Alignment check:** columns_match=`True`, dtypes_match=`True`, public_rows=`2520798`, lab_rows=`24`

## Experiment 1 (XGBoost Unified)
- **Cross-environment:** Holdout F1 `0.9873` -> Zero-shot `run_w2_02` ROC-AUC `0.2361`, F1 `0.0`.
- **Port-only shortcut:** `Destination Port` ROC-AUC `0.9317` (vs. 0.50 no-information baseline).
- **Base-rate reality:** Balanced precision `0.9923` -> Simulated 100/1M precision `0.059728`.
- **Full CIC-IDS2017 baseline:** Supervised ROC-AUC `1.0` vs. IsolationForest ROC-AUC `0.8002`.

## Experiment 2 (Beacons Under Jitter)
- Evaluated `4` jitter levels (`0%, 10%, 30%, 50%`) with recall and FPR logged in `reports/exp2_jitter.json` and plotted in `reports/figures/exp2_jitter.png`.

## Limitations & Threats to Validity
- **Small local sample:** `w2_02_aligned.csv` has 24 rows (12 `c2-beacon` positives; 0 in-window `http-exfil`).
- **Capture-window gap:** The port 9002 flow fell outside the `ground_truth.csv` windows and remained `benign` under strict UTC matching.
- **Feature-bridge approximation:** The 5-feature Zeek-to-CICFlowMeter mapping is a bridge, not a single identical extractor run on both datasets.
- **Synthetic Experiment 2 runs:** Jitter curves are currently synthetic OOD benchmarks until replaced with real VM captures from `0%-50%` jitter runs.

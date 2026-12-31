import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

base = Path.home() / "c2-poc"
proc = base / "data/processed"
reports = base / "reports"
figs = reports / "figures"
reports.mkdir(parents=True, exist_ok=True)
figs.mkdir(parents=True, exist_ok=True)

SHARED = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
]

pub = pd.read_csv(proc / "cicids_shared.csv")
lab = pd.read_csv(proc / "w2_02_aligned.csv")

X_tr, X_te, y_tr, y_te = train_test_split(
    pub[SHARED], pub["is_malicious"].astype(int),
    test_size=0.2, random_state=42, stratify=pub["is_malicious"].astype(int)
)
xgb = XGBClassifier(
    n_estimators=150, max_depth=6, learning_rate=0.1,
    eval_metric="logloss", random_state=42, n_jobs=-1
).fit(X_tr, y_tr)

prob_te = xgb.predict_proba(X_te)[:, 1]
pred_te = (prob_te >= 0.5).astype(int)
cm_te = confusion_matrix(y_te, pred_te)
fpr_te = cm_te[0, 1] / max((y_te == 0).sum(), 1)
rec_te = recall_score(y_te, pred_te, zero_division=0)
prec_te = precision_score(y_te, pred_te, zero_division=0)
pi = 100 / (1_000_000 + 100)
sim_prec = (pi * rec_te) / ((pi * rec_te) + ((1 - pi) * fpr_te))

prob_lab = xgb.predict_proba(lab[SHARED])[:, 1]
pred_lab = (prob_lab >= 0.5).astype(int)
y_lab = lab["is_malicious"].astype(int)

# Port-only (Test 2)
full = pd.read_csv(proc / "cicids_full.csv", low_memory=False)
port_cols = [c for c in full.columns if "Port" in c]
Xp = full[port_cols].select_dtypes(include="number")
yp = full["is_malicious"].astype(int)
Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp, yp, test_size=0.2, random_state=42, stratify=yp)
mp = XGBClassifier(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    eval_metric="logloss", random_state=42, n_jobs=-1
).fit(Xp_tr, yp_tr)
port_auc = float(roc_auc_score(yp_te, mp.predict_proba(Xp_te)[:, 1]))

summary = {
    "model_family": "XGBClassifier",
    "cicids_shared_holdout": {
        "roc_auc": round(float(roc_auc_score(y_te, prob_te)), 4),
        "precision": round(float(prec_te), 4),
        "recall": round(float(rec_te), 4),
        "f1": round(float(f1_score(y_te, pred_te, zero_division=0)), 4),
        "fpr": round(float(fpr_te), 6),
        "sim_precision_100_per_1m": round(float(sim_prec), 6),
    },
    "w2_02_zeroshot": {
        "rows": int(len(lab)),
        "positives": int(y_lab.sum()),
        "roc_auc": round(float(roc_auc_score(y_lab, prob_lab)), 4),
        "precision": round(float(precision_score(y_lab, pred_lab, zero_division=0)), 4),
        "recall": round(float(recall_score(y_lab, pred_lab, zero_division=0)), 4),
        "f1": round(float(f1_score(y_lab, pred_lab, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_lab, pred_lab).tolist(),
    },
    "port_only_shortcut": {
        "columns": port_cols,
        "roc_auc": round(port_auc, 4),
        "note": "Port-only proxy; raw IPs and capture timestamps were not present in cicids_full.csv.",
    },
}
(reports / "exp1_xgb_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Plot 1: Cross-environment
fig, ax = plt.subplots(figsize=(6, 4))
metrics = ["Precision", "Recall", "F1"]
pub_vals = [prec_te, rec_te, f1_score(y_te, pred_te)]
lab_vals = [
    precision_score(y_lab, pred_lab, zero_division=0),
    recall_score(y_lab, pred_lab, zero_division=0),
    f1_score(y_lab, pred_lab, zero_division=0),
]
x = range(len(metrics))
ax.bar([i - 0.18 for i in x], pub_vals, width=0.36, label="CIC-IDS2017 Holdout (XGB)")
ax.bar([i + 0.18 for i in x], lab_vals, width=0.36, label="run_w2_02 Zero-Shot (XGB)")
ax.set_xticks(list(x)); ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.08); ax.set_ylabel("Score")
ax.set_title(f"Exp 1 Test 1: Cross-Environment (Lab ROC-AUC={roc_auc_score(y_lab, prob_lab):.4f})")
ax.legend(); fig.tight_layout()
fig.savefig(figs / "exp1_test1_cross_env.png", dpi=150); plt.close(fig)

# Plot 2: Port-only shortcut
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.bar(["Destination Port Only (XGB)"], [port_auc], width=0.45)
ax.axhline(0.5, linestyle="--", label="No-Information Baseline (0.50)")
ax.set_ylim(0, 1.08); ax.set_ylabel("ROC-AUC")
ax.set_title("Exp 1 Test 2: Port-Only Shortcut Check")
ax.legend(); fig.tight_layout()
fig.savefig(figs / "exp1_test2_shortcut.png", dpi=150); plt.close(fig)

# Plot 3: Base-rate precision (same XGB model)
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.bar(["Balanced Holdout (XGB)", "Simulated 100 / 1M (XGB)"], [prec_te, sim_prec], width=0.5)
ax.set_ylim(0, 1.08); ax.set_ylabel("Precision")
ax.set_title("Exp 1 Test 3: Base-Rate Precision Collapse")
fig.tight_layout()
fig.savefig(figs / "exp1_test3_baserate.png", dpi=150); plt.close(fig)

print("Saved exp1_xgb_summary.json and unified plots.")

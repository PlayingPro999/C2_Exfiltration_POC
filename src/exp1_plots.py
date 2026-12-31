import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

base = Path.home() / "c2-poc"
proc = base / "data/processed"
reports = base / "reports"
figs = base / "reports/figures"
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

pub_pred = (xgb.predict_proba(X_te)[:, 1] >= 0.5).astype(int)
lab_prob = xgb.predict_proba(lab[SHARED])[:, 1]
lab_pred = (lab_prob >= 0.5).astype(int)
y_lab = lab["is_malicious"].astype(int)

# 1) Cross-environment F1 & Recall
fig, ax = plt.subplots(figsize=(6, 4))
metrics = ["Precision", "Recall", "F1"]
pub_vals = [precision_score(y_te, pub_pred), recall_score(y_te, pub_pred), f1_score(y_te, pub_pred)]
lab_vals = [
    precision_score(y_lab, lab_pred, zero_division=0),
    recall_score(y_lab, lab_pred, zero_division=0),
    f1_score(y_lab, lab_pred, zero_division=0),
]
x = range(len(metrics))
ax.bar([i - 0.18 for i in x], pub_vals, width=0.36, label="CIC-IDS2017 Holdout")
ax.bar([i + 0.18 for i in x], lab_vals, width=0.36, label="run_w2_02 Zero-Shot")
ax.set_xticks(list(x)); ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.08); ax.set_ylabel("Score")
ax.set_title(f"Exp 1 Test 1: Cross-Environment (Lab ROC-AUC={roc_auc_score(y_lab, lab_prob):.4f})")
ax.legend(); fig.tight_layout()
fig.savefig(figs / "exp1_test1_cross_env.png", dpi=150); plt.close(fig)

# 2) Hidden giveaway (Destination Port ROC-AUC vs 0.50 no-info)
full = pd.read_csv(proc / "cicids_full.csv", low_memory=False)
port_cols = [c for c in full.columns if "Port" in c]
Xp = full[port_cols].select_dtypes(include="number")
yp = full["is_malicious"].astype(int)
Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp, yp, test_size=0.2, random_state=42, stratify=yp)
mp = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, eval_metric="logloss", random_state=42, n_jobs=-1).fit(Xp_tr, yp_tr)
port_auc = roc_auc_score(yp_te, mp.predict_proba(Xp_te)[:, 1])

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.bar(["Port-Only Classifier"], [port_auc], width=0.45)
ax.axhline(0.5, linestyle="--", label="No-Information Baseline (0.50)")
ax.set_ylim(0, 1.08); ax.set_ylabel("ROC-AUC")
ax.set_title("Exp 1 Test 2: Collection-Field Shortcut")
ax.legend(); fig.tight_layout()
fig.savefig(figs / "exp1_test2_shortcut.png", dpi=150); plt.close(fig)

# 3) Base-rate precision collapse
exp1 = json.loads((reports / "exp1_summary.json").read_text(encoding="utf-8"))
bal_prec = exp1["cicids_shared_holdout"]["precision"]
sim_prec = exp1["cicids_shared_holdout"]["sim_precision_100_per_1m"]

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.bar(["Balanced Holdout", "Simulated 100 / 1M"], [bal_prec, sim_prec], width=0.5)
ax.set_ylim(0, 1.08); ax.set_ylabel("Precision")
ax.set_title("Exp 1 Test 3: Base-Rate Precision Collapse")
fig.tight_layout()
fig.savefig(figs / "exp1_test3_baserate.png", dpi=150); plt.close(fig)

print("Saved plots to", figs, "| Port-only ROC-AUC:", round(float(port_auc), 4))

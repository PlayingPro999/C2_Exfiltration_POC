from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

proc = Path.home() / "c2-poc/data/processed"
SHARED = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
]

df = pd.read_csv(proc / "cicids_shared.csv")
X = df[SHARED]
y = df["is_malicious"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = HistGradientBoostingClassifier(max_iter=150, random_state=42)
clf.fit(X_train, y_train)

prob_test = clf.predict_proba(X_test)[:, 1]
pred_test = (prob_test >= 0.5).astype(int)

print("=== CIC-IDS2017 Holdout (5 shared features) ===")
print("ROC-AUC:", round(roc_auc_score(y_test, prob_test), 4))
print(classification_report(y_test, pred_test, digits=4))

cm = confusion_matrix(y_test, pred_test)
fpr = cm[0, 1] / max((y_test == 0).sum(), 1)
r = recall_score(y_test, pred_test, zero_division=0)
pi = 100 / (1_000_000 + 100)
tp_sim = pi * r
fp_sim = (1 - pi) * fpr
prec_sim = tp_sim / (tp_sim + fp_sim) if (tp_sim + fp_sim) else 0.0
print(f"Simulated Precision @ ~100/1M base rate: {prec_sim:.6f} (FPR={fpr:.6f}, Recall={r:.4f})")

lab = pd.read_csv(proc / "w2_02_aligned.csv")
X_lab = lab[SHARED]
y_lab = lab["is_malicious"]
prob_lab = clf.predict_proba(X_lab)[:, 1]
pred_lab = (prob_lab >= 0.5).astype(int)

print("\n=== Zero-Shot on w2_02_aligned.csv ===")
print("Rows:", len(lab), "| Malicious:", int(y_lab.sum()))
print("ROC-AUC:", round(roc_auc_score(y_lab, prob_lab), 4))
print("Precision:", round(precision_score(y_lab, pred_lab, zero_division=0), 4))
print("Recall:", round(recall_score(y_lab, pred_lab, zero_division=0), 4))
print("F1:", round(f1_score(y_lab, pred_lab, zero_division=0), 4))
print("Confusion matrix:\n", confusion_matrix(y_lab, pred_lab))

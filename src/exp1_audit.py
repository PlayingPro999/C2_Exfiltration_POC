import json
from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

base = Path.home() / "c2-poc"
proc = base / "data/processed"
reports = base / "reports"
reports.mkdir(parents=True, exist_ok=True)

SHARED = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
]

df = pd.read_csv(proc / "cicids_shared.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df[SHARED], df["is_malicious"], test_size=0.2, random_state=42, stratify=df["is_malicious"]
)

clf = HistGradientBoostingClassifier(max_iter=150, random_state=42)
clf.fit(X_train, y_train)

prob_test = clf.predict_proba(X_test)[:, 1]
pred_test = (prob_test >= 0.5).astype(int)
cm_test = confusion_matrix(y_test, pred_test)
fpr_test = cm_test[0, 1] / max((y_test == 0).sum(), 1)
rec_test = recall_score(y_test, pred_test, zero_division=0)
pi = 100 / (1_000_000 + 100)
prec_sim = (pi * rec_test) / ((pi * rec_test) + ((1 - pi) * fpr_test))

lab = pd.read_csv(proc / "w2_02_aligned.csv")
prob_lab = clf.predict_proba(lab[SHARED])[:, 1]
pred_lab = (prob_lab >= 0.5).astype(int)

audit = lab.copy()
audit["prob_malicious"] = prob_lab.round(4)
audit["pred_0_5"] = pred_lab
audit.to_csv(reports / "exp1_w2_02_audit.csv", index=False)

summary = {
    "cicids_shared_holdout": {
        "roc_auc": round(float(roc_auc_score(y_test, prob_test)), 4),
        "precision": round(float(precision_score(y_test, pred_test, zero_division=0)), 4),
        "recall": round(float(rec_test), 4),
        "f1": round(float(f1_score(y_test, pred_test, zero_division=0)), 4),
        "fpr": round(float(fpr_test), 6),
        "sim_precision_100_per_1m": round(float(prec_sim), 6),
    },
    "w2_02_zeroshot": {
        "rows": int(len(lab)),
        "positives": int(lab["is_malicious"].sum()),
        "roc_auc": round(float(roc_auc_score(lab["is_malicious"], prob_lab)), 4),
        "precision": round(float(precision_score(lab["is_malicious"], pred_lab, zero_division=0)), 4),
        "recall": round(float(recall_score(lab["is_malicious"], pred_lab, zero_division=0)), 4),
        "f1": round(float(f1_score(lab["is_malicious"], pred_lab, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(lab["is_malicious"], pred_lab).tolist(),
    },
}
(reports / "exp1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(audit[["is_malicious", "pred_0_5", "prob_malicious"] + SHARED].to_string(index=False))
print("\nSaved:", reports / "exp1_summary.json")

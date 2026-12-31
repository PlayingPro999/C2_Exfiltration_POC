import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

base = Path.home() / "c2-poc"
proc = base / "data/processed"
reports = base / "reports"
reports.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(proc / "cicids_full.csv", low_memory=False)
y = df["is_malicious"].astype(int)
X = df.drop(columns=["is_malicious"]).select_dtypes(include=[np.number])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = HistGradientBoostingClassifier(max_iter=150, random_state=42)
clf.fit(X_train, y_train)
prob = clf.predict_proba(X_test)[:, 1]
pred = (prob >= 0.5).astype(int)

sup_auc = float(roc_auc_score(y_test, prob))
sup_macro_f1 = float(f1_score(y_test, pred, average="macro"))
print("=== Full CIC-IDS2017 Supervised (HistGradientBoosting) ===")
print("Features:", X.shape[1], "| ROC-AUC:", round(sup_auc, 4), "| Macro F1:", round(sup_macro_f1, 4))
print(classification_report(y_test, pred, digits=4))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

rng = np.random.default_rng(42)
ben_idx = np.where(y_train.to_numpy() == 0)[0]
fit_idx = rng.choice(ben_idx, size=min(100_000, len(ben_idx)), replace=False)

iso = IsolationForest(n_estimators=100, contamination="auto", random_state=42, n_jobs=-1)
iso.fit(X_train.iloc[fit_idx])
anom_score = -iso.score_samples(X_test)
iso_auc = float(roc_auc_score(y_test, anom_score))

print("\n=== Full CIC-IDS2017 Unsupervised (IsolationForest, 100k benign fit) ===")
print("ROC-AUC:", round(iso_auc, 4))

out = {
    "features": int(X.shape[1]),
    "supervised_roc_auc": round(sup_auc, 4),
    "supervised_macro_f1": round(sup_macro_f1, 4),
    "isolation_forest_roc_auc": round(iso_auc, 4),
}
(reports / "exp2_full_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Saved:", reports / "exp2_full_baseline.json")

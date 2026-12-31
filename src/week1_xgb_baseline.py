import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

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
X = df[SHARED]
y = df["is_malicious"].astype(int)

# Save agreed feature schema (names, order, dtypes)
schema = {
    "columns": SHARED + ["is_malicious"],
    "dtypes": {col: str(df[col].dtype) for col in SHARED + ["is_malicious"]},
}
(reports / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

def eval_xgb(X_tr, X_te, y_tr, y_te, label):
    model = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    res = {
        "split": label,
        "test_rows": int(len(y_te)),
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
    }
    print(f"=== XGBoost ({label}) ===")
    print(json.dumps(res, indent=2))
    return res

# 1) Stratified random split
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
res_random = eval_xgb(X_tr_r, X_te_r, y_tr_r, y_te_r, "random_80_20")

# 2) Sequential / time-based split (first 80% train, last 20% test)
cut = int(len(df) * 0.8)
res_time = eval_xgb(X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:], "time_based_80_20")

out = {"random_split": res_random, "time_based_split": res_time}
(reports / "week1_xgb_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nSaved:", reports / "week1_xgb_baseline.json")
print("Saved:", reports / "feature_schema.json")

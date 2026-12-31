from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

proc = Path.home() / "c2-poc/data/processed"
df = pd.read_csv(proc / "cicids_full.csv", low_memory=False)
y = df["is_malicious"].astype(int)

port_cols = [c for c in df.columns if "Port" in c]
print("Port columns:", port_cols)
if port_cols:
    Xp = df[port_cols].select_dtypes(include=[np.number])
    X_tr, X_te, y_tr, y_te = train_test_split(Xp, y, test_size=0.2, random_state=42, stratify=y)
    m = HistGradientBoostingClassifier(max_iter=100, random_state=42).fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    f1_val = f1_score(y_te, (p >= 0.5).astype(int), average="macro")
    print(f"Port-only ROC-AUC: {roc_auc_score(y_te, p):.4f} | Macro F1: {f1_val:.4f}")

raw = pd.read_csv(proc / "run_w2_02_features.csv")
gt = pd.read_csv(Path.home() / "c2-poc/data/raw/w2_bundle_02/ground_truth.csv")
raw["ts_utc"] = pd.to_datetime(raw["ts"], unit="s", utc=True)
gt["start_dt"] = pd.to_datetime(gt["start_utc"], utc=True)
gt["end_dt"] = pd.to_datetime(gt["end_utc"], utc=True)

print("\nconn.log UTC range:", raw["ts_utc"].min(), "->", raw["ts_utc"].max())
print(gt[["run_id", "start_dt", "end_dt", "dst_port", "activity_type"]].to_string(index=False))

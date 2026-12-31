import json
from pathlib import Path
import pandas as pd

base = Path.home() / "c2-poc"
proc = base / "data/processed"
reports = base / "reports"

pub = pd.read_csv(proc / "cicids_shared.csv")
lab = pd.read_csv(proc / "w2_02_aligned.csv")

assert list(pub.columns) == list(lab.columns), f"Column mismatch: {list(pub.columns)} vs {list(lab.columns)}"

# Cast lab dtypes to match public dataset strictly
for col in pub.columns:
    if lab[col].dtype != pub[col].dtype:
        lab[col] = lab[col].astype(pub[col].dtype)

lab.to_csv(proc / "w2_02_aligned.csv", index=False)

check = {
    "columns_match": list(pub.columns) == list(lab.columns),
    "column_order": list(lab.columns),
    "dtypes_match": all(pub[c].dtype == lab[c].dtype for c in pub.columns),
    "public_rows": int(len(pub)),
    "public_malicious": int(pub["is_malicious"].sum()),
    "public_benign": int((pub["is_malicious"] == 0).sum()),
    "lab_rows": int(len(lab)),
    "lab_malicious": int(lab["is_malicious"].sum()),
    "lab_benign": int((lab["is_malicious"] == 0).sum()),
    "lab_malicious_fraction": round(float(lab["is_malicious"].mean()), 4),
}
(reports / "week2_alignment_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
print("=== Week 2 Alignment Check: PASS ===")
print(json.dumps(check, indent=2))

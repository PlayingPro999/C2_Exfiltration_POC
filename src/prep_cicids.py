import glob
from pathlib import Path
import numpy as np
import pandas as pd

base = Path.home() / "c2-poc"
files = sorted(glob.glob(str(base / "data/raw/cicids2017_csv/**/*.csv"), recursive=True))
if not files:
    raise FileNotFoundError("No CSV files found under data/raw/cicids2017_csv")

dfs = []
for p in files:
    df = pd.read_csv(p, low_memory=False)
    df.columns = df.columns.str.strip()
    dfs.append(df)

full = pd.concat(dfs, ignore_index=True)
num_cols = full.select_dtypes(include=[np.number]).columns
full[num_cols] = full[num_cols].replace([np.inf, -np.inf], np.nan)
full = full.dropna(subset=num_cols).drop_duplicates()

full["is_malicious"] = (full["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int)

shared = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
]
out_dir = base / "data/processed"
full[shared + ["is_malicious"]].to_csv(out_dir / "cicids_shared.csv", index=False)

feat_cols = [c for c in full.columns if c not in ("Label", "is_malicious")]
full[feat_cols + ["is_malicious"]].to_csv(out_dir / "cicids_full.csv", index=False)

print("Rows:", len(full), "| Cols:", full.shape[1])
print(full["is_malicious"].value_counts())


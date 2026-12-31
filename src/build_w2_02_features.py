from pathlib import Path
import numpy as np
import pandas as pd

base = Path.home() / "c2-poc"
bundle = base / "data/raw/w2_bundle_02"
proc = base / "data/processed"

conn_path = bundle / "conn.log"
gt_matches = list(bundle.rglob("ground_truth.csv"))
if not conn_path.exists():
    raise FileNotFoundError(f"Missing {conn_path}")
if not gt_matches:
    raise FileNotFoundError(f"Missing ground_truth.csv under {bundle}")
gt_path = gt_matches[0]

fields = None
rows = []
with conn_path.open("r", encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith("#fields"):
            fields = line.strip().split("\t")[1:]
        elif line.startswith("#") or not line.strip():
            continue
        elif fields:
            rows.append(line.rstrip("\r\n").split("\t"))

conn = pd.DataFrame(rows, columns=fields)

def num(col):
    return pd.to_numeric(conn[col].replace("-", np.nan), errors="coerce").fillna(0.0)

df = pd.DataFrame({
    "ts": num("ts"),
    "src_ip": conn["id.orig_h"].astype(str).str.strip(),
    "dst_ip": conn["id.resp_h"].astype(str).str.strip(),
    "dst_port": pd.to_numeric(conn["id.resp_p"], errors="coerce").fillna(-1).astype(int),
    "proto": conn["proto"].astype(str).str.strip().str.lower(),
    "duration": num("duration"),
    "orig_pkts": num("orig_pkts"),
    "resp_pkts": num("resp_pkts"),
    "orig_bytes": num("orig_bytes"),
    "resp_bytes": num("resp_bytes"),
    "activity_type": "benign",
    "label": "benign",
})

gt = pd.read_csv(gt_path)
for _, r in gt.iterrows():
    start_ts = pd.to_datetime(r["start_utc"], utc=True).timestamp()
    end_ts = (
        pd.to_datetime(r["end_utc"], utc=True).timestamp()
        if pd.notna(r.get("end_utc")) and str(r["end_utc"]).strip()
        else float("inf")
    )
    mask = (
        (df["ts"] >= start_ts)
        & (df["ts"] <= end_ts)
        & (df["src_ip"] == str(r["src_ip"]).strip())
        & (df["dst_ip"] == str(r["dst_ip"]).strip())
        & (df["dst_port"] == int(r["dst_port"]))
    )
    if "proto" in gt.columns and pd.notna(r["proto"]):
        mask &= df["proto"] == str(r["proto"]).strip().lower()
    df.loc[mask, "label"] = str(r["label"]).strip().lower()
    if "activity_type" in gt.columns and pd.notna(r["activity_type"]):
        df.loc[mask, "activity_type"] = str(r["activity_type"]).strip().lower()

df.to_csv(proc / "run_w2_02_features.csv", index=False)
print("Saved run_w2_02_features.csv | rows:", len(df))
print(df["label"].value_counts())
print(df["activity_type"].value_counts())

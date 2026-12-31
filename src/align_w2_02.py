from pathlib import Path
import pandas as pd

proc = Path.home() / "c2-poc/data/processed"
lab = pd.read_csv(proc / "run_w2_02_features.csv")

aligned = pd.DataFrame({
    "Flow Duration": lab["duration"] * 1_000_000.0,
    "Total Fwd Packets": lab["orig_pkts"],
    "Total Backward Packets": lab["resp_pkts"],
    "Total Length of Fwd Packets": lab["orig_bytes"],
    "Total Length of Bwd Packets": lab["resp_bytes"],
    "is_malicious": (lab["label"] == "malicious").astype(int),
})
aligned.to_csv(proc / "w2_02_aligned.csv", index=False)
print("Aligned shape:", aligned.shape)
print(aligned["is_malicious"].value_counts())

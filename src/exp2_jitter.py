import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

base = Path.home() / "c2-poc"
reports = base / "reports"
figs = reports / "figures"
reports.mkdir(parents=True, exist_ok=True)
figs.mkdir(parents=True, exist_ok=True)

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

def make_timing_sequences(n_samples, is_beacon, jitter_pct, base_iat, rng, seq_len=32):
    # Ordered inter-arrival times with realistic overlap so jitter actually challenges detectors
    X_seq = np.zeros((n_samples, seq_len, 1), dtype=np.float32)
    for i in range(n_samples):
        if is_beacon:
            drift = rng.normal(0.0, 0.15 * base_iat)
            scales = rng.uniform(1.0 - jitter_pct, 1.0 + jitter_pct, size=seq_len)
            burst_mask = rng.random(seq_len) < (0.05 + 0.25 * jitter_pct)
            iat = (base_iat + drift) * scales
            iat = np.where(burst_mask, iat * rng.uniform(0.2, 2.5, size=seq_len), iat)
        else:
            # Mix of bursty web/API traffic and semi-regular background polls
            if rng.random() < 0.35:
                iat = rng.normal(loc=base_iat * 0.9, scale=base_iat * 0.35, size=seq_len)
            else:
                iat = rng.exponential(scale=base_iat * 1.1, size=seq_len)
        X_seq[i, :, 0] = np.clip(iat, 0.05, 60.0)
    return X_seq

def seq_summary(X_seq):
    iat = X_seq[:, :, 0]
    mean = iat.mean(axis=1)
    std = iat.std(axis=1)
    cv = std / (mean + 1e-6)
    ac1 = np.array([
        np.corrcoef(row[:-1], row[1:])[0, 1] if np.std(row[:-1]) > 1e-6 and np.std(row[1:]) > 1e-6 else 0.0
        for row in iat
    ])
    return np.column_stack([mean, std, iat.var(axis=1), cv, np.nan_to_num(ac1)])

def heuristic_scores(X_seq):
    iat = X_seq[:, :, 0]
    cv = iat.std(axis=1) / (iat.mean(axis=1) + 1e-6)
    return 1.0 / (1.0 + cv)

def fpr_score(y_true, y_pred):
    neg = (y_true == 0)
    return float(((y_pred == 1) & neg).sum() / max(neg.sum(), 1))

rng = np.random.default_rng(42)
b_tr = make_timing_sequences(800, False, 0.0, 5.0, rng)
m_tr = make_timing_sequences(800, True, 0.0, 5.0, rng)
X_tr = np.vstack([b_tr, m_tr])
y_tr = np.concatenate([np.zeros(800), np.ones(800)]).astype(int)

xgb = XGBClassifier(
    n_estimators=150, max_depth=4, learning_rate=0.08,
    eval_metric="logloss", random_state=42, n_jobs=-1
).fit(seq_summary(X_tr), y_tr)

heur_thresh = float(np.quantile(heuristic_scores(X_tr[y_tr == 0]), 0.95))

cnn = None
if HAS_TORCH:
    torch.manual_seed(42)
    class TimingCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(64, 1),
            )
        def forward(self, x):
            return self.net(x.transpose(1, 2)).squeeze(-1)
    cnn = TimingCNN()
    opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    ds = torch.utils.data.TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    cnn.train()
    for _ in range(15):
        for bx, by in dl:
            opt.zero_grad()
            loss = loss_fn(cnn(bx), by)
            loss.backward()
            opt.step()
    cnn.eval()

rows = []
for j in [0.0, 0.10, 0.30, 0.50]:
    b_te = make_timing_sequences(300, False, j, 5.0, rng)
    m_te = make_timing_sequences(300, True, j, 5.0, rng)
    X_te = np.vstack([b_te, m_te])
    y_te = np.concatenate([np.zeros(300), np.ones(300)]).astype(int)

    h_prob = heuristic_scores(X_te)
    h_pred = (h_prob >= heur_thresh).astype(int)

    x_prob = xgb.predict_proba(seq_summary(X_te))[:, 1]
    x_pred = (x_prob >= 0.5).astype(int)

    if cnn is not None:
        with torch.no_grad():
            s_prob = torch.sigmoid(cnn(torch.tensor(X_te))).numpy()
    else:
        s_prob = h_prob
    s_pred = (s_prob >= 0.5).astype(int)

    rows.append({
        "data_source": "synthetic_ood_overlapping_0pct_train",
        "jitter_pct": int(j * 100),
        "heuristic_recall": round(float(recall_score(y_te, h_pred, zero_division=0)), 4),
        "heuristic_fpr": round(fpr_score(y_te, h_pred), 4),
        "heuristic_auc": round(float(roc_auc_score(y_te, h_prob)), 4),
        "xgb_recall": round(float(recall_score(y_te, x_pred, zero_division=0)), 4),
        "xgb_fpr": round(fpr_score(y_te, x_pred), 4),
        "xgb_auc": round(float(roc_auc_score(y_te, x_prob)), 4),
        "seq_recall": round(float(recall_score(y_te, s_pred, zero_division=0)), 4),
        "seq_fpr": round(fpr_score(y_te, s_pred), 4),
        "seq_auc": round(float(roc_auc_score(y_te, s_prob)), 4),
        "seq_backend": "pytorch_1d_cnn" if HAS_TORCH else "fallback_cv",
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
(reports / "exp2_jitter.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(df["jitter_pct"], df["heuristic_recall"], marker="o", label="Heuristic (IAT CV)")
ax.plot(df["jitter_pct"], df["xgb_recall"], marker="s", label="XGBoost (IAT summary)")
ax.plot(df["jitter_pct"], df["seq_recall"], marker="^", label="1D-CNN" if HAS_TORCH else "Sequence fallback")
ax.set_xlabel("Jitter (%)"); ax.set_ylabel("Recall")
ax.set_ylim(-0.05, 1.08); ax.set_xticks([0, 10, 30, 50])
ax.set_title("Exp 2 (Overlapping OOD, 0% Train): Recall vs. Jitter")
ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
fig.savefig(figs / "exp2_jitter.png", dpi=150); plt.close(fig)

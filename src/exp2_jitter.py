import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, roc_auc_score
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
    # Returns shape (n_samples, seq_len, 1) containing ONLY inter-arrival times (IAT)
    X_seq = np.zeros((n_samples, seq_len, 1), dtype=np.float32)
    for i in range(n_samples):
        if is_beacon:
            scales = rng.uniform(1.0 - jitter_pct, 1.0 + jitter_pct, size=seq_len)
            iat = np.clip(base_iat * scales, 0.05, None)
        else:
            iat = rng.exponential(scale=base_iat * 1.4, size=seq_len)
        X_seq[i, :, 0] = np.clip(iat, 0.01, 60.0)
    return X_seq

def seq_to_timing_summary(X_seq):
    iat = X_seq[:, :, 0]
    return np.column_stack([
        iat.mean(axis=1),
        iat.std(axis=1),
        iat.var(axis=1),
        np.percentile(iat, 90, axis=1) - np.percentile(iat, 10, axis=1),
    ])

def heuristic_scores(X_seq):
    iat = X_seq[:, :, 0]
    cv = iat.std(axis=1) / (iat.mean(axis=1) + 1e-6)
    return 1.0 / (1.0 + cv)

def fpr_score(y_true, y_pred):
    neg = (y_true == 0)
    return float(((y_pred == 1) & neg).sum() / max(neg.sum(), 1))

rng = np.random.default_rng(42)

# Train learned models strictly on 0% jitter (out-of-distribution generalization test)
b_tr = make_timing_sequences(600, False, 0.0, 5.0, rng)
m_tr = make_timing_sequences(600, True, 0.0, 5.0, rng)
X_tr_seq = np.vstack([b_tr, m_tr])
y_tr = np.concatenate([np.zeros(600), np.ones(600)]).astype(int)

xgb = XGBClassifier(
    n_estimators=120, max_depth=4, learning_rate=0.1,
    eval_metric="logloss", random_state=42, n_jobs=-1
).fit(seq_to_timing_summary(X_tr_seq), y_tr)

ben_tr_scores = heuristic_scores(X_tr_seq[y_tr == 0])
heur_thresh = float(np.quantile(ben_tr_scores, 0.99))

cnn_model = None
if HAS_TORCH:
    torch.manual_seed(42)
    class BeaconTimingCNN(nn.Module):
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

    cnn_model = BeaconTimingCNN()
    opt = torch.optim.Adam(cnn_model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    ds = torch.utils.data.TensorDataset(torch.tensor(X_tr_seq), torch.tensor(y_tr, dtype=torch.float32))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    cnn_model.train()
    for _ in range(12):
        for bx, by in dl:
            opt.zero_grad()
            loss = loss_fn(cnn_model(bx), by)
            loss.backward()
            opt.step()
    cnn_model.eval()

jitters = [0.0, 0.10, 0.30, 0.50]
results = []
for j in jitters:
    b_te = make_timing_sequences(250, False, j, 5.0, rng)
    m_te = make_timing_sequences(250, True, j, 5.0, rng)
    X_te = np.vstack([b_te, m_te])
    y_te = np.concatenate([np.zeros(250), np.ones(250)]).astype(int)

    h_prob = heuristic_scores(X_te)
    h_pred = (h_prob >= heur_thresh).astype(int)

    x_prob = xgb.predict_proba(seq_to_timing_summary(X_te))[:, 1]
    x_pred = (x_prob >= 0.5).astype(int)

    if cnn_model is not None:
        with torch.no_grad():
            s_prob = torch.sigmoid(cnn_model(torch.tensor(X_te))).numpy()
    else:
        s_prob = 1.0 / (1.0 + (X_te[:, :, 0].std(axis=1) / (X_te[:, :, 0].mean(axis=1) + 1e-6)))
    s_pred = (s_prob >= 0.5).astype(int)

    results.append({
        "data_source": "synthetic_ood_0pct_train",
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

df_res = pd.DataFrame(results)
print(df_res.to_string(index=False))
(reports / "exp2_jitter.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(df_res["jitter_pct"], df_res["heuristic_recall"], marker="o", label="Heuristic (IAT CV)")
ax.plot(df_res["jitter_pct"], df_res["xgb_recall"], marker="s", label="XGBoost (IAT summary)")
seq_label = "1D-CNN (IAT sequence)" if HAS_TORCH else "Sequence fallback"
ax.plot(df_res["jitter_pct"], df_res["seq_recall"], marker="^", label=seq_label)
ax.set_xlabel("Jitter (%)"); ax.set_ylabel("Detection Rate (Recall)")
ax.set_ylim(-0.05, 1.08); ax.set_xticks([0, 10, 30, 50])
ax.set_title("Exp 2 (OOD: Trained on 0% Jitter): Recall vs. Jitter")
ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
fig.savefig(figs / "exp2_jitter.png", dpi=150); plt.close(fig)

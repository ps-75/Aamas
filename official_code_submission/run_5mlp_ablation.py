import os, sys, torch, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from models import PaperBaselineMLP
from evaluate_mixed_ensemble import (
    set_seed, compute_conformal_quantile, tube_loss,
    calculate_cwc, calculate_interval_score
)

FEAT_DIR = "extracted_features"
os.makedirs("results", exist_ok=True)
cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(FEAT_DIR, "train")) if f.endswith(".pt")])

rows = []
for c in cats:
    tr_d = torch.load(f"{FEAT_DIR}/train/{c}.pt", weights_only=False)
    cal_d = torch.load(f"{FEAT_DIR}/calib/{c}.pt", weights_only=False)
    test_d = torch.load(f"{FEAT_DIR}/test/{c}.pt", weights_only=False)
    mu, sigma = tr_d["log_prices"].mean().item(), tr_d["log_prices"].std().item()
    y_sc = (tr_d["log_prices"] - mu) / sigma
    y_cal = torch.exp(cal_d["log_prices"]).numpy()
    y_test = torch.exp(test_d["log_prices"]).numpy()
    y_range = float(y_test.max() - y_test.min())

    mlps5 = []
    for s in range(5):
        set_seed(42 + s)
        m = PaperBaselineMLP(in_features=1536)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        m.train()
        for _ in range(15):
            perm = torch.randperm(len(y_sc))
            for j in range(0, len(y_sc), 32):
                idx = perm[j:j+32]
                opt.zero_grad()
                o = m(tr_d["embeddings"][idx])
                loss = tube_loss(y_sc[idx], o[:, 0], o[:, 1], t=0.95, delta=0.0)
                loss.backward()
                opt.step()
        m.eval()
        mlps5.append(m)

    with torch.no_grad():
        cl = np.mean([np.exp(m(cal_d["embeddings"])[:, 0].numpy()*sigma+mu) for m in mlps5], axis=0)
        cu = np.mean([np.exp(m(cal_d["embeddings"])[:, 1].numpy()*sigma+mu) for m in mlps5], axis=0)
        tl = np.mean([np.exp(m(test_d["embeddings"])[:, 0].numpy()*sigma+mu) for m in mlps5], axis=0)
        tu = np.mean([np.exp(m(test_d["embeddings"])[:, 1].numpy()*sigma+mu) for m in mlps5], axis=0)

    q = compute_conformal_quantile(np.maximum(cl - y_cal, y_cal - cu), alpha=0.05)
    l_f, u_f = np.maximum(0.0, tl - q), tu + q
    cov = (y_test >= l_f) & (y_test <= u_f)
    n_cov, n_test = int(cov.sum()), len(y_test)
    picp = float(cov.mean())
    nmpiw = float(np.mean(u_f - l_f) / y_range)
    cwc = float(calculate_cwc(picp, nmpiw, target_t=0.95))
    isc = float(calculate_interval_score(y_test, l_f, u_f, alpha=0.05))
    rows.append({"category": c, "n_covered": n_cov, "n_test": n_test, "picp": picp, "nmpiw": nmpiw, "cwc": cwc, "interval_score": isc})

df = pd.DataFrame(rows)
df.to_csv(os.path.join("results", "5mlp_ablation_summary.csv"), index=False)
print(df.to_string(index=False))
print(f"5-MLP Summary: >=0.95 in {int((df['picp']>=0.95).sum())}/12 | Micro={int(df['n_covered'].sum())}/{int(df['n_test'].sum())} ({df['n_covered'].sum()/df['n_test'].sum():.4f}) | Mean PICP={df['picp'].mean():.4f} | Mean NMPIW={df['nmpiw'].mean():.4f} | Mean CWC={df['cwc'].mean():.4f} | Mean IS={df['interval_score'].mean():.1f}")

import os, sys, torch, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from models import PaperBaselineMLP
from patch_cross_attention import PatchTokenCrossAttentionNet
from evaluate_mixed_ensemble import (
    set_seed, compute_conformal_quantile, tube_loss,
    calculate_cwc, calculate_interval_score
)

FEAT_DIR = "extracted_features"
CKPT_DIR = "scratch/checkpoints"
cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(FEAT_DIR, "train")) if f.endswith(".pt")])


def load_saved_ensemble(cat):
    ckpt = torch.load(f"{CKPT_DIR}/{cat}.pt", weights_only=False)
    mlps = []
    for st in ckpt["mlp_states"]:
        m = PaperBaselineMLP(in_features=1536)
        m.load_state_dict(st)
        m.eval()
        mlps.append(m)
    patch = PatchTokenCrossAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)
    patch.load_state_dict(ckpt["patch_state"])
    patch.eval()
    return mlps, patch, ckpt["cat_mu"], ckpt["cat_sigma"]


def predict_raw(mlps, patch, d, mu, sigma):
    lo_all, hi_all = [], []
    with torch.no_grad():
        for m in mlps:
            out = m(d["embeddings"])
            lo_all.append(np.exp(out[:, 0].numpy() * sigma + mu))
            hi_all.append(np.exp(out[:, 1].numpy() * sigma + mu))
        out_p = patch(d["visual_patch_tokens"], d["text_word_tokens"], d["text_attention_masks"])
        lo_all.append(np.exp(out_p[:, 0].numpy() * sigma + mu))
        hi_all.append(np.exp(out_p[:, 1].numpy() * sigma + mu))
    return np.mean(lo_all, axis=0), np.mean(hi_all, axis=0)


def eval_scheme(y_test, l, u, y_range, alpha=0.05):
    cov = (y_test >= l) & (y_test <= u)
    picp = float(cov.mean())
    mpiw = float(np.mean(u - l))
    nmpiw = float(mpiw / y_range)
    cwc = float(calculate_cwc(picp, nmpiw, target_t=1.0 - alpha))
    isc = float(calculate_interval_score(y_test, l, u, alpha=alpha))
    zeros = int(np.sum(l <= 1.0))
    return picp, nmpiw, cwc, isc, int(cov.sum()), zeros


def main():
    rows = []
    for c in cats:
        cal_d = torch.load(f"{FEAT_DIR}/calib/{c}.pt", weights_only=False)
        test_d = torch.load(f"{FEAT_DIR}/test/{c}.pt", weights_only=False)
        y_cal = torch.exp(cal_d["log_prices"]).numpy()
        y_test = torch.exp(test_d["log_prices"]).numpy()
        y_range = float(y_test.max() - y_test.min())

        mlps, patch, mu, sigma = load_saved_ensemble(c)
        cl, cu = predict_raw(mlps, patch, cal_d, mu, sigma)
        tl, tu = predict_raw(mlps, patch, test_d, mu, sigma)

        # 1. Original Additive INR Conformal
        s_add = np.maximum(cl - y_cal, y_cal - cu)
        q_add = compute_conformal_quantile(s_add, alpha=0.05)
        l_add, u_add = np.maximum(0.0, tl - q_add), tu + q_add

        # 2. Width-Normalized INR Conformal (Locally Weighted Split Conformal)
        wc = np.maximum(1e-3, cu - cl)
        wt = np.maximum(1e-3, tu - tl)
        s_norm = np.maximum(cl - y_cal, y_cal - cu) / wc
        q_norm = compute_conformal_quantile(s_norm, alpha=0.05)
        l_norm, u_norm = np.maximum(0.0, tl - q_norm * wt), tu + q_norm * wt

        # 3. Multiplicative / Log-Space Conformal (strictly positive lower bound > 0!)
        s_log = np.maximum(np.log(np.maximum(1e-6, cl)) - np.log(y_cal),
                           np.log(y_cal) - np.log(np.maximum(1e-6, cu)))
        q_log = compute_conformal_quantile(s_log, alpha=0.05)
        l_log, u_log = tl * np.exp(-q_log), tu * np.exp(q_log)

        for name, (l, u) in [("Additive_INR", (l_add, u_add)),
                             ("WidthNorm_INR", (l_norm, u_norm)),
                             ("LogSpace_Mult", (l_log, u_log))]:
            picp, nmpiw, cwc, isc, n_cov, n_zero = eval_scheme(y_test, l, u, y_range)
            rows.append({
                "category": c, "scheme": name, "n_cov": n_cov, "n_test": len(y_test),
                "picp": picp, "nmpiw": nmpiw, "cwc": cwc, "is": isc, "near_zero_lo": n_zero
            })

    df = pd.DataFrame(rows)
    print("=== CONFORMAL CALIBRATION SCORING COMPARISON ON SAVED TABLE-3 MODELS ===")
    for sch, sub in df.groupby("scheme", sort=False):
        print(f"{sch:<15}: >=0.95 in {int((sub['picp']>=0.95).sum())}/12 | Micro={int(sub['n_cov'].sum())}/{int(sub['n_test'].sum())} ({sub['n_cov'].sum()/sub['n_test'].sum():.4f}) | Mean PICP={sub['picp'].mean():.4f} | Mean NMPIW={sub['nmpiw'].mean():.4f} | Mean CWC={sub['cwc'].mean():.4f} | Mean IS={sub['is'].mean():.0f} | NearZeroLo={int(sub['near_zero_lo'].sum())}/695")

    print("\n--- Per-Category NMPIW Comparison ---")
    piv = df.pivot(index="category", columns="scheme", values="nmpiw")
    piv_p = df.pivot(index="category", columns="scheme", values="picp")
    out = pd.concat({"PICP": piv_p, "NMPIW": piv}, axis=1)
    print(out.round(4).to_string())

    # 4. Also benchmark 5-MLP Homogeneous Ensemble (no Cross-Attention) vs 4 MLP + 1 Cross-Attn!
    mlp5_rows = []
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
        picp, nmpiw, cwc, isc, n_cov, n_zero = eval_scheme(y_test, np.maximum(0.0, tl - q), tu + q, y_range)
        mlp5_rows.append({"cat": c, "picp": picp, "nmpiw": nmpiw, "cwc": cwc, "is": isc, "n_cov": n_cov, "n_test": len(y_test)})
    d5 = pd.DataFrame(mlp5_rows)
    print(f"\n5-MLP Homogeneous (No X-Attn): >=0.95 in {int((d5['picp']>=0.95).sum())}/12 | Micro={int(d5['n_cov'].sum())}/{int(d5['n_test'].sum())} ({d5['n_cov'].sum()/d5['n_test'].sum():.4f}) | Mean PICP={d5['picp'].mean():.4f} | Mean NMPIW={d5['nmpiw'].mean():.4f} | Mean CWC={d5['cwc'].mean():.4f} | Mean IS={d5['is'].mean():.0f}")

if __name__ == "__main__":
    main()

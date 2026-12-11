import os
import sys
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_mixed_ensemble import (
    MixedEnsembleContainer, compute_conformal_quantile,
    calculate_interval_score, calculate_cwc, set_seed
)
from evaluate_baselines import PointRegressionNet


def main():
    feat_dir = "extracted_features"
    ckpt_dir = "checkpoints"
    os.makedirs("results", exist_ok=True)
    cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(feat_dir, "train")) if f.endswith(".pt")])

    xattn_rows = []
    all_y, all_l, all_u, all_pt_pred = [], [], [], []

    for c in cats:
        train_data = torch.load(f"{feat_dir}/train/{c}.pt", weights_only=False)
        calib_data = torch.load(f"{feat_dir}/calib/{c}.pt", weights_only=False)
        test_data = torch.load(f"{feat_dir}/test/{c}.pt", weights_only=False)
        cat_mu = train_data["log_prices"].mean().item()
        cat_sigma = train_data["log_prices"].std().item()
        y_cal = torch.exp(calib_data["log_prices"]).numpy()
        y_test = torch.exp(test_data["log_prices"]).numpy()
        y_range = float(y_test.max() - y_test.min()) if y_test.max() > y_test.min() else 1.0

        # Standalone 1-Head Cross-Attention Only vs 5-Head Mixed Ensemble
        # If pre-saved checkpoint exists, load it; otherwise train exact seed-46 ensemble
        ckpt_path = f"{ckpt_dir}/{c}.pt"
        ens = MixedEnsembleContainer(n_baselines=4)
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, weights_only=False)
            for m, sd in zip(ens.mlp_models, ckpt["mlp_states"]):
                m.load_state_dict(sd)
            ens.patch_model.load_state_dict(ckpt["patch_state"])
            q_ens = ckpt["q_ens"]
            mu_use, sg_use = ckpt["cat_mu"], ckpt["cat_sigma"]
        else:
            ens.train_models(train_data, cat_mu, cat_sigma, loss_type="tube", epochs=15, alpha=0.05, delta=0.00)
            cl, cu = ens.predict_raw_bounds(calib_data, cat_mu, cat_sigma)
            q_ens = compute_conformal_quantile(np.maximum(np.mean(cl, axis=0) - y_cal, y_cal - np.mean(cu, axis=0)), alpha=0.05)
            mu_use, sg_use = cat_mu, cat_sigma

        ens.patch_model.eval()
        with torch.no_grad():
            oc = ens.patch_model(calib_data["visual_patch_tokens"], calib_data["text_word_tokens"], calib_data["text_attention_masks"])
            lc = np.exp(oc[:, 0].numpy() * sg_use + mu_use)
            uc = np.exp(oc[:, 1].numpy() * sg_use + mu_use)
            q1 = compute_conformal_quantile(np.maximum(lc - y_cal, y_cal - uc), alpha=0.05)

            ot = ens.patch_model(test_data["visual_patch_tokens"], test_data["text_word_tokens"], test_data["text_attention_masks"])
            lt1 = np.maximum(0.0, np.exp(ot[:, 0].numpy() * sg_use + mu_use) - q1)
            ut1 = np.exp(ot[:, 1].numpy() * sg_use + mu_use) + q1
        cov1 = (y_test >= lt1) & (y_test <= ut1)
        picp1 = float(cov1.mean())
        nmpiw1 = float(np.mean(ut1 - lt1) / y_range)
        xattn_rows.append({
            "category": c, "n_covered": int(cov1.sum()), "n_test": len(y_test),
            "picp": picp1, "nmpiw": nmpiw1,
            "cwc": calculate_cwc(picp1, nmpiw1, target_t=0.95),
            "interval_score": calculate_interval_score(y_test, lt1, ut1, alpha=0.05),
        })

        lowers, uppers = ens.predict_raw_bounds(test_data, mu_use, sg_use)
        fl = np.maximum(0.0, np.mean(lowers, axis=0) - q_ens)
        fu = np.mean(uppers, axis=0) + q_ens
        all_y.append(y_test); all_l.append(fl); all_u.append(fu)

        # Deterministic Point Reg +/-25% heuristic baseline
        set_seed(42)
        pt = PointRegressionNet(train_data["embeddings"].shape[1])
        opt = torch.optim.AdamW(pt.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = torch.nn.MSELoss()
        Xt = train_data["embeddings"]
        yt = (train_data["log_prices"] - cat_mu) / cat_sigma
        pt.train()
        for _ in range(15):
            perm = torch.randperm(len(Xt))
            for j in range(0, len(Xt), 32):
                idx = perm[j : j + 32]
                opt.zero_grad(); loss_fn(pt(Xt[idx]), yt[idx]).backward(); opt.step()
        pt.eval()
        with torch.no_grad():
            all_pt_pred.append(np.exp(pt(test_data["embeddings"]).numpy() * cat_sigma + cat_mu))

    df1 = pd.DataFrame(xattn_rows)
    df1.to_csv("results/1head_xattn_ablation.csv", index=False)
    print(f"1-Head X-Attn Only: Cov={df1['n_covered'].sum()}/{df1['n_test'].sum()} | Cats={(df1['picp']>=0.95).sum()}/12 | MeanPICP={df1['picp'].mean():.4f} | MeanNMPIW={df1['nmpiw'].mean():.4f} | MeanCWC={df1['cwc'].mean():.4f} | MeanIS={df1['interval_score'].mean():,.0f}")

    y = np.concatenate(all_y); l = np.concatenate(all_l); u = np.concatenate(all_u); pt_p = np.concatenate(all_pt_pred)
    acc_rt = (y >= l) & (y <= u)
    acc_pt = (y >= 0.75 * pt_p) & (y <= 1.25 * pt_p)
    summary = pd.DataFrame([
        {"agent": "RefurbTrust (Conformal 95%)", "auto_accepted": int(acc_rt.sum()), "total": len(y), "auto_accept_rate": float(acc_rt.mean()), "false_escalation_rate": float(1.0 - acc_rt.mean())},
        {"agent": "Point Reg +/- 25% Heuristic", "auto_accepted": int(acc_pt.sum()), "total": len(y), "auto_accept_rate": float(acc_pt.mean()), "false_escalation_rate": float(1.0 - acc_pt.mean())},
    ])
    summary.to_csv("results/agent_protocol_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

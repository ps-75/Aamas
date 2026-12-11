import os, sys, time, torch, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from patch_cross_attention import PatchTokenCrossAttentionNet
from evaluate_mixed_ensemble import (
    MixedEnsembleContainer, set_seed, compute_conformal_quantile,
    calculate_cwc, calculate_interval_score
)

FEAT_DIR = "extracted_features"
CKPT_DIR = "checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs("results", exist_ok=True)
cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(FEAT_DIR, "train")) if f.endswith(".pt")])
ref_path = "benchmark_results_summary.csv" if os.path.exists("benchmark_results_summary.csv") else "results/benchmark_results_summary.csv"
bm_ref = pd.read_csv(ref_path)
bm_ref = bm_ref[bm_ref["Method"] == "RefurbTrust (Proposed)"].set_index("category")


def make_corrupted_dict(data_dict, vis_drop=0.0, txt_drop=0.0, vis_noise=0.0, seed=123):
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)

    emb = data_dict["embeddings"].clone()
    v_tok = data_dict["visual_patch_tokens"].clone()
    t_tok = data_dict["text_word_tokens"].clone()
    t_mask = data_dict["text_attention_masks"].clone()

    if vis_drop > 0.0 or vis_noise > 0.0:
        # Patch dropout + Gaussian corruption
        keep_v = (torch.rand(v_tok.shape[:2], generator=g) >= vis_drop).unsqueeze(-1).float()
        v_tok = v_tok * keep_v
        if vis_noise > 0.0:
            v_tok = v_tok + torch.randn(v_tok.shape, generator=g) * vis_noise
        # Reflect partial visual corruption in pooled visual half [:768] and re-normalize
        emb_v = emb[:, :768] * (1.0 - 0.5 * vis_drop) + torch.randn(emb[:, :768].shape, generator=g) * (0.25 * vis_noise)
        emb_v = emb_v / emb_v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        emb[:, :768] = emb_v

    if txt_drop > 0.0:
        # Randomly drop active text tokens in mask (keeping at least token 0 so softmax/pooling stays finite)
        rand_m = torch.rand(t_mask.shape, generator=g) >= txt_drop
        rand_m[:, 0] = True
        t_mask = t_mask & rand_m
        t_tok = t_tok * t_mask.unsqueeze(-1).float()
        # Attenuate/perturb pooled text half [768:] and re-normalize
        emb_t = emb[:, 768:] * (1.0 - 0.5 * txt_drop) + torch.randn(emb[:, 768:].shape, generator=g) * (0.15 * txt_drop)
        emb_t = emb_t / emb_t.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        emb[:, 768:] = emb_t

    return {
        "embeddings": emb,
        "visual_patch_tokens": v_tok,
        "text_word_tokens": t_tok,
        "text_attention_masks": t_mask,
        "log_prices": data_dict["log_prices"],
        "ids": data_dict["ids"],
    }


def eval_bounds(ensemble, d_dict, cat_mu, cat_sigma, q_ens):
    lowers, uppers = ensemble.predict_raw_bounds(d_dict, cat_mu, cat_sigma)
    avg_l = np.mean(lowers, axis=0)
    avg_u = np.mean(uppers, axis=0)
    final_l = np.maximum(0.0, avg_l - q_ens)
    final_u = avg_u + q_ens
    return final_l, final_u


def main():
    t0 = time.time()
    tier_rows = []
    noise_rows = []

    scenarios = [
        ("Clean (Baseline)", 0.0, 0.0, 0.0),
        ("Visual Noise (40% Patch Drop + Noise)", 0.40, 0.0, 0.35),
        ("Text Noise (50% Token Drop)", 0.0, 0.50, 0.0),
        ("Both Corrupt (30% Vis + 30% Txt)", 0.30, 0.30, 0.25),
    ]

    for c in cats:
        train_data = torch.load(f"{FEAT_DIR}/train/{c}.pt", weights_only=False)
        calib_data = torch.load(f"{FEAT_DIR}/calib/{c}.pt", weights_only=False)
        test_data = torch.load(f"{FEAT_DIR}/test/{c}.pt", weights_only=False)

        cat_mu = train_data["log_prices"].mean().item()
        cat_sigma = train_data["log_prices"].std().item()
        y_cal = torch.exp(calib_data["log_prices"]).numpy()
        y_test = torch.exp(test_data["log_prices"]).numpy()
        y_range = float(y_test.max() - y_test.min()) if y_test.max() > y_test.min() else 1.0

        # Replay exact RNG state left by CQR Head-5 (seed 46) in run_all_benchmarks.py so weight init matches Table 3 identically
        N_tr = len(train_data["log_prices"])
        V_tr, T_tr, M_tr = train_data["visual_patch_tokens"], train_data["text_word_tokens"], train_data["text_attention_masks"]
        dummy = PatchTokenCrossAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)
        dummy.train()
        set_seed(46)
        with torch.no_grad():
            for _ in range(15):
                perm = torch.randperm(N_tr)
                for j in range(0, N_tr, 16):
                    idx = perm[j : j + 16]
                    _ = dummy(V_tr[idx], T_tr[idx], M_tr[idx])

        ensemble = MixedEnsembleContainer(n_baselines=4)
        ensemble.train_models(train_data, cat_mu, cat_sigma, loss_type="tube", epochs=15, alpha=0.05, delta=0.00)

        cal_l, cal_u = ensemble.predict_raw_bounds(calib_data, cat_mu, cat_sigma)
        cal_scores = np.maximum(np.mean(cal_l, axis=0) - y_cal, y_cal - np.mean(cal_u, axis=0))
        q_ens = compute_conformal_quantile(cal_scores, alpha=0.05)

        # Save exact checkpoint for Table 3 reproducibility
        torch.save({
            "mlp_states": [m.state_dict() for m in ensemble.mlp_models],
            "patch_state": ensemble.patch_model.state_dict(),
            "cat_mu": cat_mu, "cat_sigma": cat_sigma, "q_ens": float(q_ens)
        }, f"{CKPT_DIR}/{c}.pt")

        # 1. Price-tier conditional reliability on Clean test set (Low / Mid / High terciles)
        clean_l, clean_u = eval_bounds(ensemble, test_data, cat_mu, cat_sigma, q_ens)
        cov_mask = (y_test >= clean_l) & (y_test <= clean_u)
        clean_nmpiw = float(np.mean(clean_u - clean_l) / y_range)
        ref_cov = int(bm_ref.loc[c, "n_covered"])
        ref_nmpiw = float(bm_ref.loc[c, "nmpiw"])
        print(f"[{c}] Match Table 3 -> Cov: {int(cov_mask.sum())}/{len(y_test)} (ref {ref_cov}) | NMPIW: {clean_nmpiw:.4f} (ref {ref_nmpiw:.4f})", flush=True)
        widths = clean_u - clean_l
        q33, q67 = np.percentile(y_test, [33.33, 66.67])
        tiers = [
            ("Budget (<P33)", y_test <= q33),
            ("Mid (P33-P67)", (y_test > q33) & (y_test <= q67)),
            ("Premium (>P67)", y_test > q67),
        ]
        for tname, tmask in tiers:
            n_t = int(tmask.sum())
            n_c = int(cov_mask[tmask].sum())
            mpiw_t = float(widths[tmask].mean()) if n_t > 0 else 0.0
            rel_w = float((widths[tmask] / np.maximum(1.0, y_test[tmask])).mean()) if n_t > 0 else 0.0
            tier_rows.append({
                "category": c, "tier": tname, "n_test": n_t, "n_covered": n_c,
                "picp": n_c / n_t if n_t else 0.0,
                "mpiw": mpiw_t, "nmpiw": mpiw_t / y_range, "rel_width_to_y": rel_w
            })

        # 2. Modality-noise robustness on same calibrated ensemble
        for sname, vd, td, vn in scenarios:
            d_eval = test_data if (vd == 0 and td == 0 and vn == 0) else make_corrupted_dict(test_data, vd, td, vn, seed=42)
            fl, fu = eval_bounds(ensemble, d_eval, cat_mu, cat_sigma, q_ens)
            cm = (y_test >= fl) & (y_test <= fu)
            n_c = int(cm.sum())
            picp = float(cm.mean())
            mpiw = float(np.mean(fu - fl))
            nmpiw = float(mpiw / y_range)
            cwc = float(calculate_cwc(picp, nmpiw, target_t=0.95))
            noise_rows.append({
                "category": c, "scenario": sname, "n_test": len(y_test), "n_covered": n_c,
                "picp": picp, "nmpiw": nmpiw, "cwc": cwc
            })
        print(f"Finished {c} ({time.time() - t0:.1f}s)")

    df_tier = pd.DataFrame(tier_rows)
    df_noise = pd.DataFrame(noise_rows)
    df_tier.to_csv("results/r3_price_tiers.csv", index=False)
    df_noise.to_csv("results/r3_modality_noise.csv", index=False)

    print("\n=== SUMMARY: PRICE-TIER CONDITIONAL RELIABILITY (AGGREGATED ACROSS 12 CATEGORIES) ===")
    for tname, sub in df_tier.groupby("tier", sort=False):
        nc = int(sub["n_covered"].sum())
        nt = int(sub["n_test"].sum())
        print(f"{tname:<18}: Micro Cov={nc}/{nt} ({nc/nt:.4f}) | Macro PICP={sub['picp'].mean():.4f} | Mean NMPIW={sub['nmpiw'].mean():.4f} | RelWidth={sub['rel_width_to_y'].mean():.2f}x")

    print("\n=== SUMMARY: MODALITY NOISE STRESS TESTS ===")
    for sname, sub in df_noise.groupby("scenario", sort=False):
        nc = int(sub["n_covered"].sum())
        nt = int(sub["n_test"].sum())
        ge95 = int((sub["picp"] >= 0.95).sum())
        print(f"{sname:<40}: >=0.95 in {ge95}/12 | Micro={nc}/{nt} ({nc/nt:.4f}) | Macro PICP={sub['picp'].mean():.4f} | Mean NMPIW={sub['nmpiw'].mean():.4f} | Mean CWC={sub['cwc'].mean():.4f}")

if __name__ == "__main__":
    main()

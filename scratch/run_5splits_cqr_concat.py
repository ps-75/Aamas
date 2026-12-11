import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
import numpy as np
import pandas as pd
from torch.optim import AdamW

sys.path.insert(0, os.path.abspath("official_code_submission"))
from models import PaperBaselineMLP
from patch_cross_attention import PatchTokenCrossAttentionNet
from evaluate_baselines import ConcatenationIntervalNet
from evaluate_mixed_ensemble import (
    set_seed, compute_conformal_quantile, cqr_loss,
    calculate_interval_score, calculate_cwc
)


def load_pooled_category(feat_dir, cat):
    parts = [torch.load(f"{feat_dir}/{split}/{cat}.pt", weights_only=False) for split in ["train", "val", "calib", "test"]]
    return {
        "visual_patch_tokens": torch.cat([p["visual_patch_tokens"] for p in parts], dim=0),
        "text_word_tokens": torch.cat([p["text_word_tokens"] for p in parts], dim=0),
        "text_attention_masks": torch.cat([p["text_attention_masks"] for p in parts], dim=0),
        "embeddings": torch.cat([p["embeddings"] for p in parts], dim=0),
        "log_prices": torch.cat([p["log_prices"] for p in parts], dim=0),
    }


def make_split_from_pooled(pooled, seed):
    n = len(pooled["log_prices"])
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_train = int(round(n * 0.60))
    n_val = int(round(n * 0.10))
    n_calib = int(round(n * 0.15))
    idx_map = {
        "train": torch.tensor(perm[:n_train], dtype=torch.long),
        "val": torch.tensor(perm[n_train : n_train + n_val], dtype=torch.long),
        "calib": torch.tensor(perm[n_train + n_val : n_train + n_val + n_calib], dtype=torch.long),
        "test": torch.tensor(perm[n_train + n_val + n_calib :], dtype=torch.long),
    }
    return {name: {k: v[idx] for k, v in pooled.items()} for name, idx in idx_map.items()}


def eval_category_worker(args):
    cat, feat_dir, split_seeds, alpha = args
    torch.set_num_threads(4)
    t0 = time.time()
    pooled = load_pooled_category(feat_dir, cat)
    rows = []

    for s_idx, seed in enumerate(split_seeds):
        sp = make_split_from_pooled(pooled, seed)
        tr, ca, te = sp["train"], sp["calib"], sp["test"]
        cat_mu = tr["log_prices"].mean().item()
        cat_sigma = tr["log_prices"].std().item()
        y_cal = torch.exp(ca["log_prices"]).numpy()
        y_test = torch.exp(te["log_prices"]).numpy()
        y_range = float(y_test.max() - y_test.min()) if y_test.max() > y_test.min() else 1.0
        y_scaled = (tr["log_prices"] - cat_mu) / cat_sigma
        N = len(y_scaled)
        seed_offset = s_idx * 10

        # 1. Concatenation + Conformal (single MLP, pinball loss)
        set_seed(42 + seed_offset)
        concat_m = ConcatenationIntervalNet(in_features=tr["embeddings"].shape[1])
        opt_c = AdamW(concat_m.parameters(), lr=1e-3, weight_decay=1e-4)
        concat_m.train()
        for _ in range(15):
            perm = torch.randperm(N)
            for j in range(0, N, 32):
                idx = perm[j : j + 32]
                opt_c.zero_grad()
                o = concat_m(tr["embeddings"][idx])
                loss = cqr_loss(y_scaled[idx], o[:, 0], o[:, 1], alpha=alpha)
                loss.backward()
                opt_c.step()
        concat_m.eval()
        with torch.no_grad():
            oc = concat_m(ca["embeddings"])
            q_c = compute_conformal_quantile(
                np.maximum(np.exp(oc[:, 0].numpy() * cat_sigma + cat_mu) - y_cal, y_cal - np.exp(oc[:, 1].numpy() * cat_sigma + cat_mu)),
                alpha=alpha
            )
            ot = concat_m(te["embeddings"])
            lc = np.maximum(0.0, np.exp(ot[:, 0].numpy() * cat_sigma + cat_mu) - q_c)
            uc = np.exp(ot[:, 1].numpy() * cat_sigma + cat_mu) + q_c
        cov_c = (y_test >= lc) & (y_test <= uc)
        picp_c = float(cov_c.mean())
        nmpiw_c = float(np.mean(uc - lc) / y_range)
        mult_cwc_c = float(nmpiw_c * (1.0 + (1.0 if picp_c < 0.95 else 0.0) * np.exp(-50 * (picp_c - 0.95))))
        rows.append({
            "method": "Concatenation + Conformal", "category": cat, "split_seed": seed,
            "n_test": len(y_test), "n_covered": int(cov_c.sum()), "picp": picp_c,
            "nmpiw": nmpiw_c, "cwc_add": calculate_cwc(picp_c, nmpiw_c, target_t=0.95),
            "cwc_mult": mult_cwc_c, "interval_score": calculate_interval_score(y_test, lc, uc, alpha=alpha)
        })

        # 2. Matched CQR (5-head mixed ensemble, pinball loss)
        X_pooled = tr["embeddings"]
        V_patches = tr["visual_patch_tokens"]
        T_words = tr["text_word_tokens"]
        T_masks = tr["text_attention_masks"]

        mlps = [PaperBaselineMLP(in_features=1536) for _ in range(4)]
        patch = PatchTokenCrossAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)

        for i, mlp in enumerate(mlps):
            set_seed(42 + seed_offset + i)
            opt = AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
            mlp.train()
            for _ in range(15):
                perm = torch.randperm(N)
                for j in range(0, N, 32):
                    idx = perm[j : j + 32]
                    opt.zero_grad()
                    out = mlp(X_pooled[idx])
                    cqr_loss(y_scaled[idx], out[:, 0], out[:, 1], alpha=alpha).backward()
                    opt.step()

        set_seed(46 + seed_offset)
        popt = AdamW(patch.parameters(), lr=5e-4, weight_decay=1e-4)
        patch.train()
        for _ in range(15):
            perm = torch.randperm(N)
            for j in range(0, N, 16):
                idx = perm[j : j + 16]
                popt.zero_grad()
                out = patch(V_patches[idx], T_words[idx], T_masks[idx])
                cqr_loss(y_scaled[idx], out[:, 0], out[:, 1], alpha=alpha).backward()
                popt.step()

        with torch.no_grad():
            def pred_raw(d):
                ls, us = [], []
                for m in mlps:
                    m.eval()
                    o = m(d["embeddings"])
                    ls.append(np.exp(o[:, 0].numpy() * cat_sigma + cat_mu))
                    us.append(np.exp(o[:, 1].numpy() * cat_sigma + cat_mu))
                patch.eval()
                op = patch(d["visual_patch_tokens"], d["text_word_tokens"], d["text_attention_masks"])
                ls.append(np.exp(op[:, 0].numpy() * cat_sigma + cat_mu))
                us.append(np.exp(op[:, 1].numpy() * cat_sigma + cat_mu))
                return np.mean(ls, axis=0), np.mean(us, axis=0)

            cl, cu = pred_raw(ca)
            q_ens = compute_conformal_quantile(np.maximum(cl - y_cal, y_cal - cu), alpha=alpha)
            tl, tu = pred_raw(te)
            fl = np.maximum(0.0, tl - q_ens)
            fu = tu + q_ens

        cov_m = (y_test >= fl) & (y_test <= fu)
        picp_m = float(cov_m.mean())
        nmpiw_m = float(np.mean(fu - fl) / y_range)
        mult_cwc_m = float(nmpiw_m * (1.0 + (1.0 if picp_m < 0.95 else 0.0) * np.exp(-50 * (picp_m - 0.95))))
        rows.append({
            "method": "CQR (Matched Backbone)", "category": cat, "split_seed": seed,
            "n_test": len(y_test), "n_covered": int(cov_m.sum()), "picp": picp_m,
            "nmpiw": nmpiw_m, "cwc_add": calculate_cwc(picp_m, nmpiw_m, target_t=0.95),
            "cwc_mult": mult_cwc_m, "interval_score": calculate_interval_score(y_test, fl, fu, alpha=alpha)
        })

    return cat, time.time() - t0, rows


def main():
    t_start = time.time()
    feat_dir = "extracted_features" if os.path.exists("extracted_features") else "official_code_submission/extracted_features"
    cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(feat_dir, "train")) if f.endswith(".pt")])
    all_rows = []

    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(eval_category_worker, (c, feat_dir, (42, 43, 44, 45, 46), 0.05)) for c in cats]
        for fut in as_completed(futs):
            cat, elapsed, rows = fut.result()
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv("scratch/5splits_cqr_concat_raw.csv", index=False)
            cqr_r = [r for r in rows if r["method"] == "CQR (Matched Backbone)"]
            print(f"[{cat:<20}] Done in {elapsed:.1f}s | CQR 5-split Mean PICP={np.mean([r['picp'] for r in cqr_r]):.4f} | pass={sum(r['picp']>=0.95 for r in cqr_r)}/5", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv("scratch/5splits_cqr_concat_raw.csv", index=False)
    print(f"\n=== ALL DONE IN {(time.time()-t_start)/60:.1f} MIN ===")
    for meth, g in df.groupby("method"):
        cat_means = g.groupby("category")["picp"].mean()
        print(f"{meth:<28}: RunPass={(g['picp']>=0.95).sum()}/{len(g)} | CatMean>=0.95={(cat_means>=0.95).sum()}/12 | MeanPICP={g['picp'].mean():.4f} | MeanNMPIW={g['nmpiw'].mean():.4f} | MeanCWC_Add={g['cwc_add'].mean():.4f} | MeanCWC_Mult={g['cwc_mult'].mean():.4f} | MeanIS={g['interval_score'].mean():,.0f}")


if __name__ == "__main__":
    main()

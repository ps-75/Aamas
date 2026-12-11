import os
import sys
import time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import pandas as pd
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from models import PaperBaselineMLP
from patch_cross_attention import PatchTokenCrossAttentionNet
from evaluate_mixed_ensemble import (
    set_seed, compute_conformal_quantile, tube_loss,
    calculate_interval_score, calculate_cwc
)


def train_and_predict_ensemble(train_data, eval_dicts, cat_mu, cat_sigma, delta=0.00, epochs=15, use_cosine=False, patch_bs=16, alpha=0.05, seed_offset=0):
    """
    Trains 4 PaperBaselineMLPs + 1 PatchTokenCrossAttentionNet on train_data
    and returns raw INR [lower, upper] arrays for each dict in eval_dicts.
    """
    X_pooled = train_data["embeddings"]
    V_patches = train_data["visual_patch_tokens"]
    T_words = train_data["text_word_tokens"]
    T_masks = train_data["text_attention_masks"]
    y_scaled = (train_data["log_prices"] - cat_mu) / cat_sigma
    N = len(y_scaled)

    mlp_models = [PaperBaselineMLP(in_features=1536) for _ in range(4)]
    patch_model = PatchTokenCrossAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)

    for i, mlp in enumerate(mlp_models):
        set_seed(42 + seed_offset + i)
        opt = AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5) if use_cosine else None
        mlp.train()
        for _ in range(epochs):
            perm = torch.randperm(N)
            for j in range(0, N, 32):
                idx = perm[j : j + 32]
                opt.zero_grad()
                out = mlp(X_pooled[idx])
                loss = tube_loss(y_scaled[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta)
                loss.backward()
                opt.step()
            if sched is not None:
                sched.step()

    set_seed(46 + seed_offset)
    patch_opt = AdamW(patch_model.parameters(), lr=5e-4, weight_decay=1e-4)
    patch_sched = CosineAnnealingLR(patch_opt, T_max=epochs, eta_min=1e-5) if use_cosine else None
    patch_model.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for j in range(0, N, patch_bs):
            idx = perm[j : j + patch_bs]
            patch_opt.zero_grad()
            out = patch_model(V_patches[idx], T_words[idx], T_masks[idx])
            loss = tube_loss(y_scaled[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta)
            loss.backward()
            patch_opt.step()
        if patch_sched is not None:
            patch_sched.step()

    outputs = []
    with torch.no_grad():
        for d in eval_dicts:
            lowers, uppers = [], []
            for mlp in mlp_models:
                mlp.eval()
                o = mlp(d["embeddings"])
                lowers.append(np.exp(o[:, 0].numpy() * cat_sigma + cat_mu))
                uppers.append(np.exp(o[:, 1].numpy() * cat_sigma + cat_mu))
            patch_model.eval()
            o_p = patch_model(d["visual_patch_tokens"], d["text_word_tokens"], d["text_attention_masks"])
            lowers.append(np.exp(o_p[:, 0].numpy() * cat_sigma + cat_mu))
            uppers.append(np.exp(o_p[:, 1].numpy() * cat_sigma + cat_mu))
            outputs.append((np.array(lowers), np.array(uppers)))
    return outputs


def evaluate_from_raw(cal_lowers, cal_uppers, y_calib_real, test_lowers, test_uppers, y_test_real, alpha=0.05):
    avg_cal_l = np.mean(cal_lowers, axis=0)
    avg_cal_u = np.mean(cal_uppers, axis=0)
    cal_scores = np.maximum(avg_cal_l - y_calib_real, y_calib_real - avg_cal_u)
    q_ens = compute_conformal_quantile(cal_scores, alpha=alpha)

    avg_test_l = np.mean(test_lowers, axis=0)
    avg_test_u = np.mean(test_uppers, axis=0)
    final_l = np.maximum(0.0, avg_test_l - q_ens)
    final_u = avg_test_u + q_ens

    disagreement_var = (np.var(test_lowers, axis=0, ddof=1) + np.var(test_uppers, axis=0, ddof=1)) / 2.0
    epistemic_std = float(np.mean(np.sqrt(disagreement_var)))

    covered = (y_test_real >= final_l) & (y_test_real <= final_u)
    n_cov = int(np.sum(covered))
    n_test = len(y_test_real)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(final_u - final_l))
    y_range = float(np.max(y_test_real) - np.min(y_test_real)) if np.max(y_test_real) > np.min(y_test_real) else 1.0
    nmpiw = float(mpiw / y_range)
    is_score = float(calculate_interval_score(y_test_real, final_l, final_u, alpha=alpha))
    cwc = float(calculate_cwc(picp, nmpiw, target_t=1.0 - alpha))

    return {
        "n_test": n_test,
        "n_covered": n_cov,
        "picp": picp,
        "mpiw": mpiw,
        "nmpiw": nmpiw,
        "cwc": cwc,
        "interval_score": is_score,
        "epistemic_std": epistemic_std,
        "q_ensemble": q_ens,
    }


def load_pooled_category(feat_dir, cat):
    parts = []
    for split in ["train", "val", "calib", "test"]:
        d = torch.load(f"{feat_dir}/{split}/{cat}.pt", weights_only=False)
        parts.append(d)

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

    splits = {}
    for name, idx in idx_map.items():
        splits[name] = {k: v[idx] for k, v in pooled.items()}
    return splits


def run_option2_all(feat_dir="extracted_features", split_seeds=(42, 43, 44, 45, 46), alpha=0.05, delta=0.00):
    t_start = time.time()
    print(f"Running 5 Repeated Splits with clean baseline config: delta={delta}, epochs=15, Const LR")

    cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(feat_dir, "train")) if f.endswith(".pt")])
    raw_rows = []

    for cat in cats:
        t_cat = time.time()
        pooled = load_pooled_category(feat_dir, cat)
        print(f"\n=== [5-Split Eval] Category: {cat} (delta={delta}, N={len(pooled['log_prices'])}) ===")

        for s_idx, seed in enumerate(split_seeds):
            splits = make_split_from_pooled(pooled, seed)
            train_d, calib_d, test_d = splits["train"], splits["calib"], splits["test"]
            cat_mu = train_d["log_prices"].mean().item()
            cat_sigma = train_d["log_prices"].std().item()
            y_calib_real = torch.exp(calib_d["log_prices"]).numpy()
            y_test_real = torch.exp(test_d["log_prices"]).numpy()

            [(cal_l, cal_u), (test_l, test_u)] = train_and_predict_ensemble(
                train_d, [calib_d, test_d], cat_mu, cat_sigma,
                delta=delta, epochs=15, use_cosine=False, patch_bs=16, alpha=alpha, seed_offset=s_idx * 10
            )
            metrics = evaluate_from_raw(cal_l, cal_u, y_calib_real, test_l, test_u, y_test_real, alpha=alpha)
            metrics["category"] = cat
            metrics["split_seed"] = seed
            metrics["delta"] = delta
            raw_rows.append(metrics)
            print(f"  [Seed {seed}] PICP={metrics['picp']:.4f} ({metrics['n_covered']}/{metrics['n_test']}) | NMPIW={metrics['nmpiw']:.4f} | IS={metrics['interval_score']:,.1f}")

            pd.DataFrame(raw_rows).to_csv("results/5splits_raw.csv", index=False)

        cat_df = pd.DataFrame([r for r in raw_rows if r["category"] == cat])
        print(f"  -> Mean±Std: PICP={cat_df['picp'].mean():.4f}±{cat_df['picp'].std():.4f} | NMPIW={cat_df['nmpiw'].mean():.4f}±{cat_df['nmpiw'].std():.4f} ({time.time()-t_cat:.1f}s)")

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv("results/5splits_raw.csv", index=False)

    summary = raw_df.groupby("category").agg(
        delta=("delta", "first"),
        n_test=("n_test", "first"),
        picp_mean=("picp", "mean"),
        picp_std=("picp", "std"),
        mpiw_mean=("mpiw", "mean"),
        nmpiw_mean=("nmpiw", "mean"),
        nmpiw_std=("nmpiw", "std"),
        cwc_mean=("cwc", "mean"),
        is_mean=("interval_score", "mean"),
        epistemic_mean=("epistemic_std", "mean"),
    ).reset_index()
    summary.to_csv("results/5splits_summary.csv", index=False)

    print(f"\n=== 5-Split Evaluation Completed in {(time.time()-t_start)/60:.1f} min ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_option2_all()

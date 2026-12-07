import os
import sys
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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


def train_and_predict_ensemble(train_data, eval_dicts, cat_mu, cat_sigma, delta=0.01, epochs=15, use_cosine=True, patch_bs=16, alpha=0.05, seed_offset=0):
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


def select_best_delta_on_val(train_data, val_data, cat_mu, cat_sigma, candidates=(0.00, 0.01, 0.02, 0.05), alpha=0.05):
    """
    Selects delta minimizing Validation Winkler Interval Score (zero leakage to calib/test).
    """
    y_val_real = torch.exp(val_data["log_prices"]).numpy()
    best_delta = candidates[0]
    best_val_is = float("inf")

    for d in candidates:
        [(val_lowers, val_uppers)] = train_and_predict_ensemble(
            train_data, [val_data], cat_mu, cat_sigma,
            delta=d, epochs=8, use_cosine=True, patch_bs=16, alpha=alpha
        )
        avg_val_l = np.mean(val_lowers, axis=0)
        avg_val_u = np.mean(val_uppers, axis=0)
        val_is = calculate_interval_score(y_val_real, avg_val_l, avg_val_u, alpha=alpha)
        val_cov = float(np.mean((y_val_real >= avg_val_l) & (y_val_real <= avg_val_u)))
        print(f"    [Val Probe] delta={d:.3f} -> Val PICP(raw)={val_cov:.3f}, Val IS={val_is:,.1f}")
        if val_is < best_val_is:
            best_val_is = val_is
            best_delta = d

    return best_delta, best_val_is


def run_option1_all(feat_dir="extracted_features", alpha=0.05):
    t_start = time.time()
    cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(feat_dir, "train")) if f.endswith(".pt")])
    rows = []

    for cat in cats:
        t0 = time.time()
        print(f"\n=== [Option 1] Category: {cat} ===")
        train_data = torch.load(f"{feat_dir}/train/{cat}.pt", weights_only=False)
        val_data = torch.load(f"{feat_dir}/val/{cat}.pt", weights_only=False)
        calib_data = torch.load(f"{feat_dir}/calib/{cat}.pt", weights_only=False)
        test_data = torch.load(f"{feat_dir}/test/{cat}.pt", weights_only=False)

        cat_mu = train_data["log_prices"].mean().item()
        cat_sigma = train_data["log_prices"].std().item()
        y_calib_real = torch.exp(calib_data["log_prices"]).numpy()
        y_test_real = torch.exp(test_data["log_prices"]).numpy()

        best_delta, best_val_is = select_best_delta_on_val(train_data, val_data, cat_mu, cat_sigma, alpha=alpha)
        print(f"  -> Selected delta={best_delta} (Val IS={best_val_is:,.1f}). Training full 20ep Cosine LR ensemble...")

        [(cal_l, cal_u), (test_l, test_u)] = train_and_predict_ensemble(
            train_data, [calib_data, test_data], cat_mu, cat_sigma,
            delta=best_delta, epochs=20, use_cosine=True, patch_bs=16, alpha=alpha
        )
        metrics = evaluate_from_raw(cal_l, cal_u, y_calib_real, test_l, test_u, y_test_real, alpha=alpha)
        metrics["category"] = cat
        metrics["best_delta"] = best_delta
        metrics["val_is"] = best_val_is
        rows.append(metrics)

        print(f"  -> [Test Result] PICP={metrics['picp']:.4f} ({metrics['n_covered']}/{metrics['n_test']}) | NMPIW={metrics['nmpiw']:.4f} | CWC={metrics['cwc']:.4f} | IS={metrics['interval_score']:,.1f} ({time.time()-t0:.1f}s)")
        pd.DataFrame(rows).to_csv("scratch/option1_delta_tuned.csv", index=False)

    df = pd.DataFrame(rows)
    cols = ["category", "best_delta", "n_covered", "n_test", "picp", "mpiw", "nmpiw", "cwc", "interval_score", "epistemic_std"]
    df = df[cols]
    df.to_csv("scratch/option1_delta_tuned.csv", index=False)
    print(f"\n=== Option 1 Completed in {(time.time()-t_start)/60:.1f} min ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_option1_all()

import os
import sys
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
from torch.optim import AdamW

from models import PaperBaselineMLP
from patch_cross_attention import PatchTokenCrossAttentionNet
from evaluate_mixed_ensemble import (
    set_seed, compute_conformal_quantile, tube_loss, cqr_loss,
    calculate_interval_score, calculate_cwc
)


def train_ensemble_get_raw_log(train_data, calib_data, test_data, cat_mu, cat_sigma, loss_type="tube", epochs=15, alpha=0.05, delta=0.00):
    X_pooled = train_data["embeddings"]
    V_patches = train_data["visual_patch_tokens"]
    T_words = train_data["text_word_tokens"]
    T_masks = train_data["text_attention_masks"]
    y_scaled = (train_data["log_prices"] - cat_mu) / cat_sigma
    N = len(y_scaled)

    mlp_models = [PaperBaselineMLP(in_features=1536) for _ in range(4)]
    patch_model = PatchTokenCrossAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)

    for i, mlp in enumerate(mlp_models):
        set_seed(42 + i)
        opt = AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        mlp.train()
        for _ in range(epochs):
            perm = torch.randperm(N)
            for j in range(0, N, 32):
                idx = perm[j : j + 32]
                opt.zero_grad()
                out = mlp(X_pooled[idx])
                loss = tube_loss(y_scaled[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta) if loss_type == "tube" else cqr_loss(y_scaled[idx], out[:, 0], out[:, 1], alpha=alpha)
                loss.backward()
                opt.step()

    set_seed(46)
    patch_opt = AdamW(patch_model.parameters(), lr=5e-4, weight_decay=1e-4)
    patch_model.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for j in range(0, N, 16):
            idx = perm[j : j + 16]
            patch_opt.zero_grad()
            out = patch_model(V_patches[idx], T_words[idx], T_masks[idx])
            loss = tube_loss(y_scaled[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta) if loss_type == "tube" else cqr_loss(y_scaled[idx], out[:, 0], out[:, 1], alpha=alpha)
            loss.backward()
            patch_opt.step()

    def predict_log_bounds(d):
        l_logs, u_logs = [], []
        with torch.no_grad():
            for mlp in mlp_models:
                mlp.eval()
                o = mlp(d["embeddings"])
                l_logs.append(o[:, 0].numpy() * cat_sigma + cat_mu)
                u_logs.append(o[:, 1].numpy() * cat_sigma + cat_mu)
            patch_model.eval()
            op = patch_model(d["visual_patch_tokens"], d["text_word_tokens"], d["text_attention_masks"])
            l_logs.append(op[:, 0].numpy() * cat_sigma + cat_mu)
            u_logs.append(op[:, 1].numpy() * cat_sigma + cat_mu)
        return np.array(l_logs), np.array(u_logs)

    return predict_log_bounds(calib_data), predict_log_bounds(test_data)


def score_metrics(y_test_real, final_l, final_u, alpha=0.05):
    covered = (y_test_real >= final_l) & (y_test_real <= final_u)
    picp = float(np.mean(covered))
    n_cov = int(np.sum(covered))
    n_test = len(y_test_real)
    mpiw = float(np.mean(final_u - final_l))
    y_range = float(np.max(y_test_real) - np.min(y_test_real))
    nmpiw = float(mpiw / y_range)
    is_score = float(calculate_interval_score(y_test_real, final_l, final_u, alpha=alpha))
    cwc = float(calculate_cwc(picp, nmpiw, target_t=1.0 - alpha))
    return n_cov, n_test, picp, mpiw, nmpiw, cwc, is_score


def compare_inr_vs_log_conformal(cats=("cars", "cycle", "flat"), feat_dir="extracted_features", alpha=0.05):
    rows = []
    for cat in cats:
        t0 = time.time()
        print(f"\n=== Testing Path A (Log-Space CR) vs Current (INR-Space CR): {cat.upper()} ===")
        train_d = torch.load(f"{feat_dir}/train/{cat}.pt", weights_only=False)
        calib_d = torch.load(f"{feat_dir}/calib/{cat}.pt", weights_only=False)
        test_d = torch.load(f"{feat_dir}/test/{cat}.pt", weights_only=False)

        cat_mu = train_d["log_prices"].mean().item()
        cat_sigma = train_d["log_prices"].std().item()

        y_cal_log = calib_d["log_prices"].numpy()
        y_cal_inr = np.exp(y_cal_log)
        y_test_inr = torch.exp(test_d["log_prices"]).numpy()

        for loss_type, label in [("tube", "RefurbTrust"), ("cqr", "Matched CQR")]:
            (cal_l_log, cal_u_log), (test_l_log, test_u_log) = train_ensemble_get_raw_log(
                train_d, calib_d, test_d, cat_mu, cat_sigma, loss_type=loss_type, epochs=15, alpha=alpha, delta=0.00
            )

            # 1. Current INR-Space Conformal
            cal_l_inr = np.exp(cal_l_log)
            cal_u_inr = np.exp(cal_u_log)
            avg_cal_l_inr = np.mean(cal_l_inr, axis=0)
            avg_cal_u_inr = np.mean(cal_u_inr, axis=0)
            q_inr = compute_conformal_quantile(np.maximum(avg_cal_l_inr - y_cal_inr, y_cal_inr - avg_cal_u_inr), alpha=alpha)

            avg_test_l_inr = np.mean(np.exp(test_l_log), axis=0)
            avg_test_u_inr = np.mean(np.exp(test_u_log), axis=0)
            fl_inr = np.maximum(0.0, avg_test_l_inr - q_inr)
            fu_inr = avg_test_u_inr + q_inr
            m_inr = score_metrics(y_test_inr, fl_inr, fu_inr, alpha=alpha)

            # 2. Path A: Log-Space Conformal (exact monotone equivalence)
            avg_cal_l_log = np.mean(cal_l_log, axis=0)
            avg_cal_u_log = np.mean(cal_u_log, axis=0)
            q_log = compute_conformal_quantile(np.maximum(avg_cal_l_log - y_cal_log, y_cal_log - avg_cal_u_log), alpha=alpha)

            avg_test_l_log = np.mean(test_l_log, axis=0)
            avg_test_u_log = np.mean(test_u_log, axis=0)
            fl_log = np.exp(avg_test_l_log - q_log)
            fu_log = np.exp(avg_test_u_log + q_log)
            m_log = score_metrics(y_test_inr, fl_log, fu_log, alpha=alpha)

            print(f"  [{label:<11} | INR CR] PICP={m_inr[2]:.4f} ({m_inr[0]}/{m_inr[1]}) | MPIW=₹{m_inr[3]:,.0f} | NMPIW={m_inr[4]:.4f} | IS={m_inr[6]:,.0f}")
            print(f"  [{label:<11} | LOG CR] PICP={m_log[2]:.4f} ({m_log[0]}/{m_log[1]}) | MPIW=₹{m_log[3]:,.0f} | NMPIW={m_log[4]:.4f} | IS={m_log[6]:,.0f}")

            for cr_mode, m in [("INR_CR", m_inr), ("LOG_CR", m_log)]:
                rows.append({
                    "category": cat, "Method": label, "CR_Space": cr_mode,
                    "n_cov": m[0], "n_test": m[1], "picp": m[2], "mpiw": m[3],
                    "nmpiw": m[4], "cwc": m[5], "interval_score": m[6]
                })
        print(f"  ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("scratch/pathA_log_vs_inr_test.csv", index=False)
    print("\nSaved Path A comparison to scratch/pathA_log_vs_inr_test.csv")


if __name__ == "__main__":
    compare_inr_vs_log_conformal()

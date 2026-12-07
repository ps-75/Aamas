import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import random
import pandas as pd

from models import PaperBaselineMLP, ConcatenationBaselineNet, MultiTokenCrossAttentionNet
from patch_cross_attention import PatchTokenCrossAttentionNet
from evaluate_mixed_ensemble import (
    set_seed, compute_conformal_quantile, tube_loss, 
    calculate_interval_score, calculate_cwc
)

# =====================================================================
# 1. UNIMODAL BASELINES (For Modality Ablation)
# =====================================================================
class ImageOnlyNet(nn.Module):
    """Image-only baseline using 49 visual patches."""
    def __init__(self, embed_dim=768, hidden_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 128),
            nn.GELU()
        )
        self.out_lower = nn.Linear(128, 1)
        self.out_width = nn.Linear(128, 1)

    def forward(self, v_tokens):
        # Mean pool over 49 patches: [B, D]
        v_mean = v_tokens.mean(dim=1)
        h = self.proj(v_mean)
        lower = self.out_lower(h)
        width = F.softplus(self.out_width(h)) + 1e-4
        return torch.cat([lower, lower + width], dim=1)

class TextOnlyNet(nn.Module):
    """Text-only baseline using 32 word tokens and attention mask."""
    def __init__(self, embed_dim=768, hidden_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 128),
            nn.GELU()
        )
        self.out_lower = nn.Linear(128, 1)
        self.out_width = nn.Linear(128, 1)

    def forward(self, t_tokens, t_mask=None):
        if t_mask is not None:
            m = t_mask.unsqueeze(-1).float()
            t_mean = (t_tokens * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            t_mean = t_tokens.mean(dim=1)
        h = self.proj(t_mean)
        lower = self.out_lower(h)
        width = F.softplus(self.out_width(h)) + 1e-4
        return torch.cat([lower, lower + width], dim=1)

# =====================================================================
# 2. ENHANCED TRAINING WITH COSINE ANNEALING & DELTA
# =====================================================================
def train_and_eval_ensemble(cat_name, feat_dir="extracted_features", delta=0.00, use_cosine=False, epochs=15, alpha=0.05):
    train_data = torch.load(f"{feat_dir}/train/{cat_name}.pt", weights_only=False)
    val_data = torch.load(f"{feat_dir}/val/{cat_name}.pt", weights_only=False)
    calib_data = torch.load(f"{feat_dir}/calib/{cat_name}.pt", weights_only=False)
    test_data = torch.load(f"{feat_dir}/test/{cat_name}.pt", weights_only=False)

    cat_mu = train_data["log_prices"].mean().item()
    cat_sigma = train_data["log_prices"].std().item()

    y_val_real = torch.exp(val_data["log_prices"]).numpy()
    y_calib_real = torch.exp(calib_data["log_prices"]).numpy()
    y_test_real = torch.exp(test_data["log_prices"]).numpy()

    X_train_pooled = train_data["embeddings"]
    V_train = train_data["visual_patch_tokens"]
    T_train = train_data["text_word_tokens"]
    M_train = train_data["text_attention_masks"]
    y_train = (train_data["log_prices"] - cat_mu) / cat_sigma
    N = len(y_train)

    # 4 MLPs + 1 PatchTokenCrossAttentionNet
    mlp_models = [PaperBaselineMLP(in_features=1536) for _ in range(4)]
    patch_model = PatchTokenCrossAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)

    # Train 4 MLPs
    for i, mlp in enumerate(mlp_models):
        set_seed(42 + i)
        opt = AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5) if use_cosine else None
        mlp.train()
        for _ in range(epochs):
            perm = torch.randperm(N)
            for j in range(0, N, 32):
                idx = perm[j : j + 32]
                opt.zero_grad()
                out = mlp(X_train_pooled[idx])
                loss = tube_loss(y_train[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta)
                loss.backward()
                opt.step()
            if sched:
                sched.step()

    # Train Patch Model
    set_seed(46)
    patch_opt = AdamW(patch_model.parameters(), lr=5e-4, weight_decay=1e-4)
    patch_sched = CosineAnnealingLR(patch_opt, T_max=epochs, eta_min=1e-5) if use_cosine else None
    patch_model.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for j in range(0, N, 16):
            idx = perm[j : j + 16]
            patch_opt.zero_grad()
            out = patch_model(V_train[idx], T_train[idx], M_train[idx])
            loss = tube_loss(y_train[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta)
            loss.backward()
            patch_opt.step()
        if patch_sched:
            patch_sched.step()

    # Helper function to predict bounds
    def get_bounds(data_dict):
        lowers, uppers = [], []
        with torch.no_grad():
            for m in mlp_models:
                m.eval()
                o = m(data_dict["embeddings"])
                lowers.append(np.exp(o[:, 0].numpy() * cat_sigma + cat_mu))
                uppers.append(np.exp(o[:, 1].numpy() * cat_sigma + cat_mu))
            patch_model.eval()
            o_p = patch_model(data_dict["visual_patch_tokens"], data_dict["text_word_tokens"], data_dict["text_attention_masks"])
            lowers.append(np.exp(o_p[:, 0].numpy() * cat_sigma + cat_mu))
            uppers.append(np.exp(o_p[:, 1].numpy() * cat_sigma + cat_mu))
        return np.mean(lowers, axis=0), np.mean(uppers, axis=0)

    # 1. Validation evaluation (to check uncalibrated width and coverage)
    val_l, val_u = get_bounds(val_data)
    val_cov = np.mean((y_val_real >= val_l) & (y_val_real <= val_u))
    val_mpiw = np.mean(val_u - val_l)

    # 2. Calibration (Untouched 15%)
    cal_l, cal_u = get_bounds(calib_data)
    cal_scores = np.maximum(cal_l - y_calib_real, y_calib_real - cal_u)
    q_ens = compute_conformal_quantile(cal_scores, alpha=alpha)

    # 3. Test Evaluation
    test_l, test_u = get_bounds(test_data)
    final_l = np.maximum(0.0, test_l - q_ens)
    final_u = test_u + q_ens

    covered = (y_test_real >= final_l) & (y_test_real <= final_u)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(final_u - final_l))
    y_range = float(np.max(y_test_real) - np.min(y_test_real)) if np.max(y_test_real) > np.min(y_test_real) else 1.0
    nmpiw = float(mpiw / y_range)
    interval_score = float(calculate_interval_score(y_test_real, final_l, final_u, alpha=alpha))
    cwc = float(calculate_cwc(picp, nmpiw, target_t=1.0 - alpha))

    return {
        "category": cat_name,
        "delta": delta,
        "use_cosine": use_cosine,
        "epochs": epochs,
        "val_picp_raw": val_cov,
        "val_mpiw_raw": val_mpiw,
        "test_picp": picp,
        "test_nmpiw": nmpiw,
        "test_interval_score": interval_score,
        "test_cwc": cwc,
        "q_ens": q_ens
    }

# =====================================================================
# 3. RUN EXPERIMENT ON SELECTED CATEGORIES
# =====================================================================
if __name__ == "__main__":
    print("=== TESTING TECHNIQUE 1 (DELTA) & TECHNIQUE 2 (COSINE SCHEDULING) ===")
    test_cats = ["cars", "games_entertainment", "bikes"]
    results = []
    
    for cat in test_cats:
        print(f"\n--- Testing Category: {cat} ---")
        # Baseline setup: delta=0.00, constant lr, 15 epochs
        res_base = train_and_eval_ensemble(cat, delta=0.00, use_cosine=False, epochs=15)
        res_base["config"] = "Current (delta=0.00, Const LR, 15ep)"
        results.append(res_base)
        print(f"  [Base]        PICP: {res_base['test_picp']:.4f} | NMPIW: {res_base['test_nmpiw']:.4f} | IS: {res_base['test_interval_score']:.1f}")

        # Technique 1a: delta=0.01, constant lr
        res_d01 = train_and_eval_ensemble(cat, delta=0.01, use_cosine=False, epochs=15)
        res_d01["config"] = "delta=0.01, Const LR, 15ep"
        results.append(res_d01)
        print(f"  [delta=0.01]  PICP: {res_d01['test_picp']:.4f} | NMPIW: {res_d01['test_nmpiw']:.4f} | IS: {res_d01['test_interval_score']:.1f}")

        # Technique 1b: delta=0.02, constant lr
        res_d02 = train_and_eval_ensemble(cat, delta=0.02, use_cosine=False, epochs=15)
        res_d02["config"] = "delta=0.02, Const LR, 15ep"
        results.append(res_d02)
        print(f"  [delta=0.02]  PICP: {res_d02['test_picp']:.4f} | NMPIW: {res_d02['test_nmpiw']:.4f} | IS: {res_d02['test_interval_score']:.1f}")

        # Technique 2: delta=0.01 + Cosine Annealing + 20 epochs
        res_cos = train_and_eval_ensemble(cat, delta=0.01, use_cosine=True, epochs=20)
        res_cos["config"] = "delta=0.01 + Cosine LR + 20ep"
        results.append(res_cos)
        print(f"  [delta+CosLR] PICP: {res_cos['test_picp']:.4f} | NMPIW: {res_cos['test_nmpiw']:.4f} | IS: {res_cos['test_interval_score']:.1f}")

    df = pd.DataFrame(results)
    df.to_csv("scratch/technique_comparison.csv", index=False)
    print("\nSaved comparison to scratch/technique_comparison.csv")

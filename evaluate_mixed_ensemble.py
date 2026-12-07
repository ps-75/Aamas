import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
import numpy as np
import random
from models import PaperBaselineMLP
from patch_cross_attention import PatchTokenCrossAttentionNet

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def compute_conformal_quantile(scores, alpha=0.05):
    """
    Computes finite-sample exact split-conformal quantile:
    level = ceil((n + 1) * (1 - alpha)) / n
    """
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))

def pinball_loss(y, pred, q):
    err = y - pred
    return torch.max(q * err, (q - 1.0) * err).mean()

def cqr_loss(y, lower, upper, alpha=0.05):
    q_low = alpha / 2.0
    q_high = 1.0 - (alpha / 2.0)
    return pinball_loss(y, lower, q_low) + pinball_loss(y, upper, q_high)

def tube_loss(y, lower, upper, t=0.95, r=0.5, delta=0.00):
    """
    RefurbTrust Asymmetric Tube Loss.
    Penalizes boundary violations and controls interval width via delta.
    """
    loss = torch.zeros_like(y)
    loss[y > upper] = t * (y[y > upper] - upper[y > upper])
    loss[y < lower] = t * (lower[y < lower] - y[y < lower])
    mid = r * upper + (1.0 - r) * lower
    mask = (y >= lower) & (y <= upper)
    loss[mask & (y >= mid)] = (1.0 - t) * (upper[mask & (y >= mid)] - y[mask & (y >= mid)])
    loss[mask & (y < mid)]  = (1.0 - t) * (y[mask & (y < mid)] - lower[mask & (y < mid)])
    return loss.mean() + (delta * torch.abs(upper - lower).mean())

def calculate_interval_score(y_true, lower, upper, alpha=0.05):
    width = upper - lower
    penalty_l = np.where(y_true < lower, (2.0 / alpha) * (lower - y_true), 0.0)
    penalty_u = np.where(y_true > upper, (2.0 / alpha) * (y_true - upper), 0.0)
    return float(np.mean(width + penalty_l + penalty_u))

def calculate_cwc(picp, nmpiw, target_t=0.95, eta=50):
    gamma = 1.0 if picp < target_t else 0.0
    return float(nmpiw + gamma * np.exp(-eta * (picp - target_t)))

class MixedEnsembleContainer:
    """
    Manages 4 Baseline MLPs (on pooled embeddings) + 1 PatchTokenCrossAttentionNet
    (on 49 visual patches and 32 text word tokens).
    """
    def __init__(self, n_baselines=4):
        self.n_baselines = n_baselines
        self.mlp_models = [PaperBaselineMLP(in_features=1536) for _ in range(n_baselines)]
        self.patch_model = PatchTokenCrossAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)

    def train_models(self, data_dict, cat_mu, cat_sigma, loss_type="tube", epochs=15, alpha=0.05, delta=0.00):
        X_pooled = data_dict["embeddings"]
        V_patches = data_dict["visual_patch_tokens"]
        T_words = data_dict["text_word_tokens"]
        T_masks = data_dict["text_attention_masks"]
        y_scaled = (data_dict["log_prices"] - cat_mu) / cat_sigma
        N = len(y_scaled)

        # 1. Train 4 MLP baselines
        for i, mlp in enumerate(self.mlp_models):
            set_seed(42 + i)
            opt = AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
            mlp.train()
            for _ in range(epochs):
                perm = torch.randperm(N)
                for j in range(0, N, 32):
                    idx = perm[j : j + 32]
                    opt.zero_grad()
                    out = mlp(X_pooled[idx])
                    if loss_type == "tube":
                        loss = tube_loss(y_scaled[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta)
                    else:
                        loss = cqr_loss(y_scaled[idx], out[:, 0], out[:, 1], alpha=alpha)
                    loss.backward()
                    opt.step()

        # 2. Train Gold-Standard PatchTokenCrossAttentionNet (Option 2)
        set_seed(42 + self.n_baselines)
        patch_opt = AdamW(self.patch_model.parameters(), lr=5e-4, weight_decay=1e-4)
        self.patch_model.train()
        for _ in range(epochs):
            perm = torch.randperm(N)
            for j in range(0, N, 16):
                idx = perm[j : j + 16]
                patch_opt.zero_grad()
                out = self.patch_model(V_patches[idx], T_words[idx], T_masks[idx])
                if loss_type == "tube":
                    loss = tube_loss(y_scaled[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta)
                else:
                    loss = cqr_loss(y_scaled[idx], out[:, 0], out[:, 1], alpha=alpha)
                loss.backward()
                patch_opt.step()

    def predict_raw_bounds(self, data_dict, cat_mu, cat_sigma):
        """
        Computes raw [l, u] bounds in real currency (INR) from all 5 models.
        """
        for m in self.mlp_models:
            m.eval()
        self.patch_model.eval()

        X_pooled = data_dict["embeddings"]
        V_patches = data_dict["visual_patch_tokens"]
        T_words = data_dict["text_word_tokens"]
        T_masks = data_dict["text_attention_masks"]

        lowers_all = []
        uppers_all = []

        with torch.no_grad():
            # 4 MLP heads
            for mlp in self.mlp_models:
                out = mlp(X_pooled)
                l = np.exp(out[:, 0].numpy() * cat_sigma + cat_mu)
                u = np.exp(out[:, 1].numpy() * cat_sigma + cat_mu)
                lowers_all.append(l)
                uppers_all.append(u)

            # 1 Patch Cross-Attention Head (Option 2 Gold Standard)
            out_patch = self.patch_model(V_patches, T_words, T_masks)
            l_patch = np.exp(out_patch[:, 0].numpy() * cat_sigma + cat_mu)
            u_patch = np.exp(out_patch[:, 1].numpy() * cat_sigma + cat_mu)
            lowers_all.append(l_patch)
            uppers_all.append(u_patch)

        return np.array(lowers_all), np.array(uppers_all)

def run_mixed_ensemble_sound_conformal(feat_dir="extracted_features", cat_name="cycle", loss_type="tube", n_baselines=4, epochs=15, alpha=0.05, delta=0.00):
    """
    Executes the Mathematically Sound Mixed Ensemble:
      - Uses Option 2: True Patch- and Token-Level Cross-Attention (49 patches x 32 words)
      - Averages raw bounds FIRST across all 5 ensemble members
      - Calibrates ONCE on the calibration set
      - Preserves the exact split-conformal finite-sample guarantee
    """
    train_data = torch.load(f"{feat_dir}/train/{cat_name}.pt", weights_only=False)
    calib_data = torch.load(f"{feat_dir}/calib/{cat_name}.pt", weights_only=False)
    test_data = torch.load(f"{feat_dir}/test/{cat_name}.pt", weights_only=False)

    cat_mu = train_data["log_prices"].mean().item()
    cat_sigma = train_data["log_prices"].std().item()

    y_calib_real = torch.exp(calib_data["log_prices"]).numpy()
    y_test_real = torch.exp(test_data["log_prices"]).numpy()

    # 1. Initialize and train ensemble
    ensemble = MixedEnsembleContainer(n_baselines=n_baselines)
    ensemble.train_models(train_data, cat_mu, cat_sigma, loss_type=loss_type, epochs=epochs, alpha=alpha, delta=delta)

    # 2. Sound Conformal Calibration:
    # Compute raw bounds on Calibration Set and average across models FIRST
    cal_lowers, cal_uppers = ensemble.predict_raw_bounds(calib_data, cat_mu, cat_sigma)
    avg_cal_lower = np.mean(cal_lowers, axis=0)
    avg_cal_upper = np.mean(cal_uppers, axis=0)

    # Non-conformity scores of the ensemble prediction
    cal_scores = np.maximum(avg_cal_lower - y_calib_real, y_calib_real - avg_cal_upper)
    q_ensemble = compute_conformal_quantile(cal_scores, alpha=alpha)

    # 3. Sound Test Evaluation:
    # Compute raw bounds on Test Set and average across models FIRST
    test_lowers, test_uppers = ensemble.predict_raw_bounds(test_data, cat_mu, cat_sigma)
    avg_test_lower = np.mean(test_lowers, axis=0)
    avg_test_upper = np.mean(test_uppers, axis=0)

    # Apply single ensemble quantile
    final_lower = np.maximum(0.0, avg_test_lower - q_ensemble)
    final_upper = avg_test_upper + q_ensemble

    # Epistemic Uncertainty (model disagreement variance across all 5 heads)
    disagreement_var = (np.var(test_lowers, axis=0, ddof=1) + np.var(test_uppers, axis=0, ddof=1)) / 2.0
    epistemic_std = float(np.mean(np.sqrt(disagreement_var)))

    # Metrics
    covered = (y_test_real >= final_lower) & (y_test_real <= final_upper)
    n_cov = int(np.sum(covered))
    n_total = len(y_test_real)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(final_upper - final_lower))
    y_range = float(np.max(y_test_real) - np.min(y_test_real)) if np.max(y_test_real) > np.min(y_test_real) else 1.0
    nmpiw = mpiw / y_range
    interval_score = calculate_interval_score(y_test_real, final_lower, final_upper, alpha=alpha)
    cwc_score = calculate_cwc(picp, nmpiw, target_t=1.0 - alpha)

    method_name = "RefurbTrust (Tube Loss + Patch Attn)" if loss_type == "tube" else "CQR Ensemble (Pinball + Patch Attn)"

    return {
        "category": cat_name,
        "Method": method_name,
        "n_calib": len(y_calib_real),
        "n_test": n_total,
        "n_covered": n_cov,
        "picp": picp,
        "nmpiw": nmpiw,
        "cwc": cwc_score,
        "interval_score": interval_score,
        "epistemic_std": epistemic_std,
        "q_ensemble": q_ensemble
    }

def run_tube_loss_patch_ensemble(feat_dir="extracted_features", cat_name="cycle", epochs=15, alpha=0.05, delta=0.00):
    return run_mixed_ensemble_sound_conformal(feat_dir, cat_name, loss_type="tube", epochs=epochs, alpha=alpha, delta=delta)

def run_cqr_patch_ensemble(feat_dir="extracted_features", cat_name="cycle", epochs=15, alpha=0.05):
    return run_mixed_ensemble_sound_conformal(feat_dir, cat_name, loss_type="cqr", epochs=epochs, alpha=alpha)

if __name__ == "__main__":
    print("Testing Sound Conformal Mixed Ensemble (Gold-Standard Patch Tokens) on 'cycle':")
    res_tube = run_tube_loss_patch_ensemble(feat_dir="extracted_features", cat_name="cycle", epochs=5)
    print("\n--- Tube Loss Result ---")
    for k, v in res_tube.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    res_cqr = run_cqr_patch_ensemble(feat_dir="extracted_features", cat_name="cycle", epochs=5)
    print("\n--- Matched CQR Result ---")
    for k, v in res_cqr.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

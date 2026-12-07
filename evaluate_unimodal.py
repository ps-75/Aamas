import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
import numpy as np
import pandas as pd

from models import PaperBaselineMLP
from evaluate_mixed_ensemble import (
    set_seed, compute_conformal_quantile, tube_loss, cqr_loss,
    calculate_interval_score, calculate_cwc
)


class UnimodalTokenAttentionNet(nn.Module):
    """
    Unimodal self-attention architecture operating on either:
      - 49 spatial visual patches [B, 49, 768] (Image-Only), OR
      - 32 masked text word tokens [B, 32, 768] (Text-Only).
    Strictly enforces ordered bounds mu1 <= mu2 via positive Softplus width.
    """
    def __init__(self, embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2):
        super().__init__()
        self.ln = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.GELU()
        )
        self.out_lower = nn.Linear(128, 1)
        self.out_width = nn.Linear(128, 1)

    def forward(self, tokens, mask=None):
        x_norm = self.ln(tokens.float())
        pad_mask = (~mask) if mask is not None else None
        attn_out, _ = self.self_attn(
            query=x_norm, key=x_norm, value=x_norm, key_padding_mask=pad_mask
        )
        fused = self.proj(x_norm + attn_out)
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            pooled = (fused * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            pooled = fused.mean(dim=1)

        h = self.head(pooled)
        lower = self.out_lower(h)
        width = F.softplus(self.out_width(h)) + 1e-4
        return torch.cat([lower, lower + width], dim=1)


class UnimodalEnsembleContainer:
    """
    5-head unimodal ensemble (4 PaperBaselineMLPs on 768-D pooled features
    + 1 UnimodalTokenAttentionNet on patch/word tokens), matching the
    exact ensemble structure and conformal protocol of MixedEnsembleContainer.
    """
    def __init__(self, modality="image", n_baselines=4):
        assert modality in ("image", "text")
        self.modality = modality
        self.n_baselines = n_baselines
        self.mlp_models = [PaperBaselineMLP(in_features=768) for _ in range(n_baselines)]
        self.attn_model = UnimodalTokenAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)

    def _get_inputs(self, data_dict):
        if self.modality == "image":
            pooled = data_dict["embeddings"][:, :768]
            tokens = data_dict["visual_patch_tokens"]
            mask = None
        else:
            pooled = data_dict["embeddings"][:, 768:]
            tokens = data_dict["text_word_tokens"]
            mask = data_dict["text_attention_masks"]
        return pooled, tokens, mask

    def train_models(self, data_dict, cat_mu, cat_sigma, loss_type="tube", epochs=15, alpha=0.05, delta=0.00):
        X_pooled, Tokens, Masks = self._get_inputs(data_dict)
        y_scaled = (data_dict["log_prices"] - cat_mu) / cat_sigma
        N = len(y_scaled)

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
                    loss = (
                        tube_loss(y_scaled[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta)
                        if loss_type == "tube"
                        else cqr_loss(y_scaled[idx], out[:, 0], out[:, 1], alpha=alpha)
                    )
                    loss.backward()
                    opt.step()

        set_seed(42 + self.n_baselines)
        attn_opt = AdamW(self.attn_model.parameters(), lr=5e-4, weight_decay=1e-4)
        self.attn_model.train()
        for _ in range(epochs):
            perm = torch.randperm(N)
            for j in range(0, N, 16):
                idx = perm[j : j + 16]
                attn_opt.zero_grad()
                m_idx = Masks[idx] if Masks is not None else None
                out = self.attn_model(Tokens[idx], m_idx)
                loss = (
                    tube_loss(y_scaled[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=delta)
                    if loss_type == "tube"
                    else cqr_loss(y_scaled[idx], out[:, 0], out[:, 1], alpha=alpha)
                )
                loss.backward()
                attn_opt.step()

    def predict_raw_bounds(self, data_dict, cat_mu, cat_sigma):
        for m in self.mlp_models:
            m.eval()
        self.attn_model.eval()

        X_pooled, Tokens, Masks = self._get_inputs(data_dict)
        lowers_all, uppers_all = [], []

        with torch.no_grad():
            for mlp in self.mlp_models:
                out = mlp(X_pooled)
                lowers_all.append(np.exp(out[:, 0].numpy() * cat_sigma + cat_mu))
                uppers_all.append(np.exp(out[:, 1].numpy() * cat_sigma + cat_mu))

            out_attn = self.attn_model(Tokens, Masks)
            lowers_all.append(np.exp(out_attn[:, 0].numpy() * cat_sigma + cat_mu))
            uppers_all.append(np.exp(out_attn[:, 1].numpy() * cat_sigma + cat_mu))

        return np.array(lowers_all), np.array(uppers_all)


def run_unimodal_eval(feat_dir="extracted_features", cat_name="cycle", modality="image", loss_type="tube", epochs=15, alpha=0.05, delta=0.00):
    train_data = torch.load(f"{feat_dir}/train/{cat_name}.pt", weights_only=False)
    calib_data = torch.load(f"{feat_dir}/calib/{cat_name}.pt", weights_only=False)
    test_data = torch.load(f"{feat_dir}/test/{cat_name}.pt", weights_only=False)

    cat_mu = train_data["log_prices"].mean().item()
    cat_sigma = train_data["log_prices"].std().item()
    y_calib_real = torch.exp(calib_data["log_prices"]).numpy()
    y_test_real = torch.exp(test_data["log_prices"]).numpy()

    ensemble = UnimodalEnsembleContainer(modality=modality, n_baselines=4)
    ensemble.train_models(train_data, cat_mu, cat_sigma, loss_type=loss_type, epochs=epochs, alpha=alpha, delta=delta)

    # Sound Conformal Calibration: average raw bounds across 5 heads FIRST
    cal_lowers, cal_uppers = ensemble.predict_raw_bounds(calib_data, cat_mu, cat_sigma)
    avg_cal_lower = np.mean(cal_lowers, axis=0)
    avg_cal_upper = np.mean(cal_uppers, axis=0)
    cal_scores = np.maximum(avg_cal_lower - y_calib_real, y_calib_real - avg_cal_upper)
    q_ensemble = compute_conformal_quantile(cal_scores, alpha=alpha)

    # Test evaluation
    test_lowers, test_uppers = ensemble.predict_raw_bounds(test_data, cat_mu, cat_sigma)
    avg_test_lower = np.mean(test_lowers, axis=0)
    avg_test_upper = np.mean(test_uppers, axis=0)

    final_lower = np.maximum(0.0, avg_test_lower - q_ensemble)
    final_upper = avg_test_upper + q_ensemble

    disagreement_var = (np.var(test_lowers, axis=0, ddof=1) + np.var(test_uppers, axis=0, ddof=1)) / 2.0
    epistemic_std = float(np.mean(np.sqrt(disagreement_var)))

    covered = (y_test_real >= final_lower) & (y_test_real <= final_upper)
    n_cov = int(np.sum(covered))
    n_total = len(y_test_real)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(final_upper - final_lower))
    y_range = float(np.max(y_test_real) - np.min(y_test_real)) if np.max(y_test_real) > np.min(y_test_real) else 1.0
    nmpiw = float(mpiw / y_range)
    interval_score = float(calculate_interval_score(y_test_real, final_lower, final_upper, alpha=alpha))
    cwc_score = float(calculate_cwc(picp, nmpiw, target_t=1.0 - alpha))

    return {
        "category": cat_name,
        "Modality": "Image-Only" if modality == "image" else "Text-Only",
        "Method": "TL+CR (RefurbTrust)" if loss_type == "tube" else "CQR",
        "n_calib": len(y_calib_real),
        "n_test": n_total,
        "n_covered": n_cov,
        "picp": picp,
        "mpiw": mpiw,
        "nmpiw": nmpiw,
        "cwc": cwc_score,
        "interval_score": interval_score,
        "epistemic_std": epistemic_std,
    }


def build_complete_table3(unimodal_df, multimodal_csv="benchmark_results_summary.csv"):
    mm_df = pd.read_csv(multimodal_csv)
    mm_keep = mm_df[mm_df["Method"].isin(["RefurbTrust (Proposed)", "CQR Ensemble (Matched Backbone)"])].copy()
    mm_keep["Method"] = mm_keep["Method"].map({
        "RefurbTrust (Proposed)": "TL+CR (RefurbTrust)",
        "CQR Ensemble (Matched Backbone)": "CQR"
    })
    mm_keep["Modality"] = "Multimodal"

    combined = pd.concat([
        mm_keep[["category", "Modality", "Method", "n_covered", "n_test", "picp", "nmpiw", "cwc", "interval_score", "epistemic_std"]],
        unimodal_df[["category", "Modality", "Method", "n_covered", "n_test", "picp", "nmpiw", "cwc", "interval_score", "epistemic_std"]],
    ], ignore_index=True)

    # Wide Paper Table 3 format: Category x Method -> (MM, Text, Image) metrics
    rows = []
    for cat in sorted(combined["category"].unique()):
        for meth in ["TL+CR (RefurbTrust)", "CQR"]:
            row = {"Category": cat, "Method": meth}
            for mod, prefix in [("Multimodal", "MM"), ("Text-Only", "Text"), ("Image-Only", "Img")]:
                sub = combined[(combined["category"] == cat) & (combined["Method"] == meth) & (combined["Modality"] == mod)]
                if not sub.empty:
                    r = sub.iloc[0]
                    row[f"{prefix}_Cov"] = f"{int(r['n_covered'])}/{int(r['n_test'])}"
                    row[f"{prefix}_PICP"] = round(float(r["picp"]), 4)
                    row[f"{prefix}_NMPIW"] = round(float(r["nmpiw"]), 4)
                    row[f"{prefix}_CWC"] = round(float(r["cwc"]), 4)
                    row[f"{prefix}_IS"] = round(float(r["interval_score"]), 1)
            rows.append(row)

    wide_df = pd.DataFrame(rows)
    wide_df.to_csv("table3_complete_paper.csv", index=False)
    print("\nSaved unified Paper Table 3 to table3_complete_paper.csv")
    return wide_df


if __name__ == "__main__":
    t_start = time.time()
    feat_dir = "extracted_features"
    cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(feat_dir, "train")) if f.endswith(".pt")])
    all_rows = []

    for cat in cats:
        t0 = time.time()
        print(f"\n=== Unimodal Evaluation: {cat.upper()} ===")
        for modality in ["text", "image"]:
            for loss_type in ["tube", "cqr"]:
                res = run_unimodal_eval(feat_dir, cat, modality=modality, loss_type=loss_type, epochs=15, alpha=0.05, delta=0.00)
                all_rows.append(res)
                print(f"  [{res['Modality']:<10} | {res['Method']:<19}] PICP={res['picp']:.4f} ({res['n_covered']}/{res['n_test']}) | NMPIW={res['nmpiw']:.4f} | CWC={res['cwc']:.4f} | IS={res['interval_score']:,.1f}")
        pd.DataFrame(all_rows).to_csv("unimodal_results_summary.csv", index=False)
        print(f"  ({time.time()-t0:.1f}s)")

    unimodal_df = pd.DataFrame(all_rows)
    unimodal_df.to_csv("unimodal_results_summary.csv", index=False)
    build_complete_table3(unimodal_df)
    print(f"\nAll Unimodal evaluations completed in {(time.time()-t_start)/60:.1f} min!")

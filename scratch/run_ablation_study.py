import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
import numpy as np
import random
import pandas as pd

from models import PaperBaselineMLP, ConcatenationBaselineNet, MultiTokenCrossAttentionNet
from patch_cross_attention import PatchTokenCrossAttentionNet
from evaluate_mixed_ensemble import (
    set_seed, compute_conformal_quantile, tube_loss, 
    calculate_interval_score, calculate_cwc
)
from test_enhancements import ImageOnlyNet, TextOnlyNet

def evaluate_single_model(model, train_data, calib_data, test_data, cat_mu, cat_sigma, model_type="multimodal", epochs=15, alpha=0.05):
    """
    Trains a single model, calibrates with split-conformal, and evaluates on test.
    """
    set_seed(42)
    y_train = (train_data["log_prices"] - cat_mu) / cat_sigma
    y_calib_real = torch.exp(calib_data["log_prices"]).numpy()
    y_test_real = torch.exp(test_data["log_prices"]).numpy()
    N = len(y_train)

    opt = AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    model.train()

    for _ in range(epochs):
        perm = torch.randperm(N)
        for j in range(0, N, 16):
            idx = perm[j : j + 16]
            opt.zero_grad()
            if model_type == "image_only":
                out = model(train_data["visual_patch_tokens"][idx])
            elif model_type == "text_only":
                out = model(train_data["text_word_tokens"][idx], train_data["text_attention_masks"][idx])
            elif model_type == "concat":
                out = model(train_data["embeddings"][idx])
            elif model_type == "opt1_multitoken":
                out = model(train_data["embeddings"][idx])
            else: # multimodal patch
                out = model(train_data["visual_patch_tokens"][idx], train_data["text_word_tokens"][idx], train_data["text_attention_masks"][idx])
            loss = tube_loss(y_train[idx], out[:, 0], out[:, 1], t=1.0 - alpha, delta=0.01)
            loss.backward()
            opt.step()

    model.eval()
    def predict(data_dict):
        with torch.no_grad():
            if model_type == "image_only":
                out = model(data_dict["visual_patch_tokens"])
            elif model_type == "text_only":
                out = model(data_dict["text_word_tokens"], data_dict["text_attention_masks"])
            elif model_type == "concat":
                out = model(data_dict["embeddings"])
            elif model_type == "opt1_multitoken":
                out = model(data_dict["embeddings"])
            else:
                out = model(data_dict["visual_patch_tokens"], data_dict["text_word_tokens"], data_dict["text_attention_masks"])
            l = np.exp(out[:, 0].numpy() * cat_sigma + cat_mu)
            u = np.exp(out[:, 1].numpy() * cat_sigma + cat_mu)
        return l, u

    cal_l, cal_u = predict(calib_data)
    cal_scores = np.maximum(cal_l - y_calib_real, y_calib_real - cal_u)
    q = compute_conformal_quantile(cal_scores, alpha=alpha)

    test_l, test_u = predict(test_data)
    final_l = np.maximum(0.0, test_l - q)
    final_u = test_u + q

    covered = (y_test_real >= final_l) & (y_test_real <= final_u)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(final_u - final_l))
    y_range = float(np.max(y_test_real) - np.min(y_test_real)) if np.max(y_test_real) > np.min(y_test_real) else 1.0
    nmpiw = float(mpiw / y_range)
    interval_score = float(calculate_interval_score(y_test_real, final_l, final_u, alpha=alpha))
    cwc = float(calculate_cwc(picp, nmpiw, target_t=1.0 - alpha))

    return {
        "picp": picp,
        "nmpiw": nmpiw,
        "cwc": cwc,
        "interval_score": interval_score,
        "q": q
    }

def run_ablation_for_category(cat_name, feat_dir="extracted_features", epochs=15, alpha=0.05):
    train_data = torch.load(f"{feat_dir}/train/{cat_name}.pt", weights_only=False)
    calib_data = torch.load(f"{feat_dir}/calib/{cat_name}.pt", weights_only=False)
    test_data = torch.load(f"{feat_dir}/test/{cat_name}.pt", weights_only=False)

    cat_mu = train_data["log_prices"].mean().item()
    cat_sigma = train_data["log_prices"].std().item()

    cat_results = []

    # 1. Image-Only
    m_img = ImageOnlyNet(embed_dim=768)
    res_img = evaluate_single_model(m_img, train_data, calib_data, test_data, cat_mu, cat_sigma, "image_only", epochs, alpha)
    res_img.update({"category": cat_name, "Ablation": "1. Modality: Image-Only (Patches)", "Architecture": "Single Head"})
    cat_results.append(res_img)

    # 2. Text-Only
    m_txt = TextOnlyNet(embed_dim=768)
    res_txt = evaluate_single_model(m_txt, train_data, calib_data, test_data, cat_mu, cat_sigma, "text_only", epochs, alpha)
    res_txt.update({"category": cat_name, "Ablation": "1. Modality: Text-Only (Words)", "Architecture": "Single Head"})
    cat_results.append(res_txt)

    # 3. Multimodal Concat
    m_concat = ConcatenationBaselineNet(in_features=1536)
    res_concat = evaluate_single_model(m_concat, train_data, calib_data, test_data, cat_mu, cat_sigma, "concat", epochs, alpha)
    res_concat.update({"category": cat_name, "Ablation": "2. Fusion: Feature Concatenation", "Architecture": "Single Head"})
    cat_results.append(res_concat)

    # 4. Multimodal Option 1 (MultiToken Pooled)
    m_opt1 = MultiTokenCrossAttentionNet(embed_dim=768, num_tokens=8, token_dim=128, num_heads=4)
    res_opt1 = evaluate_single_model(m_opt1, train_data, calib_data, test_data, cat_mu, cat_sigma, "opt1_multitoken", epochs, alpha)
    res_opt1.update({"category": cat_name, "Ablation": "2. Fusion: Pooled MultiToken (Opt 1)", "Architecture": "Single Head"})
    cat_results.append(res_opt1)

    # 5. Multimodal Option 2 (PatchToken) - Single Head
    m_opt2 = PatchTokenCrossAttentionNet(embed_dim=768, num_heads=8, hidden_dim=512, dropout=0.2)
    res_opt2_single = evaluate_single_model(m_opt2, train_data, calib_data, test_data, cat_mu, cat_sigma, "multimodal", epochs, alpha)
    res_opt2_single.update({"category": cat_name, "Ablation": "3. Backbone: Patch Cross-Attn (Opt 2)", "Architecture": "Single Head"})
    cat_results.append(res_opt2_single)

    return cat_results

if __name__ == "__main__":
    print("=== RUNNING SYSTEMATIC ABLATION STUDY (Table 4) ===")
    test_cats = ["bikes", "games_entertainment", "washingmachine"]
    all_ablation = []
    for c in test_cats:
        print(f"Running ablations for {c}...")
        res = run_ablation_for_category(c, epochs=15)
        all_ablation.extend(res)

    df = pd.DataFrame(all_ablation)
    df.to_csv("scratch/ablation_study_summary.csv", index=False)
    print("\nSaved full ablation study to scratch/ablation_study_summary.csv")

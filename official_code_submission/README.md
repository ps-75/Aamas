# RefurbTrust: Anonymous Code & Reproducibility Supplement

Official anonymous code repository for **RefurbTrust**, a trustworthy multimodal prediction-interval framework for refurbished product asking-price estimation.

## Directory Structure
- `clean_dataset.py`: Audits raw scraped listings (missing images, invalid/spam prices, duplicates, corrupt files) across 12 categories (4,635 verified pairs) and produces `cleaned_dataset/`.
- `create_splits.py`: Creates a disjoint 4-way stratified split (60% Train : 10% Val : 15% Calib : 15% Test) per category under `dataset_splits/`.
- `extract_patch_features.py`: Extracts frozen CLIP ViT-L/14 representations (49 x 768 spatially pooled visual patches via 7x7 adaptive pooling from 16x16, 32 x 768 masked word tokens, and 1536-D L2-normalized pooled embeddings).
- `models.py` & `patch_cross_attention.py`: `PaperBaselineMLP` (853,890 params), `PatchTokenCrossAttentionNet` (6,109,058 params), and Softplus-ordered bound parameterization (`mu_2 = mu_1 + Softplus(w) + 1e-4`).
- `evaluate_baselines.py`: Point Regression + Conformal and Feature Concatenation + Conformal baselines.
- `evaluate_mixed_ensemble.py`: 5-head mixed ensemble (4 MLPs + 1 Patch Cross-Attention) with ensemble-first split-conformal calibration.
- `run_all_benchmarks.py`: Runs all 4 multimodal methods across all 12 categories.
- `run_5mlp_ablation.py`: Runs the homogeneous 5-MLP (no cross-attention) structural ablation across all 12 categories (`results/5mlp_ablation_summary.csv`).
- `evaluate_unimodal.py`: Runs Text-Only and Image-Only 5-head unimodal self-attention ensembles across all 12 categories.
- `run_5splits_eval.py`: Evaluates 5-split (seeds 42-46) stability for RefurbTrust across all 12 categories.
- `run_5splits_cqr_concat.py`: Evaluates 5-split (seeds 42-46) baselines (Matched CQR and Concatenation + Conformal) across all 12 categories (`results/5splits_cqr_concat_raw.csv`).
- `run_agent_protocol_eval.py`: Evaluates the standalone 1-Head Cross-Attention ablation (`results/1head_xattn_ablation.csv`) and Section 5.9 marketplace auto-acceptance protocol (`results/agent_protocol_summary.csv`).
- `run_conditional_noise_eval.py`: Runs price-tier tercile reliability and modality-noise stress tests.
- `extract_qualitative_samples.py`: Generates qualitative test interval predictions.
- `cleaned_dataset/`, `dataset_splits/`, `results/`: Pre-verified split indices and benchmark CSV outputs.

## Reproduction Steps
1. Install dependencies: `pip install -r requirements.txt`
2. *(Optional, from raw dataset)* Clean and split data:
   ```bash
   python clean_dataset.py
   python create_splits.py
   python extract_patch_features.py
   ```
3. Run multimodal benchmarks, structural/unimodal ablations, 5-split stability, agent protocol, and stress tests:
   ```bash
   python run_all_benchmarks.py
   python run_5mlp_ablation.py
   python evaluate_unimodal.py
   python run_5splits_eval.py
   python run_5splits_cqr_concat.py
   python run_agent_protocol_eval.py
   python run_conditional_noise_eval.py
   ```

import os
import torch
import numpy as np
import pandas as pd
from evaluate_baselines import run_point_regression_conformal, run_concatenation_conformal
from evaluate_mixed_ensemble import run_tube_loss_patch_ensemble, run_cqr_patch_ensemble

def run_benchmarks_for_category(feat_dir="extracted_features", cat_name="cycle", epochs=15, alpha=0.05, delta=0.00):
    """
    Runs the comprehensive suite of models for Table 3:
      1. Point-Regression + Conformal Residuals Baseline
      2. Simple Feature Concatenation + Conformal Baseline
      3. Matched-Architecture CQR Mixed Ensemble (Pinball Loss + Patch Cross-Attn)
      4. Proposed RefurbTrust (Tube Loss + Patch Cross-Attn Ensemble)
    """
    print(f"\n" + "="*75)
    print(f"BENCHMARKING CATEGORY: {cat_name.upper()} (alpha={alpha}, Target Coverage={1-alpha:.0%})")
    print("="*75)

    # 1. Point Regression + Conformal Baseline
    print("  -> [1/4] Running Baseline 1: Point Regression + Conformal Residuals...")
    res_point = run_point_regression_conformal(feat_dir, cat_name, epochs=epochs, alpha=alpha)
    res_point["Method"] = "Point Reg + Conformal"

    # 2. Simple Feature Concatenation + Conformal Baseline
    print("  -> [2/4] Running Baseline 2: Concatenation + Conformal...")
    res_concat = run_concatenation_conformal(feat_dir, cat_name, epochs=epochs, alpha=alpha)
    res_concat["Method"] = "Concatenation + Conformal"

    # 3. Matched CQR Mixed Ensemble (Pinball Loss + Patch Cross-Attn)
    print("  -> [3/4] Running Baseline 3: Matched CQR Ensemble (Pinball + Patch Attn)...")
    res_cqr = run_cqr_patch_ensemble(feat_dir, cat_name, epochs=epochs, alpha=alpha)
    res_cqr["Method"] = "CQR Ensemble (Matched Backbone)"

    # 4. Proposed RefurbTrust (Tube Loss + Patch Cross-Attn)
    print("  -> [4/4] Running Proposed: RefurbTrust (Tube Loss + Patch Attn)...")
    res_tube = run_tube_loss_patch_ensemble(feat_dir, cat_name, epochs=epochs, alpha=alpha, delta=delta)
    res_tube["Method"] = "RefurbTrust (Proposed)"

    return [res_point, res_concat, res_cqr, res_tube]

def run_all_available_categories(feat_dir="extracted_features", epochs=15, alpha=0.05, delta=0.00):
    train_dir = os.path.join(feat_dir, "train")
    if not os.path.exists(train_dir):
        print(f"Directory {train_dir} does not exist.")
        return None

    available_cats = sorted([f.replace(".pt", "") for f in os.listdir(train_dir) if f.endswith(".pt")])
    print(f"Found {len(available_cats)} extracted categories: {available_cats}")

    all_results = []
    for cat in available_cats:
        cat_results = run_benchmarks_for_category(feat_dir, cat, epochs=epochs, alpha=alpha, delta=delta)
        all_results.extend(cat_results)

    df = pd.DataFrame(all_results)
    cols = ["category", "Method", "n_test", "n_covered", "picp", "nmpiw", "cwc", "interval_score", "epistemic_std"]
    available_cols = [c for c in cols if c in df.columns]
    summary_df = df[available_cols]

    print("\n" + "="*85)
    print("COMPLETE BENCHMARK EVALUATION SUMMARY (Table 3 for Paper)")
    print("="*85)
    print(summary_df.to_string(index=False))

    summary_df.to_csv("benchmark_results_summary.csv", index=False)
    print("\nSaved full results to benchmark_results_summary.csv")
    return summary_df

if __name__ == "__main__":
    run_all_available_categories(epochs=15)

import os
import sys
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import pandas as pd

from run_option1 import train_and_predict_ensemble, evaluate_from_raw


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
    print(f"Running Option 2 (5 Repeated Splits) with clean baseline config: delta={delta}, epochs=15, Const LR")

    cats = sorted([f.replace(".pt", "") for f in os.listdir(os.path.join(feat_dir, "train")) if f.endswith(".pt")])
    raw_rows = []

    for cat in cats:
        t_cat = time.time()
        pooled = load_pooled_category(feat_dir, cat)
        print(f"\n=== [Option 2: 5 Splits] Category: {cat} (delta={delta}, N={len(pooled['log_prices'])}) ===")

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

            pd.DataFrame(raw_rows).to_csv("scratch/option2_5splits_raw.csv", index=False)

        cat_df = pd.DataFrame([r for r in raw_rows if r["category"] == cat])
        print(f"  -> Mean±Std: PICP={cat_df['picp'].mean():.4f}±{cat_df['picp'].std():.4f} | NMPIW={cat_df['nmpiw'].mean():.4f}±{cat_df['nmpiw'].std():.4f} ({time.time()-t_cat:.1f}s)")

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv("scratch/option2_5splits_raw.csv", index=False)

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
    summary.to_csv("scratch/option2_5splits_summary.csv", index=False)

    print(f"\n=== Option 2 Completed in {(time.time()-t_start)/60:.1f} min ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_option2_all()

import os
import glob
import json
import pandas as pd
import numpy as np

OUTPUT_DIR = "dataset_splits"
SPLITS = ["train", "val", "calib", "test"]

# Create directory structure
for s in SPLITS:
    os.makedirs(os.path.join(OUTPUT_DIR, s), exist_ok=True)

clean_files = sorted(glob.glob("cleaned_dataset/*_cleaned.csv"))
print(f"Found {len(clean_files)} cleaned category files.\n")

summary = {}
all_split_dfs = {s: [] for s in SPLITS}

for f in clean_files:
    cat = os.path.basename(f).replace("_cleaned.csv", "")
    df = pd.read_csv(f)
    n = len(df)
    
    # Deterministic shuffle
    df_shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # 60 / 10 / 15 / 15 calculation
    n_train = int(round(n * 0.60))
    n_val = int(round(n * 0.10))
    n_calib = int(round(n * 0.15))
    n_test = n - (n_train + n_val + n_calib)  # Exact partition
    
    # Partition
    train_df = df_shuffled.iloc[:n_train]
    val_df = df_shuffled.iloc[n_train : n_train + n_val]
    calib_df = df_shuffled.iloc[n_train + n_val : n_train + n_val + n_calib]
    test_df = df_shuffled.iloc[n_train + n_val + n_calib:]
    
    # Sanity checks
    assert len(train_df) == n_train
    assert len(val_df) == n_val
    assert len(calib_df) == n_calib
    assert len(test_df) == n_test
    assert len(train_df) + len(val_df) + len(calib_df) + len(test_df) == n
    
    # Save individual category split CSVs
    train_df.to_csv(os.path.join(OUTPUT_DIR, "train", f"{cat}.csv"), index=False)
    val_df.to_csv(os.path.join(OUTPUT_DIR, "val", f"{cat}.csv"), index=False)
    calib_df.to_csv(os.path.join(OUTPUT_DIR, "calib", f"{cat}.csv"), index=False)
    test_df.to_csv(os.path.join(OUTPUT_DIR, "test", f"{cat}.csv"), index=False)
    
    all_split_dfs["train"].append(train_df)
    all_split_dfs["val"].append(val_df)
    all_split_dfs["calib"].append(calib_df)
    all_split_dfs["test"].append(test_df)
    
    summary[cat] = {
        "total": n,
        "train": n_train,
        "val": n_val,
        "calib": n_calib,
        "test": n_test
    }
    print(f"[{cat:<20}] Total={n:<4} | Train={n_train:<4} | Val={n_val:<3} | Calib={n_calib:<3} | Test={n_test:<3}")

# Save combined splits
for s in SPLITS:
    combined_df = pd.concat(all_split_dfs[s], ignore_index=True)
    combined_df.to_csv(os.path.join(OUTPUT_DIR, f"all_{s}.csv"), index=False)
    print(f"Combined {s:<5} set: {len(combined_df)} samples")

# Save summary JSON
with open(os.path.join(OUTPUT_DIR, "split_summary.json"), "w") as fp:
    json.dump(summary, fp, indent=2)

print("\nSuccessfully generated all dataset splits in 'dataset_splits/'!")

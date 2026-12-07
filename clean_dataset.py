import os
import re
import glob
import json
import pandas as pd
import numpy as np
from PIL import Image

# Ensure output directory
OUTPUT_DIR = "cleaned_dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Sensible Price Bounds per unified category
CATEGORY_CONFIG = {
    "bikes": {
        "sources": ["olx_bikes_dataset"],
        "min_price": 10000,
        "max_price": 1500000
    },
    "books": {
        "sources": ["olx_books_dataset"],
        "min_price": 30,
        "max_price": 10000
    },
    "cars": {
        "sources": ["olx_cars_dataset"],
        "min_price": 50000,
        "max_price": 15000000
    },
    "cycle": {
        "sources": ["olx_cycle_dataset"],
        "min_price": 500,
        "max_price": 150000
    },
    "flat": {
        "sources": ["olx_flat_dataset"],
        "min_price": 500000,
        "max_price": 150000000
    },
    "fridges": {
        "sources": ["olx_fridges_dataset"],
        "min_price": 1500,
        "max_price": 100000
    },
    "games_entertainment": {
        "sources": ["olx_gamesentertainment_dataset", "olx_games_dataset"],
        "min_price": 200,
        "max_price": 100000
    },
    "laptop": {
        "sources": ["olx_laptop_dataset"],
        "min_price": 3000,
        "max_price": 250000
    },
    "mobiles": {
        "sources": ["olx_mobile_dataset", "olx_phones_dataset"],
        "min_price": 500,
        "max_price": 150000
    },
    "printer": {
        "sources": ["olx_printer_dataset"],
        "min_price": 500,
        "max_price": 100000
    },
    "tv": {
        "sources": ["olx_tv_dataset"],
        "min_price": 1000,
        "max_price": 250000
    },
    "washingmachine": {
        "sources": ["olx_washingmachine_dataset"],
        "min_price": 1500,
        "max_price": 100000
    }
}

def parse_price_hints(text):
    if not isinstance(text, str):
        return None
    # match patterns like 3.25 Cr, 15Cr, 86 lakhs, 46.75L, 60 Lakh
    m_cr = re.search(r'(\d+(?:\.\d+)?)\s*(?:cr|crore)s?', text, re.IGNORECASE)
    if m_cr:
        val = float(m_cr.group(1))
        if val > 0:
            return val * 10000000
    m_lakh = re.search(r'(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|\bl\b)', text, re.IGNORECASE)
    if m_lakh:
        val = float(m_lakh.group(1))
        if val > 0:
            return val * 100000
    return None

def find_primary_valid_image(folder_path):
    if not os.path.exists(folder_path) or not os.path.isdir(folder_path):
        return None, None
    files = os.listdir(folder_path)
    def sort_key(name):
        base = name.split('.')[0]
        return int(base) if base.isdigit() else 9999
    
    sorted_files = sorted(files, key=sort_key)
    for fname in sorted_files:
        fpath = os.path.join(folder_path, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, 'rb') as fp:
                head = fp.read(40)
            # Filter SVG / XML vector icons
            if b'<svg' in head or b'<?xml' in head or b'<!DOCTYPE svg' in head:
                continue
            with Image.open(fpath) as im:
                w, h = im.size
                # Must be genuine photo dimension
                if w >= 100 and h >= 100:
                    return fname, (w, h, im.format)
        except Exception:
            continue
    return None, None

def clean_all_categories():
    report = {}

    for cat_name, config in CATEGORY_CONFIG.items():
        print(f"\n================ Processing Category: {cat_name} ================")
        combined_dfs = []
        raw_rows_total = 0
        raw_prices_all = []

        for src in config["sources"]:
            csv_path = os.path.join("RFP_Dataset", src, "dataset.csv")
            if not os.path.exists(csv_path):
                print(f"Warning: {csv_path} not found.")
                continue
            try:
                df = pd.read_csv(csv_path, encoding='utf-8')
            except Exception:
                df = pd.read_csv(csv_path, encoding='latin-1')
            
            df["source_folder"] = src
            combined_dfs.append(df)
            raw_rows_total += len(df)
            
            # Record raw numeric prices
            p_numeric = pd.to_numeric(df['price'].astype(str).str.replace(r'[^\d.]', '', regex=True), errors='coerce')
            raw_prices_all.extend(p_numeric.dropna().tolist())

        if not combined_dfs:
            continue

        full_df = pd.concat(combined_dfs, ignore_index=True)
        
        # Track statistics
        stats = {
            "category": cat_name,
            "raw_total": raw_rows_total,
            "raw_min_price": float(np.min(raw_prices_all)) if raw_prices_all else 0,
            "raw_max_price": float(np.max(raw_prices_all)) if raw_prices_all else 0,
            "raw_median_price": float(np.median(raw_prices_all)) if raw_prices_all else 0,
            "raw_mean_price": float(np.mean(raw_prices_all)) if raw_prices_all else 0,
            "recovered_prices_count": 0,
            "dropped_missing_image_folder": 0,
            "dropped_corrupt_or_svg_images": 0,
            "dropped_invalid_price": 0,
            "dropped_duplicates": 0,
            "dropped_empty_text": 0,
            "clean_total": 0
        }

        min_p = config["min_price"]
        max_p = config["max_price"]

        cleaned_records = []

        for idx, row in full_df.iterrows():
            item_id = str(row.get('id', '')).strip()
            src_fld = row["source_folder"]
            title = str(row.get('title', '')).strip()
            desc = str(row.get('description', '')).strip()
            raw_price_str = str(row.get('price', '')).strip()

            # Clean text
            if len(title) < 3 and len(desc) < 5:
                stats["dropped_empty_text"] += 1
                continue

            # Parse Price
            raw_num_match = re.sub(r'[^\d.]', '', raw_price_str)
            try:
                curr_price = float(raw_num_match) if raw_num_match else np.nan
            except ValueError:
                curr_price = np.nan

            # Attempt recovery if price is suspiciously low
            if pd.isna(curr_price) or curr_price < min_p:
                hint_price = parse_price_hints(title + " " + desc)
                if hint_price is not None and min_p <= hint_price <= max_p:
                    curr_price = hint_price
                    stats["recovered_prices_count"] += 1

            # Validate price bounds
            if pd.isna(curr_price) or curr_price < min_p or curr_price > max_p:
                stats["dropped_invalid_price"] += 1
                continue

            # Validate Image on Disk
            img_folder = os.path.join("RFP_Dataset", src_fld, "images", item_id)
            if not os.path.exists(img_folder):
                stats["dropped_missing_image_folder"] += 1
                continue

            best_img, img_info = find_primary_valid_image(img_folder)
            if best_img is None:
                stats["dropped_corrupt_or_svg_images"] += 1
                continue

            rel_img_path = os.path.join("RFP_Dataset", src_fld, "images", item_id, best_img).replace("\\", "/")

            cleaned_records.append({
                "id": item_id,
                "category": cat_name,
                "source": src_fld,
                "title": title,
                "description": desc,
                "clean_price": float(curr_price),
                "original_price": raw_price_str,
                "image_path": rel_img_path,
                "image_width": img_info[0],
                "image_height": img_info[1],
                "image_format": img_info[2]
            })

        clean_df = pd.DataFrame(cleaned_records)

        # De-duplicate
        if not clean_df.empty:
            initial_clean_count = len(clean_df)
            clean_df = clean_df.drop_duplicates(subset=["title", "clean_price"])
            stats["dropped_duplicates"] = initial_clean_count - len(clean_df)

            # Final Stats
            stats["clean_total"] = len(clean_df)
            stats["clean_min_price"] = float(clean_df["clean_price"].min())
            stats["clean_max_price"] = float(clean_df["clean_price"].max())
            stats["clean_median_price"] = float(clean_df["clean_price"].median())
            stats["clean_mean_price"] = float(clean_df["clean_price"].mean())

            # Save clean CSV
            out_file = os.path.join(OUTPUT_DIR, f"{cat_name}_cleaned.csv")
            clean_df.to_csv(out_file, index=False)
            print(f"Saved: {out_file} ({len(clean_df)} clean listings)")
        else:
            stats["clean_total"] = 0
            stats["clean_min_price"] = 0
            stats["clean_max_price"] = 0
            stats["clean_median_price"] = 0
            stats["clean_mean_price"] = 0

        report[cat_name] = stats
        print(f"  Summary for {cat_name}: Raw={stats['raw_total']} -> Clean={stats['clean_total']}")
        print(f"  Dropped: MissingImgs={stats['dropped_missing_image_folder']}, Fake/SVGImgs={stats['dropped_corrupt_or_svg_images']}, BadPrices={stats['dropped_invalid_price']}, Dups={stats['dropped_duplicates']}")

    # Save complete summary report
    with open(os.path.join(OUTPUT_DIR, "cleaning_summary_report.json"), "w") as fp:
        json.dump(report, fp, indent=2)

    print("\nData cleaning finished successfully!")

if __name__ == "__main__":
    clean_all_categories()

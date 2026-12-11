import os
import textwrap
import torch
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from evaluate_mixed_ensemble import (
    MixedEnsembleContainer, compute_conformal_quantile
)


def format_inr(val):
    val = float(val)
    if val >= 100000:
        return f"₹{val/100000:.2f}L" if val < 10000000 else f"₹{val/10000000:.2f}Cr"
    if val >= 1000:
        return f"₹{val/1000:.1f}K"
    return f"₹{val:.0f}"


def get_test_predictions_for_category(cat_name, feat_dir="extracted_features", split_dir="dataset_splits", epochs=15, alpha=0.05, delta=0.00):
    train_data = torch.load(f"{feat_dir}/train/{cat_name}.pt", weights_only=False)
    calib_data = torch.load(f"{feat_dir}/calib/{cat_name}.pt", weights_only=False)
    test_data = torch.load(f"{feat_dir}/test/{cat_name}.pt", weights_only=False)
    test_csv = pd.read_csv(f"{split_dir}/test/{cat_name}.csv")

    cat_mu = train_data["log_prices"].mean().item()
    cat_sigma = train_data["log_prices"].std().item()
    y_calib_real = torch.exp(calib_data["log_prices"]).numpy()
    y_test_real = torch.exp(test_data["log_prices"]).numpy()

    ensemble = MixedEnsembleContainer(n_baselines=4)
    ensemble.train_models(train_data, cat_mu, cat_sigma, loss_type="tube", epochs=epochs, alpha=alpha, delta=delta)

    cal_lowers, cal_uppers = ensemble.predict_raw_bounds(calib_data, cat_mu, cat_sigma)
    avg_cal_l = np.mean(cal_lowers, axis=0)
    avg_cal_u = np.mean(cal_uppers, axis=0)
    cal_scores = np.maximum(avg_cal_l - y_calib_real, y_calib_real - avg_cal_u)
    q_ens = compute_conformal_quantile(cal_scores, alpha=alpha)

    test_lowers, test_uppers = ensemble.predict_raw_bounds(test_data, cat_mu, cat_sigma)
    avg_test_l = np.mean(test_lowers, axis=0)
    avg_test_u = np.mean(test_uppers, axis=0)
    final_l = np.maximum(0.0, avg_test_l - q_ens)
    final_u = avg_test_u + q_ens

    # Map metadata by string ID
    test_csv["id_str"] = test_csv["id"].astype(str)
    meta_map = test_csv.set_index("id_str").to_dict(orient="index")

    records = []
    for idx, item_id in enumerate(test_data["ids"]):
        meta = meta_map.get(str(item_id), {})
        ap = float(y_test_real[idx])
        lo = float(final_l[idx])
        hi = float(final_u[idx])
        covered = (ap >= lo) and (ap <= hi)
        records.append({
            "category": cat_name,
            "id": str(item_id),
            "title": str(meta.get("title", "")),
            "description": str(meta.get("description", "")),
            "image_path": str(meta.get("image_path", "")),
            "actual_price_inr": round(ap, 2),
            "pred_lower_inr": round(lo, 2),
            "pred_upper_inr": round(hi, 2),
            "interval_width_inr": round(hi - lo, 2),
            "covered": bool(covered),
        })

    return pd.DataFrame(records)


def pick_representative_samples(df_cat, n_pick=3):
    """
    Picks clean covered test samples with valid images, avoiding degenerate lo==0 if tighter non-zero exists.
    """
    cov = df_cat[df_cat["covered"]].copy()
    if cov.empty:
        return df_cat.head(n_pick)

    # Prefer samples with positive lower bound and readable title, sorted by tighter interval width near median price
    cov["has_img"] = cov["image_path"].apply(lambda p: os.path.exists(p))
    cov = cov[cov["has_img"]].copy()
    if cov.empty:
        return df_cat[df_cat["covered"]].head(n_pick)

    # Filter out off-topic fitness equipment scraped under games_entertainment for qualitative visual clarity
    if (cov["category"] == "games_entertainment").all():
        non_fitness = cov[~cov["title"].str.lower().str.contains("treadmill|thread mill|elliptical", na=False)]
        if not non_fitness.empty:
            cov = non_fitness

    cov["pos_lo"] = (cov["pred_lower_inr"] > 0).astype(int)
    cov["rel_width"] = cov["interval_width_inr"] / cov["actual_price_inr"].clip(lower=1.0)
    cov = cov.sort_values(by=["pos_lo", "rel_width"], ascending=[False, True])
    return cov.head(n_pick)


def render_figure4_grid(selected_rows, out_img="figure4_qualitative_samples.png"):
    fig, axes = plt.subplots(2, 4, figsize=(16, 9.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#93C5FD")
            sp.set_linewidth(1.5)
        ax.set_facecolor("#F8FAFC")

        if i >= len(selected_rows):
            ax.axis("off")
            continue

        row = selected_rows.iloc[i]
        # Category badge
        ax.text(
            0.5, 0.965, row["category"].replace("_", " ").upper(),
            ha="center", va="top", transform=ax.transAxes,
            fontsize=8.5, fontweight="bold", color="#1E40AF"
        )

        # Display image cleanly below category badge
        img_ax = ax.inset_axes([0.08, 0.43, 0.84, 0.46])
        img_ax.axis("off")
        try:
            with Image.open(row["image_path"]) as im:
                img_ax.imshow(im.convert("RGB"))
        except Exception:
            img_ax.text(0.5, 0.5, "Image Unavailable", ha="center", va="center", fontsize=9)

        # Title + description snippet
        snippet = f"{row['title']} — {row['description']}".replace("\n", " ").strip()
        wrapped = "\n".join(textwrap.wrap(snippet[:105], width=32)[:3])
        ax.text(
            0.5, 0.41, wrapped,
            ha="center", va="top", transform=ax.transAxes,
            fontsize=8.5, color="#1E293B", linespacing=1.25
        )

        # Actual Price (AP)
        ap_str = format_inr(row["actual_price_inr"])
        ax.text(
            0.5, 0.14, f"AP: {ap_str} (₹{row['actual_price_inr']:,.0f})",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", color="#DC2626"
        )

        # Predicted Interval Price (PIP)
        lo_str = format_inr(row["pred_lower_inr"])
        hi_str = format_inr(row["pred_upper_inr"])
        ax.text(
            0.5, 0.055, f"PIP: [{lo_str}, {hi_str}]",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", color="#15803D"
        )

    plt.suptitle(
        "Qualitative Price Interval Examples Across Categories (RefurbTrust: AP = Actual Price, PIP = Predicted Interval Price)",
        fontsize=12.5, fontweight="bold", color="#0F172A", y=0.98
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.95])
    plt.savefig(out_img, dpi=180)
    plt.close(fig)
    print(f"Saved qualitative Figure 4 grid to {out_img}")


if __name__ == "__main__":
    # 8 categories matching Figure 4 in the paper
    target_cats = [
        "books", "washingmachine", "mobiles", "laptop",
        "games_entertainment", "cars", "bikes", "printer"
    ]
    all_picked = []
    fig4_cards = []

    for cat in target_cats:
        print(f"Generating test predictions & samples for: {cat}...")
        df_cat = get_test_predictions_for_category(cat, epochs=15, alpha=0.05, delta=0.00)
        picked = pick_representative_samples(df_cat, n_pick=3)
        all_picked.append(picked)
        if not picked.empty:
            fig4_cards.append(picked.iloc[0])

    samples_df = pd.concat(all_picked, ignore_index=True)
    samples_df.to_csv("qualitative_samples.csv", index=False)
    print("\nSaved 24 qualitative samples (3 per category) to qualitative_samples.csv")

    fig4_df = pd.DataFrame(fig4_cards)
    print("\n=== Top 8 Figure-4 Examples ===")
    print(fig4_df[["category", "title", "actual_price_inr", "pred_lower_inr", "pred_upper_inr", "covered"]].to_string(index=False))
    render_figure4_grid(fig4_df, out_img="figure4_qualitative_samples.png")

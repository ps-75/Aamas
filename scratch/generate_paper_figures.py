import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Set crisp publication typography
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#EFF6FF", ec="#2563EB", lw=1.4,
             title_color="#0F172A", sub_color="#334155", title_size=8.5, sub_size=7.0):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.3, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color, linewidth=lw, zorder=2
    )
    ax.add_patch(arr)


def generate_figure2():
    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Title banner explaining red/green updates
    ax.text(0.50, 0.965,
            "Revised RefurbTrust Architecture: Multi-Token Cross-Attention & Ensemble-First Split-Conformal Pipeline",
            ha="center", va="top", fontsize=11.0, fontweight="bold", color="#0F172A")
    ax.text(0.50, 0.920,
            "Red borders/text denote architectural & calibration updates; small green text marks replaced original assumptions.",
            ha="center", va="top", fontsize=8.0, color="#DC2626", style="italic")

    # Column 1: Multimodal Inputs + Frozen Backbone
    draw_box(ax, 0.015, 0.56, 0.14, 0.24,
             "Product Image", "RGB Listing Photo", fc="#F8FAFC", ec="#475569")
    draw_box(ax, 0.015, 0.14, 0.14, 0.24,
             "Seller Text", "Title + Description", fc="#F8FAFC", ec="#475569")

    draw_box(ax, 0.185, 0.14, 0.155, 0.66,
             "Frozen CLIP\nViT-L/14",
             "Shared Backbone\n(768-D per token)\nCategory-wise\n60:10:15:15 Split",
             fc="#EFF6FF", ec="#2563EB", lw=1.5)
    # Show old split in small green inside or beneath
    ax.text(0.262, 0.095, "Old: 70:15:15 split", ha="center", va="center",
            fontsize=6.8, color="#15803D")
    ax.text(0.262, 0.055, "New: 60:10:15:15 (Train:Val:Cal:Test)", ha="center", va="center",
            fontsize=6.8, color="#DC2626", fontweight="bold")

    draw_arrow(ax, 0.155, 0.68, 0.185, 0.68)
    draw_arrow(ax, 0.155, 0.26, 0.185, 0.26)

    # Top Branch: NEW Patch- & Word-Token Cross-Attention Head (Seed 46)
    draw_box(ax, 0.375, 0.60, 0.18, 0.22,
             "Patch & Word Tokens",
             "ViT-L/14: 256 -> 7x7 Pool\nV: [49 x 768] | T: [32 x 768]",
             fc="#FEF2F2", ec="#DC2626", lw=1.6, title_color="#991B1B", sub_color="#DC2626")
    ax.text(0.465, 0.845, "Old: length-1 pooled [1x768]", ha="center", va="center",
            fontsize=6.8, color="#15803D")

    draw_box(ax, 0.585, 0.58, 0.185, 0.26,
             "8-Head Bidir. X-Attn\n(Head 5, Seed 46)",
             "Img->Txt & Txt->Img + Resid.\nMasked Mean Pool -> Fusion\nSoftplus Bounds (6.11M params)",
             fc="#FEF2F2", ec="#DC2626", lw=1.6, title_color="#991B1B", sub_color="#7F1D1D")
    ax.text(0.677, 0.865, "Old X-Attn: 5.58M -> New: 6.11M", ha="center", va="center",
            fontsize=6.8, color="#DC2626")

    # Bottom Branch: Pooled 4x MLP Heads (Seeds 42-45)
    draw_box(ax, 0.375, 0.16, 0.18, 0.22,
             "L2-Norm Pooled Vec.",
             "[e_img || e_txt] in R^1536\n(Per-Category Z-Score y)",
             fc="#F0FDF4", ec="#2563EB", lw=1.3)

    draw_box(ax, 0.585, 0.14, 0.185, 0.26,
             "4x MLP Heads\n(Heads 1-4, Seeds 42-45)",
             "1536 -> 512 -> 128 -> (lo, w)\nSoftplus Ordered: mu2 > mu1\n853,890 params/head (3.42M)",
             fc="#EFF6FF", ec="#2563EB", lw=1.4)

    draw_arrow(ax, 0.340, 0.71, 0.375, 0.71, color="#DC2626")
    draw_arrow(ax, 0.340, 0.27, 0.375, 0.27, color="#2563EB")
    draw_arrow(ax, 0.555, 0.71, 0.585, 0.71, color="#DC2626")
    draw_arrow(ax, 0.555, 0.27, 0.585, 0.27, color="#2563EB")

    # Tube Loss tag linking both branches cleanly in open middle gap
    ax.text(0.677, 0.49,
            "Joint Tube Loss Training (Log-Space, 15 ep, alpha=0.05)\n1x Param Parity w/ Matched CQR (9.52M total)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#DC2626",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#F97316", lw=1.0), zorder=5)

    # Stage 3: Ensemble Mean FIRST + Split-Conformal Calibration
    draw_box(ax, 0.805, 0.54, 0.18, 0.29,
             "1. Ensemble Mean FIRST",
             r"$\bar{\mu}_k = \frac{1}{5}\sum_{j=1}^5 \mu_k^{(j)}$" + "\nExp -> INR Space\n" + r"Epistemic Spread $\sigma_{\mathrm{model}}$",
             fc="#FEF2F2", ec="#DC2626", lw=1.6, title_color="#991B1B", sub_color="#7F1D1D")

    draw_box(ax, 0.805, 0.14, 0.18, 0.30,
             r"2. Split-Conformal $\hat{Q}_{\mathrm{ens}}$",
             r"Single $\hat{Q}_{\mathrm{ens}}$ on $\mathcal{D}_{\mathrm{cal}}$ (15%)" + "\nFinal 95% Interval:\n" + r"$[\max(0, \bar{\mu}_1 - \hat{Q}),\; \bar{\mu}_2 + \hat{Q}]$",
             fc="#FEF2F2", ec="#DC2626", lw=1.6, title_color="#991B1B", sub_color="#7F1D1D")
    ax.text(0.895, 0.085, "Old: per-head conformal/no split order", ha="center", va="center",
            fontsize=6.4, color="#15803D")

    draw_arrow(ax, 0.770, 0.71, 0.805, 0.71, color="#DC2626")
    draw_arrow(ax, 0.770, 0.27, 0.805, 0.65, color="#2563EB", rad=-0.12)
    draw_arrow(ax, 0.895, 0.54, 0.895, 0.44, color="#DC2626", lw=1.6)

    plt.tight_layout(pad=0.3)
    plt.savefig("figure2_architecture.pdf", bbox_inches="tight")
    plt.savefig("figure2_architecture.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("Saved figure2_architecture.pdf & .png")


def generate_figure3():
    df_bm = pd.read_csv("benchmark_results_summary.csv")
    ranges = {}
    for c in sorted(df_bm["category"].unique()):
        td = torch.load(f"extracted_features/test/{c}.pt", weights_only=False)
        y = torch.exp(td["log_prices"]).numpy()
        ranges[c] = float(y.max() - y.min())
    df_bm["mpiw"] = df_bm["nmpiw"] * df_bm["category"].map(ranges)

    cats = sorted(df_bm["category"].unique())
    pretty = {
        "bikes": "Bikes", "books": "Books", "cars": "Cars", "cycle": "Cycle",
        "flat": "Flat", "fridges": "Fridges", "games_entertainment": "Game Ent.",
        "laptop": "Laptop", "mobiles": "Mobiles", "printer": "Printer",
        "tv": "TV", "washingmachine": "WM"
    }
    x_labels = [pretty[c] for c in cats]

    tl = df_bm[df_bm["Method"] == "RefurbTrust (Proposed)"].set_index("category").loc[cats]
    cqr = df_bm[df_bm["Method"] == "CQR Ensemble (Matched Backbone)"].set_index("category").loc[cats]

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 8.6), dpi=220, sharex=True)
    fig.patch.set_facecolor("#FFFFFF")
    x = np.arange(len(cats))
    w = 0.36

    # (a) PICP
    ax0 = axes[0]
    b1 = ax0.bar(x - w/2, tl["picp"].values, width=w, color="#6366F1", edgecolor="#1E293B", linewidth=0.7, label="TL+CR (RefurbTrust, Proposed)")
    b2 = ax0.bar(x + w/2, cqr["picp"].values, width=w, color="#FB923C", edgecolor="#1E293B", linewidth=0.7, label="CQR (Matched Backbone)")
    ax0.axhline(0.95, color="#DC2626", linestyle="--", linewidth=1.4, label="Target Coverage = 0.95")
    ax0.set_ylim(0.88, 1.045)
    ax0.set_ylabel("PICP", fontsize=10, fontweight="bold")
    ax0.set_title("(a) Prediction Interval Coverage Probability (PICP) Across 12 Clean Categories (12/12 TL+CR vs. 9/12 CQR >= 0.95)",
                  fontsize=10, fontweight="bold", pad=22)
    ax0.grid(axis="y", linestyle=":", alpha=0.6)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), ncol=3, fontsize=8.5, frameon=True)
    # Mark CQR failures in red inside bar top
    for idx_i, c in enumerate(cats):
        val_c = cqr.loc[c, "picp"]
        if val_c < 0.95:
            ax0.text(x[idx_i] + w/2, val_c - 0.015, f"{val_c:.3f}*", ha="center", va="top",
                     fontsize=7.0, fontweight="bold", color="#FFFFFF")

    # (b) NMPIW (dimensionless, matching Table 3 & Table 4)
    ax1 = axes[1]
    ax1.bar(x - w/2, tl["nmpiw"].values, width=w, color="#6366F1", edgecolor="#1E293B", linewidth=0.7)
    ax1.bar(x + w/2, cqr["nmpiw"].values, width=w, color="#FB923C", edgecolor="#1E293B", linewidth=0.7)
    ax1.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.1, label="Unit Range = 1.0")
    ax1.set_ylim(0, 1.78)
    ax1.set_ylabel("NMPIW (ratio)", fontsize=10, fontweight="bold")
    ax1.set_title("(b) Normalized Mean Prediction Interval Width (NMPIW, dimensionless; 'Games' merged into 'Game Ent.')",
                  fontsize=10, fontweight="bold", pad=6)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    for idx_i, c in enumerate(cats):
        v_tl = tl.loc[c, "nmpiw"]
        v_cqr = cqr.loc[c, "nmpiw"]
        ax1.text(x[idx_i] - w/2, v_tl + 0.03, f"{v_tl:.2f}", ha="center", va="bottom", fontsize=6.7, color="#312E81")
        ax1.text(x[idx_i] + w/2, v_cqr + 0.03, f"{v_cqr:.2f}", ha="center", va="bottom", fontsize=6.7, color="#9A3412")

    # (c) CWC (penalty-corrected)
    ax2 = axes[2]
    ax2.bar(x - w/2, tl["cwc"].values, width=w, color="#6366F1", edgecolor="#1E293B", linewidth=0.7)
    ax2.bar(x + w/2, cqr["cwc"].values, width=w, color="#FB923C", edgecolor="#1E293B", linewidth=0.7)
    ax2.set_ylabel("CWC (Corrected)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 3.65)
    ax2.set_title("(c) Coverage Width-Based Criterion (Corrected: CWC = NMPIW when PICP >= 0.95; CQR penalized on Cycle/Flat/Mobiles)",
                  fontsize=10, fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    for idx_i, c in enumerate(cats):
        v_tl = tl.loc[c, "cwc"]
        v_cqr = cqr.loc[c, "cwc"]
        ax2.text(x[idx_i] - w/2, v_tl + 0.05, f"{v_tl:.2f}", ha="center", va="bottom", fontsize=6.7, color="#312E81")
        col_c = "#DC2626" if cqr.loc[c, "picp"] < 0.95 else "#9A3412"
        fw_c = "bold" if cqr.loc[c, "picp"] < 0.95 else "normal"
        ax2.text(x[idx_i] + w/2, v_cqr + 0.05, f"{v_cqr:.2f}", ha="center", va="bottom", fontsize=6.7, color=col_c, fontweight=fw_c)

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9.2, fontweight="bold")

    plt.tight_layout(h_pad=1.0)
    plt.savefig("figure3_comparison.pdf", bbox_inches="tight")
    plt.savefig("figure3_comparison.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("Saved figure3_comparison.pdf & .png")


if __name__ == "__main__":
    generate_figure2()
    generate_figure3()

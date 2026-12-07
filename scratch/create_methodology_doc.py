import json
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn


def set_cell_bg(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_heading_styled(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Calibri"
        if level == 1:
            run.font.size = Pt(14)
            run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        elif level == 2:
            run.font.size = Pt(12)
            run.font.color.rgb = RGBColor(0x25, 0x63, 0xEB)
    return h


def add_para(doc, text="", bold_prefix=None, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_b = p.add_run(bold_prefix)
        r_b.bold = True
        r_b.font.name = "Calibri"
        r_b.font.size = Pt(11)
        r_b.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    return p


def add_bullet(doc, bold_prefix, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_b = p.add_run(bold_prefix)
        r_b.bold = True
        r_b.font.name = "Calibri"
        r_b.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    return p


def add_equation(doc, eq_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(eq_text)
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    r.italic = True
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    return p


def build_methodology_docx(output_path="RefurbTrust_Revised_Methodology.docx"):
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    # Title
    t = doc.add_heading("RefurbTrust: Revised Methodology & Experimental Protocol", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in t.runs:
        r.font.name = "Calibri"
        r.font.size = Pt(18)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(12)
    r_sub = sub.add_run("Updated Technical Specification for Manuscript Revision (Addresses All Reviewer 1, 2 & 3 Critiques)")
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(10.5)
    r_sub.italic = True
    r_sub.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    # 1. Problem Formulation
    add_heading_styled(doc, "1. Problem Formulation & Prediction Target", level=1)
    add_para(
        doc,
        "We formulate trustworthy refurbished product valuation as distribution-free prediction interval estimation. "
        "Let x = (I, T) denote a marketplace listing within category c, consisting of a product image I and textual "
        "metadata T (title and description). The target variable y > 0 is consistently defined as the seller's Asking Resale Price (INR). "
        "Given a miscoverage level α = 0.05 (nominal 95% confidence), RefurbTrust predicts an ordered interval [L̂(x), Û(x)] satisfying "
        "the finite-sample split-conformal marginal coverage guarantee:"
    )
    add_equation(doc, "P( y_test ∈ [ L̂(x_test), Û(x_test) ] )  ≥  1 − α  =  0.95")

    # 2. Data Curation & 4-Way Split
    add_heading_styled(doc, "2. Dataset Curation & Leakage-Free 4-Way Splitting", level=1)
    add_heading_styled(doc, "2.1 Automated Multimodal Cleaning (5,605 Raw → 4,635 Verified Listings)", level=2)
    add_bullet(doc, "Image Hygiene: ", "Inspected binary file headers to remove SVG/XML UI icons mistakenly saved with .jpg extensions; retained only verified raster product images (JPEG/PNG/WebP) with dimensions ≥ 100 × 100 px.")
    add_bullet(doc, "Price Filtering & Text Recovery: ", "Filtered dummy clickbait prices (e.g., ₹1, ₹999,999) against category-specific valid bounds and recovered truncated prices (e.g., 3 cars and 6 flats) by parsing explicit 'Cr/Crore' and 'Lakh/Lac' patterns from listing text.")
    add_bullet(doc, "Deduplication & Category Consolidation: ", "Removed duplicate (title, clean_price) pairs and merged fragmented categories: games + gamesentertainment → games_entertainment (488 listings) and mobile + phones → mobiles (583 listings), yielding 4,635 verified multimodal pairs across 12 categories.")

    add_heading_styled(doc, "2.2 Strict Disjoint 4-Way Split (60% Train : 10% Val : 15% Calib : 15% Test)", level=2)
    add_para(
        doc,
        "To eliminate validation/calibration data leakage identified by Reviewers 1, 2, and 3, each category is deterministically shuffled "
        "(random_state=42) and partitioned into four strictly disjoint splits: 60% Training, 10% Validation (hyperparameter/loss monitoring only), "
        "15% Calibration (strictly untouched during training/tuning), and 15% Test (held-out evaluation). "
        "Every category satisfies the finite-sample conformal rank condition ⌈(1−α)(n_cal + 1)⌉ ≤ n_cal (minimum n_cal = 28 in cycle, rank = 28; "
        "games_entertainment has n_cal = 73, n_test = 73)."
    )

    # Split summary table from split_summary.json
    with open("dataset_splits/split_summary.json", "r") as fp:
        splits = json.load(fp)
    tbl = doc.add_table(rows=len(splits) + 2, cols=6)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    headers = ["Category", "Total Clean", "Train (60%)", "Val (10%)", "Calib (15%)", "Test (15%)"]
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        set_cell_bg(cell, "E2E8F0")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)

    totals = [0, 0, 0, 0, 0]
    for i, cat in enumerate(sorted(splits.keys()), start=1):
        s = splits[cat]
        vals = [cat, s["total"], s["train"], s["val"], s["calib"], s["test"]]
        for k in range(5):
            totals[k] += vals[k + 1]
        for j, v in enumerate(vals):
            p = tbl.cell(i, j).paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(v))
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)

    tot_row = ["Total (12 Categories)"] + [str(x) for x in totals]
    for j, v in enumerate(tot_row):
        cell = tbl.cell(len(splits) + 1, j)
        set_cell_bg(cell, "F1F5F9")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(v)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)

    add_para(doc, "Target prices are standardized in log-space using training-split statistics (μ_c, σ_c) only:", space_after=2)
    add_equation(doc, "ỹ = ( log(y) − μ_c ) / σ_c ,      ŷ_INR = exp( ỹ_pred · σ_c + μ_c )")

    # 3. Token & Patch Feature Extraction
    add_heading_styled(doc, "3. Token- & Patch-Level Multimodal Representation", level=1)
    add_para(
        doc,
        "Using frozen CLIP ViT-L/14 encoders (openai/clip-vit-large-patch14), we extract unpooled sequence representations "
        "alongside pooled embeddings:"
    )
    add_bullet(doc, "Spatial Visual Patches (V ∈ R^{49×768}): ", "The 256 spatial patch projections (16×16 grid, excluding [CLS]) are reshaped to 16×16×768 and adaptively average-pooled to a 7×7 grid, yielding N_v = 49 patch tokens.")
    add_bullet(doc, "Masked Text Word Tokens (T ∈ R^{32×768}, M ∈ {0,1}^{32}): ", "Structured prompts ('Product: {title}. Details: {desc[:200]}') are tokenized with max_length=32, extracting per-token projections T and binary attention mask M.")
    add_bullet(doc, "Pooled Embeddings (e ∈ R^{1536}): ", "L2-normalized pooled image (768-D) and text (768-D) vectors concatenated for baseline MLP heads.")

    # 4. Architecture
    add_heading_styled(doc, "4. Bidirectional Patch Cross-Attention & Ordered Interval Bounds", level=1)
    add_para(
        doc,
        "To resolve the length-1 Softmax collapse (Softmax ≡ 1.0) in the previous formulation, PatchTokenCrossAttentionNet performs "
        "query-dependent bidirectional 8-head attention between all 49 visual patches and 32 masked text tokens:"
    )
    add_bullet(doc, "1. Layer Normalization: ", "V_norm = LN_v(V), T_norm = LN_t(T).")
    add_bullet(doc, "2. Image-to-Text Attention (49 × 32): ", "Visual patches query non-padding text tokens via 8-head MultiheadAttention (key_padding_mask = ~M), followed by residual projection V_fused = GELU(LN(W_v(V_norm + MHA_{v→t}))) ∈ R^{49×512}.")
    add_bullet(doc, "3. Text-to-Image Attention (32 × 49): ", "Text tokens query spatial patches via 8-head MultiheadAttention with residual projection into T_fused ∈ R^{32×512}.")
    add_bullet(doc, "4. Pooling & Joint Fusion: ", "Mean-pooled visual patches v̄ ∈ R^{512} and masked-mean-pooled text tokens t̄ ∈ R^{512} are concatenated into [v̄; t̄] ∈ R^{1024} and passed through a fusion MLP (1024 → 512 → 128, GELU, Dropout=0.2).")
    add_para(doc, "To guarantee valid non-overlapping intervals (μ_1 ≤ μ_2) for all inputs, bounds are structurally ordered via positive Softplus width:", space_after=2)
    add_equation(doc, "μ_1(x) = w_1ᵀ h + b_1 ,      μ_2(x) = μ_1(x) + Softplus(w_2ᵀ h + b_2) + 10⁻⁴")

    # 5. Mixed Deep Ensemble & Tube Loss
    add_heading_styled(doc, "5. Mixed Deep Ensemble & Asymmetric Tube Loss", level=1)
    add_para(
        doc,
        "For each category, we train a 5-member mixed ensemble (MixedEnsembleContainer) for 15 epochs: "
        "4 PaperBaselineMLP heads (1536 → 512 → 128 → [lower, width], seeds 42–45, AdamW lr=1e-3, batch=32) on pooled embeddings e, "
        "and 1 PatchTokenCrossAttentionNet head (seed 46, AdamW lr=5e-4, batch=16) on (V, T, M). Each head minimizes the Asymmetric Tube Loss "
        "(t = 1 − α = 0.95, r = 0.5, δ = 0.00; optional δ > 0 regularizes raw width):"
    )
    add_equation(doc, "L_tube(ỹ, μ_1, μ_2) = mean( ℓ(ỹ, μ_1, μ_2) ) + δ · mean(|μ_2 − μ_1|)")
    add_para(
        doc,
        "where ℓ penalizes exterior violations by t·(ỹ − μ_2) or t·(μ_1 − ỹ), and interior deviations around midpoint m = r·μ_2 + (1−r)·μ_1 "
        "by (1−t)·(μ_2 − ỹ) for ỹ ≥ m and (1−t)·(ỹ − μ_1) for ỹ < m."
    )

    # 6. Post-Aggregation Conformal Calibration & Metrics
    add_heading_styled(doc, "6. Ensemble-First Conformal Calibration & Evaluation Metrics", level=1)
    add_para(
        doc,
        "Correcting the calibration-order flaw in Figure 2, raw INR bounds are averaged across all M = 5 heads BEFORE conformal calibration:"
    )
    add_equation(doc, "μ̄_1(x) = (1/M) ∑_j μ_{1,j}(x),     μ̄_2(x) = (1/M) ∑_j μ_{2,j}(x)")
    add_para(doc, "On the untouched 15% Calibration set, signed ensemble non-conformity scores are computed and calibrated once:")
    add_equation(doc, "s_i = max( μ̄_1(x_i) − y_i,  y_i − μ̄_2(x_i) ),     Q̂_ens = Quantile_{⌈(n_cal+1)(1−α)⌉ / n_cal}( {s_i} )")
    add_equation(doc, "L̂(x_test) = max(0, μ̄_1(x_test) − Q̂_ens),     Û(x_test) = μ̄_2(x_test) + Q̂_ens")
    add_bullet(doc, "Epistemic Uncertainty (σ_model): ", "Normalized across N_test samples as the mean inter-head standard deviation: (1/N_test) ∑_i sqrt( 0.5 · (Var_j(μ_{1,i}^{(j)}) + Var_j(μ_{2,i}^{(j)})) ).")
    add_bullet(doc, "Four Evaluation Metrics: ", "(1) PICP (exact N_cov / N_test), (2) MPIW (INR) & dimensionless NMPIW = MPIW / (y_max − y_min), (3) CWC = NMPIW + γ·exp(−50(PICP − 0.95)) where γ=0 if PICP ≥ 0.95 (so CWC = NMPIW whenever coverage holds), and (4) Winkler Interval Score (IS) with 2/α = 40× exterior miss penalty.")

    # 7. Baselines, Unimodal Ablations & Manuscript Checklist
    add_heading_styled(doc, "7. Matched Baselines, Unimodal Ablations & Paper Updates", level=1)
    add_bullet(doc, "Point Regression + Conformal: ", "Single MLP (1536 → 512 → 128 → 1, MSE loss) conformalized via |y_i − ŷ_i| calibration residuals.")
    add_bullet(doc, "Concatenation + Conformal: ", "Single MLP (1536 → 512 → 128 → [lower, width], no cross-attention) trained with symmetric Pinball loss (α/2, 1−α/2).")
    add_bullet(doc, "Matched-Backbone CQR Ensemble: ", "Identical 5-head MixedEnsembleContainer (1× parameters, replacing Pinball loss only) — removing the obsolete '2× parameter cost' claim.")
    add_bullet(doc, "Text-Only & Image-Only Ensembles: ", "4 PaperBaselineMLP(768) heads + 1 UnimodalTokenAttentionNet self-attention head (over 32 word tokens or 49 image patches) evaluated identically for both TL+CR and CQR across all 12 categories.")
    add_bullet(doc, "Key Paper Text Updates Needed: ", "Update dataset count (51,783/13 cats → 4,635/12 cats), Figure 2 (move CR after ensemble averaging), Figure 3(c) (CWC = NMPIW when PICP ≥ 0.95), metric count ('three' → 'four'), target term ('Asking Resale Price'), NMPIW vs. IS trade-off discussion, and citations (Han et al. 2020; Bose et al. 2024; Pearce et al. 2018; Rossellini et al. 2024; Ma et al. 2021; Sesia & Romano 2021).")

    doc.save(output_path)
    print(f"Saved Word document to {output_path}")


if __name__ == "__main__":
    build_methodology_docx()

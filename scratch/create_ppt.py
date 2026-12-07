import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# Light theme color palette
BG_COLOR = RGBColor(0xF8, 0xFA, 0xFC)       # Soft light off-white
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)        # Crisp white
BORDER_GRAY = RGBColor(0xE2, 0xE8, 0xF0)    # Subtle slate border
TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)      # Deep charcoal
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)     # Muted slate
BLUE = RGBColor(0x25, 0x63, 0xEB)           # Primary blue
BLUE_SOFT = RGBColor(0xEF, 0xF6, 0xFF)      # Soft blue tint
TEAL = RGBColor(0x0D, 0x94, 0x88)           # Emerald/teal accent
TEAL_SOFT = RGBColor(0xF0, 0xFD, 0xFA)      # Soft teal tint
RED = RGBColor(0xDC, 0x26, 0x26)            # Soft coral/red accent
RED_SOFT = RGBColor(0xFE, 0xF2, 0xF2)       # Soft red tint
SLATE_SOFT = RGBColor(0xF1, 0xF5, 0xF9)     # Table header tint

FONT_NAME = "Segoe UI"


def set_slide_bg(slide, color=BG_COLOR):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, tag_text, title_text, slide_num, total_slides=4, tag_color=BLUE, tag_bg=BLUE_SOFT):
    # Top thin accent line
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # Section tag pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(0.24), Inches(3.2), Inches(0.28))
    pill.fill.solid()
    pill.fill.fore_color.rgb = tag_bg
    pill.line.fill.background()
    tf_p = pill.text_frame
    tf_p.margin_left = Inches(0.1)
    tf_p.margin_top = Inches(0.02)
    tf_p.margin_bottom = Inches(0.02)
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_p = tf_p.paragraphs[0]
    p_p.text = tag_text
    p_p.font.name = FONT_NAME
    p_p.font.size = Pt(9.5)
    p_p.font.bold = True
    p_p.font.color.rgb = tag_color

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.56), Inches(12.1), Inches(0.55))
    tf = title_box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = FONT_NAME
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = TEXT_DARK

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.16), Inches(12.133), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER_GRAY
    line.line.fill.background()

    # Footer
    f_left = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(9.0), Inches(0.3))
    tf_fl = f_left.text_frame
    tf_fl.margin_left = 0
    p_fl = tf_fl.paragraphs[0]
    p_fl.text = "RefurbTrust (AAAI 2027)  |  Code & Experimental Extension Summary"
    p_fl.font.name = FONT_NAME
    p_fl.font.size = Pt(9.5)
    p_fl.font.color.rgb = TEXT_MUTED

    f_right = slide.shapes.add_textbox(Inches(11.5), Inches(7.08), Inches(1.233), Inches(0.3))
    tf_fr = f_right.text_frame
    tf_fr.margin_right = 0
    p_fr = tf_fr.paragraphs[0]
    p_fr.alignment = PP_ALIGN.RIGHT
    p_fr.text = f"{slide_num} / {total_slides}"
    p_fr.font.name = FONT_NAME
    p_fr.font.size = Pt(9.5)
    p_fr.font.bold = True
    p_fr.font.color.rgb = TEXT_MUTED


def add_card(slide, x, y, w, h, title, items, accent_color=BLUE, badge_text=None, badge_bg=BLUE_SOFT, font_size=12.5, space_after=10):
    # Card base
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.02
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1.0)

    # Top accent strip inside card
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.02), Inches(y), Inches(w - 0.04), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    # Title inside card
    t_box = slide.shapes.add_textbox(Inches(x + 0.28), Inches(y + 0.2), Inches(w - 0.56), Inches(0.45))
    tf_t = t_box.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = 0
    tf_t.margin_top = 0
    p_t = tf_t.paragraphs[0]
    p_t.text = title
    p_t.font.name = FONT_NAME
    p_t.font.size = Pt(15)
    p_t.font.bold = True
    p_t.font.color.rgb = TEXT_DARK

    if badge_text:
        b_w = min(1.85, len(badge_text) * 0.095 + 0.35)
        badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + w - b_w - 0.25), Inches(y + 0.2), Inches(b_w), Inches(0.28))
        badge.fill.solid()
        badge.fill.fore_color.rgb = badge_bg
        badge.line.fill.background()
        tf_b = badge.text_frame
        tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_b.margin_left = Inches(0.05)
        tf_b.margin_right = Inches(0.05)
        p_b = tf_b.paragraphs[0]
        p_b.alignment = PP_ALIGN.CENTER
        p_b.text = badge_text
        p_b.font.name = FONT_NAME
        p_b.font.size = Pt(9)
        p_b.font.bold = True
        p_b.font.color.rgb = accent_color

    # Bullet items: list of (bold_prefix, regular_body)
    body_box = slide.shapes.add_textbox(Inches(x + 0.28), Inches(y + 0.72), Inches(w - 0.56), Inches(h - 0.9))
    tf = body_box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0
    tf.margin_right = 0

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.22

        r_dot = p.add_run()
        r_dot.text = "•  "
        r_dot.font.name = FONT_NAME
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = accent_color

        r_lead = p.add_run()
        r_lead.text = lead + " "
        r_lead.font.name = FONT_NAME
        r_lead.font.size = Pt(font_size)
        r_lead.font.bold = True
        r_lead.font.color.rgb = TEXT_DARK

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_NAME
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = TEXT_MUTED


def add_flow_strip(slide, y, title_label, steps, accent_color=BLUE, soft_bg=BLUE_SOFT):
    # Outer container card
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(y), Inches(12.133), Inches(1.55))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1.0)

    lbl = slide.shapes.add_textbox(Inches(0.85), Inches(y + 0.14), Inches(11.6), Inches(0.3))
    tf_l = lbl.text_frame
    tf_l.margin_left = 0
    tf_l.margin_top = 0
    p_l = tf_l.paragraphs[0]
    p_l.text = title_label
    p_l.font.name = FONT_NAME
    p_l.font.size = Pt(11)
    p_l.font.bold = True
    p_l.font.color.rgb = accent_color

    n = len(steps)
    box_w = 2.55
    arrow_w = 0.42
    total_w = n * box_w + (n - 1) * arrow_w
    start_x = 0.6 + (12.133 - total_w) / 2.0
    box_y = y + 0.50
    box_h = 0.86

    for i, (st_title, st_sub) in enumerate(steps):
        bx = start_x + i * (box_w + arrow_w)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(box_y), Inches(box_w), Inches(box_h))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = soft_bg if i == n - 1 else SLATE_SOFT
        box.line.color.rgb = accent_color if i == n - 1 else BORDER_GRAY
        box.line.width = Pt(1.2 if i == n - 1 else 0.8)

        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.08)
        tf.margin_right = Inches(0.08)
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        p1.text = st_title
        p1.font.name = FONT_NAME
        p1.font.size = Pt(11.5)
        p1.font.bold = True
        p1.font.color.rgb = accent_color if i == n - 1 else TEXT_DARK

        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(2)
        p2.text = st_sub
        p2.font.name = FONT_NAME
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = TEXT_MUTED

        if i < n - 1:
            ax = bx + box_w + 0.04
            arr = slide.shapes.add_textbox(Inches(ax), Inches(box_y + 0.18), Inches(arrow_w - 0.08), Inches(0.45))
            tf_a = arr.text_frame
            tf_a.margin_left = 0
            tf_a.margin_right = 0
            p_a = tf_a.paragraphs[0]
            p_a.alignment = PP_ALIGN.CENTER
            p_a.text = "→"
            p_a.font.name = FONT_NAME
            p_a.font.size = Pt(18)
            p_a.font.bold = True
            p_a.font.color.rgb = accent_color


def build_presentation(output_path="RefurbTrust_Extension_Summary.pptx"):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Paper Work & Limitations
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1)
    add_header(s1, "01  |  EXISTING WORK & GAPS", "RefurbTrust (Original Paper): Approach & Key Limitations", 1)

    add_card(
        s1, x=0.6, y=1.38, w=5.92, h=5.48,
        title="What the Original Paper Already Does",
        badge_text="Baseline Paper", badge_bg=BLUE_SOFT, accent_color=BLUE,
        font_size=13, space_after=14,
        items=[
            ("Core Goal:", "Predicts 95% price intervals [μ₁, μ₂] rather than point prices for heterogeneous refurbished products."),
            ("Frozen Encoders:", "Uses CLIP ViT-L/14 image and text encoders to represent product listings."),
            ("Tube Loss & Ensemble:", "Trains a 5-member ensemble with Asymmetric Tube Loss (t = 0.95) to estimate interval bounds."),
            ("Conformal Calibration:", "Applies post-hoc Conformal Recalibration (CR) targeting finite-sample 95% coverage."),
            ("Evaluation Suite:", "Compares against CQR using PICP, NMPIW, CWC, Winkler Interval Score, and epistemic σ_model.")
        ]
    )

    add_card(
        s1, x=6.81, y=1.38, w=5.92, h=5.48,
        title="Critical Limitations Identified",
        badge_text="Reviewer Critiques", badge_bg=RED_SOFT, accent_color=RED,
        font_size=13, space_after=12,
        items=[
            ("Degenerate Cross-Attention:", "Treated pooled CLIP vectors as length-1 sequences (Softmax ≡ 1.0), ignoring image queries."),
            ("Data Leakage & CR Order:", "Reused the same 15% split for δ tuning and calibration; calibrated heads before averaging."),
            ("Unordered Bounds:", "Unconstrained dual outputs allowed μ₁ > μ₂, violating interval and conformal scoring math."),
            ("Dataset & 'Games' Flaw:", "Noisy prices/SVG UI icons; Games (n_cal = 18) failed 95% rank (19 > 18) with unusable NMPIW = 1.9183."),
            ("Incomplete Comparison:", "Missing Point+Conformal & Concatenation baselines; unmatched CQR parameter comparison.")
        ]
    )

    # =========================================================================
    # SLIDE 2: Our Extension (Part 1 - Data, Splits & Patch Features)
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2)
    add_header(s2, "02  |  OUR EXTENSION (PART 1)", "Data Hygiene, Zero-Leakage Splitting & Token Extraction", 2)

    add_card(
        s2, x=0.6, y=1.38, w=5.92, h=3.68,
        title="1. Dataset Cleaning & Consolidation",
        badge_text="4,635 Verified", badge_bg=TEAL_SOFT, accent_color=TEAL,
        font_size=12.5, space_after=10,
        items=[
            ("Raw Audit:", "Cleaned 5,605 raw scraped rows into 4,635 verified image–text–price pairs across 12 categories."),
            ("Image Filtering:", "Removed <svg>/XML website icons masquerading as .jpg; required real raster photos (≥ 100×100 px)."),
            ("Price Recovery:", "Filtered clickbaits (₹1, ₹999k), deduplicated listings, and parsed Cr/Lakh text hints for truncated prices."),
            ("Category Fix:", "Merged fragmented folders into games_entertainment (488) and mobiles (583).")
        ]
    )

    add_card(
        s2, x=6.81, y=1.38, w=5.92, h=3.68,
        title="2. Disjoint Split & Patch Token Extraction",
        badge_text="Zero Leakage", badge_bg=BLUE_SOFT, accent_color=BLUE,
        font_size=12.5, space_after=10,
        items=[
            ("4-Way Split (60/10/15/15):", "Strict disjoint Train (60%), Val (10%), untouched Calibration (15%), and Test (15%) per category."),
            ("Valid Quantile Rank:", "⌈0.95(n_cal + 1)⌉ ≤ n_cal holds for all 12 categories (smallest cycle: 28 ≤ 28; games_ent: n_cal = 73)."),
            ("49 Visual Patches:", "Extracted unpooled 7×7 spatial patch tokens [N, 49, 768] from CLIP ViT-L/14."),
            ("32 Word Tokens:", "Extracted padded word tokens [N, 32, 768] + attention masks across all 48 split files.")
        ]
    )

    add_flow_strip(
        s2, y=5.28,
        title_label="END-TO-END DATA & FEATURE PIPELINE",
        accent_color=TEAL, soft_bg=TEAL_SOFT,
        steps=[
            ("1. Raw Scrape", "5,605 raw rows (12 sources)"),
            ("2. Cleaned Dataset", "4,635 verified listings"),
            ("3. 60 / 10 / 15 / 15 Split", "Calibration 100% untouched"),
            ("4. Patch + Word Tensors", "49 patches × 32 tokens ready")
        ]
    )

    # =========================================================================
    # SLIDE 3: Our Extension (Part 2 - Architecture, Conformal & Baselines)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3)
    add_header(s3, "03  |  OUR EXTENSION (PART 2)", "Patch Cross-Attention, Conformal Rigor & Fair Baselines", 3)

    add_card(
        s3, x=0.6, y=1.38, w=5.92, h=3.68,
        title="3. True Cross-Attention & Ordered Bounds",
        badge_text="PatchTokenNet", badge_bg=BLUE_SOFT, accent_color=BLUE,
        font_size=12.5, space_after=10,
        items=[
            ("Bidirectional Attention:", "8-head MultiheadAttention across 49 image patches and 32 masked text tokens with residual links."),
            ("No Scalar Collapse:", "Replaces length-1 Softmax ≡ 1.0 with genuine query-dependent defect grounding."),
            ("Strictly Ordered Bounds:", "Enforces μ₂ = μ₁ + Softplus(width) + 1e-4 across all models (0 bound inversions)."),
            ("Mixed 5-Head Ensemble:", "4 MLP heads (pooled 1536-D) + 1 PatchTokenCrossAttentionNet head (49×32 tokens).")
        ]
    )

    add_card(
        s3, x=6.81, y=1.38, w=5.92, h=3.68,
        title="4. Sound Conformal Pipeline & Benchmarks",
        badge_text="4 Methods", badge_bg=TEAL_SOFT, accent_color=TEAL,
        font_size=12.5, space_after=10,
        items=[
            ("Fixed Calibration Order:", "Averages raw INR bounds across all 5 heads FIRST, then computes one split-conformal quantile Q_ens."),
            ("Corrected Metrics:", "Fixed CWC (equals NMPIW when PICP ≥ 0.95), normalized σ_model by N_test, added exact counts."),
            ("4-Method Comparison:", "Point+Conformal, Concat+Conformal, Matched CQR Ensemble (1× params), and RefurbTrust."),
            ("Tuning & Ablations:", "Evaluated δ = 0.01 width penalty, Cosine LR scheduling, and unimodal/fusion ablations.")
        ]
    )

    add_flow_strip(
        s3, y=5.28,
        title_label="CORRECTED ENSEMBLE & CONFORMAL CALIBRATION ORDER (FIXES FIGURE 2)",
        accent_color=BLUE, soft_bg=BLUE_SOFT,
        steps=[
            ("1. 5 Ensemble Heads", "4 MLPs + 1 Patch Cross-Attn"),
            ("2. Average Raw Bounds", "Compute mean (μ̄₁, μ̄₂) first"),
            ("3. Single Quantile Q_ens", "From untouched 15% calib set"),
            ("4. Certified Interval", "[max(0, μ̄₁ − Q), μ̄₂ + Q]")
        ]
    )

    # =========================================================================
    # SLIDE 4: Results & Small Future Work
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4)
    add_header(s4, "04  |  RESULTS & FUTURE WORK", "Benchmark Results Across 12 Categories & Next Steps", 4, tag_color=TEAL, tag_bg=TEAL_SOFT)

    # Left top: 3 KPI highlight boxes
    kpis = [
        ("12 / 12 Categories", "Met ≥ 95% target (vs CQR 9/12)", TEAL, TEAL_SOFT),
        ("97.99% (681 / 695)", "Overall test coverage (mean 98.23%)", BLUE, BLUE_SOFT),
        ("Games NMPIW -67.5%", "Dropped 1.9183 → 0.6238 (beats CQR)", TEAL, TEAL_SOFT),
    ]
    kpi_w = 2.52
    kpi_gap = 0.16
    for i, (k_val, k_lbl, k_col, k_bg) in enumerate(kpis):
        kx = 0.6 + i * (kpi_w + kpi_gap)
        kbox = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(kx), Inches(1.32), Inches(kpi_w), Inches(0.84))
        kbox.adjustments[0] = 0.08
        kbox.fill.solid()
        kbox.fill.fore_color.rgb = k_bg
        kbox.line.color.rgb = k_col
        kbox.line.width = Pt(1.0)
        tf_k = kbox.text_frame
        tf_k.word_wrap = True
        tf_k.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_k.margin_left = Inches(0.1)
        tf_k.margin_right = Inches(0.1)
        p1 = tf_k.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        p1.text = k_val
        p1.font.name = FONT_NAME
        p1.font.size = Pt(14)
        p1.font.bold = True
        p1.font.color.rgb = k_col
        p2 = tf_k.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(2)
        p2.text = k_lbl
        p2.font.name = FONT_NAME
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = TEXT_DARK

    # Left middle: 4-method comparison table
    rows, cols = 5, 4
    tbl_shape = s4.shapes.add_table(rows, cols, Inches(0.6), Inches(2.30), Inches(7.88), Inches(2.05))
    table = tbl_shape.table
    col_widths = [Inches(3.48), Inches(1.45), Inches(1.45), Inches(1.50)]
    for c_idx, cw in enumerate(col_widths):
        table.columns[c_idx].width = cw

    table_data = [
        ["Method (12 Categories, 695 Test Items)", "Cats ≥ 95%", "Mean PICP", "Mean NMPIW"],
        ["Point Regression + Conformal", "10 / 12", "0.9842", "1.0182"],
        ["Concatenation + Conformal", "10 / 12", "0.9773", "0.8503"],
        ["CQR Ensemble (Matched Backbone)", "9 / 12", "0.9746", "0.8471"],
        ["RefurbTrust (Proposed Tube + Patch Attn)", "12 / 12", "0.9823", "1.0172"],
    ]

    for r_idx, row_vals in enumerate(table_data):
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.1)
            cell.margin_right = Inches(0.1)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = SLATE_SOFT
            elif r_idx == 4:
                cell.fill.fore_color.rgb = TEAL_SOFT
            else:
                cell.fill.fore_color.rgb = CARD_BG

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            p.text = val
            p.font.name = FONT_NAME
            p.font.size = Pt(11 if r_idx > 0 else 10.5)
            p.font.bold = (r_idx == 0 or r_idx == 4)
            p.font.color.rgb = TEAL if (r_idx == 4 and c_idx in (0, 1)) else TEXT_DARK

    # Left bottom: Key takeaways card
    add_card(
        s4, x=0.6, y=4.50, w=7.88, h=2.38,
        title="Key Experimental Takeaways",
        accent_color=BLUE, font_size=11.5, space_after=8,
        items=[
            ("Only Reliable Method:", "CQR fails 95% on cycle (93.1%), flat (93.8%), and mobiles (93.2%); RefurbTrust passes 12/12."),
            ("Head-to-Head Wins:", "Beats CQR on both NMPIW & Interval Score in bikes, books, games_entertainment, and washingmachine."),
            ("δ = 0.01 Width Gains:", "Cuts NMPIW by 56.7% on cars (2.97→1.29) and 85.2% on bikes (4.96→0.73) with ≥ 95% coverage.")
        ]
    )

    # Right side: Future Work Card
    add_card(
        s4, x=8.70, y=1.32, w=4.03, h=5.56,
        title="Small Future Work",
        badge_text="Next Steps", badge_bg=TEAL_SOFT, accent_color=TEAL,
        font_size=12, space_after=14,
        items=[
            ("Full δ = 0.01 + Cosine LR:", "Run all 12 categories with tuned width penalty δ = 0.01 and Cosine LR to tighten high-variance widths (cars, flat)."),
            ("Subgroup Reliability:", "Evaluate stratified coverage across budget vs. luxury price tiers and condition levels."),
            ("Modality Noise Stress Test:", "Benchmark robustness under missing, blurred, or contradictory image/text inputs."),
            ("Temporal & Seller Splits:", "Add seller-grouped and time-aware splits to validate against real-world price drift.")
        ]
    )

    prs.save(output_path)
    print(f"Saved presentation successfully to {output_path}")


if __name__ == "__main__":
    build_presentation()

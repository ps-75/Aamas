import pandas as pd, numpy as np

t3 = pd.read_csv("table3_complete_paper.csv")
bm = pd.read_csv("benchmark_results_summary.csv")
uni = pd.read_csv("unimodal_results_summary.csv")
sp5 = pd.read_csv("scratch/option2_5splits_summary.csv")

pretty = {
    "bikes": "Bikes", "books": "Books", "cars": "Cars", "cycle": "Cycle",
    "flat": "Flat", "fridges": "Fridges", "games_entertainment": "Game Ent.",
    "laptop": "Laptop", "mobiles": "Mobiles", "printer": "Printer",
    "tv": "TV", "washingmachine": "WM"
}

# Original paper Table 3 values (exact from latex_pdf_code.tex lines 630-680)
orig_t3 = {
    ("bikes", "TL+CR"): ("0.9653", "0.1545", "232,204", "0.9545", "0.1262", "395,825", "0.9545", "0.1197", "570,965"),
    ("bikes", "CQR"): ("0.9773", "0.2100", "239,650", "0.8936", "0.1597", "345,493", "0.9091", "0.1517", "282,837"),
    ("books", "TL+CR"): ("0.9565", "0.6080", "25,968", "0.9348", "0.6559", "26,686", "0.9621", "1.1145", "36,252"),
    ("books", "CQR"): ("0.9632", "1.0953", "21,917", "0.9565", "0.8798", "23,241", "0.9565", "0.8095", "37,693"),
    ("cars", "TL+CR"): ("0.9555", "0.6256", "9,493,838", "0.9677", "0.5625", "6,754,444", "0.9677", "0.7122", "8,226,431"),
    ("cars", "CQR"): ("0.9600", "0.4858", "5,772,990", "0.9677", "0.6419", "7,893,695", "0.8500", "0.0026", "7,291,044"),
    ("cycle", "TL+CR"): ("0.9682", "0.0427", "179,461", "0.8621", "0.0275", "55,257", "0.8500", "0.0386", "47,434"),
    ("cycle", "CQR"): ("0.9655", "0.0459", "36,667", "0.9310", "0.0394", "33,236", "0.8621", "0.0237", "72,212"),
    ("flat", "TL+CR"): ("0.9713", "0.6454", "24,140,172", "0.9804", "0.5063", "25,188,196", "0.9608", "0.4734", "22,642,804"),
    ("flat", "CQR"): ("0.9647", "0.9489", "18,696,610", "0.9216", "0.3632", "20,529,293", "0.9131", "0.3631", "23,830,783"),
    ("fridges", "TL+CR"): ("0.9733", "0.6447", "94,647", "0.9600", "0.1503", "96,925", "0.9733", "0.1491", "56,674"),
    ("fridges", "CQR"): ("0.9867", "0.6535", "95,937", "0.9867", "0.4918", "290,676", "0.8933", "0.3318", "129,017"),
    ("games_entertainment", "TL+CR"): ("0.9698", "1.0263", "90,313", "0.9067", "0.5330", "138,148", "0.9867", "0.5628", "89,011"),
    ("games_entertainment", "CQR"): ("0.9600", "1.6328", "110,210", "0.9733", "0.6594", "101,090", "0.9867", "0.6358", "78,771"),
    ("laptop", "TL+CR"): ("0.9765", "0.2393", "120,050", "0.9365", "0.2642", "114,916", "0.9524", "0.3295", "133,256"),
    ("laptop", "CQR"): ("0.9841", "0.2787", "107,720", "0.9603", "0.4918", "126,009", "0.9365", "0.4089", "157,359"),
    ("mobiles", "TL+CR"): ("0.9747", "0.5637", "131,437", "0.9032", "0.5356", "226,230", "0.9785", "0.8758", "393,416"),
    ("mobiles", "CQR"): ("0.9892", "0.7360", "112,262", "0.9570", "0.7501", "183,343", "0.9570", "0.7547", "197,833"),
    ("printer", "TL+CR"): ("0.9625", "0.7682", "456,337", "0.9150", "1.1125", "552,212", "0.9750", "0.4578", "229,436"),
    ("printer", "CQR"): ("0.9581", "0.8872", "262,402", "0.9000", "1.3700", "658,237", "0.9250", "0.7053", "367,055"),
    ("tv", "TL+CR"): ("0.9751", "0.2870", "179,225", "0.9748", "0.1902", "165,072", "1.0000", "0.4193", "250,908"),
    ("tv", "CQR"): ("0.9633", "0.9816", "268,704", "0.9661", "0.2909", "205,909", "0.9861", "0.1986", "287,424"),
    ("washingmachine", "TL+CR"): ("0.9718", "0.0931", "20,057", "0.9359", "0.1694", "39,118", "0.9859", "0.0924", "24,978"),
    ("washingmachine", "CQR"): ("0.9861", "0.1816", "36,805", "0.9296", "0.1777", "57,175", "0.9155", "0.1552", "49,756"),
}

orig_t4 = {
    ("bikes", "CQR"): "58,323", ("bikes", "TL+CR"): "41,956",
    ("books", "CQR"): "2,163", ("books", "TL+CR"): "1,962",
    ("cars", "CQR"): "1,004,981", ("cars", "TL+CR"): "3,502,617",
    ("cycle", "CQR"): "12,800", ("cycle", "TL+CR"): "89,730",
    ("flat", "CQR"): "11,062,238", ("flat", "TL+CR"): "4,538,677",
    ("fridges", "CQR"): "8,424", ("fridges", "TL+CR"): "5,808",
    ("games_entertainment", "CQR"): "103,470", ("games_entertainment", "TL+CR"): "23,103",
    ("laptop", "CQR"): "7,250", ("laptop", "TL+CR"): "7,993",
    ("mobiles", "CQR"): "16,412", ("mobiles", "TL+CR"): "11,891",
    ("printer", "CQR"): "56,749", ("printer", "TL+CR"): "593,146",
    ("tv", "CQR"): "51,157", ("tv", "TL+CR"): "9,393",
    ("washingmachine", "CQR"): "12,027", ("washingmachine", "TL+CR"): "2,297",
}

def fmt_int(v):
    return f"{int(round(float(v))):,}"

print("=== TABLE 3 BODY ===")
cats = sorted(t3["Category"].unique())
for c in cats:
    if c == "laptop":
        pass
    for idx_m, meth_csv in enumerate(["TL+CR (RefurbTrust)", "CQR"]):
        mshort = "TL+CR" if idx_m == 0 else "CQR"
        r = t3[(t3["Category"] == c) & (t3["Method"] == meth_csv)].iloc[0]
        o = orig_t3[(c, mshort)]
        cat_cell = f"\\textbf{{{pretty[c]}}}" if idx_m == 0 else ""
        # Use \oldval{...} \new{...} for updated metrics; \new{...} for newly added Cov and CWC columns
        line = (
            f"{cat_cell} & {mshort} & "
            f"\\new{{{r['MM_Cov']}}} & \\oldval{{{o[0]}}} \\new{{{r['MM_PICP']:.4f}}} & \\oldval{{{o[1]}}} \\new{{{r['MM_NMPIW']:.4f}}} & \\new{{{r['MM_CWC']:.4f}}} & \\oldval{{{o[2]}}} \\new{{{fmt_int(r['MM_IS'])}}} & "
            f"\\new{{{r['Text_Cov']}}} & \\oldval{{{o[3]}}} \\new{{{r['Text_PICP']:.4f}}} & \\oldval{{{o[4]}}} \\new{{{r['Text_NMPIW']:.4f}}} & \\oldval{{{o[5]}}} \\new{{{fmt_int(r['Text_IS'])}}} & "
            f"\\new{{{r['Img_Cov']}}} & \\oldval{{{o[6]}}} \\new{{{r['Img_PICP']:.4f}}} & \\oldval{{{o[7]}}} \\new{{{r['Img_NMPIW']:.4f}}} & \\oldval{{{o[8]}}} \\new{{{fmt_int(r['Img_IS'])}}} \\\\"
        )
        print(line)
    print("\\hline")
    if c == "fridges":
        print("\\old{\\textbf{Games} (merged)} & \\old{TL+CR} & \\old{--} & \\old{0.9588} & \\old{1.9183} & \\old{--} & \\old{56,684} & \\old{--} & \\old{0.9181} & \\old{1.3594} & \\old{51,929} & \\old{--} & \\old{1.0000} & \\old{1.3426} & \\old{67,955} \\\\")
        print(" & \\old{CQR} & \\old{--} & \\old{0.9621} & \\old{1.1771} & \\old{--} & \\old{44,965} & \\old{--} & \\old{0.9256} & \\old{0.9674} & \\old{36,955} & \\old{--} & \\old{1.0000} & \\old{0.9674} & \\old{36,955} \\\\")
        print("\\hline")

print("\n=== TABLE 3B: MULTIMODAL BASELINES SUMMARY ===")
# Pivot concise baseline table across 12 categories: Point Reg, Concatenation, Matched CQR, RefurbTrust
for c in cats:
    sub = bm[bm["category"] == c].set_index("Method")
    r_pt = sub.loc["Point Reg + Conformal"]
    r_cc = sub.loc["Concatenation + Conformal"]
    r_cq = sub.loc["CQR Ensemble (Matched Backbone)"]
    r_rf = sub.loc["RefurbTrust (Proposed)"]
    s5 = sp5[sp5["category"] == c].iloc[0]
    row = (
        f"\\new{{\\textbf{{{pretty[c]}}}}} & "
        f"\\new{{{r_pt['picp']:.4f}}} & \\new{{{r_pt['nmpiw']:.4f}}} & \\new{{{r_pt['cwc']:.4f}}} & "
        f"\\new{{{r_cc['picp']:.4f}}} & \\new{{{r_cc['nmpiw']:.4f}}} & \\new{{{r_cc['cwc']:.4f}}} & "
        f"\\new{{{r_cq['picp']:.4f}}} & \\new{{{r_cq['nmpiw']:.4f}}} & \\new{{{r_cq['cwc']:.4f}}} & "
        f"\\new{{{r_rf['picp']:.4f}}} & \\new{{{r_rf['nmpiw']:.4f}}} & \\new{{{r_rf['cwc']:.4f}}} & "
        f"\\new{{{s5['picp_mean']:.4f}$\\pm${s5['picp_std']:.3f}}} \\\\"
    )
    print(row)

print("\n=== TABLE 4: EPISTEMIC STD ===")
for m_csv, m_lbl in [("CQR Ensemble (Matched Backbone)", "\\textbf{CQR}"), ("RefurbTrust (Proposed)", "\\textbf{TL + CR}")]:
    mshort = "CQR" if "CQR" in m_csv else "TL+CR"
    sub = bm[bm["Method"] == m_csv].set_index("category")
    cells = []
    for c in cats:
        oldv = orig_t4[(c, mshort)]
        newv = fmt_int(sub.loc[c, "epistemic_std"])
        cells.append(f"\\oldval{{{oldv}}} \\new{{{newv}}}")
    print(m_lbl, "& $\\sigma_{model}$ &", " & ".join(cells[:6]))
    print("   (+ rest):", " & ".join(cells[6:]))

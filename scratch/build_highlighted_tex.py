import difflib
import re

with open("latex_aamas_submission.tex", "r", encoding="utf-8") as f:
    src = f.read()

out = src

# 1. Safe preamble setup (\PassOptionsToPackage BEFORE \documentclass{acmart} to prevent xcolor clash)
old_pre = r"""\documentclass[sigconf,anonymous]{acmart}

\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{graphicx}"""

new_pre = r"""\PassOptionsToPackage{table}{xcolor}
\documentclass[sigconf,anonymous]{acmart}

\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{soul}
\sethlcolor{yellow!50}
\soulregister\cite7
\soulregister\citet7
\soulregister\citep7
\soulregister\ref7
\soulregister\eqref7
\soulregister\textbf7
\soulregister\emph7
\soulregister\textit7
\soulregister\texttt7
\DeclareRobustCommand{\hlmath}[1]{{\setlength{\fboxsep}{0.4pt}\colorbox{yellow!50}{\ensuremath{#1}}}}
\soulregister\hlmath7
\DeclareRobustCommand{\hlb}[1]{{\setlength{\fboxsep}{0pt}\colorbox{yellow!50}{\vphantom{Ag}#1}}}
\soulregister\hlb7"""


def sub(old, new):
    global out
    assert old in out, f"Missing target:\n{old[:180]}"
    assert out.count(old) == 1, f"Non-unique target:\n{old[:180]}"
    out = out.replace(old, new, 1)


def cap_sub(body, new_body):
    """Replace \\caption{body} with \\caption[body]{new_body} so LoT/LoF auxiliary writes stay clean."""
    sub(f"\\caption{{{body}}}", f"\\caption[{body}]{{{new_body}}}")


sub(old_pre, new_pre)

# 2. Abstract + required 1-sentence highlight note
sub(
    r"We propose \textbf{RefurbTrust}, a multimodal, uncertainty-aware framework that predicts calibrated asking resale price intervals rather than point estimates, enabling transparent, risk-aware pricing decisions. "
    r"RefurbTrust employs frozen CLIP ViT-L/14 vision--language encoders with a token-level bidirectional cross-attention fusion module over $49$ spatially pooled ($7\times 7$ from $16\times 16$) image patches and $32$ masked text tokens (paired with four pooled-feature MLP heads in a five-member deep ensemble) to model images and textual descriptions jointly. "
    r"To directly optimize prediction intervals, we adopt bound-ordered Tube Loss in category-standardized log-price space, which jointly estimates the lower and upper interval bounds within a single objective, and combine ensemble-first mean aggregation across all five heads with post-hoc split-conformal calibration on strictly untouched calibration data to provide finite-sample coverage guarantees. "
    r"To facilitate research on trustworthy pricing for refurbished products, we curate a verified multimodal dataset containing \textbf{4,635} product listings (audited from 5,605 raw scraped entries) spanning \textbf{12} categories, each paired with an image, a textual description, and a listed asking price. "
    r"Extensive experiments across multimodal, image-only, and text-only settings, alongside point-regression conformal, concatenation conformal, and parameter-matched ($1\times$) conformalized quantile regression (CQR) baselines, demonstrate that RefurbTrust consistently achieves well-calibrated \textbf{95\%} prediction intervals on 12/12 categories (mean PICP $= 0.9823$, mean CWC $= 1.0172$; achieving $12/12$ category means and $46/60$ run-level passes across five random splits at $0.9699$ mean PICP) whereas matched CQR drops below nominal coverage on three categories (mean CWC $= 1.4248$; $11/12$ category means and $45/60$ runs across five splits). "
    r"We further characterize the width-versus-Interval-Score trade-off between joint Tube Loss and pinball-based CQR across heterogeneous price distributions.",
    r"We propose \textbf{RefurbTrust}, a multimodal, uncertainty-aware framework that predicts calibrated \hl{asking resale} price intervals rather than point estimates, enabling transparent, risk-aware pricing decisions. "
    r"RefurbTrust employs frozen CLIP ViT-L/14 vision--language encoders with a \hl{token-level} bidirectional cross-attention fusion module \hl{over} \hlmath{49} \hl{spatially pooled (}\hlmath{7\times 7} \hl{from} \hlmath{16\times 16}\hl{) image patches and} \hlmath{32} \hl{masked text tokens (paired with four pooled-feature MLP heads in a five-member deep ensemble)} to model images and textual descriptions jointly. "
    r"To directly optimize prediction intervals, we adopt \hl{bound-ordered} Tube Loss \hl{in category-standardized log-price space}, which jointly estimates the lower and upper interval bounds within a single objective, and combine \hl{ensemble-first mean aggregation across all five heads with post-hoc split-conformal calibration on strictly untouched calibration data} to provide finite-sample coverage guarantees. "
    r"To facilitate research on trustworthy pricing for refurbished products, we curate a \hl{verified} multimodal dataset containing \hl{\textbf{4,635}} product listings \hl{(audited from 5,605 raw scraped entries)} spanning \hl{\textbf{12}} categories, each paired with an image, a textual description, and a \hl{listed asking} price. "
    r"Extensive experiments across multimodal, image-only, and text-only settings, \hl{alongside point-regression conformal, concatenation conformal, and parameter-matched (}\hlmath{1\times}\hl{)} conformalized quantile regression (CQR) \hl{baselines}, demonstrate that RefurbTrust consistently achieves well-calibrated \textbf{95\%} prediction intervals \hl{on 12/12 categories (mean PICP} \hlmath{= 0.9823}\hl{, mean CWC} \hlmath{= 1.0172}\hl{; achieving} \hlmath{12/12} \hl{category means and} \hlmath{46/60} \hl{run-level passes across five random splits at} \hlmath{0.9699} \hl{mean PICP) whereas matched CQR drops below nominal coverage on three categories (mean CWC} \hlmath{= 1.4248}\hl{;} \hlmath{11/12} \hl{category means and} \hlmath{45/60} \hl{runs across five splits). We further characterize the width-versus-Interval-Score trade-off between joint Tube Loss and pinball-based CQR across heterogeneous price distributions. All revisions from the previous submission are highlighted in yellow.}"
)

# 2b. Figure 1 caption + Intro Paragraph 4 (note: keep \keywords plain because \hl inside acmart \keywords crashes \maketitle)
cap_sub(
    r"Illustration demonstrating how calibrated asking-price intervals establish mutual trust compared with point-based prediction.",
    r"Illustration demonstrating how \hl{calibrated asking-price intervals establish mutual trust compared with} point-based prediction."
)
sub(
    r"Existing automated pricing models~\cite{bergmann2025machine, jin2021price, sluijterman2024evaluate} predominantly output point estimates that hide uncertainty under data sparsity, outliers, or condition variance.",
    r"\hl{Existing automated pricing models}~\hl{\cite{bergmann2025machine, jin2021price, sluijterman2024evaluate} predominantly output point estimates that hide uncertainty under data sparsity, outliers, or condition variance.}"
)

# 3. Section 1 (Introduction)
sub(
    r"\textbf{A buyer who cannot judge whether a quoted asking price is fair suspects overpricing, while a seller cannot easily defend a fair asking price.} Throughout this work, we explicitly define the prediction target as the \emph{seller-listed asking resale price} rather than settled transaction value or intrinsic fair-market value; accordingly, a calibrated 95\% prediction interval bounds plausible marketplace asking prices for comparable refurbished listings, mitigating mutual distrust.",
    r"\textbf{A buyer who cannot judge whether a quoted asking price is fair suspects overpricing, while a seller cannot easily defend a fair asking price.} \hl{Throughout this work, we explicitly define the prediction target as the} \emph{\hl{seller-listed asking resale price}} \hl{rather than settled transaction value or intrinsic fair-market value; accordingly, a calibrated 95\% prediction interval bounds plausible marketplace asking prices for comparable refurbished listings, mitigating mutual distrust.}"
)
sub(
    r"From a multi-agent systems perspective, decentralized refurbished marketplaces function as negotiation environments where bounded-rational buyer agents, heterogeneous seller agents, and automated pricing assistants interact under asymmetric condition information; calibrated intervals provide a shared trust signal that aligns pricing beliefs and reduces transaction friction.",
    r"\hl{From a multi-agent systems perspective, decentralized refurbished marketplaces function as negotiation environments where bounded-rational buyer agents, heterogeneous seller agents, and automated pricing assistants interact under asymmetric condition information; calibrated intervals provide a shared trust signal that aligns pricing beliefs and reduces transaction friction.}"
)
sub(
    r"to buyers, sellers, and platform agents (Figure~\ref{master}).",
    r"to buyers, sellers\hl{, and platform agents} (Figure~\ref{master})."
)
sub(
    r"\item [(i)] \textbf{Audited Multimodal RFP Dataset:} We curate \textbf{4,635 verified RFP pairs} (audited from 5,605 raw scraped records) across \textbf{12 categories}, pairing an image, description, and listed asking price to support category-aware calibration.",
    r"\item [(i)] \textbf{\hl{Audited Multimodal RFP Dataset:}} \hl{We curate} \textbf{\hl{4,635 verified RFP pairs}} \hl{(audited from 5,605 raw scraped records) across} \textbf{\hl{12 categories}}\hl{, pairing an image, description, and listed asking price to support category-aware calibration.}"
)
sub(
    r"\item [(ii)] \textbf{Token-Level Cross-Attention Fusion:} An 8-head bidirectional cross-attention module aligns $49$ spatially pooled ($16\times 16 \to 7\times 7$) CLIP ViT-L/14 visual patches with $32$ masked word tokens, outperforming unimodal, point conformal, concatenation conformal, and homogeneous 5-MLP ensembles.",
    r"\item [(ii)] \textbf{\hl{Token-Level Cross-Attention Fusion:}} \hl{An 8-head bidirectional cross-attention module aligns} \hlmath{49} \hl{spatially pooled (}\hlmath{16\times 16 \to 7\times 7}\hl{) CLIP ViT-L/14 visual patches with} \hlmath{32} \hl{masked word tokens, outperforming unimodal, point conformal, concatenation conformal, and homogeneous 5-MLP ensembles.}"
)
sub(
    r"\item [(iii)] \textbf{Bound-Ordered Tube Loss \& Ensemble-First Conformalization:} Positive Softplus ordering in category-standardized log-price space estimates both bounds in a single objective \cite{anand2026tube}, followed by ensemble-mean-first split-conformal calibration \cite{vovk2005algorithmic,angelopoulos2021gentle} on strictly disjoint $60:10:15:15$ splits plus normalized epistemic spread $\sigma_{model}$ \cite{lakshminarayanan2017simple}.",
    r"\item [(iii)] \textbf{\hl{Bound-Ordered Tube Loss \& Ensemble-First Conformalization:}} \hl{Positive Softplus ordering in category-standardized log-price space estimates both bounds in a single objective \cite{anand2026tube}, followed by ensemble-mean-first split-conformal calibration \cite{vovk2005algorithmic,angelopoulos2021gentle} on strictly disjoint} \hlmath{60:10:15:15} \hl{splits plus normalized epistemic spread} \hlmath{\sigma_{model}} \hl{\cite{lakshminarayanan2017simple}.}"
)
sub(
    r"\item [(iv)] \textbf{Comprehensive 12-Category Evaluation:} Across multimodal, unimodal, 5-split, and price-tier/noise stress tests using PICP, NMPIW, CWC \cite{khosravi2011lube}, and IS \cite{winkler1972decision}, RefurbTrust is the only multimodal method achieving $\ge 95\%$ coverage on all $12/12$ categories (mean PICP $= 0.9823$, mean CWC $= 1.0172$), while characterizing width-versus-IS trade-offs against matched ($1\times$) CQR \cite{romano2019conformalized}.",
    r"\item [(iv)] \textbf{\hl{Comprehensive 12-Category Evaluation:}} \hl{Across multimodal, unimodal, 5-split, and price-tier/noise stress tests using PICP, NMPIW, CWC \cite{khosravi2011lube}, and IS \cite{winkler1972decision}, RefurbTrust is the only multimodal method achieving} \hlmath{\ge 95\%} \hl{coverage on all} \hlmath{12/12} \hl{categories (mean PICP} \hlmath{= 0.9823}\hl{, mean CWC} \hlmath{= 1.0172}\hl{), while characterizing width-versus-IS trade-offs against matched (}\hlmath{1\times}\hl{) CQR \cite{romano2019conformalized}.}"
)

# 4. Section 2 (New third paragraph; use \texorpdfstring and close \hl before ~)
sub(
    "\\subsubsection*{Uncertainty-Aware Multimodal Regression and Prediction Intervals}\n"
    r"Prior uncertainty quantification research spans evidential regression, ensembled prediction-interval optimization, and distribution-free conformal calibration. Direct neural interval optimization with deep ensembles was pioneered by \citet{pearce2018high}, predating Tube Loss~\cite{anand2026tube}. In multimodal settings, \citet{ma2021trustworthy} estimate uncertainty via mixtures of Normal-Inverse Gamma distributions, while \citet{bose2024conformal} study conformal prediction for multimodal regression. For skewed or conditional distributions, \citet{sesia2021conformal} propose conformal histogram regression, and \citet{rossellini2024integrating} integrate epistemic uncertainty directly into conformalized quantile regression (CQR)~\cite{romano2019conformalized}. Rather than claiming a new conformal or ensembled interval primitive in isolation, \textbf{RefurbTrust} contributes an integrated multimodal asking-price system and audited 12-category benchmark uniting token-level CLIP cross-attention, ordered log-space Tube Loss, ensemble epistemic spread, and ensemble-first split-conformal guarantees.",
    "\\subsubsection*{\\texorpdfstring{\\hl{Uncertainty-Aware Multimodal Regression and Prediction Intervals}}{Uncertainty-Aware Multimodal Regression and Prediction Intervals}}\n"
    r"\hl{Prior uncertainty quantification research spans evidential regression, ensembled prediction-interval optimization, and distribution-free conformal calibration. Direct neural interval optimization with deep ensembles was pioneered by \citet{pearce2018high}, predating Tube Loss}~\hl{\cite{anand2026tube}. In multimodal settings, \citet{ma2021trustworthy} estimate uncertainty via mixtures of Normal-Inverse Gamma distributions, while \citet{bose2024conformal} study conformal prediction for multimodal regression. For skewed or conditional distributions, \citet{sesia2021conformal} propose conformal histogram regression, and \citet{rossellini2024integrating} integrate epistemic uncertainty directly into conformalized quantile regression (CQR)}~\hl{\cite{romano2019conformalized}. Rather than claiming a new conformal or ensembled interval primitive in isolation, \textbf{RefurbTrust} contributes an integrated multimodal asking-price system and audited 12-category benchmark uniting token-level CLIP cross-attention, ordered log-space Tube Loss, ensemble epistemic spread, and ensemble-first split-conformal guarantees.}"
)

# 5. Section 3 & Tables 1-2
sub(
    r"\subsection{Dataset Description} We compile an audited multimodal dataset of RFP listings from online marketplaces, pairing each listing's \textbf{product image}, \textbf{textual description}, and listed asking resale price (Figure~\ref{fig:qualitative_examples}). Strict quality auditing (removing $600$ missing image folders, $214$ invalid placeholder prices, $150$ duplicates, and $6$ corrupt/SVG files from $5{,}605$ raw scraped records) yields \textbf{4,635 verified RFP pairs} across \textbf{12 categories}, with the sparse standalone \textit{Games} subset ($12$ raw listings) merged into \textit{Games \& Entertainment} ($488$ verified pairs) so every category satisfies $n_{\text{cal}} \ge 28$ for finite-sample 95\% calibration. Natural marketplace imbalance spans from laptops ($781$) and mobiles ($583$) down to cars ($203$) and cycles ($189$), making category-wise calibration essential.",
    r"\subsection{Dataset Description} We compile an \hl{audited} multimodal dataset of RFP listings from online marketplaces, pairing each listing's \textbf{product image}, \textbf{textual description}, and \hl{listed asking resale price} (Figure~\ref{fig:qualitative_examples}). \hl{Strict quality auditing (removing} \hlmath{600} \hl{missing image folders,} \hlmath{214} \hl{invalid placeholder prices,} \hlmath{150} \hl{duplicates, and} \hlmath{6} \hl{corrupt/SVG files from} \hlmath{5{,}605} \hl{raw scraped records) yields} \textbf{\hl{4,635 verified RFP pairs}} \hl{across} \textbf{\hl{12 categories}}\hl{, with the sparse standalone \textit{Games} subset (}\hlmath{12} \hl{raw listings) merged into} \textit{\hl{Games \& Entertainment}} \hl{(}\hlmath{488} \hl{verified pairs) so every category satisfies} \hlmath{n_{\text{cal}} \ge 28} \hl{for finite-sample 95\% calibration.} Natural marketplace imbalance spans from laptops (\hlmath{781}) and mobiles (\hlmath{583}) down to cars (\hlmath{203}) and cycles (\hlmath{189}), making category-wise calibration essential."
)

cap_sub(
    r"Statistics of the collected refurbished product dataset (clean verified pairs; all prices in INR). Columns report per-category Median price and exact $60:10:15:15$ splits.",
    r"Statistics of the collected refurbished product dataset (\hl{clean verified pairs}; all prices in INR). \hl{Columns report per-category Median price and exact} \hlmath{60:10:15:15} \hl{splits.}"
)
sub(
    r"\textbf{Split (Tr/Va/Cal/Te)} & \textbf{Status / Audit Note}",
    r"\hlb{\textbf{Split (Tr/Va/Cal/Te)}} & \hlb{\textbf{Status / Audit Note}}"
)

for cat_row in [
    "Bikes & 269", "Books & 286", "Cars & 203", "Cycle & 189",
    "Flat & 326", "Fridges & 398", "Game Ent. & 488", "Laptop & 781",
    "Mobiles & 583", "Printer & 246", "TV & 432", "WM & 434",
    r"\textbf{Total} & \textbf{4,635 (12)}"
]:
    sub("\n" + cat_row, "\n\\rowcolor{yellow!35} " + cat_row)

sub(
    r"Raw asking prices exhibit severe right skewness and cross-category scale disparity, spanning from INR~$39$ (Books) to INR~$150{,}000\text{K}$ (Flat) in Table~\ref{tab:dataset_statistics}, with high standard deviations relative to medians across electronics and vehicles due to heterogeneous condition and brand specifications. Transforming prices to $\log(y)$ (Table~\ref{tab:price_stats_log}, reporting true empirical sample means $\frac{1}{N_c}\sum_i \log(y_i)$ and standard deviations) compresses extreme tails into consistent log-standard deviations ($0.57$--$1.42$), stabilizing neural interval optimization.",
    r"\hl{Raw asking prices exhibit severe right skewness and cross-category scale disparity, spanning from INR}~\hlmath{39} \hl{(Books) to INR}~\hlmath{150{,}000\text{K}} \hl{(Flat) in Table}~\hl{\ref{tab:dataset_statistics}, with high standard deviations relative to medians across electronics and vehicles due to heterogeneous condition and brand specifications. Transforming prices to} \hlmath{\log(y)} \hl{(Table}~\hl{\ref{tab:price_stats_log}, reporting true empirical sample means} \hlmath{\frac{1}{N_c}\sum_i \log(y_i)} \hl{and standard deviations) compresses extreme tails into consistent log-standard deviations (}\hlmath{0.57}\hlb{--}\hlmath{1.42}\hl{), stabilizing neural interval optimization.}"
)

cap_sub(
    r"Empirical raw mean price and true sample mean/std.\ dev.\ of $\log(y)$ across all 12 verified categories.",
    r"\hl{Empirical raw mean price and true sample mean/std.}\ \hl{dev.}\ \hl{of} \hlmath{\log(y)} \hl{across all 12 verified categories.}"
)

for row_p in [
    "Bikes & 107,792", "Books & 1,327", "Cars & 1,104,141", "Cycle & 8,482",
    "Flat & 8,195,389", "Fridges & 12,102", "Game Ent. & 16,818", "Laptop & 30,662",
    "Mobiles & 27,580", "Printer & 13,284", "TV & 15,903", "WM & 8,649"
]:
    sub("\n" + row_p, "\n\\rowcolor{yellow!35} " + row_p)

# 6. Section 4 & Figure 2 & Eqs (1)-(10)
sub(
    "seller-written description, and the ground-truth listed asking resale price\n"
    r"$y_i \in \mathbb{R}^+$. Within each category $c$, we standardize log-transformed prices using training-split statistics $(\hat{\mu}_c, \hat{\sigma}_c)$ via $z_i = (\log y_i - \hat{\mu}_c)/\hat{\sigma}_c$. The task is to learn a pair of functions" + "\n"
    r"$(\mu_1, \mu_2)$ whose post-calibrated INR interval $[\hat{y}_i^l, \hat{y}_i^u]$ with $\hat{y}_i^l \le \hat{y}_i^u$ contains",
    "seller-written description, and the ground-truth \\hl{listed asking} resale price\n"
    r"$y_i \in \mathbb{R}^+$. \hl{Within each category} \hlmath{c}\hl{, we standardize log-transformed prices using training-split statistics} \hlmath{(\hat{\mu}_c, \hat{\sigma}_c)} \hl{via} \hlmath{z_i =} \hlmath{(\log y_i - \hat{\mu}_c)/\hat{\sigma}_c}\hl{.} The task is to learn a pair of functions" + "\n"
    r"$(\mu_1, \mu_2)$ whose \hl{post-calibrated INR} interval \hlmath{[\hat{y}_i^l, \hat{y}_i^u]} \hl{with} \hlmath{\hat{y}_i^l \le \hat{y}_i^u} contains"
)

sub(
    r"\paragraph{Multimodal~Token-Level Cross-Attention Fusion.}",
    r"\paragraph{\texorpdfstring{\hl{Multimodal}~\hl{Token-Level Cross-Attention Fusion}}{Multimodal~Token-Level Cross-Attention Fusion}.}"
)
sub(
    r"Rather than discarding fine-grained spatial and lexical structure, we extract the $16\times 16 = 256$ spatial patch tokens from CLIP ViT-L/14's penultimate visual grid (projected to $768$-D and reshaped to $16\times 16$), apply $7\times 7$ adaptive average pooling to obtain $L_v = 49$ regional visual tokens $V_i \in \mathbb{R}^{49 \times 768}$, and extract $L_t = 32$ text word tokens $T_i \in \mathbb{R}^{32 \times 768}$ accompanied by a binary padding mask $M_i \in \{0,1\}^{32}$, alongside $L_2$-normalized global embeddings $\mathbf{e}_i = [\mathbf{e}_i^{img} \,\|\, \mathbf{e}_i^{txt}] \in \mathbb{R}^{1536}$ for the MLP ensemble heads.",
    r"\hl{Rather than discarding fine-grained spatial and lexical structure, we extract the} \hlmath{16\times 16 = 256} \hl{spatial patch tokens from CLIP ViT-L/14's penultimate visual grid (projected to} \hlmath{768}\hl{-D and reshaped to} \hlmath{16\times 16}\hl{), apply} \hlmath{7\times 7} \hl{adaptive average pooling to obtain} \hlmath{L_v = 49} \hl{regional visual tokens} \hlmath{V_i \in \mathbb{R}^{49 \times 768}}\hl{, and extract} \hlmath{L_t = 32} \hl{text word tokens} \hlmath{T_i \in \mathbb{R}^{32 \times 768}} \hl{accompanied by a binary padding mask} \hlmath{M_i \in \{0,1\}^{32}}\hl{, alongside} \hlmath{L_2}\hl{-normalized global embeddings} \hlmath{\mathbf{e}_i =} \hlmath{[\mathbf{e}_i^{img} \,\|\, \mathbf{e}_i^{txt}]} \hlmath{\in \mathbb{R}^{1536}} \hl{for the MLP ensemble heads.}"
)
cap_sub(
    r"\textbf{RefurbTrust} multi-token cross-attention and ensemble-first split-conformal pipeline ($7\times 7$ pooled $49\times 768$ visual patches, $32\times 768$ word tokens, Softplus-ordered bounds, $60:10:15:15$ split, and ensemble-mean-first conformal calibration).",
    r"\textbf{RefurbTrust} \hl{multi-token cross-attention and ensemble-first split-conformal pipeline (}\hlmath{7\times 7} \hl{pooled} \hlmath{49\times 768} \hl{visual patches,} \hlmath{32\times 768} \hl{word tokens, Softplus-ordered bounds,} \hlmath{60:10:15:15} \hl{split, and ensemble-mean-first conformal calibration).}"
)

sub(
    "To enable genuine query-dependent cross-modal alignment over token sequences rather than length-one vectors, we first apply layer normalization $\\tilde{V}_i = \\mathrm{LN}_v(V_i)$ and $\\tilde{T}_i = \\mathrm{LN}_t(T_i)$ and compute $8$-head ($d_k = 96$) bidirectional cross-attention with dropout ($p=0.2$):\n"
    "\\begin{equation}\\small\n"
    "A^{img \\to txt}_{i} = \\operatorname{MHA}_{v \\to t}\\!\\left(\\tilde{V}_i,\\, \\tilde{T}_i,\\, \\tilde{T}_i;\\, M_i\\right) \\in \\mathbb{R}^{49 \\times 768},\n"
    "\\label{eq:attn1}\n"
    "\\end{equation}\n"
    "\\begin{equation}\\small\n"
    "A^{txt \\to img}_{i} = \\operatorname{MHA}_{t \\to v}\\!\\left(\\tilde{T}_i,\\, \\tilde{V}_i,\\, \\tilde{V}_i\\right) \\in \\mathbb{R}^{32 \\times 768},\n"
    "\\label{eq:attn2}\n"
    "\\end{equation}\n"
    "where $\\operatorname{MHA}_{v \\to t}$ masks padded text tokens ($M_{i,t}=0$ assigned $-\\infty$ pre-softmax). Residual connections add each cross-attended sequence back to its normalized source tokens, followed by projection blocks ($\\mathrm{Linear}(768 \\to 512) + \\mathrm{LayerNorm} + \\mathrm{GELU}$), spatial averaging over the $49$ patches ($\\mathbf{p}_i^v = \\frac{1}{49}\\sum_{v=1}^{49}\\mathbf{z}_{i,v}^v$), and masked mean pooling over active word tokens ($\\mathbf{p}_i^t = \\frac{\\sum_{t=1}^{32} M_{i,t} \\mathbf{z}_{i,t}^t}{\\max(1,\\sum_{t=1}^{32} M_{i,t})}$). Concatenating $\\mathbf{p}_i^v$ and $\\mathbf{p}_i^t$ into $\\mathbb{R}^{1024}$ and projecting through a fusion MLP ($1024 \\to 512 \\to 128$ with LayerNorm, GELU, and Dropout) produces the fused multimodal representation\n"
    "\\begin{equation}\n"
    "h_i^{attn} = \\text{FFN}_{\\text{fus}}\\big(\\left[\\mathbf{p}_i^v \\,\\|\\, \\mathbf{p}_i^t\\right]\\big) \\in \\mathbb{R}^{128}.\n"
    "\\label{eq:fusion}\n"
    "\\end{equation}",
    "\\hl{To enable genuine query-dependent cross-modal alignment over token sequences rather than length-one vectors, we first apply layer normalization} \\hlmath{\\tilde{V}_i = \\mathrm{LN}_v(V_i)} \\hl{and} \\hlmath{\\tilde{T}_i = \\mathrm{LN}_t(T_i)} \\hl{and compute} \\hlmath{8}\\hl{-head (}\\hlmath{d_k = 96}\\hl{) bidirectional cross-attention with dropout (}\\hlmath{p=0.2}\\hl{):}\n"
    "\\begin{equation}\\small\n"
    "\\setlength{\\fboxsep}{1.5pt}\\colorbox{yellow!50}{$\\displaystyle A^{img \\to txt}_{i} = \\operatorname{MHA}_{v \\to t}\\!\\left(\\tilde{V}_i,\\, \\tilde{T}_i,\\, \\tilde{T}_i;\\, M_i\\right) \\in \\mathbb{R}^{49 \\times 768}$},\n"
    "\\label{eq:attn1}\n"
    "\\end{equation}\n"
    "\\begin{equation}\\small\n"
    "\\setlength{\\fboxsep}{1.5pt}\\colorbox{yellow!50}{$\\displaystyle A^{txt \\to img}_{i} = \\operatorname{MHA}_{t \\to v}\\!\\left(\\tilde{T}_i,\\, \\tilde{V}_i,\\, \\tilde{V}_i\\right) \\in \\mathbb{R}^{32 \\times 768}$},\n"
    "\\label{eq:attn2}\n"
    "\\end{equation}\n"
    "\\hl{where} \\hlmath{\\operatorname{MHA}_{v \\to t}} \\hl{masks padded text tokens (}\\hlmath{M_{i,t}=0} \\hl{assigned} \\hlmath{-\\infty} \\hl{pre-softmax). Residual connections add each cross-attended sequence back to its normalized source tokens, followed by projection blocks (}\\hlmath{\\mathrm{Linear}(768 \\to 512)} \\hlmath{+} \\hlmath{\\mathrm{LayerNorm}} \\hlmath{+} \\hlmath{\\mathrm{GELU}}\\hl{), spatial averaging over the} \\hlmath{49} \\hl{patches (}\\hlmath{\\mathbf{p}_i^v =} \\hlmath{\\frac{1}{49}\\sum_{v=1}^{49}\\mathbf{z}_{i,v}^v}\\hl{), and masked mean pooling over active word tokens (}\\hlmath{\\mathbf{p}_i^t =} \\hlmath{\\frac{\\sum_{t=1}^{32} M_{i,t} \\mathbf{z}_{i,t}^t}{\\max(1,\\sum_{t=1}^{32} M_{i,t})}}\\hl{). Concatenating} \\hlmath{\\mathbf{p}_i^v} \\hl{and} \\hlmath{\\mathbf{p}_i^t} \\hl{into} \\hlmath{\\mathbb{R}^{1024}} \\hl{and projecting through a fusion MLP (}\\hlmath{1024 \\to 512 \\to 128} \\hl{with LayerNorm, GELU, and Dropout) produces the fused multimodal representation}\n"
    "\\begin{equation}\n"
    "\\setlength{\\fboxsep}{1.5pt}\\colorbox{yellow!50}{$\\displaystyle h_i^{attn} = \\text{FFN}_{\\text{fus}}\\big(\\left[\\mathbf{p}_i^v \\,\\|\\, \\mathbf{p}_i^t\\right]\\big) \\in \\mathbb{R}^{128}$}.\n"
    "\\label{eq:fusion}\n"
    "\\end{equation}"
)

sub(
    "\\paragraph{Bound-Ordered Tube Loss uncertainty framework.}\n"
    "Each prediction head produces strictly ordered lower and upper log-standardized bounds\n"
    "$\\tilde{\\mu}_1^j(x_i) = b_i^j$ and $\\tilde{\\mu}_2^j(x_i) = b_i^j + \\operatorname{Softplus}(w_i^j) + 10^{-4}$ from two linear output heads ($b_i^j, w_i^j \\in \\mathbb{R}$), guaranteeing $\\tilde{\\mu}_1^j < \\tilde{\\mu}_2^j$ and preventing quantile crossing prior to conformal scoring. The network is trained by back-propagating the Tube loss \\cite{anand2026tube} error on $z_i = (\\log y_i - \\hat{\\mu}_c)/\\hat{\\sigma}_c$ with $1-\\alpha =0.95$, that is given by\n"
    "\\begin{eqnarray}\n"
    "L(\\theta_j) = \\frac{1}{N}\\sum_{i=1}^{N}\n"
    "L^{r}_{1-\\alpha}\\big(z_i-\\tilde{\\mu}_1^j(x_i),\\, z_i-\\tilde{\\mu}_2^j(x_i)\\big) \\nonumber \\\\\n"
    "+ \\frac{\\delta}{N}\\sum_{i=1}^{N}\n"
    "\\big(\\tilde{\\mu}_2^j(x_i) - \\tilde{\\mu}_1^j(x_i)\\big)\n"
    "\\label{eq:tube_total}\n"
    "\\end{eqnarray}",
    "\\paragraph{\\texorpdfstring{\\hl{Bound-Ordered} Tube Loss uncertainty framework}{Bound-Ordered Tube Loss uncertainty framework}.}\n"
    "\\hl{Each prediction head produces strictly ordered lower and upper log-standardized bounds}\n"
    "\\hlmath{\\tilde{\\mu}_1^j(x_i) = b_i^j} \\hl{and} \\hlmath{\\tilde{\\mu}_2^j(x_i) =} \\hlmath{b_i^j + \\operatorname{Softplus}(w_i^j)} \\hlmath{+ 10^{-4}} \\hl{from two linear output heads (}\\hlmath{b_i^j, w_i^j \\in \\mathbb{R}}\\hl{), guaranteeing} \\hlmath{\\tilde{\\mu}_1^j < \\tilde{\\mu}_2^j} \\hl{and preventing quantile crossing prior to conformal scoring.} The network is trained by back-propagating the Tube loss \\cite{anand2026tube} error \\hl{on} \\hlmath{z_i =} \\hlmath{(\\log y_i - \\hat{\\mu}_c)/\\hat{\\sigma}_c} with $1-\\alpha =0.95$, that is given by\n"
    "\\begin{eqnarray}\n"
    "L(\\hlmath{\\theta_j}) = \\frac{1}{N}\\sum_{i=1}^{N}\n"
    "L^{r}_{1-\\alpha}\\big(\\hlmath{z_i-\\tilde{\\mu}_1^j(x_i),\\, z_i-\\tilde{\\mu}_2^j(x_i)}\\big) \\nonumber \\\\\n"
    "+ \\frac{\\delta}{N}\\sum_{i=1}^{N}\n"
    "\\big(\\hlmath{\\tilde{\\mu}_2^j(x_i) - \\tilde{\\mu}_1^j(x_i)}\\big)\n"
    "\\label{eq:tube_total}\n"
    "\\end{eqnarray}"
)

sub(
    r"The Tube Loss in \eqref{eq:tube_total} involves two parameters: the shift parameter $r = 0.5$ and the width penalty $\delta$. To eliminate validation-to-calibration label leakage and ensure uniform training across all 12 categories (including small categories such as Cycle), we fix $\delta = 0.00$ and $r = 0.5$ across all runs over a fixed $15$-epoch schedule: the $10\%$ validation split $\mathcal{D}_{val}$ is held out strictly independently to verify this fixed hyperparameter regime without epoch-by-epoch early stopping or any exposure to the $15\%$ conformal calibration split $\mathcal{D}_{cal}$ (preliminary validation runs with $\delta > 0$ degraded small-sample categories).",
    r"The Tube Loss in \eqref{eq:tube_total} involves two parameters: the shift parameter $r = 0.5$ and the width penalty $\delta$. \hl{To eliminate validation-to-calibration label leakage and ensure uniform training across all 12 categories (including small categories such as Cycle), we fix} \hlmath{\delta = 0.00} \hl{and} \hlmath{r = 0.5} \hl{across all runs over a fixed} \hlmath{15}\hl{-epoch schedule: the} \hlmath{10\%} \hl{validation split} \hlmath{\mathcal{D}_{val}} \hl{is held out strictly independently to verify this fixed hyperparameter regime without epoch-by-epoch early stopping or any exposure to the} \hlmath{15\%} \hl{conformal calibration split} \hlmath{\mathcal{D}_{cal}} \hl{(preliminary validation runs with} \hlmath{\delta > 0} \hl{degraded small-sample categories).}"
)

sub(
    r"To ensure a fair, controlled comparison, our CQR baseline employs the \emph{exact same} shared five-head neural architecture with dual Softplus-ordered outputs ($1\times$ parameter parity), changing only the training objective from Tube Loss \eqref{eq:tube_total} to summed pinball losses at quantiles $\alpha/2$ and $1-\alpha/2$.",
    r"\hl{To ensure a fair, controlled comparison, our CQR baseline employs the} \emph{\hl{exact same}} \hl{shared five-head neural architecture with dual Softplus-ordered outputs (}\hlmath{1\times} \hl{parameter parity), changing only the training objective from Tube Loss \eqref{eq:tube_total} to summed pinball losses at quantiles} \hlmath{\alpha/2} \hl{and} \hlmath{1-\alpha/2}\hl{.}"
)

sub(
    "\\paragraph{Ensemble-First Post-Hoc Split-Conformal Calibration.}\n"
    "Both quantile and Tube Loss objectives provide only asymptotic coverage guarantees. To obtain distribution-free finite-sample coverage guarantees, we combine a five-member deep ensemble ($4$ pooled-feature MLPs initialized with seeds $42$--$45$ on $\\mathbf{e}_i \\in \\mathbb{R}^{1536}$ plus $1$ token-level cross-attention head with seed $46$ on $(V_i, T_i, M_i)$) and enforce ensemble averaging \\emph{strictly before} conformalization. Each head $j \\in \\{1,\\dots,M\\}$ ($M=5$) maps its log-standardized predictions back to INR space via $\\hat{y}_{k,i}^{(j)} = \\exp\\big(\\tilde{\\mu}_k^j(x_i)\\hat{\\sigma}_c + \\hat{\\mu}_c\\big)$ ($k \\in \\{1,2\\}$). The raw ensemble interval bounds are averaged first:\n"
    "\\begin{equation}\n"
    "\\bar{y}_k(x) = \\frac{1}{M}\\sum_{j=1}^{M} \\hat{y}_k^{(j)}(x), \\qquad k \\in \\{1, 2\\}.\n"
    "\\label{eq:ensemble_mean}\n"
    "\\end{equation}\n"
    "Next, using a strictly untouched, exchangeable calibration split $\\mathcal{D}_{cal} = \\{(x_k, y_k)\\}_{k=1}^{n}$ ($n \\ge 28$ for all 12 categories, guaranteeing $\\lceil (1-\\alpha)(n+1) \\rceil \\le n$), we compute a single ensemble-level non-conformity score \\cite{vovk2005algorithmic,romano2019conformalized}:\n"
    "\\begin{equation}\n"
    "E_k = \\max\\big(\\bar{y}_1(x_k) - y_k,\\; y_k - \\bar{y}_2(x_k)\\big),\n"
    "\\label{eq:conformity}\n"
    "\\end{equation}\n"
    "and extract the finite-sample conformal quantile:\n"
    "\\begin{equation}\n"
    "\\hat{Q}_{ens} = \\operatorname{Quantile}\\!\\left(\\{E_k\\}_{k=1}^{n};\\;\n"
    "\\frac{\\lceil (1-\\alpha)(n+1) \\rceil}{n}\\right).\n"
    "\\label{eq:conformal_quantile}\n"
    "\\end{equation}\n"
    "At test time, the final calibrated prediction interval is formed via a single additive adjustment with a non-negativity price floor:\n"
    "\\begin{equation}\n"
    "\\big[\\hat{y}^l(x),\\ \\hat{y}^u(x)\\big] =\n"
    "\\big[\\max\\big(0,\\, \\bar{y}_1(x) - \\hat{Q}_{ens}\\big),\\ \\ \\bar{y}_2(x) + \\hat{Q}_{ens}\\big],\n"
    "\\label{eq:cqr_interval}\n"
    "\\end{equation}\n"
    "guaranteeing marginal finite-sample coverage $\\mathbb{P}(y_{test} \\in [\\hat{y}^l, \\hat{y}^u]) \\ge 1-\\alpha$ under exchangeability.",
    "\\paragraph{\\texorpdfstring{\\hl{Ensemble-First Post-Hoc Split-Conformal Calibration}}{Ensemble-First Post-Hoc Split-Conformal Calibration}.}\n"
    "Both quantile and Tube Loss objectives provide only asymptotic coverage guarantees. To obtain distribution-free finite-sample coverage guarantees, \\hl{we combine a five-member deep ensemble (}\\hlmath{4} \\hl{pooled-feature MLPs initialized with seeds} \\hlmath{42}\\hlb{--}\\hlmath{45} \\hl{on} \\hlmath{\\mathbf{e}_i \\in \\mathbb{R}^{1536}} \\hl{plus} \\hlmath{1} \\hl{token-level cross-attention head with seed} \\hlmath{46} \\hl{on} \\hlmath{(V_i, T_i, M_i)}\\hl{) and enforce ensemble averaging} \\emph{\\hl{strictly before}} \\hl{conformalization. Each head} \\hlmath{j \\in \\{1,\\dots,M\\}} \\hl{(}\\hlmath{M=5}\\hl{) maps its log-standardized predictions back to INR space via} \\hlmath{\\hat{y}_{k,i}^{(j)} =} \\hlmath{\\exp\\big(\\tilde{\\mu}_k^j(x_i)\\hat{\\sigma}_c} \\hlmath{+ \\hat{\\mu}_c\\big)} \\hl{(}\\hlmath{k \\in \\{1,2\\}}\\hl{). The raw ensemble interval bounds are averaged first:}\n"
    "\\begin{equation}\n"
    "\\setlength{\\fboxsep}{1.5pt}\\colorbox{yellow!50}{$\\displaystyle \\bar{y}_k(x) = \\frac{1}{M}\\sum_{j=1}^{M} \\hat{y}_k^{(j)}(x), \\qquad k \\in \\{1, 2\\}$}.\n"
    "\\label{eq:ensemble_mean}\n"
    "\\end{equation}\n"
    "\\hl{Next, using a strictly untouched, exchangeable calibration split} \\hlmath{\\mathcal{D}_{cal} =} \\hlmath{\\{(x_k, y_k)\\}_{k=1}^{n}} \\hl{(}\\hlmath{n \\ge 28} \\hl{for all 12 categories, guaranteeing} \\hlmath{\\lceil (1-\\alpha)(n+1) \\rceil} \\hlmath{\\le n}\\hl{), we compute a single ensemble-level non-conformity score \\cite{vovk2005algorithmic,romano2019conformalized}:}\n"
    "\\begin{equation}\n"
    "\\setlength{\\fboxsep}{1.5pt}\\colorbox{yellow!50}{$\\displaystyle E_k = \\max\\big(\\bar{y}_1(x_k) - y_k,\\; y_k - \\bar{y}_2(x_k)\\big)$},\n"
    "\\label{eq:conformity}\n"
    "\\end{equation}\n"
    "and extract the finite-sample conformal quantile:\n"
    "\\begin{equation}\n"
    "\\setlength{\\fboxsep}{1.5pt}\\colorbox{yellow!50}{$\\displaystyle \\hat{Q}_{ens} = \\operatorname{Quantile}\\!\\left(\\{E_k\\}_{k=1}^{n};\\;\n"
    "\\frac{\\lceil (1-\\alpha)(n+1) \\rceil}{n}\\right)$}.\n"
    "\\label{eq:conformal_quantile}\n"
    "\\end{equation}\n"
    "\\hl{At test time, the final calibrated prediction interval is formed via a single additive adjustment with a non-negativity price floor:}\n"
    "\\begin{equation}\n"
    "\\setlength{\\fboxsep}{1.5pt}\\colorbox{yellow!50}{$\\displaystyle \\big[\\hat{y}^l(x),\\ \\hat{y}^u(x)\\big] =\n"
    "\\big[\\max\\big(0,\\, \\bar{y}_1(x) - \\hat{Q}_{ens}\\big),\\ \\ \\bar{y}_2(x) + \\hat{Q}_{ens}\\big]$},\n"
    "\\label{eq:cqr_interval}\n"
    "\\end{equation}\n"
    "\\hl{guaranteeing marginal finite-sample coverage} \\hlmath{\\mathbb{P}(y_{test} \\in [\\hat{y}^l, \\hat{y}^u])} \\hlmath{\\ge 1-\\alpha} \\hl{under exchangeability.}"
)

sub(
    "\\paragraph{Normalized Epistemic Uncertainty Quantification.}\n"
    "Following \\cite{lakshminarayanan2017simple}, we decouple \\emph{epistemic} uncertainty from the calibrated interval by measuring inter-member disagreement across the $M=5$ structurally heterogeneous heads over $T$ test points. To ensure direct comparability across categories of varying test size $T$, we compute the sample-averaged epistemic standard deviation in INR:\n"
    "\\begin{equation}\\small\n"
    "\\sigma_{model} = \\frac{1}{T}\\sum_{i=1}^{T}\n"
    "\\sqrt{\\frac{1}{2}\\Big(\\operatorname{Var}_j\\big(\\hat{y}_{1,i}^{(j)}\\big) + \\operatorname{Var}_j\\big(\\hat{y}_{2,i}^{(j)}\\big)\\Big)},\n"
    "\\label{eq:epistemic}\n"
    "\\end{equation}\n"
    "where $\\operatorname{Var}_j(\\cdot)$ uses Bessel correction $\\frac{1}{M-1}$, making $\\sigma_{model}$ directly comparable across categories of different test sizes $T$.",
    "\\paragraph{\\texorpdfstring{\\hl{Normalized} Epistemic Uncertainty Quantification}{Normalized Epistemic Uncertainty Quantification}.}\n"
    "Following \\cite{lakshminarayanan2017simple}, we decouple \\emph{epistemic} uncertainty from the calibrated interval by measuring inter-member disagreement across the $M=5$ structurally heterogeneous heads over $T$ test points. \\hl{To ensure direct comparability across categories of varying test size} \\hlmath{T}\\hl{, we compute the sample-averaged epistemic standard deviation in INR:}\n"
    "\\begin{equation}\\small\n"
    "\\setlength{\\fboxsep}{1.5pt}\\colorbox{yellow!50}{$\\displaystyle \\sigma_{model} = \\frac{1}{T}\\sum_{i=1}^{T}\n"
    "\\sqrt{\\frac{1}{2}\\Big(\\operatorname{Var}_j\\big(\\hat{y}_{1,i}^{(j)}\\big) + \\operatorname{Var}_j\\big(\\hat{y}_{2,i}^{(j)}\\big)\\Big)}$},\n"
    "\\label{eq:epistemic}\n"
    "\\end{equation}\n"
    "\\hl{where} \\hlmath{\\operatorname{Var}_j(\\cdot)} \\hl{uses Bessel correction} \\hlmath{\\frac{1}{M-1}}\\hl{, making} \\hlmath{\\sigma_{model}} \\hl{directly comparable across categories of different test sizes} \\hlmath{T}\\hl{.}"
)

# 7. Table 3 & Section 5.1-5.4
cap_sub(
    r"Uncertainty estimation performance for multimodal (Image+Text), Text-only, and Image-only models using Tube Loss + Conformal (TL+CR) and parameter-matched Conformal Quantile Regression (CQR). Normalized Prediction Interval Mean Width (NMPIW) is dimensionless; CWC and Interval Score (IS, in INR) alongside exact test coverage fractions (Cov = $N_{\text{cov}}/N_{\text{test}}$) are reported. Abbreviations: WM = Washing Machine; TV = Television; Game Ent. = Game Entertainment.",
    r"Uncertainty estimation performance for multimodal (Image+Text), Text-only, and Image-only models using Tube Loss + Conformal (TL+CR) and \hl{parameter-matched} Conformal Quantile Regression (CQR). Normalized Prediction Interval Mean Width (NMPIW) is \hl{dimensionless; CWC and Interval Score (IS, in INR) alongside exact test coverage fractions (Cov} \hlmath{= N_{\text{cov}}/N_{\text{test}}}\hl{) are reported.} Abbreviations: WM = Washing Machine; TV = Television; Game Ent. = Game Entertainment."
)

for row_t3 in [
    r"\textbf{Bikes} & TL+CR", " & CQR & 40/41",
    r"\textbf{Books} & TL+CR", " & CQR & 42/42",
    r"\textbf{Cars} & TL+CR", " & CQR & 31/31",
    r"\textbf{Cycle} & TL+CR", " & CQR & 27/29",
    r"\textbf{Flat} & TL+CR", " & CQR & 45/48",
    r"\textbf{Fridges} & TL+CR", " & CQR & 58/59",
    r"\textbf{Game Ent.} & TL+CR", " & CQR & 72/73",
    r"\textbf{Laptop} & TL+CR", " & CQR & 113/117",
    r"\textbf{Mobiles} & TL+CR", " & CQR & 82/88",
    r"\textbf{Printer} & TL+CR", " & CQR & 36/36",
    r"\textbf{TV} & TL+CR", " & CQR & 64/65",
    r"\textbf{WM} & TL+CR", " & CQR & 66/66",
    r"\textbf{Mean ($\ge$0.95)} & \textbf{TL+CR}", r" & \textbf{CQR} & 676/695"
]:
    sub("\n" + row_t3, "\n\\rowcolor{yellow!35} " + row_t3)

sub(
    r"\subsection{Data Splitting Strategy} We split the collected dataset into strictly disjoint training, validation, conformal calibration, and test partitions using a $60:10:15:15$ stratified ratio for each product category (yielding $2{,}782 / 464 / 694 / 695$ total samples, with every calibration split $\mathcal{D}_{cal}$ satisfying $n \ge 28$ so $\lceil 0.95(n+1) \rceil \le n$ always holds cleanly; $\mathcal{D}_{val}$ verifies fixed hyperparameters without epoch-wise checkpoint selection or overlap with $\mathcal{D}_{cal}$).",
    r"\subsection{Data Splitting Strategy} We split the collected dataset into \hl{strictly disjoint training, validation, conformal calibration, and test partitions using a} \hlmath{60:10:15:15} \hl{stratified ratio} for each product category \hl{(yielding} \hlmath{2{,}782 / 464 / 694 / 695} \hl{total samples, with every calibration split} \hlmath{\mathcal{D}_{cal}} \hl{satisfying} \hlmath{n \ge 28} \hl{so} \hlmath{\lceil 0.95(n+1) \rceil \le n} \hl{always holds cleanly;} \hlmath{\mathcal{D}_{val}} \hl{verifies fixed hyperparameters without epoch-wise checkpoint selection or overlap with} \hlmath{\mathcal{D}_{cal}}\hl{).}"
)

sub(
    r"\subsection{Evaluation Metrics} We evaluate intervals with four standard metrics:",
    r"\subsection{Evaluation Metrics} We evaluate intervals with \hl{four} standard metrics:"
)
sub(
    r"\textbf{CWC} (additive variant adapted from \cite{khosravi2011lube}) $= \mathrm{NMPIW} + \gamma \exp(-\eta(\mathrm{PICP} - (1-\alpha)))$ with $\gamma = \mathbb{I}[\mathrm{PICP} < 1-\alpha]$ and $\eta = 50$ applies an additive under-coverage penalty independent of small $\mathrm{NMPIW}$ (reducing to $\mathrm{NMPIW}$ when $\mathrm{PICP} \ge 0.95$; lower is better; standard multiplicative CWC yields the identical method ranking, $1.0172$ for RefurbTrust vs.\ $1.0677$--$2.9977$ across baselines).",
    r"\textbf{CWC} \hl{(additive variant adapted from \cite{khosravi2011lube})} \hlmath{= \mathrm{NMPIW}} \hlmath{+} \hlmath{\gamma \exp(-\eta(\mathrm{PICP}} \hlmath{- (1-\alpha)))} with \hlmath{\gamma =} \hlmath{\mathbb{I}[\mathrm{PICP} < 1-\alpha]} and \hlmath{\eta = 50} \hl{applies an additive under-coverage penalty independent of small} \hlmath{\mathrm{NMPIW}} \hl{(reducing to} \hlmath{\mathrm{NMPIW}} \hl{when} \hlmath{\mathrm{PICP} \ge 0.95}\hl{; lower is better; standard multiplicative CWC yields the identical method ranking,} \hlmath{1.0172} \hl{for RefurbTrust vs.}\ \hlmath{1.0677}\hlb{--}\hlmath{2.9977} \hl{across baselines)}."
)

sub(
    r"to obtain spatial patch tokens $V_i \in \mathbb{R}^{49\times 768}$, masked word tokens $T_i \in \mathbb{R}^{32\times 768}$, and global pooled embeddings $\mathbf{e}_i \in \mathbb{R}^{1536}$, ensuring stable representation learning and reducing the risk of overfitting. All model parameters outside the CLIP backbone---namely the token-level cross-attention fusion module ($6{,}109{,}058$ parameters) and the four pooled MLP heads ($853{,}890$ parameters each)---are trained from scratch per category with AdamW ($15$ epochs per head, learning rate $10^{-3}$ / batch size $32$ for MLPs and $5\times 10^{-4}$ / batch size $16$ for cross-attention, weight decay $10^{-4}$) by back-propagating the Tube loss error (quantile loss for the parameter-matched CQR ablation, with $\delta = 0.00$ and $r = 0.5$). Dropout ($p=0.2$) and layer normalization are applied throughout the fusion and prediction-head layers to stabilize training and limit overfitting. Each product category is trained independently. For the primary (multimodal) configuration, this means 12 categories $\times$ 2 objectives $\times$ 5 heads $= 120$ neural networks trained in total; point-regression conformal ($853{,}761$ params) and pinball-trained concatenation conformal ($853{,}890$ params) use matched single-head MLPs, the 5-MLP ablation uses five $1536$-D MLPs, and each $12$-category unimodal ablation pairs four $768$-D MLPs with one self-attention head over $32$ text or $49$ patch tokens ($4{,}930{,}954$ params). Each head is initialized from a fixed seed (42--46) so that ensemble composition is identical and reproducible across categories. We further evaluate \textbf{RefurbTrust} across five independent stratified random splits (seeds 42--46) to verify stability.",
    r"to obtain \hl{spatial patch tokens} \hlmath{V_i \in \mathbb{R}^{49\times 768}}\hl{, masked word tokens} \hlmath{T_i \in \mathbb{R}^{32\times 768}}\hl{, and global pooled embeddings} \hlmath{\mathbf{e}_i \in \mathbb{R}^{1536}}\hl{,} ensuring stable representation learning and reducing the risk of overfitting. All model parameters outside the CLIP backbone\hlb{---}\hl{namely the token-level cross-attention fusion module (}\hlmath{6{,}109{,}058} \hl{parameters) and the four pooled MLP heads (}\hlmath{853{,}890} \hl{parameters each)}\hlb{---}are trained from scratch per category \hl{with AdamW (}\hlmath{15} \hl{epochs per head, learning rate} \hlmath{10^{-3}} \hl{/ batch size} \hlmath{32} \hl{for MLPs and} \hlmath{5\times 10^{-4}} \hl{/ batch size} \hlmath{16} \hl{for cross-attention, weight decay} \hlmath{10^{-4}}\hl{)} by back-propagating the Tube loss error (quantile loss for the \hl{parameter-matched CQR} ablation\hl{, with} \hlmath{\delta = 0.00} \hl{and} \hlmath{r = 0.5}\hl{)}. Dropout ($p=0.2$) and layer normalization are applied throughout the fusion and prediction-head layers to stabilize training and limit overfitting. Each product category is trained independently. For the primary (multimodal) configuration, this means \hl{12 categories} \hlmath{\times} \hl{2 objectives} \hlmath{\times} \hl{5 heads} \hlmath{= 120} \hl{neural networks trained in total; point-regression conformal (}\hlmath{853{,}761} \hl{params) and pinball-trained concatenation conformal (}\hlmath{853{,}890} \hl{params) use matched single-head MLPs, the 5-MLP ablation uses five} \hlmath{1536}\hl{-D MLPs, and each} \hlmath{12}\hl{-category unimodal ablation pairs four} \hlmath{768}\hl{-D MLPs with one self-attention head over} \hlmath{32} \hl{text or} \hlmath{49} \hl{patch tokens (}\hlmath{4{,}930{,}954} \hl{params). Each head is} initialized from a fixed seed (42--46) so that ensemble composition is identical and reproducible across categories. \hl{We further evaluate \textbf{RefurbTrust} across five independent stratified random splits (seeds 42}\hlb{--}\hl{46) to verify stability.}"
)

sub(
    r"\subsection{Results and Discussion} Table~\ref{tab:interval_comparison} and Table~\ref{tab:baseline_comparison} report category-wise performance on the audited $12$-category dataset. In the multimodal setting, \textbf{RefurbTrust} attains PICP $\ge 0.95$ on every category ($12/12$, mean PICP $= 0.9823$, $681/695 = 97.99\%$) with the lowest mean CWC ($1.0172$) among all baselines while matched CQR ($1.4248$), homogeneous 5-MLP ($2.7637$), concatenation ($1.2211$), and point-regression conformal ($1.3202$) fall below $0.95$ on two or three categories. Across five random splits ($60$ runs total), RefurbTrust achieves $12/12$ category means $\ge 0.95$ and the highest run-level pass rate ($46/60$, mean PICP $= 0.9699$, mean CWC $= 3.80$ add / $2.21$ mult), outperforming matched CQR ($11/12$ category means due to Fridges $0.9322$ and $0.8136$ on seed $46$, $45/60$ runs, mean PICP $= 0.9659$, CWC $= 18.02$ add / $5.16$ mult) and avoiding extreme tail misses while concatenation achieves narrower 5-split Mean CWC ($2.11$ add / $1.50$ mult) at lower pass rate ($43/60$ runs). Note that single-split $\mathrm{PICP} = 1.0000$ on smaller categories ($n_{\text{test}} \in [31, 59]$) reflects finite-sample discrete quantile conservatism rather than overfitting: across all five splits in Table~\ref{tab:baseline_comparison}, zero of twelve categories stay at $1.0000$ ($0.9525$--$0.9917$).",
    r"\subsection{Results and Discussion} Table~\ref{tab:interval_comparison} \hl{and Table}~\hl{\ref{tab:baseline_comparison}} report category-wise performance on the \hl{audited} \hlmath{12}\hl{-category dataset. In the multimodal setting, \textbf{RefurbTrust} attains PICP} \hlmath{\ge 0.95} \hl{on every category (}\hlmath{12/12}\hl{, mean PICP} \hlmath{= 0.9823}\hl{,} \hlmath{681/695 = 97.99\%}\hl{) with the lowest mean CWC (}\hlmath{1.0172}\hl{) among all baselines while matched CQR (}\hlmath{1.4248}\hl{), homogeneous 5-MLP (}\hlmath{2.7637}\hl{), concatenation (}\hlmath{1.2211}\hl{), and point-regression conformal (}\hlmath{1.3202}\hl{) fall below} \hlmath{0.95} \hl{on two or three categories. Across five random splits (}\hlmath{60} \hl{runs total), RefurbTrust achieves} \hlmath{12/12} \hl{category means} \hlmath{\ge 0.95} \hl{and the highest run-level pass rate (}\hlmath{46/60}\hl{, mean PICP} \hlmath{= 0.9699}\hl{, mean CWC} \hlmath{= 3.80} \hl{add /} \hlmath{2.21} \hl{mult), outperforming matched CQR (}\hlmath{11/12} \hl{category means due to Fridges} \hlmath{0.9322} \hl{and} \hlmath{0.8136} \hl{on seed} \hlmath{46}\hl{,} \hlmath{45/60} \hl{runs, mean PICP} \hlmath{= 0.9659}\hl{, CWC} \hlmath{= 18.02} \hl{add /} \hlmath{5.16} \hl{mult) and avoiding extreme tail misses while concatenation achieves narrower 5-split Mean CWC (}\hlmath{2.11} \hl{add /} \hlmath{1.50} \hl{mult) at lower pass rate (}\hlmath{43/60} \hl{runs). Note that single-split} \hlmath{\mathrm{PICP} = 1.0000} \hl{on smaller categories (}\hlmath{n_{\text{test}} \in [31, 59]}\hl{) reflects finite-sample discrete quantile conservatism rather than overfitting: across all five splits in Table}~\hl{\ref{tab:baseline_comparison}, zero of twelve categories stay at} \hlmath{1.0000} \hl{(}\hlmath{0.9525}\hlb{--}\hlmath{0.9917}\hl{).}"
)

# 8. Table 4 (fix nested \hlmath{\alpha = 0.05}, preserve vs.\ , and add [short] caption)
cap_sub(
    r"\textbf{Baseline, Structural Ablation \& Multi-Split Robustness Comparison (Multimodal, $\alpha = 0.05$):} Comparison against Point-Reg + Conformal, Concat + Conformal, Matched ($1\times$) CQR, and 5-MLP Ensemble (No X-Attn), plus 5-Split Mean$\pm$Std PICP (CQR vs.\ RefurbTrust) across seeds 42--46. Single-split Mean IS (INR): Point Reg $2.91\text{M}$, Concat $2.88\text{M}$, CQR $2.58\text{M}$, 5-MLP $12.80\text{M}$, RefurbTrust $4.13\text{M}$. Overall 5-split ($60$-run) pass rate / NMPIW / CWC (add/mult) / IS: RefurbTrust $46/60$ ($1.15$, $3.80/2.21$, $5.87\text{M}$), CQR $45/60$ ($0.93$, $18.02/5.16$, $5.34\text{M}$), Concat $43/60$ ($0.97$, $2.11/1.50$, $5.75\text{M}$). Bold indicates PICP $< 0.95$.",
    r"\textbf{\hl{Baseline, Structural Ablation \& Multi-Split Robustness Comparison (Multimodal,} \hlmath{\alpha = 0.05}\hl{):}} \hl{Comparison against Point-Reg + Conformal, Concat + Conformal, Matched (}\hlmath{1\times}\hl{) CQR, and 5-MLP Ensemble (No X-Attn), plus 5-Split Mean}\hlmath{\pm}\hl{Std PICP (CQR vs.}\ \hl{RefurbTrust) across seeds 42}\hlb{--}\hl{46. Single-split Mean IS (INR): Point Reg} \hlmath{2.91\text{M}}\hl{, Concat} \hlmath{2.88\text{M}}\hl{, CQR} \hlmath{2.58\text{M}}\hl{, 5-MLP} \hlmath{12.80\text{M}}\hl{, RefurbTrust} \hlmath{4.13\text{M}}\hl{. Overall 5-split (}\hlmath{60}\hl{-run) pass rate / NMPIW / CWC (add/mult) / IS: RefurbTrust} \hlmath{46/60} \hl{(}\hlmath{1.15}\hl{,} \hlmath{3.80/2.21}\hl{,} \hlmath{5.87\text{M}}\hl{), CQR} \hlmath{45/60} \hl{(}\hlmath{0.93}\hl{,} \hlmath{18.02/5.16}\hl{,} \hlmath{5.34\text{M}}\hl{), Concat} \hlmath{43/60} \hl{(}\hlmath{0.97}\hl{,} \hlmath{2.11/1.50}\hl{,} \hlmath{5.75\text{M}}\hl{). Bold indicates PICP} \hlmath{< 0.95}\hl{.}"
)

for row_t4 in [
    r"\textbf{Bikes} & 1.0000", r"\textbf{Books} & 1.0000", r"\textbf{Cars} & 1.0000",
    r"\textbf{Cycle} & 0.9310", r"\textbf{Flat} & 0.9792", r"\textbf{Fridges} & 0.9492",
    r"\textbf{Game Ent.} & 1.0000", r"\textbf{Laptop} & 0.9658", r"\textbf{Mobiles} & 1.0000",
    r"\textbf{Printer} & 1.0000", r"\textbf{TV} & 1.0000", r"\textbf{WM} & 0.9848",
    r"\textbf{Mean ($\ge$0.95)} & 0.9842"
]:
    sub("\n" + row_t4, "\n\\rowcolor{yellow!35} " + row_t4)

# Figure 4 transparent INR-0 clamping note + Figure 3 & Figure 4 captions
sub(
    r"We note transparently that additive INR-space conformal shifts ($\max(0, \bar{y}_1 - \hat{Q}_{ens})$) clamp lower bounds at INR~0 on low-priced or high-variance listings such as Books ($[0, 12.0\text{K}]$) and Printer ($[0, 107.0\text{K}]$), highlighting residual tail dispersion that log-space multiplicative conformal scoring can sharpen in future work.",
    r"\hl{We note transparently that additive INR-space conformal shifts (}\hlmath{\max(0, \bar{y}_1 - \hat{Q}_{ens})}\hl{) clamp lower bounds at INR}~\hl{0 on low-priced or high-variance listings such as Books (}\hlmath{[0, 12.0\text{K}]}\hl{) and Printer (}\hlmath{[0, 107.0\text{K}]}\hl{), highlighting residual tail dispersion that log-space multiplicative conformal scoring can sharpen in future work.}"
)
cap_sub(
    r"Category-wise evaluation of interval prediction performance across the 12 verified categories under Tube Loss + Conformal (TL+CR) and parameter-matched Conformal Quantile Regression (CQR). Subplots illustrate: (a) PICP ($12/12$ TL+CR vs.\ $9/12$ CQR $\ge 0.95$), (b) NMPIW (dimensionless ratio, matching Tables~\ref{tab:interval_comparison}--\ref{tab:baseline_comparison}), and (c) CWC (where $\mathrm{CWC} = \mathrm{NMPIW}$ whenever $\mathrm{PICP} \ge 0.95$).",
    r"Category-wise evaluation of interval prediction performance across the \hl{12 verified} categories under Tube Loss + Conformal (TL+CR) and \hl{parameter-matched} Conformal Quantile Regression (CQR). Subplots illustrate: (a) PICP \hl{(}\hlmath{12/12} \hl{TL+CR vs.}\ \hlmath{9/12} \hl{CQR} \hlmath{\ge 0.95}\hl{)}, (b) \hl{NMPIW (dimensionless ratio, matching Tables}~\hl{\ref{tab:interval_comparison}}\hlb{--}\hl{\ref{tab:baseline_comparison})}, and (c) CWC \hl{(where} \hlmath{\mathrm{CWC} = \mathrm{NMPIW}} \hl{whenever} \hlmath{\mathrm{PICP} \ge 0.95}\hl{)}."
)
cap_sub(
    r"Qualitative calibrated test-set intervals across 8 categories (including Xbox One 1TB for Games Entertainment; AP = Actual Asking Price, PIP = Predicted Interval Price).",
    r"Qualitative \hl{calibrated test-set} intervals across 8 categories \hl{(including Xbox One 1TB for Games Entertainment;} AP = Actual \hl{Asking} Price, PIP = Predicted Interval Price)."
)

# Table 5
cap_sub(
    r"Test-normalized Epistemic Uncertainty ($\sigma_{model}$ in INR, Eq.~\ref{eq:epistemic}) of the \textbf{RefurbTrust} neural architecture vs.\ Parameter-Matched CQR.",
    r"\hl{Test-normalized} Epistemic Uncertainty (\hlmath{\sigma_{model}} \hl{in INR, Eq.}~\hl{\ref{eq:epistemic}}) of the \textbf{RefurbTrust} neural architecture vs.\ \hl{Parameter-Matched} CQR."
)
sub(r"\textbf{CQR} & $\sigma_{model}$ & 245,811", r"\rowcolor{yellow!35} \textbf{CQR} & $\sigma_{model}$ & 245,811")
sub(r"\textbf{TL + CR} & $\sigma_{model}$ & 75,322", r"\rowcolor{yellow!35} \textbf{TL + CR} & $\sigma_{model}$ & 75,322")

# 9. Section 5.5 Ablation Study + Section 5.6 + Table 6 + Sections 5.7-5.10
sub(
    r"We evaluate RefurbTrust's design across four controlled ablations. First, Table~\ref{tab:interval_comparison} and Table~\ref{tab:baseline_comparison} isolate multimodal cross-attention fusion: neither unimodal variant satisfies $0.95$ across all categories (under TL+CR, image-only fails Cycle $0.8966$ and Flat $0.9375$, while text-only fails Game Ent.\ $0.9452$; under CQR, image-only fails Cycle and Flat, and text-only fails Cycle $0.9310$), and multimodal point-regression ($10/12$) and simple concatenation ($10/12$) fail Cycle ($0.9310$) alongside Fridges ($0.9492$) or Flat ($0.9375$). Second, replacing one pooled MLP with \texttt{PatchTokenCrossAttentionNet} (5-MLP $\to$ RefurbTrust in Table~\ref{tab:baseline_comparison}) lifts category coverage from $10/12$ (Cycle $0.8966$, Mobiles $0.9318$) to $12/12$ ($0.9753 \to 0.9823$ mean PICP), narrows mean NMPIW by $24.7\%$ ($1.3506 \to 1.0172$; $3.4\times$ tighter on Flat, $2.8\times$ on Bikes), cuts mean CWC by $63.2\%$ ($2.7637 \to 1.0172$), and cuts mean IS by $3.1\times$ ($12.80\text{M} \to 4.13\text{M}$ INR). Conversely, standalone 1-head Cross-Attention (Head~5 alone) already attains $12/12$ coverage ($683/695$, PICP $0.9878$, NMPIW $1.4216$, IS $5.80\text{M}$), showing cross-attention drives coverage while mixing four MLPs trims NMPIW by $28.4\%$ and IS by $28.7\%$." + "\n\n" +
    r"Third, comparing objectives under $1\times$ parameter parity (Figure~\ref{fig111}) confirms a clear reliability--sharpness trade-off: \textbf{RefurbTrust} hits $\ge 95\%$ coverage on $12/12$ categories (CWC $1.0172$ vs.\ $1.4248$) with narrower NMPIW and lower IS on Bikes, Books, Game Ent., and WM (plus lower IS on Mobiles), whereas CQR wins single-split NMPIW on $8/12$ categories ($0.8471$ vs.\ $1.0172$) and IS on $7/12$ ($2.58\text{M}$ vs.\ $4.13\text{M}$), falling short on Cycle, Flat, and Mobiles. Across five random splits ($60$ runs), single-split gaps reflect finite-sample variance ($46/60$ vs.\ $45/60$ runs), with RefurbTrust curbing under-coverage spikes ($3.80$ vs.\ $18.02$ CWC) while CQR remains narrower ($0.9328$ vs.\ $1.1472$ NMPIW). Modality ablations also match physical cues: image-only fails Cycle ($0.8966$) and Flat ($0.9375$) where floor-area/condition metadata is unobserved, while text-only under-covers Game Ent.\ ($0.9452$) where bundled accessories appear visually.",
    r"\hl{We evaluate RefurbTrust's design across four controlled ablations. First, Table}~\hl{\ref{tab:interval_comparison} and Table}~\hl{\ref{tab:baseline_comparison} isolate multimodal cross-attention fusion: neither unimodal variant satisfies} \hlmath{0.95} \hl{across all categories (under TL+CR, image-only fails Cycle} \hlmath{0.8966} \hl{and Flat} \hlmath{0.9375}\hl{, while text-only fails Game Ent.}\ \hlmath{0.9452}\hl{; under CQR, image-only fails Cycle and Flat, and text-only fails Cycle} \hlmath{0.9310}\hl{), and multimodal point-regression (}\hlmath{10/12}\hl{) and simple concatenation (}\hlmath{10/12}\hl{) fail Cycle (}\hlmath{0.9310}\hl{) alongside Fridges (}\hlmath{0.9492}\hl{) or Flat (}\hlmath{0.9375}\hl{). Second, replacing one pooled MLP with \texttt{PatchTokenCrossAttentionNet} (5-MLP} \hlmath{\to} \hl{RefurbTrust in Table}~\hl{\ref{tab:baseline_comparison}) lifts category coverage from} \hlmath{10/12} \hl{(Cycle} \hlmath{0.8966}\hl{, Mobiles} \hlmath{0.9318}\hl{) to} \hlmath{12/12} \hl{(}\hlmath{0.9753 \to 0.9823} \hl{mean PICP), narrows mean NMPIW by} \hlmath{24.7\%} \hl{(}\hlmath{1.3506 \to 1.0172}\hl{;} \hlmath{3.4\times} \hl{tighter on Flat,} \hlmath{2.8\times} \hl{on Bikes), cuts mean CWC by} \hlmath{63.2\%} \hl{(}\hlmath{2.7637 \to 1.0172}\hl{), and cuts mean IS by} \hlmath{3.1\times} \hl{(}\hlmath{12.80\text{M} \to 4.13\text{M}} \hl{INR). Conversely, standalone 1-head Cross-Attention (Head}~\hl{5 alone) already attains} \hlmath{12/12} \hl{coverage (}\hlmath{683/695}\hl{, PICP} \hlmath{0.9878}\hl{, NMPIW} \hlmath{1.4216}\hl{, IS} \hlmath{5.80\text{M}}\hl{), showing cross-attention drives coverage while mixing four MLPs trims NMPIW by} \hlmath{28.4\%} \hl{and IS by} \hlmath{28.7\%}\hl{.}" + "\n\n" +
    r"\hl{Third, comparing objectives under} \hlmath{1\times} \hl{parameter parity (Figure}~\hl{\ref{fig111}) confirms a clear reliability}\hlb{--}\hl{sharpness trade-off: \textbf{RefurbTrust} hits} \hlmath{\ge 95\%} \hl{coverage on} \hlmath{12/12} \hl{categories (CWC} \hlmath{1.0172} \hl{vs.}\ \hlmath{1.4248}\hl{) with narrower NMPIW and lower IS on Bikes, Books, Game Ent., and WM (plus lower IS on Mobiles), whereas CQR wins single-split NMPIW on} \hlmath{8/12} \hl{categories (}\hlmath{0.8471} \hl{vs.}\ \hlmath{1.0172}\hl{) and IS on} \hlmath{7/12} \hl{(}\hlmath{2.58\text{M}} \hl{vs.}\ \hlmath{4.13\text{M}}\hl{), falling short on Cycle, Flat, and Mobiles. Across five random splits (}\hlmath{60} \hl{runs), single-split gaps reflect finite-sample variance (}\hlmath{46/60} \hl{vs.}\ \hlmath{45/60} \hl{runs), with RefurbTrust curbing under-coverage spikes (}\hlmath{3.80} \hl{vs.}\ \hlmath{18.02} \hl{CWC) while CQR remains narrower (}\hlmath{0.9328} \hl{vs.}\ \hlmath{1.1472} \hl{NMPIW). Modality ablations also match physical cues: image-only fails Cycle (}\hlmath{0.8966}\hl{) and Flat (}\hlmath{0.9375}\hl{) where floor-area/condition metadata is unobserved, while text-only under-covers Game Ent.}\ \hlmath{(0.9452)} \hl{where bundled accessories appear visually.}"
)
# Keep exact grouping ($0.9452$) in that last phrase: fix `Ent.}\ \hlmath{(0.9452)} \hl{where` -> `Ent.}\ \hl{(}\hlmath{0.9452}\hl{) where`:
out = out.replace(
    r"text-only under-covers Game Ent.}\ \hlmath{(0.9452)} \hl{where",
    r"text-only under-covers Game Ent.}\ \hl{(}\hlmath{0.9452}\hl{) where",
    1
)

sub(
    r"Table~\ref{tab:ensemble_stddev}. TL+CR attains substantially lower inter-member disagreement on $5/12$ categories (including a $3.3\times$ reduction on Bikes: $75{,}322$ vs.\ $245{,}811$, Books: $656$ vs.\ $1{,}177$, Game Ent.: $12{,}058$ vs.\ $22{,}726$, Laptop: $10{,}554$ vs.\ $25{,}378$, and TV: $30{,}482$ vs.\ $54{,}133$), whereas matched CQR shows lower dispersion on extreme high-scale categories such as Cars ($372{,}114$ vs.\ $2{,}219{,}320$) and Flat ($4{,}725{,}084$ vs.\ $17{,}088{,}386$).",
    r"Table~\ref{tab:ensemble_stddev}. \hl{TL+CR attains substantially lower inter-member disagreement on} \hlmath{5/12} \hl{categories (including a} \hlmath{3.3\times} \hl{reduction on Bikes:} \hlmath{75{,}322} \hl{vs.}\ \hlmath{245{,}811}\hl{, Books:} \hlmath{656} \hl{vs.}\ \hlmath{1{,}177}\hl{, Game Ent.:} \hlmath{12{,}058} \hl{vs.}\ \hlmath{22{,}726}\hl{, Laptop:} \hlmath{10{,}554} \hl{vs.}\ \hlmath{25{,}378}\hl{, and TV:} \hlmath{30{,}482} \hl{vs.}\ \hlmath{54{,}133}\hl{), whereas matched CQR shows lower dispersion on extreme high-scale categories such as Cars (}\hlmath{372{,}114} \hl{vs.}\ \hlmath{2{,}219{,}320}\hl{) and Flat (}\hlmath{4{,}725{,}084} \hl{vs.}\ \hlmath{17{,}088{,}386}\hl{).}"
)

# Table 6 (use \cellcolor on changed X-Attn cols 2-4 to protect \multirow, plus \rowcolor on Total row)
cap_sub(
    r"Trainable parameter breakdown across the five-member mixed ensemble ($4\times$ MLP heads + $1\times$ Token-Level Cross-Attention head).",
    r"\hl{Trainable parameter breakdown across the five-member mixed ensemble (}\hlmath{4\times} \hl{MLP heads +} \hlmath{1\times} \hl{Token-Level Cross-Attention head).}"
)
for old_t6, new_t6 in [
    (
        r" & Input LN ($\mathrm{LN}_v, \mathrm{LN}_t$) & $1{,}536 + 1{,}536$ & 3,072 \\",
        r" & \cellcolor{yellow!35}Input LN ($\mathrm{LN}_v, \mathrm{LN}_t$) & \cellcolor{yellow!35}$1{,}536 + 1{,}536$ & \cellcolor{yellow!35}3,072 \\"
    ),
    (
        r" & Bi-Dir.\ 8-Head Attn ($\times 2$) & $2\times (4\cdot 768^2 + 4\cdot 768)$ & 4,724,736 \\",
        r" & \cellcolor{yellow!35}Bi-Dir.\ 8-Head Attn ($\times 2$) & \cellcolor{yellow!35}$2\times (4\cdot 768^2 + 4\cdot 768)$ & \cellcolor{yellow!35}4,724,736 \\"
    ),
    (
        r" & Token Proj.\ ($768\to 512$ + LN) & $2\times (393{,}216+512+1{,}024)$ & 789,504 \\",
        r" & \cellcolor{yellow!35}Token Proj.\ ($768\to 512$ + LN) & \cellcolor{yellow!35}$2\times (393{,}216+512+1{,}024)$ & \cellcolor{yellow!35}789,504 \\"
    ),
    (
        r" & Fusion MLP ($1024\to 512\to 128\to 2$) & $590{,}080+1{,}664+2$ & 591,746 \\",
        r" & \cellcolor{yellow!35}Fusion MLP ($1024\to 512\to 128\to 2$) & \cellcolor{yellow!35}$590{,}080+1{,}664+2$ & \cellcolor{yellow!35}591,746 \\"
    ),
    (
        r" & \textbf{Cross-Attn Subtotal} & ($64.1\%$ of ensemble) & \textbf{6,109,058} \\",
        r" & \cellcolor{yellow!35}\textbf{Cross-Attn Subtotal} & \cellcolor{yellow!35}($64.1\%$ of ensemble) & \cellcolor{yellow!35}\textbf{6,109,058} \\"
    ),
    (
        r"\multicolumn{3}{l}{\textbf{Total Five-Member Ensemble ($4\times \text{MLP} + 1\times \text{X-Attn}$)}} & \textbf{9,524,618} \\",
        r"\rowcolor{yellow!35} \multicolumn{3}{l}{\textbf{Total Five-Member Ensemble ($4\times \text{MLP} + 1\times \text{X-Attn}$)}} & \textbf{9,524,618} \\"
    ),
]:
    sub(old_t6, new_t6)

# Section 5.7
sub(
    r"Table~\ref{tab:ensemble_params} details the trainable parameters across our mixed five-head ensemble: four pooled MLPs ($853{,}890$ parameters each) plus one token-level cross-attention head ($6{,}109{,}058$ parameters, $64.1\%$ of total), yielding $9{,}524{,}618$ trainable parameters in total; pairing one cross-attention head with four lightweight MLPs avoids $30.5\text{M}$-parameter overfitting on small categories such as Cycle ($n_{\text{train}}=113$). Our matched CQR baseline uses this identical shared five-head ensemble ($1\times$ parameter parity), isolating objective differences without architectural confounding.",
    r"\hl{Table}~\hl{\ref{tab:ensemble_params} details the trainable parameters across our mixed five-head ensemble: four pooled MLPs (}\hlmath{853{,}890} \hl{parameters each) plus one token-level cross-attention head (}\hlmath{6{,}109{,}058} \hl{parameters,} \hlmath{64.1\%} \hl{of total), yielding} \hlmath{9{,}524{,}618} \hl{trainable parameters in total; pairing one cross-attention head with four lightweight MLPs avoids} \hlmath{30.5\text{M}}\hl{-parameter overfitting on small categories such as Cycle (}\hlmath{n_{\text{train}}=113}\hl{). Our matched CQR baseline uses this identical shared five-head ensemble (}\hlmath{1\times} \hl{parameter parity), isolating objective differences without architectural confounding.}"
)

# Section 5.8 + Table 7
sub(
    r"\subsection{Conditional Price-Tier Reliability and Modality-Noise Robustness}" + "\n" +
    r"Table~\ref{tab:conditional_noise} stress-tests the exact calibrated \textbf{RefurbTrust} ensembles from Tables~\ref{tab:interval_comparison}--\ref{tab:baseline_comparison} across all $695$ test listings without recalibrating $\hat{Q}_{ens}$. Stratifying each category into Budget ($<P_{33}$), Mid ($P_{33}$--$P_{67}$), and Premium ($>P_{67}$) terciles yields $>95\%$ micro coverage in every tier ($98.74\%$, $100.0\%$, and $95.22\%$; passing $12/12$ categories in Mid and $9/12$ on smaller $10$--$39$-sample extreme terciles), ruling out single-tier collapse while additive shifts yield relative width ratios narrowing from $24.70\times$ (Budget) and $7.96\times$ (Mid) to $3.49\times$ (Premium). Under severe $30$--$50\%$ visual patch dropout/noise and word-token masking, intervals widen modestly by $1.6$--$2.3\%$ while preserving $97.41$--$98.13\%$ micro coverage.",
    r"\subsection{\texorpdfstring{\hl{Conditional Price-Tier Reliability and Modality-Noise Robustness}}{Conditional Price-Tier Reliability and Modality-Noise Robustness}}" + "\n" +
    r"\hl{Table}~\hl{\ref{tab:conditional_noise} stress-tests the exact calibrated \textbf{RefurbTrust} ensembles from Tables}~\hl{\ref{tab:interval_comparison}}\hlb{--}\hl{\ref{tab:baseline_comparison} across all} \hlmath{695} \hl{test listings without recalibrating} \hlmath{\hat{Q}_{ens}}\hl{. Stratifying each category into Budget (}\hlmath{<P_{33}}\hl{), Mid (}\hlmath{P_{33}}\hlb{--}\hlmath{P_{67}}\hl{), and Premium (}\hlmath{>P_{67}}\hl{) terciles yields} \hlmath{>95\%} \hl{micro coverage in every tier (}\hlmath{98.74\%}\hl{,} \hlmath{100.0\%}\hl{, and} \hlmath{95.22\%}\hl{; passing} \hlmath{12/12} \hl{categories in Mid and} \hlmath{9/12} \hl{on smaller} \hlmath{10}\hlb{--}\hlmath{39}\hl{-sample extreme terciles), ruling out single-tier collapse while additive shifts yield relative width ratios narrowing from} \hlmath{24.70\times} \hl{(Budget) and} \hlmath{7.96\times} \hl{(Mid) to} \hlmath{3.49\times} \hl{(Premium). Under severe} \hlmath{30}\hlb{--}\hlmath{50\%} \hl{visual patch dropout/noise and word-token masking, intervals widen modestly by} \hlmath{1.6}\hlb{--}\hlmath{2.3\%} \hl{while preserving} \hlmath{97.41}\hlb{--}\hlmath{98.13\%} \hl{micro coverage.}"
)
cap_sub(
    r"\textbf{Conditional Price-Tier Coverage \& Modality-Noise Stress Tests:} Evaluated on the identical Table~\ref{tab:interval_comparison} calibrated \textbf{RefurbTrust} models across all $695$ test listings ($12$ categories; Clean Baseline matches Table~\ref{tab:interval_comparison} exactly).",
    r"\textbf{\hl{Conditional Price-Tier Coverage \& Modality-Noise Stress Tests:}} \hl{Evaluated on the identical Table}~\hl{\ref{tab:interval_comparison} calibrated \textbf{RefurbTrust} models across all} \hlmath{695} \hl{test listings (}\hlmath{12} \hl{categories; Clean Baseline matches Table}~\hl{\ref{tab:interval_comparison} exactly).}"
)
for row_t7 in [
    "Tier 1:", "Tier 2:", "Tier 3:",
    "Clean Baseline", "Visual Noise", "Text Noise", "Both Corrupt"
]:
    sub("\n" + row_t7, "\n\\rowcolor{yellow!35} " + row_t7)

# Section 5.9
sub(
    r"\subsection{Multi-Agent Marketplace Decision Protocol}" + "\n" +
    r"In automated and semi-autonomous second-hand commerce, \textbf{RefurbTrust} integrates directly into platform pricing and negotiation agents via three verifiable rules. First, for seller-listed offers satisfying $y_{\text{ask}} \in [\hat{y}^l(x), \hat{y}^u(x)]$, buyer and recommender agents treat the listing as statistically consistent with peer refurbished stock at $95\%$ finite-sample confidence (empirically auto-accepting $681/695 = 97.99\%$ of verified test listings with $2.01\%$ false-flag escalations, vs.\ only $275/695 = 39.57\%$ auto-acceptance and $60.43\%$ false escalations under an uncalibrated Point-Regression $\pm 25\%$ heuristic agent), reducing buyer hesitation. Second, offers falling outside $[\hat{y}^l(x), \hat{y}^u(x)]$ provide explicit directional signals: listings above $\hat{y}^u$ trigger automated buyer counter-offer prompts anchored inside the calibrated range, whereas unusually low quotes ($< \hat{y}^l$) flag potential omitted defects or counterfeit/spam risk. Third, exposing ensemble epistemic disagreement $\sigma_{model}(x)$ enables marketplace orchestrators to route high-uncertainty listings (e.g., conflicting image/text cues) for human-in-the-loop inspection or additional condition verification before concluding autonomous transactions.",
    r"\subsection{\texorpdfstring{\hl{Multi-Agent Marketplace Decision Protocol}}{Multi-Agent Marketplace Decision Protocol}}" + "\n" +
    r"\hl{In automated and semi-autonomous second-hand commerce, \textbf{RefurbTrust} integrates directly into platform pricing and negotiation agents via three verifiable rules. First, for seller-listed offers satisfying} \hlmath{y_{\text{ask}} \in} \hlmath{[\hat{y}^l(x), \hat{y}^u(x)]}\hl{, buyer and recommender agents treat the listing as statistically consistent with peer refurbished stock at} \hlmath{95\%} \hl{finite-sample confidence (empirically auto-accepting} \hlmath{681/695 = 97.99\%} \hl{of verified test listings with} \hlmath{2.01\%} \hl{false-flag escalations, vs.}\ \hl{only} \hlmath{275/695 = 39.57\%} \hl{auto-acceptance and} \hlmath{60.43\%} \hl{false escalations under an uncalibrated Point-Regression} \hlmath{\pm 25\%} \hl{heuristic agent), reducing buyer hesitation. Second, offers falling outside} \hlmath{[\hat{y}^l(x), \hat{y}^u(x)]} \hl{provide explicit directional signals: listings above} \hlmath{\hat{y}^u} \hl{trigger automated buyer counter-offer prompts anchored inside the calibrated range, whereas unusually low quotes (}\hlmath{< \hat{y}^l}\hl{) flag potential omitted defects or counterfeit/spam risk. Third, exposing ensemble epistemic disagreement} \hlmath{\sigma_{model}(x)} \hl{enables marketplace orchestrators to route high-uncertainty listings (e.g., conflicting image/text cues) for human-in-the-loop inspection or additional condition verification before concluding autonomous transactions.}"
)

# Section 5.10
sub(
    r"\subsection{Scope, Limitations, and Deployment Considerations}" + "\n" +
    r"Several practical boundaries frame our findings. First, because our benchmark pairs images and descriptions with seller-listed asking prices rather than completed transaction receipts, RefurbTrust models market asking-price uncertainty rather than final negotiated settlement values. Second, our curated cross-sectional corpus lacks timestamps and unique seller identifiers, preventing chronological or seller-grouped validation against temporal price drift and multi-item dealer patterns; production deployment should incorporate time-ordered calibration splits. Third, while Table~\ref{tab:conditional_noise} confirms $>95\%$ coverage across price terciles and up to $50\%$ modality corruption, split conformalization provides marginal rather than conditional guarantees, and additive INR shifts clamped at zero ($\max(0, \bar{y}_1 - \hat{Q}_{ens})$) yield high relative widths ($24.70\times$) and INR~0 floors on low-priced listings~\cite{sesia2021conformal,rossellini2024integrating}. As a post-hoc sensitivity check on the exact same ensembles, multiplicative log-space conformalization eliminates all INR~0 bounds ($0.0\%$ across $695$ test items at $12/12 \ge 0.95$ coverage), but increases Mean NMPIW ($1.0172 \to 1.3172$) via upper-tail expansion; we therefore retain additive calibration for tighter overall intervals." + "\n\n" +
    r"Reproducibility scripts, pre-verified $60{:}10{:}15{:}15$ split indices, and benchmark CSV outputs for \textbf{RefurbTrust} are provided in the anonymized supplementary code archive.",
    r"\subsection{\texorpdfstring{\hl{Scope, Limitations, and Deployment Considerations}}{Scope, Limitations, and Deployment Considerations}}" + "\n" +
    r"\hl{Several practical boundaries frame our findings. First, because our benchmark pairs images and descriptions with seller-listed asking prices rather than completed transaction receipts, RefurbTrust models market asking-price uncertainty rather than final negotiated settlement values. Second, our curated cross-sectional corpus lacks timestamps and unique seller identifiers, preventing chronological or seller-grouped validation against temporal price drift and multi-item dealer patterns; production deployment should incorporate time-ordered calibration splits. Third, while Table}~\hl{\ref{tab:conditional_noise} confirms} \hlmath{>95\%} \hl{coverage across price terciles and up to} \hlmath{50\%} \hl{modality corruption, split conformalization provides marginal rather than conditional guarantees, and additive INR shifts clamped at zero (}\hlmath{\max(0, \bar{y}_1 - \hat{Q}_{ens})}\hl{) yield high relative widths (}\hlmath{24.70\times}\hl{) and INR}~\hl{0 floors on low-priced listings}~\hl{\cite{sesia2021conformal,rossellini2024integrating}. As a post-hoc sensitivity check on the exact same ensembles, multiplicative log-space conformalization eliminates all INR}~\hl{0 bounds (}\hlmath{0.0\%} \hl{across} \hlmath{695} \hl{test items at} \hlmath{12/12 \ge 0.95} \hl{coverage), but increases Mean NMPIW (}\hlmath{1.0172 \to 1.3172}\hl{) via upper-tail expansion; we therefore retain additive calibration for tighter overall intervals.}" + "\n\n" +
    r"\hl{Reproducibility scripts, pre-verified} \hlmath{60{:}10{:}15{:}15} \hl{split indices, and benchmark CSV outputs for \textbf{RefurbTrust} are provided in the anonymized supplementary code archive.}"
)

# Section 6 (Conclusions)
sub(
    r"predicting refurbished product asking prices, explicitly addressing uncertainty arising from heterogeneous product conditions and incomplete multimodal information. By replacing point-wise estimates with bound-ordered, conformalized price intervals via ensemble-first aggregation over token-level CLIP cross-attention and four MLP heads, the approach provides more reliable and interpretable pricing guidance. Experiments on 4,635 verified listings spanning 12 categories (alongside 5-split stability verification) demonstrate that \textbf{RefurbTrust} is the only tested method achieving $\ge 95\%$ coverage across all 12/12 categories ($1.0172$ mean CWC vs.\ $1.4248$ for matched CQR and $2.7637$ for a 5-MLP ensemble without cross-attention), while documenting clear trade-offs with pinball-based width and additive lower-bound clamping to provide trustworthy price ranges for buyer, seller, and automated marketplace agents negotiating refurbished transactions.",
    r"predicting refurbished product \hl{asking} prices, explicitly addressing uncertainty arising from heterogeneous product conditions and incomplete multimodal information. By replacing point-wise estimates with \hl{bound-ordered}, conformalized price intervals \hl{via ensemble-first aggregation over token-level CLIP cross-attention and four MLP heads}, the approach provides more reliable and interpretable pricing guidance. Experiments on \hl{4,635 verified listings spanning 12 categories (alongside 5-split stability verification)} demonstrate that \textbf{RefurbTrust} \hl{is the only tested method achieving} \hlmath{\ge 95\%} \hl{coverage across all 12/12 categories (}\hlmath{1.0172} \hl{mean CWC vs.}\ \hlmath{1.4248} \hl{for matched CQR and} \hlmath{2.7637} \hl{for a 5-MLP ensemble without cross-attention), while documenting clear trade-offs with pinball-based width and additive lower-bound clamping to provide trustworthy price ranges for buyer, seller, and automated marketplace agents negotiating refurbished transactions.}"
)

def isolate_cites_refs_from_hl(text):
    """Move \\cite, \\citet, \\citep, \\ref, \\eqref outside \\hl{...} into \\hlb{...} so soul never touches natbib/ref internals."""
    pat = re.compile(r"\\(?:citet|citep|cite|eqref|ref)\{[^}]+\}")
    res = []
    idx = 0
    while True:
        pos = text.find(r"\hl{", idx)
        if pos == -1:
            res.append(text[idx:])
            break
        res.append(text[idx:pos])
        i = pos + 4
        d = 1
        while i < len(text) and d > 0:
            if text[i] == "\\" and i + 1 < len(text):
                i += 2
                continue
            if text[i] == "{":
                d += 1
            elif text[i] == "}":
                d -= 1
            i += 1
        body = text[pos + 4 : i - 1]
        parts = []
        last = 0
        for m in pat.finditer(body):
            seg = body[last : m.start()]
            if seg:
                lead = " " if seg.startswith(" ") else ""
                trail = " " if len(seg) > len(lead) and seg.endswith(" ") else ""
                mid = seg[len(lead) : len(seg) - len(trail)]
                parts.append(lead)
                if mid:
                    parts.append(f"\\hl{{{mid}}}")
                parts.append(trail)
            parts.append(f"\\hlb{{{m.group(0)}}}")
            last = m.end()
        tail = body[last:]
        if tail:
            lead = " " if tail.startswith(" ") else ""
            mid = tail[len(lead) :]
            parts.append(lead)
            if mid:
                parts.append(f"\\hl{{{mid}}}")
        res.append("".join(parts))
        idx = i
    return "".join(res)


out = isolate_cites_refs_from_hl(out)

with open("latex_aamas_highlighted.tex", "w", encoding="utf-8") as f:
    f.write(out)

# Strict automated verification!
ALLOWED_HL_CMDS = {r"\%", r"\&", r"\emph", r"\textbf", r"\textit", r"\texttt"}


def check_hl_safety(text):
    idx = 0
    count_hl = 0
    bad = []
    cmds = set()
    while True:
        pos = text.find(r"\hl{", idx)
        if pos == -1:
            break
        count_hl += 1
        i = pos + 4
        depth = 1
        while i < len(text) and depth > 0:
            if text[i] == "\\" and i + 1 < len(text):
                i += 2
                continue
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            bad.append(("UNCLOSED", pos))
            break
        body = text[pos + 4 : i - 1]
        if "$" in body:
            bad.append(("BARE_DOLLAR", body[:80]))
        if "~" in body:
            bad.append(("TILDE", body[:80]))
        if "\n\n" in body:
            bad.append(("BLANK_LINE", body[:80]))
        if r"\ " in body:
            bad.append(("BS_SPACE", body[:80]))
        if "--" in body:
            bad.append(("DOUBLE_DASH", body[:80]))
        for m in re.findall(r"\\[A-Za-z]+|\\.", body):
            cmds.add(m)
            if m not in ALLOWED_HL_CMDS:
                bad.append(("DISALLOWED_CMD:" + m, body[:80]))
        idx = i
    return count_hl, bad, sorted(cmds)


def unwrap_cmd(text, cmd_prefix, take_second=False):
    """Unwrap \\cmd{A} -> A (or \\cmd{A}{B} -> B when take_second=True)."""
    res = []
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find(cmd_prefix, idx)
        if pos == -1:
            res.append(text[idx:])
            break
        res.append(text[idx:pos])
        i = pos + len(cmd_prefix)
        d = 1
        while i < n and d > 0:
            if text[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if text[i] == "{":
                d += 1
            elif text[i] == "}":
                d -= 1
            i += 1
        arg1 = text[pos + len(cmd_prefix) : i - 1]
        if not take_second:
            res.append(unwrap_cmd(arg1, cmd_prefix, False))
            idx = i
        else:
            assert i < n and text[i] == "{", f"Expected second arg after {cmd_prefix}"
            j = i + 1
            d2 = 1
            while j < n and d2 > 0:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "{":
                    d2 += 1
                elif text[j] == "}":
                    d2 -= 1
                j += 1
            arg2 = text[i + 1 : j - 1]
            res.append(arg2)
            idx = j
    return "".join(res)


def strip_caption_opt(text):
    res = []
    idx = 0
    n = len(text)
    pat = r"\caption["
    while idx < n:
        pos = text.find(pat, idx)
        if pos == -1:
            res.append(text[idx:])
            break
        res.append(text[idx:pos])
        i = pos + len(pat)
        d = 1
        while i < n and d > 0:
            if text[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if text[i] == "[":
                d += 1
            elif text[i] == "]":
                d -= 1
            i += 1
        res.append(r"\caption")
        idx = i
    return "".join(res)


def strip_highlights_for_parity(text):
    t = text.replace(new_pre, old_pre, 1)
    t = t.replace(" All revisions from the previous submission are highlighted in yellow.", "")
    t = unwrap_cmd(t, r"\texorpdfstring{", take_second=True)
    t = strip_caption_opt(t)
    t = unwrap_cmd(t, r"\hl{")
    t = unwrap_cmd(t, r"\hlmath{")
    t = unwrap_cmd(t, r"\hlb{")
    t = unwrap_cmd(t, r"\colorbox{yellow!50}{")
    t = t.replace(r"\setlength{\fboxsep}{1.5pt}", "")
    t = t.replace(r"\displaystyle ", "")
    t = t.replace(r"\rowcolor{yellow!35} ", "")
    t = t.replace(r"\cellcolor{yellow!35}", "")
    return t


def extract_cmd_args(text, names):
    """Extract top-level {arg} bodies for each \\cmd{arg} in names."""
    out_args = []
    for nm in names:
        pat = "\\" + nm + "{"
        idx = 0
        while True:
            pos = text.find(pat, idx)
            if pos == -1:
                break
            i = pos + len(pat)
            d = 1
            while i < len(text) and d > 0:
                if text[i] == "\\" and i + 1 < len(text):
                    i += 2
                    continue
                if text[i] == "{":
                    d += 1
                elif text[i] == "}":
                    d -= 1
                i += 1
            out_args.append((nm, text[pos + len(pat) : i - 1]))
            idx = i
    return out_args


cnt_hl, bad_hl, hl_cmds = check_hl_safety(out)
print(f"HL blocks: {cnt_hl} | Safety issues inside \\hl{{...}}: {bad_hl}")
print(f"Commands inside \\hl{{...}}: {hl_cmds}")

non_ascii = sum(1 for ch in out if ord(ch) > 127)
depth = sum(1 for ch in out if ch == "{") - sum(1 for ch in out if ch == "}")
envs = re.findall(r"\\(begin|end)\{([^}]+)\}", out)
stack = []
env_ok = True
for k, nm in envs:
    if k == "begin":
        stack.append(nm)
    else:
        if not stack or stack[-1] != nm:
            env_ok = False
            break
        stack.pop()
if stack:
    env_ok = False
labels = set(re.findall(r"\\label\{([^}]+)\}", out))
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", out))
unresolved = sorted(refs - labels)
print(f"Lines={len(out.splitlines())} | NonASCII={non_ascii} | BraceDepth={depth} | EnvOK={env_ok} | Unresolved={unresolved}")

# Check heading bookmark safety & paragraph single trailing period
bad_headings = [
    (nm, arg)
    for nm, arg in extract_cmd_args(out, ["section", "subsection", "subsubsection*", "paragraph"])
    if (r"\hl{" in arg or r"\hlmath{" in arg) and r"\texorpdfstring" not in arg
]
print(f"Headings missing \\texorpdfstring: {bad_headings}")
bad_para_dots = [arg for _, arg in extract_cmd_args(out, ["paragraph"]) if not arg.endswith(".")]
print(f"Paragraphs missing outer period: {bad_para_dots}")

# Check max length of \hlmath{...} and dash-ref patterns inside \hl
hlmath_args = [arg for _, arg in extract_cmd_args(out, ["hlmath"])]
long_hlmath = [(len(a), a) for a in hlmath_args if len(a) > 48]
print(f"Long \\hlmath (>48 chars): {long_hlmath}")

# Parity check (normalize whitespace and strip inline $ delimiters)
norm_src = " ".join(src.replace("$", "").split())
norm_stripped = " ".join(strip_highlights_for_parity(out).replace("$", "").split())
if norm_src == norm_stripped:
    print("TEXT PARITY CHECK: 100% EXACT MATCH with latex_aamas_submission.tex!")
else:
    diff = list(difflib.unified_diff(norm_src.split(), norm_stripped.split(), lineterm="", n=3))
    print(f"TEXT PARITY DIFF ({len(diff)} lines):")
    for dline in diff[:40]:
        print(" ", dline)

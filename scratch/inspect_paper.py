import pypdf, os, numpy as np, pandas as pd

for mod in ['fitz', 'pypdfium2', 'pdf2image', 'PIL']:
    try:
        __import__(mod)
        print('Available:', mod)
    except ImportError:
        print('Not available:', mod)

os.makedirs('scratch/orig_figs', exist_ok=True)
reader = pypdf.PdfReader('43394_RefurbTrust_A_Trustworth.pdf')
img_count = 0
for pno, page in enumerate(reader.pages):
    for im in page.images:
        img_count += 1
        fname = f'scratch/orig_figs/p{pno+1}_{img_count}_{im.name}'
        with open(fname, 'wb') as f:
            f.write(im.data)
        print('Extracted:', fname)

df_bm = pd.read_csv('benchmark_results_summary.csv')
print('\n=== MULTIMODAL BENCHMARK AVERAGES (12 Categories) ===')
for m in ['Point Reg + Conformal', 'Concatenation + Conformal', 'CQR Ensemble (Matched Backbone)', 'RefurbTrust (Proposed)']:
    sub = df_bm[df_bm['Method'] == m]
    cov_ge = int((sub['picp'] >= 0.95).sum())
    tot_cov = int(sub['n_covered'].sum())
    tot_n = int(sub['n_test'].sum())
    print(f'{m}: >=0.95 in {cov_ge}/12 | Micro={tot_cov}/{tot_n} ({tot_cov/tot_n:.4f}) | Mean PICP={sub["picp"].mean():.4f} | Mean NMPIW={sub["nmpiw"].mean():.4f} | Mean CWC={sub["cwc"].mean():.4f} | Mean IS={sub["interval_score"].mean():.1f}')

df_uni = pd.read_csv('unimodal_results_summary.csv')
print('\n=== UNIMODAL BENCHMARK AVERAGES (12 Categories) ===')
for (mod, meth), sub in df_uni.groupby(['Modality', 'Method']):
    cov_ge = int((sub['picp'] >= 0.95).sum())
    tot_cov = int(sub['n_covered'].sum())
    tot_n = int(sub['n_test'].sum())
    print(f'{mod} | {meth}: >=0.95 in {cov_ge}/12 | Micro={tot_cov}/{tot_n} ({tot_cov/tot_n:.4f}) | Mean PICP={sub["picp"].mean():.4f} | Mean NMPIW={sub["nmpiw"].mean():.4f} | Mean CWC={sub["cwc"].mean():.4f} | Mean IS={sub["interval_score"].mean():.1f}')

df_5s = pd.read_csv('scratch/option2_5splits_summary.csv')
print('\n=== 5-SPLIT SUMMARY AVERAGES ===')
print(f'12/12 >=0.95? {int((df_5s["picp_mean"]>=0.95).sum())}/12 | Mean PICP={df_5s["picp_mean"].mean():.4f} | Mean NMPIW={df_5s["nmpiw_mean"].mean():.4f} | Mean CWC={df_5s["cwc_mean"].mean():.4f}')

print('\n=== TABLE 4 EPISTEMIC STD COMPARISON ===')
t4 = df_bm[df_bm['Method'].isin(['CQR Ensemble (Matched Backbone)', 'RefurbTrust (Proposed)'])][['category', 'Method', 'epistemic_std']]
print(t4.pivot(index='category', columns='Method', values='epistemic_std').to_string())

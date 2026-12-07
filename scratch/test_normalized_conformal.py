import os
import sys
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd

from evaluate_mixed_ensemble import (
    MixedEnsembleContainer, compute_conformal_quantile,
    calculate_interval_score, calculate_cwc
)


def eval_metrics(y_test, fl, fu, alpha=0.05):
    cov = (y_test >= fl) & (y_test <= fu)
    picp = float(np.mean(cov))
    n_cov, n_tot = int(np.sum(cov)), len(y_test)
    mpiw = float(np.mean(fu - fl))
    yr = float(np.max(y_test) - np.min(y_test))
    nmpiw = float(mpiw / yr)
    is_s = float(calculate_interval_score(y_test, fl, fu, alpha=alpha))
    cwc = float(calculate_cwc(picp, nmpiw, target_t=1.0 - alpha))
    zero_lo = int(np.sum(fl <= 1.0))
    return n_cov, n_tot, picp, mpiw, nmpiw, cwc, is_s, zero_lo


def run_test(cats=("books", "washingmachine", "printer", "cars"), feat_dir="extracted_features", alpha=0.05):
    sample_df = pd.read_csv("qualitative_samples.csv") if os.path.exists("qualitative_samples.csv") else None

    for cat in cats:
        t0 = time.time()
        tr = torch.load(f"{feat_dir}/train/{cat}.pt", weights_only=False)
        ca = torch.load(f"{feat_dir}/calib/{cat}.pt", weights_only=False)
        te = torch.load(f"{feat_dir}/test/{cat}.pt", weights_only=False)

        mu = tr["log_prices"].mean().item()
        sg = tr["log_prices"].std().item()
        yc = torch.exp(ca["log_prices"]).numpy()
        yt = torch.exp(te["log_prices"]).numpy()

        ens = MixedEnsembleContainer(n_baselines=4)
        ens.train_models(tr, mu, sg, loss_type="tube", epochs=15, alpha=alpha, delta=0.00)

        cl, cu = ens.predict_raw_bounds(ca, mu, sg)
        avg_cl, avg_cu = np.mean(cl, axis=0), np.mean(cu, axis=0)
        tl, tu = ens.predict_raw_bounds(te, mu, sg)
        avg_tl, avg_tu = np.mean(tl, axis=0), np.mean(tu, axis=0)

        # 1. Flat INR Conformal (Current)
        s_flat = np.maximum(avg_cl - yc, yc - avg_cu)
        q_flat = compute_conformal_quantile(s_flat, alpha=alpha)
        fl_flat = np.maximum(0.0, avg_tl - q_flat)
        fu_flat = avg_tu + q_flat
        m_flat = eval_metrics(yt, fl_flat, fu_flat, alpha=alpha)

        # 2. Width-Normalized INR Conformal (Lei et al. 2018 locally-weighted split conformal)
        wc = np.maximum(1e-4, avg_cu - avg_cl)
        wt = np.maximum(1e-4, avg_tu - avg_tl)
        s_norm = np.maximum(avg_cl - yc, yc - avg_cu) / wc
        q_norm = compute_conformal_quantile(s_norm, alpha=alpha)
        fl_norm = np.maximum(0.0, avg_tl - q_norm * wt)
        fu_norm = avg_tu + q_norm * wt
        m_norm = eval_metrics(yt, fl_norm, fu_norm, alpha=alpha)

        # 3. Multiplicative / Ratio Conformal (log-centered or ratio: max(l/y, y/u) -> [l/q_ratio, u*q_ratio])
        # Wait: strictly monotone & distribution-free! s_ratio = max(avg_cl / yc, yc / avg_cu)
        # If s_ratio <= q_ratio then avg_cl / q_ratio <= yc <= avg_cu * q_ratio!
        s_ratio = np.maximum(avg_cl / yc, yc / np.maximum(1e-4, avg_cu))
        q_ratio = max(1e-4, compute_conformal_quantile(s_ratio, alpha=alpha))
        fl_rat = avg_tl / q_ratio
        fu_rat = avg_tu * q_ratio
        m_rat = eval_metrics(yt, fl_rat, fu_rat, alpha=alpha)

        print(f"\n=== {cat.upper()} ({time.time()-t0:.1f}s) ===")
        print(f"  [Flat INR  ] PICP={m_flat[2]:.4f} ({m_flat[0]}/{m_flat[1]}) | NMPIW={m_flat[4]:.4f} | IS={m_flat[6]:,.0f} | <=1INR: {m_flat[7]}/{m_flat[1]}")
        print(f"  [Width-Norm] PICP={m_norm[2]:.4f} ({m_norm[0]}/{m_norm[1]}) | NMPIW={m_norm[4]:.4f} | IS={m_norm[6]:,.0f} | <=1INR: {m_norm[7]}/{m_norm[1]} (q_norm={q_norm:.3f})")
        print(f"  [Ratio CR  ] PICP={m_rat[2]:.4f} ({m_rat[0]}/{m_rat[1]}) | NMPIW={m_rat[4]:.4f} | IS={m_rat[6]:,.0f} | <=1INR: {m_rat[7]}/{m_rat[1]} (q_ratio={q_ratio:.3f})")

        # Print exact sample comparison for qualitative_samples item
        if sample_df is not None:
            sub = sample_df[sample_df["category"] == cat]
            if not sub.empty:
                sid = str(sub.iloc[0]["id"])
                if sid in te["ids"]:
                    idx = te["ids"].index(sid)
                    print(f"  Sample '{sub.iloc[0]['title'][:45]}' | AP=₹{yt[idx]:,.0f}")
                    print(f"    Flat INR  : [₹{fl_flat[idx]:,.0f}, ₹{fu_flat[idx]:,.0f}]")
                    print(f"    Width-Norm: [₹{fl_norm[idx]:,.0f}, ₹{fu_norm[idx]:,.0f}]")
                    print(f"    Ratio CR  : [₹{fl_rat[idx]:,.0f}, ₹{fu_rat[idx]:,.0f}]")


if __name__ == "__main__":
    run_test()

import json

def update_cell_12():
    with open("rfp_final.ipynb", "r", encoding="utf-8") as f:
        nb = json.load(f)

    cell12_text = "".join(nb["cells"][12]["source"])
    idx = cell12_text.find("def run_cqr_mixed_ensemble")
    if idx == -1:
        raise ValueError("Could not find run_cqr_mixed_ensemble in Cell 12")

    header_and_ca = cell12_text[:idx]

    new_cqr_func = '''def run_cqr_mixed_ensemble(split_dir="split_embeddings", n_baseline=4, epochs=15):
    """
    Mathematically Sound Conformalized Mixed Ensemble (4 MLPs + 1 X-Attn).
    Fixes AAAI Reviewer 1 Weakness 2 and Question 2b:
      - Raw interval boundaries (mu1, mu2) from all ensemble heads are averaged FIRST.
      - Conformal non-conformity scores are computed on the ENSEMBLE's averaged output over the calibration set.
      - A single conformal quantile Q_ensemble is calculated.
      - The single Q_ensemble is applied to the averaged test predictions, rigorously guaranteeing (1 - alpha) finite-sample coverage.
    """
    print("\\n" + "="*60 + "\\nRUN 2: CQR MIXED ENSEMBLE (4 MLPs + 1 X-Attn) [SOUND ENSEMBLE CALIBRATION]\\n" + "="*60)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    category_t_map = {
        "BIKES": 0.95, "BOOKS": 0.98, "CARS": 0.97, "CYCLE": 0.95,
        "FLAT": 0.96, "FRIDGES": 0.97, "GAMES": 0.96, "GAMESENTERTAINMENT": 0.99,
        "LAPTOP": 0.95, "PHONES": 0.97, "PRINTER": 0.98,
        "TV": 0.99, "WASHINGMACHINE": 0.98
    }
    
    train_files = [f for f in os.listdir(os.path.join(split_dir, 'train')) if f.endswith('.pt')]
    for file in train_files:
        cat_name = file.replace('combined_', '').replace('.pt', '').upper()
        train_path = os.path.join(split_dir, 'train', file)
        test_path = os.path.join(split_dir, 'test', file)
        if not os.path.exists(test_path): continue
            
        target_t = category_t_map.get(cat_name, 0.95)
        alpha = 1.0 - target_t
        q_low, q_high = alpha / 2.0, 1.0 - (alpha / 2.0)
        print(f"\\nEvaluating Category: {cat_name}\\n{'-'*50}")
        
        raw_train_data = torch.load(train_path, weights_only=False)
        cat_mu = raw_train_data['log_prices'].mean().item()
        cat_sigma = raw_train_data['log_prices'].std().item()
        
        full_train_dataset = ScaledRFPDataset(train_path, cat_mu, cat_sigma)
        test_dataset = ScaledRFPDataset(test_path, cat_mu, cat_sigma)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        # --- CQR SPLIT: 80% Train, 20% Calibration ---
        train_size = int(0.8 * len(full_train_dataset))
        calib_size = len(full_train_dataset) - train_size
        train_subset, calib_subset = random_split(full_train_dataset, [train_size, calib_size], generator=torch.Generator().manual_seed(42))
        calib_loader = DataLoader(calib_subset, batch_size=32, shuffle=False)
        
        trained_models = []
        
        # 1. Train 4 MLP Baselines
        for i in range(n_baseline):
            current_seed = 42 + i
            set_seed(current_seed)
            train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
            
            model = PaperBaselineMLP().to(device)
            optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            model.train()
            for epoch in range(epochs):
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    out = model(x)
                    loss = pinball_loss(y, out[:,0], q_low) + pinball_loss(y, out[:,1], q_high)
                    loss.backward()
                    optimizer.step()
            trained_models.append(model)
            
        # 2. Train 1 Cross-Attention Model
        cross_attn_seed = 42 + n_baseline
        set_seed(cross_attn_seed)
        train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
        
        ca_model = CrossAttentionNet().to(device)
        ca_optimizer = AdamW(ca_model.parameters(), lr=1e-3, weight_decay=1e-4)
        ca_model.train()
        for epoch in range(epochs):
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                ca_optimizer.zero_grad()
                out = ca_model(x)
                loss = pinball_loss(y, out[:,0], q_low) + pinball_loss(y, out[:,1], q_high)
                loss.backward()
                ca_optimizer.step()
        trained_models.append(ca_model)
        
        # --- STEP 3: SOUND CONFORMAL CALIBRATION OF THE ENSEMBLE ---
        # Average uncalibrated bounds FIRST across all ensemble members, THEN compute conformity scores
        for m in trained_models:
            m.eval()
            
        ensemble_calib_scores = []
        with torch.no_grad():
            for x_cal, y_cal in calib_loader:
                x_cal_dev = x_cal.to(device)
                y_cal_real = torch.exp(y_cal.to(device) * cat_sigma + cat_mu)
                
                batch_lowers, batch_uppers = [], []
                for m in trained_models:
                    out = m(x_cal_dev)
                    l_raw = torch.exp(out[:,0] * cat_sigma + cat_mu)
                    u_raw = torch.exp(out[:,1] * cat_sigma + cat_mu)
                    batch_lowers.append(l_raw)
                    batch_uppers.append(u_raw)
                
                # Ensemble uncalibrated raw predictions
                avg_l_cal = torch.stack(batch_lowers).mean(dim=0)
                avg_u_cal = torch.stack(batch_uppers).mean(dim=0)
                
                # Ensemble non-conformity score
                batch_scores = torch.max(avg_l_cal - y_cal_real, y_cal_real - avg_u_cal)
                ensemble_calib_scores.append(batch_scores)
                
        ensemble_calib_scores = torch.cat(ensemble_calib_scores).cpu().numpy()
        n_cal = len(ensemble_calib_scores)
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_ensemble = float(np.quantile(ensemble_calib_scores, q_level))
        
        # --- STEP 4: EVALUATE ENSEMBLE ON TEST SET ---
        ensemble_lowers, ensemble_uppers, ys = [], [], []
        model_lowers_all = {i: [] for i in range(len(trained_models))}
        model_uppers_all = {i: [] for i in range(len(trained_models))}
        
        with torch.no_grad():
            for x, y_batch in test_loader:
                x_device = x.to(device)
                y_true = torch.exp(y_batch.to(device) * cat_sigma + cat_mu)
                batch_raw_lowers, batch_raw_uppers = [], []
                
                for i, m in enumerate(trained_models):
                    out = m(x_device)
                    l_raw = torch.exp(out[:,0] * cat_sigma + cat_mu)
                    u_raw = torch.exp(out[:,1] * cat_sigma + cat_mu)
                    batch_raw_lowers.append(l_raw)
                    batch_raw_uppers.append(u_raw)
                    model_lowers_all[i].append(l_raw)
                    model_uppers_all[i].append(u_raw)
                    
                # 1. Ensemble raw bounds
                avg_l_raw = torch.stack(batch_raw_lowers).mean(dim=0)
                avg_u_raw = torch.stack(batch_raw_uppers).mean(dim=0)
                
                # 2. Calibrate the ensemble output ONCE using Q_ensemble
                l_calibrated = torch.clamp(avg_l_raw - q_ensemble, min=0.0)
                u_calibrated = avg_u_raw + q_ensemble
                
                ensemble_lowers.append(l_calibrated)
                ensemble_uppers.append(u_calibrated)
                ys.append(y_true)
                
        l_preds = torch.cat(ensemble_lowers)
        u_preds = torch.cat(ensemble_uppers)
        y_trues = torch.cat(ys)
        
        # Epistemic Uncertainty (Model Disagreement across ensemble members)
        all_l_stacked = torch.stack([torch.cat(model_lowers_all[i]) for i in range(len(trained_models))])
        all_u_stacked = torch.stack([torch.cat(model_uppers_all[i]) for i in range(len(trained_models))])
        interval_var = (all_l_stacked.var(dim=0, unbiased=True) + all_u_stacked.var(dim=0, unbiased=True)) / 2.0
        mean_epistemic_std = torch.sqrt(interval_var).mean().item()
        
        # Metrics
        covered = (y_trues >= l_preds) & (y_trues <= u_preds)
        n_cov = covered.sum().item()
        n_total = len(y_trues)
        picp = covered.float().mean().item()
        mpiw = (u_preds - l_preds).mean().item()
        y_max, y_min = y_trues.max().item(), y_trues.min().item()
        range_y = y_max - y_min if (y_max - y_min) > 0 else 1.0
        nmpiw = mpiw / range_y
        is_score = calculate_interval_score(y_trues, l_preds, u_preds, alpha=alpha)
        cwc_score = calculate_cwc(picp, nmpiw, target_t=target_t)
        
        print(f"PICP (Coverage):   {picp:.4f} ({n_cov}/{n_total})")
        print(f"NMPIW (Width):      ₹{nmpiw:,.4f}")
        print(f"CWC Score:         {cwc_score:.4f}")
        print(f"Interval Score:    {is_score:,.0f}")
        print(f"Epistemic StdDev:  ₹{mean_epistemic_std:,.0f} (Model Disagreement)\\n")

# RUN EXPERIMENT 2
# %time run_cqr_mixed_ensemble(split_dir=r"split_embeddings")
'''

    new_source = header_and_ca + new_cqr_func
    nb["cells"][12]["source"] = [line + "\n" for line in new_source.split("\n")[:-1]] + [new_source.split("\n")[-1]]

    with open("rfp_final.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print("Successfully updated Cell 12 with sound ensemble calibration!")

if __name__ == "__main__":
    update_cell_12()

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. EVALUATION METRICS
# ==========================================

def calculate_interval_score(y_true, lower, upper, alpha=0.05):
    """
    Winkler Interval Score (IS): Penalizes width and coverage violations.
    """
    width = upper - lower
    penalty_lower = np.where(y_true < lower, (2.0 / alpha) * (lower - y_true), 0.0)
    penalty_upper = np.where(y_true > upper, (2.0 / alpha) * (y_true - upper), 0.0)
    return np.mean(width + penalty_lower + penalty_upper)

def calculate_cwc(picp, nmpiw, target_t=0.95, eta=50):
    gamma = 1.0 if picp < target_t else 0.0
    return float(nmpiw + gamma * np.exp(-eta * (picp - target_t)))

def calculate_metrics(y_true, lower, upper, alpha=0.05, cat_name=None):
    """
    Calculates PICP (Coverage), MPIW (Raw Width), NMPIW (Normalized Width), IS, and CWC.
    """
    covered = (y_true >= lower) & (y_true <= upper)
    picp = float(np.mean(covered))
    covered_count = int(np.sum(covered))
    total_count = len(y_true)
    
    mpiw = float(np.mean(upper - lower))
    y_range = float(np.max(y_true) - np.min(y_true))
    nmpiw = float(mpiw / (y_range if y_range > 0 else 1.0))
    
    is_score = float(calculate_interval_score(y_true, lower, upper, alpha=alpha))
    cwc = float(calculate_cwc(picp, nmpiw, target_t=1.0 - alpha))
    
    res = {
        "picp": picp,
        "n_covered": covered_count,
        "n_test": total_count,
        "mpiw": mpiw,
        "nmpiw": nmpiw,
        "cwc": cwc,
        "interval_score": is_score,
        "epistemic_std": 0.0
    }
    if cat_name is not None:
        res["category"] = cat_name
    return res

# ==========================================
# 2. CONFORMAL QUANTILE ENGINE
# ==========================================

def compute_conformal_quantile(calib_scores, alpha=0.05):
    """
    Standard Split-Conformal Finite-Sample Quantile:
    ceil((1 - alpha) * (n + 1)) / n
    """
    n = len(calib_scores)
    level = min(1.0, np.ceil((1.0 - alpha) * (n + 1)) / n)
    # Using method='higher' or standard empirical quantile
    return np.quantile(calib_scores, level, method="higher")

# ==========================================
# 3. BASELINE MODELS
# ==========================================

class PointRegressionNet(nn.Module):
    """
    Baseline: Standard MLP for Point Price Estimation (y_hat).
    Used for Point-Regression + Conformal Residuals baseline.
    """
    def __init__(self, in_features=1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.net(x.float()).squeeze(-1)

class ConcatenationIntervalNet(nn.Module):
    """
    Baseline: Direct Concatenation [img; txt] -> MLP -> [mu1, mu2]
    Without cross-attention, answering Reviewer 1 Weakness 3.
    """
    def __init__(self, in_features=1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        self.out_lower = nn.Linear(128, 1)
        self.out_width = nn.Linear(128, 1)

    def forward(self, x):
        h = self.net(x.float())
        lower = self.out_lower(h)
        width = F.softplus(self.out_width(h)) + 1e-4
        return torch.cat([lower, lower + width], dim=1)

# ==========================================
# 4. TRAINING & EVALUATION FUNCTIONS
# ==========================================

def run_point_regression_conformal(feat_dir, cat_name, epochs=15, alpha=0.05):
    """
    Executes Point Regression + Conformal Baseline:
    1. Trains PointRegressionNet on Train (60%).
    2. Computes absolute residuals R_i = |y_i - y_hat_i| on Calibration (15%).
    3. Finds conformal quantile Q_res.
    4. Evaluates [y_hat - Q_res, y_hat + Q_res] on Test (15%).
    """
    train_data = torch.load(f"{feat_dir}/train/{cat_name}.pt", weights_only=False)
    val_data = torch.load(f"{feat_dir}/val/{cat_name}.pt", weights_only=False)
    calib_data = torch.load(f"{feat_dir}/calib/{cat_name}.pt", weights_only=False)
    test_data = torch.load(f"{feat_dir}/test/{cat_name}.pt", weights_only=False)

    cat_mu = train_data["log_prices"].mean().item()
    cat_sigma = train_data["log_prices"].std().item()

    X_train = train_data["embeddings"]
    y_train = (train_data["log_prices"] - cat_mu) / cat_sigma

    X_calib = calib_data["embeddings"]
    y_calib_real = torch.exp(calib_data["log_prices"]).numpy()

    X_test = test_data["embeddings"]
    y_test_real = torch.exp(test_data["log_prices"]).numpy()

    model = PointRegressionNet(in_features=X_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    # Train
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_train))
        for j in range(0, len(X_train), 32):
            idx = perm[j : j + 32]
            optimizer.zero_grad()
            pred = model(X_train[idx])
            loss = loss_fn(pred, y_train[idx])
            loss.backward()
            optimizer.step()

    # Conformalize on untouched Calibration set
    model.eval()
    with torch.no_grad():
        calib_preds_scaled = model(X_calib).numpy()
        calib_preds_real = np.exp(calib_preds_scaled * cat_sigma + cat_mu)
        calib_residuals = np.abs(y_calib_real - calib_preds_real)
        
        q_res = compute_conformal_quantile(calib_residuals, alpha=alpha)

        # Test Evaluation
        test_preds_scaled = model(X_test).numpy()
        test_preds_real = np.exp(test_preds_scaled * cat_sigma + cat_mu)
        
        lower_real = np.maximum(0.0, test_preds_real - q_res)
        upper_real = test_preds_real + q_res

    return calculate_metrics(y_test_real, lower_real, upper_real, alpha=alpha, cat_name=cat_name)

def run_concatenation_conformal(feat_dir, cat_name, epochs=15, alpha=0.05):
    """
    Executes Simple Feature Concatenation + Conformal Baseline:
    1. Trains ConcatenationIntervalNet with Pinball / Tube Loss.
    2. Computes non-conformity scores on Calibration set.
    3. Conformalizes intervals and evaluates on Test.
    """
    train_data = torch.load(f"{feat_dir}/train/{cat_name}.pt", weights_only=False)
    calib_data = torch.load(f"{feat_dir}/calib/{cat_name}.pt", weights_only=False)
    test_data = torch.load(f"{feat_dir}/test/{cat_name}.pt", weights_only=False)

    cat_mu = train_data["log_prices"].mean().item()
    cat_sigma = train_data["log_prices"].std().item()

    X_train = train_data["embeddings"]
    y_train = (train_data["log_prices"] - cat_mu) / cat_sigma

    X_calib = calib_data["embeddings"]
    y_calib_real = torch.exp(calib_data["log_prices"]).numpy()

    X_test = test_data["embeddings"]
    y_test_real = torch.exp(test_data["log_prices"]).numpy()

    model = ConcatenationIntervalNet(in_features=X_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Pinball loss for [alpha/2, 1 - alpha/2]
    q_low, q_high = alpha / 2.0, 1.0 - alpha / 2.0
    def pinball(y, pred, q):
        err = y - pred
        return torch.max(q * err, (q - 1.0) * err).mean()

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_train))
        for j in range(0, len(X_train), 32):
            idx = perm[j : j + 32]
            optimizer.zero_grad()
            out = model(X_train[idx])
            loss = pinball(y_train[idx], out[:, 0], q_low) + pinball(y_train[idx], out[:, 1], q_high)
            loss.backward()
            optimizer.step()

    # Calibrate on untouched Calibration set
    model.eval()
    with torch.no_grad():
        calib_out = model(X_calib)
        l_cal = np.exp(calib_out[:, 0].numpy() * cat_sigma + cat_mu)
        u_cal = np.exp(calib_out[:, 1].numpy() * cat_sigma + cat_mu)
        calib_scores = np.maximum(l_cal - y_calib_real, y_calib_real - u_cal)
        
        q_val = compute_conformal_quantile(calib_scores, alpha=alpha)

        # Test
        test_out = model(X_test)
        l_test = np.maximum(0.0, np.exp(test_out[:, 0].numpy() * cat_sigma + cat_mu) - q_val)
        u_test = np.exp(test_out[:, 1].numpy() * cat_sigma + cat_mu) + q_val

    return calculate_metrics(y_test_real, l_test, u_test, alpha=alpha, cat_name=cat_name)

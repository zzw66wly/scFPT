"""Exact full-cell distributional and mean evaluation metrics used in the scFPT paper."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, wasserstein_distance
import torch


def get_fixed_sw_directions(n_genes: int) -> torch.Tensor:
    """1,024 fixed unit projection vectors (seeds 0-3 x 256) for reproducible SW_1."""
    blocks = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        d = rng.standard_normal((256, n_genes))
        blocks.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    return torch.from_numpy(np.concatenate(blocks, axis=0).T.copy())  # [G, 1024] float64


def evaluate_condition_pair(
    pred: np.ndarray,
    real: np.ndarray,
    ctrl_mean: np.ndarray | None = None,
    *,
    sw_dirs: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute exact full-cell mean and distributional metrics for one perturbation condition.

    Args:
        pred: Predicted cells [M, G] (nonnegative log-expression).
        real: Measured treated cells [N, G].
        ctrl_mean: Optional control mean vector [G] for Delta Pearson (P_Delta).
        sw_dirs: Optional precomputed [G, 1024] unit directions for Sliced Wasserstein-1.
    """
    X = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(real, dtype=np.float64)
    m, g = X.shape
    n = Y.shape[0]
    if Y.shape[1] != g:
        raise ValueError("Gene dimension mismatch between pred and real")

    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(Y)

    # Pairwise Euclidean distances (exact float64, explicit zero diagonal)
    dxx = torch.cdist(Xt, Xt, p=2.0)
    dyy = torch.cdist(Yt, Yt, p=2.0)
    dxx.fill_diagonal_(0.0)
    dyy.fill_diagonal_(0.0)
    dxy = torch.cdist(Xt, Yt, p=2.0)

    dxy_mean = float(dxy.mean().item())
    dxx_v = float(dxx.sum().item()) / (m * m)
    dyy_v = float(dyy.sum().item()) / (n * n)
    energy_v = max(0.0, 2.0 * dxy_mean - dxx_v - dyy_v)

    dxx_u = float(dxx.sum().item()) / (m * (m - 1)) if m > 1 else 0.0
    dyy_u = float(dyy.sum().item()) / (n * (n - 1)) if n > 1 else 0.0
    energy_u = 2.0 * dxy_mean - dxx_u - dyy_u

    # Unbiased RBF-MMD^2 with real-side median heuristic s^2 = 0.5 * median_{i<j} ||Y_i - Y_j||^2
    dyy_sq = dyy * dyy
    triu = torch.triu(torch.ones((n, n), dtype=torch.bool), diagonal=1)
    upper_sq = dyy_sq[triu]
    s2 = float(0.5 * torch.median(upper_sq).item()) if upper_sq.numel() > 0 else 1.0
    if s2 <= 1e-12:
        s2 = 1.0
    kxx = torch.exp(-(dxx * dxx) / (2.0 * s2))
    kyy = torch.exp(-dyy_sq / (2.0 * s2))
    kxy = torch.exp(-(dxy * dxy) / (2.0 * s2))
    kxx_off = float((kxx.sum().item() - m) / (m * (m - 1))) if m > 1 else 0.0
    kyy_off = float((kyy.sum().item() - n) / (n * (n - 1))) if n > 1 else 0.0
    mmd2_unbiased = kxx_off + kyy_off - 2.0 * float(kxy.mean().item())

    # Sliced Wasserstein-1 (1,024 fixed unit directions)
    D_T = get_fixed_sw_directions(g) if sw_dirs is None else sw_dirs
    xp = torch.sort(Xt @ D_T, dim=0).values.numpy()
    yp = torch.sort(Yt @ D_T, dim=0).values.numpy()
    if m == n:
        sw1 = float(np.abs(xp - yp).mean())
    else:
        sw1 = float(np.mean([wasserstein_distance(xp[:, j], yp[:, j]) for j in range(D_T.shape[1])]))

    # Per-gene 1D Wasserstein-1
    if m == n:
        w1_gene = float(np.abs(np.sort(X, axis=0) - np.sort(Y, axis=0)).mean())
    else:
        w1_gene = float(np.mean([wasserstein_distance(X[:, j], Y[:, j]) for j in range(g)]))

    # Zero-fraction MAE & mean metrics
    zf_pred = (X == 0.0).mean(axis=0)
    zf_real = (Y == 0.0).mean(axis=0)
    zf_mae = float(np.abs(zf_pred - zf_real).mean())

    mu_pred = X.mean(axis=0)
    mu_real = Y.mean(axis=0)
    diff = mu_pred - mu_real
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    l2 = float(np.linalg.norm(diff))

    out = {
        "mse": mse,
        "mae": mae,
        "l2": l2,
        "energy_v": energy_v,
        "energy_u": energy_u,
        "mmd2_unbiased": mmd2_unbiased,
        "sw1": sw1,
        "w1_gene": w1_gene,
        "zero_frac_mae": zf_mae,
    }
    if ctrl_mean is not None:
        cm = np.asarray(ctrl_mean, dtype=np.float64)
        dp, dr = mu_pred - cm, mu_real - cm
        out["pearson_delta"] = float(pearsonr(dp, dr).statistic) if (np.std(dp) > 1e-12 and np.std(dr) > 1e-12) else 0.0
    return out

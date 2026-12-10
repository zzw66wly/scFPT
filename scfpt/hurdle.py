"""Stage 3 (Factor 3): Training-free Poisson-inspired Hurdle support calibration (Eqs. 6-7).

This module is completely model-agnostic and can be applied directly to scFPT
or any continuous perturbation predictor (e.g., STATE-HVG, Linear Ridge) using
only training-control statistics (mu0, p0) with zero test-set leakage.
"""

from __future__ import annotations

import numpy as np


def fit_ctrl_hurdle_params(ctrl_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate gene-wise control mean (mu0) and nonzero detection rate (p0) from training controls."""
    c = np.asarray(ctrl_train, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] < 1:
        raise ValueError("ctrl_train must be a nonempty 2D array [N_ctrl, G]")
    mu0 = c.mean(axis=0)
    p0 = (c > 0.0).mean(axis=0)
    return mu0, p0


def hurdle_support_project(
    x_bare: np.ndarray,
    mu0: np.ndarray,
    p0: np.ndarray,
    *,
    gamma: float = 1.0,
) -> np.ndarray:
    """Apply deterministic Top-k_g Poisson-Hurdle support projection conserving m_g = max(mean(x_bare), 0).

    Args:
        x_bare: Predicted cell expression matrix [S, G] (unclipped bare endpoint or continuous output).
        mu0: Training-control gene means [G].
        p0: Training-control gene nonzero detection rates [G].
        gamma: Calibration exponent (frozen at 1.0 in the paper).

    Returns:
        Calibrated strictly nonnegative expression matrix [S, G] in float32.
    """
    xf = np.asarray(x_bare, dtype=np.float64)
    if xf.ndim != 2 or xf.shape[0] < 1:
        raise ValueError("x_bare must be a nonempty 2D array [S, G]")
    x_pos = np.clip(xf, 0.0, None)
    n_cells, n_genes = xf.shape
    mu_star = np.clip(xf.mean(axis=0), 0.0, None)

    # Eq. (6): Monotone control-anchored target detection rate p_g^*
    valid = (mu0 > 1e-6) & (p0 > 1e-6) & (p0 < 1.0 - 1e-5)
    alpha = np.zeros(n_genes, dtype=np.float64)
    alpha[valid] = -np.log1p(-p0[valid]) / mu0[valid]
    med_alpha = float(np.median(alpha[valid])) if valid.any() else 1.5

    ratio = np.where(mu0 > 1e-6, mu_star / np.maximum(mu0, 1e-6), 1.0)
    log_q0 = np.where(valid, np.log1p(-p0), -med_alpha * mu_star)
    log_q_star = np.where(
        valid,
        log_q0 * np.power(np.maximum(ratio, 0.0), float(gamma)),
        -med_alpha * mu_star,
    )
    p_star = 1.0 - np.exp(np.clip(log_q_star, -30.0, 0.0))
    p_star = np.where(p0 >= 1.0 - 1e-5, 1.0, p_star)

    # Active-cell budget k_g = clip(round(S * p_g^*), 1, S) for m_g > 1e-12
    k = np.rint(n_cells * p_star).astype(np.int64)
    k = np.where(mu_star > 1e-12, np.clip(k, 1, n_cells), 0)

    # Eq. (7): Deterministic Top-k_g selection ranked by bare output + exact mean-conserving rescale
    order = np.argsort(-xf, axis=0, kind="mergesort")
    ranks = np.empty_like(order)
    ranks[order, np.arange(n_genes)[None, :]] = np.arange(n_cells)[:, None]
    mask = ranks < k[None, :]

    kept = np.where(mask, x_pos, 0.0)
    kept_mean = kept.mean(axis=0)
    scale = np.where(kept_mean > 1e-12, mu_star / np.maximum(kept_mean, 1e-12), 0.0)
    out = kept * scale[None, :]
    out[:, mu_star <= 1e-12] = 0.0
    return out.astype(np.float32)

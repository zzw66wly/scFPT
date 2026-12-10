#!/usr/bin/env python3
"""Apply training-free Stage 3 Poisson-Hurdle calibration to ANY predictor's .h5ad export."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scfpt.hurdle import fit_ctrl_hurdle_params, hurdle_support_project


def to_dense(x: np.ndarray | sparse.spmatrix) -> np.ndarray:
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply zero-parameter Poisson-Hurdle calibration to predicted single-cell exports."
    )
    parser.add_argument("--pred-h5ad", type=Path, required=True, help="Input predicted .h5ad file.")
    parser.add_argument("--train-ctrl-h5ad", type=Path, required=True, help="Training control cells .h5ad file.")
    parser.add_argument("--output-h5ad", type=Path, required=True, help="Output calibrated .h5ad file.")
    parser.add_argument("--cond-col", type=str, default="condition", help="obs column naming perturbation conditions.")
    parser.add_argument("--ctrl-label", type=str, default="non-targeting", help="Control label to skip/copy verbatim.")
    parser.add_argument("--gamma", type=float, default=1.0, help="Hurdle calibration exponent (default: 1.0).")
    args = parser.parse_args()

    pred_ad = ad.read_h5ad(args.pred_h5ad)
    ctrl_ad = ad.read_h5ad(args.train_ctrl_h5ad)

    if list(pred_ad.var_names) != list(ctrl_ad.var_names):
        ctrl_ad = ctrl_ad[:, pred_ad.var_names].copy()

    ctrl_x = to_dense(ctrl_ad.X)
    if args.cond_col in ctrl_ad.obs.columns and (ctrl_ad.obs[args.cond_col].astype(str) == args.ctrl_label).any():
        ctrl_x = ctrl_x[(ctrl_ad.obs[args.cond_col].astype(str) == args.ctrl_label).to_numpy()]

    mu0, p0 = fit_ctrl_hurdle_params(ctrl_x)
    X_in = to_dense(pred_ad.X).astype(np.float32, copy=False)
    X_out = X_in.copy()

    conds = pred_ad.obs[args.cond_col].astype(str).to_numpy()
    for cond in np.unique(conds):
        if cond == args.ctrl_label:
            continue
        idx = np.flatnonzero(conds == cond)
        X_out[idx] = hurdle_support_project(X_in[idx], mu0, p0, gamma=args.gamma)

    out_ad = pred_ad.copy()
    out_ad.X = X_out
    args.output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    out_ad.write_h5ad(args.output_h5ad)
    print(f"Hurdle-calibrated export saved to {args.output_h5ad}")


if __name__ == "__main__":
    main()

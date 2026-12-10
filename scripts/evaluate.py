#!/usr/bin/env python3
"""Evaluate predicted .h5ad against ground-truth .h5ad on mean and distributional metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scfpt.metrics import evaluate_condition_pair, get_fixed_sw_directions


def to_dense(x: np.ndarray | sparse.spmatrix) -> np.ndarray:
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate single-cell perturbation predictions.")
    parser.add_argument("--pred-h5ad", type=Path, required=True, help="Predicted .h5ad file.")
    parser.add_argument("--real-h5ad", type=Path, required=True, help="Ground-truth .h5ad file.")
    parser.add_argument("--cond-col", type=str, default="condition", help="obs column naming perturbation conditions.")
    parser.add_argument("--ctrl-label", type=str, default="non-targeting", help="Control condition label.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON path for summary report.")
    args = parser.parse_args()

    pred_ad = ad.read_h5ad(args.pred_h5ad)
    real_ad = ad.read_h5ad(args.real_h5ad)
    if list(pred_ad.var_names) != list(real_ad.var_names):
        pred_ad = pred_ad[:, real_ad.var_names].copy()

    X_pred = to_dense(pred_ad.X)
    X_real = to_dense(real_ad.X)
    c_pred = pred_ad.obs[args.cond_col].astype(str).to_numpy()
    c_real = real_ad.obs[args.cond_col].astype(str).to_numpy()

    ctrl_mask = c_real == args.ctrl_label
    ctrl_mean = X_real[ctrl_mask].mean(axis=0) if bool(ctrl_mask.any()) else None
    sw_dirs = get_fixed_sw_directions(X_real.shape[1])

    shared = sorted(set(c_pred) & set(c_real) - {args.ctrl_label})
    if not shared:
        raise ValueError("No shared non-control perturbation conditions found between pred and real")

    per_cond = {}
    for cond in shared:
        p_idx = np.flatnonzero(c_pred == cond)
        r_idx = np.flatnonzero(c_real == cond)
        per_cond[cond] = evaluate_condition_pair(X_pred[p_idx], X_real[r_idx], ctrl_mean=ctrl_mean, sw_dirs=sw_dirs)

    metric_names = list(next(iter(per_cond.values())).keys())
    summary = {k: float(np.mean([per_cond[c][k] for c in shared])) for k in metric_names}
    summary["n_conditions"] = len(shared)

    print(json.dumps(summary, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps({"summary": summary, "per_condition": per_cond}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

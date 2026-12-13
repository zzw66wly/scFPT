#!/usr/bin/env python3
"""Convert a preprocessed AnnData (.h5ad) perturbation dataset into an scFPT .pt pack."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
import torch


def build_pack_from_h5ad(
    h5ad_path: Path,
    output_path: Path,
    *,
    cond_col: str = "condition",
    split_col: str = "split",
    context_col: str | None = None,
    mode_col: str | None = None,
    ctrl_label: str = "non-targeting",
    combo_sep: str = "+",
    min_cells: int = 1,
) -> dict[str, object]:
    """Pack an AnnData object into the exact dictionary format consumed by scfpt/data.py."""
    adata = ad.read_h5ad(h5ad_path)
    X = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    counts = torch.from_numpy(np.asarray(X, dtype=np.float32))
    gene_names = [str(g) for g in adata.var_names]

    conds = adata.obs[cond_col].astype(str).to_numpy()
    splits = adata.obs[split_col].astype(str).to_numpy()
    contexts_arr = adata.obs[context_col].astype(str).to_numpy() if context_col else np.full(len(conds), "default")
    modes_arr = adata.obs[mode_col].astype(str).to_numpy() if mode_col else np.full(len(conds), "perturbation")

    context_vocab = sorted(set(contexts_arr.tolist()))
    ctx_to_id = {c: i for i, c in enumerate(context_vocab)}
    mode_vocab = sorted(set(modes_arr.tolist()))
    mode_to_id = {m: i for i, m in enumerate(mode_vocab)}

    # Collect control cell indices per cellular context
    ctrl_by_ctx: dict[int, torch.Tensor] = {}
    for ctx_name, ctx_id in ctx_to_id.items():
        ctrl_idx = np.flatnonzero((conds == ctrl_label) & (contexts_arr == ctx_name))
        if len(ctrl_idx) > 0:
            ctrl_by_ctx[ctx_id] = torch.from_numpy(ctrl_idx.astype(np.int64))

    # Build target vocabulary from all non-control perturbation tokens
    target_set: set[str] = set()
    for c in set(conds.tolist()):
        if c == ctrl_label:
            continue
        for tok in c.split(combo_sep):
            tok = tok.strip()
            if tok and tok != ctrl_label and tok.lower() != "ctrl":
                target_set.add(tok)
    gene_vocab = sorted(target_set)
    tgt_to_id = {t: i for i, t in enumerate(gene_vocab)}

    groups = []
    # Group non-control cells by (split, context, condition, mode)
    keys = sorted(
        {
            (str(sp), str(cx), str(cd), str(md))
            for sp, cx, cd, md in zip(splits, contexts_arr, conds, modes_arr)
            if cd != ctrl_label and sp in ("train", "val", "test")
        }
    )
    for sp, cx, cd, md in keys:
        idx = np.flatnonzero((splits == sp) & (contexts_arr == cx) & (conds == cd) & (modes_arr == md))
        if len(idx) < min_cells:
            continue
        ctx_id = ctx_to_id[cx]
        if ctx_id not in ctrl_by_ctx:
            raise ValueError(f"No control cells ({ctrl_label!r}) found for context {cx!r}")
        tokens = [t.strip() for t in cd.split(combo_sep) if t.strip() and t.strip() != ctrl_label and t.strip().lower() != "ctrl"]
        gene_ids = [tgt_to_id[t] for t in tokens]
        groups.append(
            {
                "split": sp,
                "context": ctx_id,
                "genes": gene_ids,
                "mode": mode_to_id[md],
                "rows": torch.from_numpy(idx.astype(np.int64)),
                "controls": ctrl_by_ctx[ctx_id],
            }
        )

    pack = {
        "counts": counts,
        "gene_names": gene_names,
        "gene_vocab": gene_vocab,
        "contexts": context_vocab,
        "modes": mode_vocab,
        "groups": groups,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pack, output_path)
    return {
        "n_cells": int(counts.shape[0]),
        "n_genes": len(gene_names),
        "n_targets": len(gene_vocab),
        "n_contexts": len(context_vocab),
        "n_groups": len(groups),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a perturbation .h5ad dataset into an scFPT .pt pack.")
    parser.add_argument("--h5ad", type=Path, required=True, help="Input .h5ad file (log-normalized nonnegative expression).")
    parser.add_argument("--output", type=Path, required=True, help="Output .pt pack path.")
    parser.add_argument("--cond-col", type=str, default="condition", help="obs column naming perturbation conditions.")
    parser.add_argument("--split-col", type=str, default="split", help="obs column with values in {train, val, test}.")
    parser.add_argument("--context-col", type=str, default=None, help="Optional obs column for cell line / context.")
    parser.add_argument("--mode-col", type=str, default=None, help="Optional obs column for perturbation modality.")
    parser.add_argument("--ctrl-label", type=str, default="non-targeting", help="Control label in --cond-col.")
    parser.add_argument("--combo-sep", type=str, default="+", help="Delimiter for multi-perturbation names (default: '+').")
    parser.add_argument("--min-cells", type=int, default=1, help="Minimum treated cells required per condition.")
    args = parser.parse_args()

    summary = build_pack_from_h5ad(
        args.h5ad,
        args.output,
        cond_col=args.cond_col,
        split_col=args.split_col,
        context_col=args.context_col,
        mode_col=args.mode_col,
        ctrl_label=args.ctrl_label,
        combo_sep=args.combo_sep,
        min_cells=args.min_cells,
    )
    print(f"Saved scFPT pack to {args.output}: {summary}")


if __name__ == "__main__":
    main()

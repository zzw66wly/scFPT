#!/usr/bin/env python3
"""One-step scFPT inference with optional Stage 3 Poisson-Hurdle export calibration."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scfpt.config import scFPTConfig
from scfpt.data import collect_context_controls, load_data_pack
from scfpt.hurdle import fit_ctrl_hurdle_params, hurdle_support_project
from scfpt.model import TransportConditions
from scfpt.trainer import build_model_from_pack


@torch.no_grad()
def predict_split(
    checkpoint_path: Path,
    *,
    split: str = "test",
    output_path: Path,
    apply_hurdle: bool = True,
    gamma: float = 1.0,
    use_ema: bool = True,
    chunk_size: int = 128,
    seed: int = 7,
    device_str: str = "cuda",
) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = scFPTConfig.from_dict(ckpt["config"])
    data = load_data_pack(cfg.data_path)

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    model = build_model_from_pack(cfg, data).to(device)
    state_key = "ema_state" if (use_ema and "ema_state" in ckpt) else "model_state"
    model.load_state_dict(ckpt[state_key], strict=True)
    model.eval()

    train_groups = [g for g in data["groups"] if g["split"] == "train"]
    eval_groups = [g for g in data["groups"] if g["split"] == split]
    if not eval_groups:
        raise ValueError(f"No groups found for split={split!r}")

    # Fit Stage 3 Hurdle parameters (and dynamic target control-pool anchor for unseen zero-shot contexts)
    hurdle_params: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ctx_id in sorted({int(g["context"]) for g in eval_groups}):
        is_unseen_ctx = not bool(model.train_ctrl_mean_valid[ctx_id])
        if apply_hurdle or (is_unseen_ctx and cfg.model.eval_ctrl_pool_anchor):
            ctrl_cells, seen_in_train = collect_context_controls(data, train_groups, eval_groups, ctx_id)
            mu0, p0 = fit_ctrl_hurdle_params(ctrl_cells)
            if apply_hurdle:
                hurdle_params[ctx_id] = (mu0, p0)
            if is_unseen_ctx and cfg.model.eval_ctrl_pool_anchor:
                model.set_eval_dynamic_ctrl_mean(ctx_id, mu0)
                src_n = int(model.train_ctrl_mean_valid.sum().item())
                print(
                    f"[Zero-Shot] Attached dynamic target control-pool anchor for unseen context {ctx_id} "
                    f"({len(ctrl_cells)} controls, seen_in_train={seen_in_train}) "
                    f"with output-space ensembling across {src_n} trained source contexts."
                )

    gene_vocab = [str(x) for x in data["gene_vocab"]]
    gene_names = [str(x) for x in data["gene_names"]]
    counts = data["counts"]
    gen = torch.Generator().manual_seed(seed)

    all_preds: list[np.ndarray] = []
    obs_rows: list[dict[str, object]] = []

    for g in eval_groups:
        n_cells = len(g["rows"])
        ctx_id = int(g["context"])
        genes = [int(x) for x in g["genes"]]
        pert_label = "+".join(gene_vocab[idx] for idx in genes)
        c_pool = torch.as_tensor(g["controls"], dtype=torch.long).cpu()
        mode_val = g.get("mode", 0)

        cond_chunks: list[np.ndarray] = []
        remaining = n_cells
        while remaining > 0:
            s = min(chunk_size, remaining)
            c_idx = c_pool[torch.randint(len(c_pool), (s,), generator=gen)]
            z0 = torch.as_tensor(counts[c_idx], dtype=torch.float32).unsqueeze(0).to(device)
            t_ids = torch.tensor([genes], dtype=torch.long, device=device)
            if isinstance(mode_val, (list, tuple)):
                m_ids = torch.tensor([list(mode_val)], dtype=torch.long, device=device)
            else:
                m_ids = torch.full_like(t_ids, int(mode_val))
            c_ids = torch.tensor([ctx_id], dtype=torch.long, device=device)

            bare = model.sample_bare(TransportConditions(z0, t_ids, m_ids, c_ids))[0].cpu().numpy()
            cond_chunks.append(bare)
            remaining -= s

        bare_cond = np.concatenate(cond_chunks, axis=0)
        if apply_hurdle:
            mu0, p0 = hurdle_params[ctx_id]
            pred_cond = hurdle_support_project(bare_cond, mu0, p0, gamma=gamma)
        else:
            pred_cond = np.clip(bare_cond, 0.0, None).astype(np.float32)

        all_preds.append(pred_cond)
        obs_rows.extend({"condition": pert_label, "context": ctx_id} for _ in range(n_cells))

    X = np.concatenate(all_preds, axis=0)
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(obs_rows),
        var=pd.DataFrame(index=gene_names),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    print(f"Saved {X.shape[0]} predicted cells across {len(eval_groups)} conditions to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one-step scFPT inference and export .h5ad.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained checkpoint (.pt).")
    parser.add_argument("--output", type=Path, required=True, help="Output .h5ad path.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Evaluation split.")
    parser.add_argument("--no-hurdle", action="store_true", help="Disable Stage 3 Poisson-Hurdle calibration.")
    parser.add_argument("--gamma", type=float, default=1.0, help="Poisson-Hurdle exponent (default: 1.0).")
    parser.add_argument("--no-ema", action="store_true", help="Use raw weights instead of EMA weights.")
    parser.add_argument("--chunk-size", type=int, default=128, help="Cells per one-step forward pass.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for control draws.")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device (cuda or cpu).")
    args = parser.parse_args()

    predict_split(
        args.checkpoint,
        split=args.split,
        output_path=args.output,
        apply_hurdle=not args.no_hurdle,
        gamma=args.gamma,
        use_ema=not args.no_ema,
        chunk_size=args.chunk_size,
        seed=args.seed,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()

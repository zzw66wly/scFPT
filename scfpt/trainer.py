"""Fixed-budget epoch trainer with EMA weights and leak-free reference setup."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn

from .config import scFPTConfig
from .data import (
    attach_training_condition_means,
    build_epoch_plan,
    build_single_delta_bank,
    build_target_to_panel_idx,
    build_train_ctrl_means_by_context,
    build_train_delta_basis,
    build_train_mean_delta_ref_by_context,
    collate_training_batch,
    compute_train_condition_deltas,
    load_data_pack,
    load_feature_bank,
)
from .losses import scfpt_loss
from .model import scFPT


class ModelEMA:
    """Exponential moving average of trainable model parameters (frozen buffers kept exact)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.param_names = {name for name, _ in model.named_parameters()}
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.param_names and v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def attach_training_references(model: scFPT, data: dict[str, Any], cfg: scFPTConfig) -> list[dict[str, Any]]:
    """Build and attach all training-only buffers/references (SVD U_128, cis map, control/delta refs)."""
    train_groups = [g for g in data["groups"] if g["split"] == "train"]
    if not train_groups:
        raise ValueError("Data pack contains no training groups")

    train_groups = attach_training_condition_means(
        data,
        train_groups,
        set_size=cfg.train.set_size,
        condition_balanced=cfg.train.condition_balanced_mean,
    )

    ctrl_means, ctrl_valid, _ = build_train_ctrl_means_by_context(data, train_groups, cfg.model.n_contexts)
    model.train_ctrl_mean.copy_(ctrl_means.to(model.train_ctrl_mean.device))
    model.train_ctrl_mean_valid.copy_(ctrl_valid.to(model.train_ctrl_mean_valid.device))
    model.train_ctrl_mean_ref = ctrl_means

    deltas, ctx_ids = compute_train_condition_deltas(data, train_groups, ctrl_means, ctrl_valid)
    model.train_mean_delta_ref = build_train_mean_delta_ref_by_context(deltas, ctx_ids, cfg.model.n_contexts)

    if cfg.model.mean_basis_dim > 0 and hasattr(model.mean_response, "mean_basis"):
        basis = build_train_delta_basis(deltas, cfg.model.mean_basis_dim)
        model.mean_response.mean_basis.copy_(basis.to(model.mean_response.mean_basis.device))

    if cfg.model.cis_head and hasattr(model.mean_response, "target_to_panel_idx"):
        panel_map = build_target_to_panel_idx(data["gene_names"], data["gene_vocab"])
        model.mean_response.target_to_panel_idx.copy_(panel_map.to(model.mean_response.target_to_panel_idx.device))

    if cfg.loss.single_anchor_weight > 0 and cfg.model.additive_combo:
        bank, valid = build_single_delta_bank(data, train_groups, cfg.model.n_targets)
        model.single_delta_bank = bank
        model.single_delta_bank_valid = valid
        model.expose_single_deltas = True

    return train_groups


def build_model_from_pack(cfg: scFPTConfig, data: dict[str, Any]) -> scFPT:
    """Instantiate scFPT with dimensions inferred from the data pack and feature banks."""
    gene_vocab = [str(x) for x in data["gene_vocab"]]
    cfg.model.n_genes = len(data["gene_names"])
    cfg.model.n_targets = len(gene_vocab)
    cfg.model.n_contexts = max(1, len(data.get("contexts", [0])))
    cfg.model.n_modes = max(1, len(data.get("modes", [0])))

    features, available = load_feature_bank(
        cfg.features_path, gene_vocab, aliases_path=cfg.feature_aliases_path or None
    )
    cfg.model.feature_dim = int(features.shape[1])

    aux_features, aux_available = None, None
    if cfg.aux_features_path:
        aux_features, aux_available = load_feature_bank(
            cfg.aux_features_path, gene_vocab, aliases_path=cfg.feature_aliases_path or None
        )
        cfg.model.aux_feature_dim = int(aux_features.shape[1])
    else:
        cfg.model.aux_feature_dim = 0

    return scFPT(cfg.model, features, available, aux_features, aux_available)


def train_scfpt(cfg: scFPTConfig) -> Path:
    """Train scFPT end-to-end and save final EMA + raw checkpoints to cfg.run_dir."""
    seed_everything(cfg.train.seed)
    device = torch.device(cfg.train.device if (cfg.train.device == "cpu" or torch.cuda.is_available()) else "cpu")

    data = load_data_pack(cfg.data_path)
    model = build_model_from_pack(cfg, data).to(device)
    train_groups = attach_training_references(model, data, cfg)

    out_dir = Path(cfg.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "config.json")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    ema = ModelEMA(model, decay=cfg.train.ema_decay)

    use_bf16 = device.type == "cuda" and cfg.train.precision.lower() == "bf16"
    amp_ctx = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16))
        if use_bf16
        else nullcontext
    )

    gen = torch.Generator().manual_seed(cfg.train.seed)
    global_step = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        t0 = time.time()
        plan = build_epoch_plan(train_groups, set_size=cfg.train.set_size, seed=cfg.train.seed, epoch=epoch)
        running: dict[str, float] = {}
        n_batches = 0

        for start in range(0, len(plan), cfg.train.batch_size):
            batch_items = plan[start : start + cfg.train.batch_size]
            conditions, targets = collate_training_batch(
                data,
                train_groups,
                batch_items,
                set_size=cfg.train.set_size,
                generator=gen,
                device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                losses = scfpt_loss(
                    model,
                    conditions,
                    targets,
                    cfg.loss,
                    clean_mean_context=cfg.train.clean_mean_context,
                )
            losses["loss"].backward()
            if cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            ema.update(model)

            global_step += 1
            n_batches += 1
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.detach().item())

            if cfg.train.log_every > 0 and global_step % cfg.train.log_every == 0:
                print(
                    f"[epoch {epoch:03d} | step {global_step:05d}] "
                    f"loss={losses['loss'].item():.4f} "
                    f"mean_mse={losses['mean_mse'].item():.5f} "
                    f"ep={losses['endpoint_mse'].item():.5f} "
                    f"energy={losses['energy'].item():.4f} "
                    f"mmd={losses['mmd'].item():.5f}",
                    flush=True,
                )

        epoch_stats = {k: v / max(1, n_batches) for k, v in running.items()}
        epoch_stats.update(epoch=epoch, step=global_step, seconds=round(time.time() - t0, 2))
        history.append(epoch_stats)

        if epoch % cfg.train.save_every == 0 or epoch == cfg.train.epochs:
            ckpt = {
                "epoch": epoch,
                "step": global_step,
                "config": cfg.to_dict(),
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema_state": ema.state_dict(),
                "gene_names": list(data["gene_names"]),
                "gene_vocab": list(data["gene_vocab"]),
            }
            ckpt_name = "final.pt" if epoch == cfg.train.epochs else f"epoch_{epoch:03d}.pt"
            torch.save(ckpt, out_dir / ckpt_name)

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return out_dir / "final.pt"

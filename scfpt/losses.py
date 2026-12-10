"""Training objectives L_total = L_mean + L_flow matching Eq. (8) and Supplementary Table 5."""

from __future__ import annotations

import math
import torch
from torch import Tensor
import torch.nn.functional as F

from .config import LossConfig
from .model import TransportConditions, scFPT
from .ot import coupled_targets_proximal


def batched_multiscale_mmd(x: Tensor, y: Tensor) -> Tensor:
    """Per-condition multiscale RBF-MMD^2 [B] with detached real-side median bandwidth."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf, yf = x.float(), y.float()
        xx = torch.cdist(xf, xf).square()
        yy = torch.cdist(yf, yf).square()
        xy = torch.cdist(xf, yf).square()
        with torch.no_grad():
            valid = (~torch.eye(yf.shape[1], device=yf.device, dtype=torch.bool))[None] & (yy > 1e-8)
            counts = valid.flatten(1).sum(dim=1)
            ordered = yy.masked_fill(~valid, torch.inf).flatten(1).sort(dim=1).values
            indices = (counts - 1).clamp_min(0) // 2
            scale = ordered.gather(1, indices[:, None]).squeeze(1)
            scale = torch.where(counts > 0, scale, torch.ones_like(scale)).clamp_min(1e-6)
        factors = xf.new_tensor([0.5, 1.0, 2.0, 4.0])
        denom = 2.0 * scale[:, None, None, None] * factors[None, :, None, None]
        values = (
            (-xx[:, None] / denom).exp().mean((-2, -1))
            + (-yy[:, None] / denom).exp().mean((-2, -1))
            - 2.0 * (-xy[:, None] / denom).exp().mean((-2, -1))
        )
        return values.mean(dim=1).clamp_min(0.0)


def batched_energy_distance(x: Tensor, y: Tensor) -> Tensor:
    """Differentiable batched Energy Distance [B] normalized by sqrt(G)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf, yf = x.float(), y.float()
        scale = math.sqrt(max(1, xf.shape[-1]))
        xy = torch.cdist(xf, yf, p=2.0).mean((-2, -1)) / scale
        xx = torch.cdist(xf, xf, p=2.0).mean((-2, -1)) / scale
        yy = torch.cdist(yf, yf, p=2.0).mean((-2, -1)) / scale
        return (2.0 * xy - xx - yy).clamp_min(0.0)


def batched_gene_wasserstein1(x: Tensor, y: Tensor) -> Tensor:
    """Differentiable per-gene 1D Wasserstein-1 distance [B]."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf, yf = x.float(), y.float()
        xs = torch.sort(xf, dim=1).values
        ys = torch.sort(yf, dim=1).values
        if xs.shape[1] != ys.shape[1]:
            ys = F.interpolate(
                ys.permute(0, 2, 1), size=xs.shape[1], mode="linear", align_corners=True
            ).permute(0, 2, 1)
        return (xs - ys).abs().mean((-2, -1))


def mean_response_pearson_loss(pred_delta: Tensor, real_delta: Tensor, weights: Tensor | None = None) -> Tensor:
    """Per-condition 1 - Pearson correlation across genes."""
    p = pred_delta.float()
    y = real_delta.float()
    p = p - p.mean(dim=-1, keepdim=True)
    y = y - y.mean(dim=-1, keepdim=True)
    valid = y.square().mean(dim=-1) > 1e-12
    scale = (torch.linalg.vector_norm(p, dim=-1) / math.sqrt(p.shape[-1])).clamp_min(1e-4) * (
        torch.linalg.vector_norm(y, dim=-1) / math.sqrt(y.shape[-1])
    ).clamp_min(1e-6)
    corr = ((p * y).mean(dim=-1) / scale).clamp(-1.0, 1.0)
    if weights is not None:
        return ((1.0 - corr) * valid * weights).mean()
    return (1.0 - corr[valid]).mean() if bool(valid.any()) else p.sum() * 0.0


def scfpt_loss(
    model: scFPT,
    conditions: TransportConditions,
    targets: Tensor,
    loss_cfg: LossConfig,
    *,
    clean_mean_context: bool = True,
) -> dict[str, Tensor]:
    """Compute exact gradient-isolated L_total = L_mean + L_flow (Eq. 8)."""
    z0 = conditions.controls
    real = targets

    # --- Construct centered Sinkhorn OT + proximal paired targets Y^{prox} ---
    with torch.no_grad():
        y_prox = coupled_targets_proximal(
            z0,
            real,
            epsilon=loss_cfg.ot_epsilon,
            iterations=loss_cfg.ot_iterations,
            subspace_genes=loss_cfg.ot_subspace_genes,
            proximal_top_k=loss_cfg.ot_proximal_top_k,
        )
        t = torch.rand(z0.shape[0], device=z0.device)
        z_t = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * y_prox

    # --- Factor 2: Interpolated endpoint MSE + 1-step rollout distributional losses ---
    context = model.encode_conditions(conditions, dropout=model.training)
    pred_interp = model.endpoint(z_t, t, context)
    loss_ep = (pred_interp.float() - y_prox.float()).square().mean()

    rollout_ctx = model.encode_conditions(conditions, dropout=False)
    pred_rollout = model.predict_one_step(z0, rollout_ctx)

    dist_p = F.relu(pred_rollout.float())
    dist_p = dist_p - dist_p.mean(dim=1, keepdim=True)
    dist_y = real.float() - real.float().mean(dim=1, keepdim=True)

    loss_energy = batched_energy_distance(dist_p, dist_y).mean() if loss_cfg.energy_weight > 0 else loss_ep.new_zeros(())
    loss_w1 = batched_gene_wasserstein1(dist_p, dist_y).mean() if loss_cfg.gene_w1_weight > 0 else loss_ep.new_zeros(())
    if loss_cfg.mmd_weight > 0:
        n_sub = min(loss_cfg.mmd_genes, real.shape[-1])
        gene_idx = torch.randperm(real.shape[-1], device=real.device)[:n_sub]
        loss_mmd = batched_multiscale_mmd(dist_p[..., gene_idx], dist_y[..., gene_idx]).mean()
    else:
        loss_mmd = loss_ep.new_zeros(())

    if loss_cfg.proximal_residual_weight > 0:
        mean_only = z0.float() + (pred_rollout.float().mean(dim=1, keepdim=True) - z0.float().mean(dim=1, keepdim=True))
        loss_prox = (pred_rollout.float() - mean_only).square().mean()
    else:
        loss_prox = loss_ep.new_zeros(())

    h_gate = rollout_ctx.heterogeneity_gate
    loss_het = h_gate.abs().mean() if (loss_cfg.heterogeneity_gate_sparsity_weight > 0 and h_gate is not None) else loss_ep.new_zeros(())

    # --- Factor 1: Gradient-isolated population mean supervision ---
    mean_ctx = rollout_ctx if clean_mean_context else context
    ctrl_mean = z0.float().mean(dim=1)
    real_mean = real.float().mean(dim=1) if conditions.mean_target is None else conditions.mean_target.detach().float()
    real_delta = real_mean - ctrl_mean
    weights = conditions.mean_weight.detach().float() if conditions.mean_weight is not None else None

    per_cond_mse = (mean_ctx.mean_delta.float() - real_delta).square().mean(dim=-1)
    loss_mean_mse = (per_cond_mse * weights).mean() if weights is not None else per_cond_mse.mean()
    loss_pearson = mean_response_pearson_loss(mean_ctx.mean_delta, real_delta, weights)

    # Inverse-baseline-weighted relative MSE
    if loss_cfg.mean_rel_mse_weight > 0 and model.train_ctrl_mean_ref is not None:
        ctrl_ref = model.train_ctrl_mean_ref.to(device=real_delta.device, dtype=torch.float32)
        if ctrl_ref.ndim == 2:
            inv_w = 1.0 / (ctrl_ref[conditions.context_ids].clamp_min(0.0) + 0.1)
            inv_w = inv_w / inv_w.mean(dim=-1, keepdim=True).clamp_min(1e-8)
            per_rel = ((mean_ctx.mean_delta.float() - real_delta).square() * inv_w).mean(dim=-1)
        else:
            inv_w = 1.0 / (ctrl_ref.clamp_min(0.0) + 0.1)
            inv_w = inv_w / inv_w.mean().clamp_min(1e-8)
            per_rel = ((mean_ctx.mean_delta.float() - real_delta).square() * inv_w[None]).mean(dim=-1)
        loss_rel_mse = (per_rel * weights).mean() if weights is not None else per_rel.mean()
    else:
        loss_rel_mse = loss_ep.new_zeros(())

    # Context-centered direction loss
    if loss_cfg.centered_delta_dir_weight > 0 and model.train_mean_delta_ref is not None:
        ref = model.train_mean_delta_ref.to(device=real_delta.device, dtype=torch.float32)
        ref_row = ref[conditions.context_ids] if ref.ndim == 2 else ref[None]
        cos = F.cosine_similarity(mean_ctx.mean_delta.float() - ref_row, real_delta - ref_row, dim=-1, eps=1e-6)
        per_dir = 1.0 - cos
        loss_dir = ((per_dir * weights).sum() / weights.sum().clamp_min(1e-8)) if weights is not None else per_dir.mean()
    else:
        loss_dir = loss_ep.new_zeros(())

    # Target-gene Cis MSE (evaluates to 0 automatically when targets are absent from panel, e.g., drugs)
    loss_cis = loss_ep.new_zeros(())
    if loss_cfg.cis_mse_weight > 0 and mean_ctx.cis_delta is not None:
        panel_map = getattr(model.mean_response, "target_to_panel_idx", None)
        if panel_map is not None:
            ids = conditions.target_ids
            pidx = panel_map.to(ids.device)[ids.clamp_min(0)]
            slot_mask = (ids >= 0) & (pidx >= 0)
            if bool(slot_mask.any()):
                hits = torch.zeros_like(real_delta)
                hits.scatter_add_(1, pidx.clamp_min(0), slot_mask.to(real_delta.dtype))
                b_idx, g_idx = (hits > 0).nonzero(as_tuple=True)
                err = (mean_ctx.cis_delta.float()[b_idx, g_idx] - real_delta[b_idx, g_idx]).square()
                loss_cis = (err * weights[b_idx]).mean() if weights is not None else err.mean()

    # Post-clipping log-mean consistency (detached target mean so flow absorbs clipping bias)
    if loss_cfg.clip_mean_consistency_weight > 0:
        target_pos_mean = F.relu(ctrl_mean + mean_ctx.mean_delta.detach().float())
        pos_mean = F.relu(pred_rollout.float()).mean(dim=1)
        loss_clip = (torch.log(pos_mean + 0.05) - torch.log(target_pos_mean + 0.05)).abs().mean()
    else:
        loss_clip = loss_ep.new_zeros(())

    # Combinatorial single-effect anchor supervision & synergy gate sparsity
    loss_single = loss_ep.new_zeros(())
    if (
        loss_cfg.single_anchor_weight > 0
        and mean_ctx.single_deltas is not None
        and mean_ctx.single_deltas_mask is not None
        and model.single_delta_bank is not None
        and model.single_delta_bank_valid is not None
    ):
        bank = model.single_delta_bank.to(device=real_delta.device, dtype=torch.float32)
        bank_valid = model.single_delta_bank_valid.to(device=real_delta.device)
        ids = conditions.target_ids
        safe = ids.clamp_min(0)
        usable = (mean_ctx.single_deltas_mask & (ids >= 0) & bank_valid[safe]).float()
        if weights is not None:
            usable = usable * weights[:, None]
        per_slot = (mean_ctx.single_deltas.float() - bank[safe]).square().mean(dim=-1)
        denom = usable.sum()
        if denom > 0:
            loss_single = (per_slot * usable).sum() / denom

    loss_syn = loss_ep.new_zeros(())
    if (
        loss_cfg.synergy_gate_sparsity_weight > 0
        and mean_ctx.synergy_gate is not None
        and mean_ctx.synergy_gate_mask is not None
        and bool(mean_ctx.synergy_gate_mask.any())
    ):
        loss_syn = mean_ctx.synergy_gate[mean_ctx.synergy_gate_mask].mean()

    loss_mean = (
        loss_cfg.mean_mse_weight * loss_mean_mse
        + loss_cfg.mean_rel_mse_weight * loss_rel_mse
        + loss_cfg.mean_pearson_weight * loss_pearson
        + loss_cfg.centered_delta_dir_weight * loss_dir
        + loss_cfg.cis_mse_weight * loss_cis
        + loss_cfg.single_anchor_weight * loss_single
        + loss_cfg.synergy_gate_sparsity_weight * loss_syn
    )
    loss_flow = (
        loss_cfg.endpoint_mse_weight * loss_ep
        + loss_cfg.energy_weight * loss_energy
        + loss_cfg.mmd_weight * loss_mmd
        + loss_cfg.gene_w1_weight * loss_w1
        + loss_cfg.clip_mean_consistency_weight * loss_clip
        + loss_cfg.heterogeneity_gate_sparsity_weight * loss_het
        + loss_cfg.proximal_residual_weight * loss_prox
    )

    return {
        "loss": loss_mean + loss_flow,
        "loss_mean": loss_mean,
        "loss_flow": loss_flow,
        "mean_mse": loss_mean_mse,
        "mean_rel_mse": loss_rel_mse,
        "mean_pearson": loss_pearson,
        "centered_dir": loss_dir,
        "cis_mse": loss_cis,
        "single_anchor": loss_single,
        "synergy_gate": loss_syn,
        "endpoint_mse": loss_ep,
        "energy": loss_energy,
        "mmd": loss_mmd,
        "gene_w1": loss_w1,
        "clip_mean": loss_clip,
        "het_gate": loss_het,
        "prox_res": loss_prox,
    }

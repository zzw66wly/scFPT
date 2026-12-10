"""Centered 1-to-1 Sinkhorn OT coupling and variance-preserving proximal projection."""

from __future__ import annotations

import math
import torch
from torch import Tensor


@torch.no_grad()
def sinkhorn_coupling(source: Tensor, target: Tensor, *, epsilon: float = 0.05, iterations: int = 100) -> Tensor:
    """Log-domain stabilized entropic Sinkhorn transport plan between [B, N, D] and [B, M, D]."""
    if source.ndim != 3 or target.ndim != 3 or source.shape[0] != target.shape[0] or source.shape[-1] != target.shape[-1]:
        raise ValueError("Sinkhorn coupling expects [B, N, D] and [B, M, D]")
    with torch.autocast(device_type=source.device.type, enabled=False):
        cost = torch.cdist(source.float(), target.float()).square() / source.shape[-1]
        scale = cost.flatten(1).median(dim=1).values.clamp_min(1e-6)
        kernel = -cost / (scale[:, None, None] * epsilon)
        log_a = source.new_full(source.shape[:2], -math.log(source.shape[1]), dtype=torch.float32)
        log_b = target.new_full(target.shape[:2], -math.log(target.shape[1]), dtype=torch.float32)
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)
        for _ in range(iterations):
            u = log_a - torch.logsumexp(kernel + v[:, None], dim=-1)
            v = log_b - torch.logsumexp(kernel + u[:, :, None], dim=-2)
        return (kernel + u[:, :, None] + v[:, None]).exp()


@torch.no_grad()
def coupled_targets_proximal(
    source: Tensor,
    target: Tensor,
    *,
    epsilon: float = 0.05,
    iterations: int = 100,
    subspace_genes: int = 512,
    proximal_top_k: int = 512,
) -> Tensor:
    """Construct low-variance paired targets Y^{prox} via centered 1-to-1 Sinkhorn OT (Supplementary Note 1.4)."""
    with torch.autocast(device_type=source.device.type, enabled=False):
        z0 = source.float()
        z1 = target.float()
        B, S, G = z0.shape
        M = z1.shape[1]

        z0_mean = z0.mean(dim=1, keepdim=True)
        z1_mean = z1.mean(dim=1, keepdim=True)
        z0_c = z0 - z0_mean
        z1_c = z1 - z1_mean

        # Top-512 high-variance basal gene subspace for homologous cell-state matching
        if 0 < subspace_genes < G:
            var0 = z0_c.var(dim=1).mean(dim=0)
            sub_idx = torch.topk(var0, k=subspace_genes, largest=True).indices
            s0, s1 = z0_c[:, :, sub_idx], z1_c[:, :, sub_idx]
        else:
            s0, s1 = z0_c, z1_c

        plan = sinkhorn_coupling(s0, s1, epsilon=epsilon, iterations=iterations)

        if S == M:
            # Batched greedy 1-to-1 bipartite matching (prevents duplicate cell collapse)
            row_order = torch.argsort(plan.max(dim=-1).values, dim=-1, descending=True)
            p_ordered = plan.gather(1, row_order[..., None].expand(-1, -1, M))
            used = torch.zeros((B, M), dtype=torch.bool, device=source.device)
            b_idx = torch.arange(B, device=source.device)
            assigned_ordered = torch.empty((B, S), dtype=torch.long, device=source.device)
            for k in range(S):
                c_idx = p_ordered[:, k, :].masked_fill(used, -1.0).argmax(dim=-1)
                assigned_ordered[:, k] = c_idx
                used[b_idx, c_idx] = True
            ids = torch.empty((B, S), dtype=torch.long, device=source.device)
            ids.scatter_(1, row_order, assigned_ordered)
        else:
            ids = torch.multinomial(plan.flatten(0, 1).clamp_min(1e-30), 1).reshape(B, S)

        paired = z1.gather(1, ids[..., None].expand(-1, -1, G))
        paired_c = paired - z1_mean

        # Proximal activity gate over responsive genes + variance-preserving rescale
        delta_abs = (z1_mean.squeeze(1) - z0_mean.squeeze(1)).abs()
        sd_diff = (z1.std(dim=1) - z0.std(dim=1)).abs()
        score = delta_abs + 0.5 * sd_diff
        se0 = z0.std(dim=1) / math.sqrt(max(1, S)) + 0.015
        activity = ((score - 0.5 * se0) / (se0 + 1e-5)).clamp(0.0, 1.0)
        if 0 < proximal_top_k < G:
            topk = torch.topk(score, k=proximal_top_k, dim=-1).indices
            mask = torch.zeros_like(activity)
            mask.scatter_(1, topk, 1.0)
            activity = activity * mask

        prox_c = (1.0 - activity[:, None, :]) * z0_c + activity[:, None, :] * paired_c
        target_std = (1.0 - activity) * z0_c.std(dim=1) + activity * paired_c.std(dim=1)
        current_std = prox_c.std(dim=1)
        prox_c = prox_c * (target_std / current_std.clamp_min(1e-8))[:, None, :]
        return (z1_mean + prox_c).to(dtype=target.dtype)

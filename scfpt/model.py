"""Finalized scFPT architecture: Factor 1 (Trans/Cis Mean) and Factor 2 (1-Step EndpointDiT)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn

from .config import ModelConfig


@dataclass
class TransportConditions:
    """Inputs for one batch of perturbation conditions."""

    controls: Tensor                 # [B, S, G] nonnegative log-expression control cells
    target_ids: Tensor               # [B, K] perturbation token indices (-1 = padding)
    mode_ids: Tensor                 # [B, K] or [B] perturbation modality indices
    context_ids: Tensor              # [B] cellular context indices
    mean_target: Tensor | None = None  # [B, G] training-only full-condition treated mean
    mean_weight: Tensor | None = None  # [B] training-only condition-balance weights


@dataclass
class TransportContext:
    """Encoded population, perturbation, and Factor-1 mean context."""

    population: Tensor               # [B, slots, width]
    perturbation: Tensor             # [B, K, width]
    perturbation_mask: Tensor        # [B, K] True = padding
    summary: Tensor                  # [B, width]
    modulation_summary: Tensor       # [B, width] context-ID conditioning vector
    source_mean: Tensor              # [B, G]
    source_std: Tensor               # [B, G]
    mean_delta: Tensor               # [B, G]
    heterogeneity_gate: Tensor | None = None
    single_deltas: Tensor | None = None
    single_deltas_mask: Tensor | None = None
    synergy_gate: Tensor | None = None
    synergy_gate_mask: Tensor | None = None
    cis_delta: Tensor | None = None


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1.0 + scale[:, None]) + shift[:, None]


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding for continuous interpolant progress t in [0, 1]."""

    def __init__(self, width: int) -> None:
        super().__init__()
        half = width // 2
        self.register_buffer(
            "frequencies",
            torch.exp(-math.log(10000.0) * torch.arange(half) / max(half - 1, 1)),
        )
        self.project = nn.Sequential(
            nn.Linear(2 * half, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, t: Tensor) -> Tensor:
        angle = 1000.0 * t[:, None] * self.frequencies[None]
        return self.project(torch.cat([angle.sin(), angle.cos()], dim=-1))


class PopulationEncoder(nn.Module):
    """Set Transformer encoding an unordered control cell population into fixed slots."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Linear(cfg.n_genes, cfg.width), nn.GELU())
        layer = nn.TransformerEncoderLayer(
            cfg.width,
            cfg.heads,
            4 * cfg.width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cells = nn.TransformerEncoder(layer, cfg.population_depth, enable_nested_tensor=False)
        self.slots = nn.Parameter(torch.randn(cfg.slots, cfg.width) * 0.02)
        self.norm = nn.LayerNorm(cfg.width)
        self.read = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width, cfg.width))

    def forward(self, z0: Tensor) -> Tensor:
        memory = self.cells(self.input(z0))
        normed = self.norm(memory)
        queries = self.slots[None].expand(z0.shape[0], -1, -1)
        attended = self.read(queries, normed, normed, need_weights=False)[0]
        return self.output(queries + attended)


class PerturbationEncoder(nn.Module):
    """Multimodal perturbation encoder fusing frozen primary (ESM-2/drug) and zero-init GenePT banks."""

    def __init__(
        self,
        cfg: ModelConfig,
        features: Tensor,
        available: Tensor,
        aux_features: Tensor | None = None,
        aux_available: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        if features.shape != (cfg.n_targets, cfg.feature_dim) or available.shape != (cfg.n_targets,):
            raise ValueError("Primary feature bank shape mismatch")
        self.register_buffer("features", features.detach().float().clone())
        self.register_buffer("available", available.detach().bool().clone())
        self.projection = nn.Linear(cfg.feature_dim, cfg.width)

        self.aux_norm: nn.LayerNorm | None = None
        self.aux_projection: nn.Linear | None = None
        self.aux_unknown: nn.Parameter | None = None
        if cfg.aux_feature_dim > 0:
            if aux_features is None or aux_available is None:
                raise ValueError("aux_features and aux_available are required when aux_feature_dim > 0")
            if aux_features.shape != (cfg.n_targets, cfg.aux_feature_dim) or aux_available.shape != (cfg.n_targets,):
                raise ValueError("Auxiliary feature bank shape mismatch")
            self.register_buffer("aux_features", aux_features.detach().float().clone())
            self.register_buffer("aux_available", aux_available.detach().bool().clone())
            self.aux_norm = nn.LayerNorm(cfg.aux_feature_dim)
            self.aux_projection = nn.Linear(cfg.aux_feature_dim, cfg.width)
            self.aux_unknown = nn.Parameter(torch.zeros(cfg.width))
            # Eq. (1): zero-initialized residual fusion keeps initial optimization anchored on primary priors
            nn.init.zeros_(self.aux_projection.weight)
            nn.init.zeros_(self.aux_projection.bias)

        self.unknown = nn.Parameter(torch.randn(cfg.width) * 0.02)
        self.null = nn.Parameter(torch.randn(cfg.width) * 0.02)
        self.mode = nn.Embedding(cfg.n_modes, cfg.width)
        self.pool_query = nn.Parameter(torch.randn(cfg.width) * 0.02)

    def forward(self, target_ids: Tensor, mode_ids: Tensor, *, dropout: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        cfg = self.cfg
        if target_ids.ndim != 2 or target_ids.dtype != torch.long:
            raise ValueError("target_ids must be LongTensor [B, K]")
        if mode_ids.ndim == 1:
            mode_ids = mode_ids[:, None].expand_as(target_ids)

        valid = target_ids >= 0
        safe = target_ids.clamp_min(0)

        known = self.available[safe]
        if dropout and cfg.modality_dropout > 0.0:
            known = known & (torch.rand(target_ids.shape, device=target_ids.device) >= cfg.modality_dropout)
        tokens = torch.where(known[..., None], self.projection(self.features[safe]), self.unknown)

        if self.aux_projection is not None and self.aux_norm is not None and self.aux_unknown is not None:
            aux_known = self.aux_available[safe]
            if dropout and cfg.modality_dropout > 0.0:
                aux_known = aux_known & (torch.rand(target_ids.shape, device=target_ids.device) >= cfg.modality_dropout)
            aux_tokens = torch.where(
                aux_known[..., None],
                self.aux_projection(self.aux_norm(self.aux_features[safe])),
                self.aux_unknown,
            )
            tokens = tokens + aux_tokens

        tokens = tokens + self.mode(mode_ids)

        null_valid = ~valid.any(-1, keepdim=True)
        tokens = torch.where(null_valid[..., None], self.null[None, None], tokens)
        mask = ~valid
        mask = torch.cat((mask[:, :1] & ~null_valid, mask[:, 1:]), dim=1)

        scores = (tokens * self.pool_query).sum(-1) / math.sqrt(cfg.width)
        weights = scores.masked_fill(mask, -torch.inf).softmax(-1)
        summary = (tokens * weights[..., None]).sum(1)
        return tokens, mask, summary


class CisHead(nn.Module):
    """Dual-branch cis self-effect bypass head (equal 16+16 channel budget, zero-initialized)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.pert_norm = nn.LayerNorm(width)
        self.pert_proj = nn.Linear(width, 16)
        self.basal_proj = nn.Linear(3, 16)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, pert: Tensor, basal: Tensor) -> Tensor:
        h = torch.cat(
            (self.pert_proj(self.pert_norm(pert.float())), self.basal_proj(basal.float())),
            dim=-1,
        )
        return self.out(h)


class MeanResponseHead(nn.Module):
    """Factor 1: 8-query Trans/Cis population mean shift head with optional combinatorial synergy gate."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_queries = cfg.mean_num_queries

        self.query = nn.Parameter(torch.randn(1, cfg.mean_num_queries, cfg.width) * 0.02)
        self.norms = nn.ModuleList([nn.LayerNorm(cfg.width) for _ in range(2)])
        self.population_attention = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
        self.perturbation_attention = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)

        self.output = nn.Sequential(
            nn.LayerNorm(cfg.width),
            nn.Linear(cfg.width, cfg.mean_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.mean_hidden_dim, cfg.n_genes),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

        # Frozen training-set SVD co-expression basis U_128 [G, B]
        self.basis_projection: nn.Linear | None = None
        if cfg.mean_basis_dim > 0:
            self.register_buffer("mean_basis", torch.zeros(cfg.n_genes, cfg.mean_basis_dim))
            self.basis_projection = nn.Linear(cfg.mean_hidden_dim, cfg.mean_basis_dim)
            nn.init.zeros_(self.basis_projection.weight)
            nn.init.zeros_(self.basis_projection.bias)

        # Dedicated combinatorial interaction decoder & symmetric pair synergy gate (Eq. 3)
        self.correction_output: nn.Sequential | None = None
        if cfg.additive_combo:
            self.correction_output = nn.Sequential(
                nn.LayerNorm(cfg.width),
                nn.Linear(cfg.width, cfg.mean_hidden_dim),
                nn.GELU(),
                nn.Linear(cfg.mean_hidden_dim, cfg.n_genes),
            )
            nn.init.zeros_(self.correction_output[-1].weight)
            nn.init.zeros_(self.correction_output[-1].bias)

        self.synergy_gate: nn.Sequential | None = None
        if cfg.synergy_gate:
            self.synergy_gate = nn.Sequential(
                nn.LayerNorm(2 * cfg.width),
                nn.Linear(2 * cfg.width, cfg.width),
                nn.GELU(),
                nn.Linear(cfg.width, cfg.n_genes),
            )
            nn.init.zeros_(self.synergy_gate[-1].weight)
            nn.init.zeros_(self.synergy_gate[-1].bias)

        # Parallel cis self-effect bypass for panel-present target genes (Eq. 2)
        self.cis_head: CisHead | None = None
        if cfg.cis_head:
            self.register_buffer("target_to_panel_idx", torch.full((cfg.n_targets,), -1, dtype=torch.long))
            self.cis_head = CisHead(cfg.width)

        self._cis_scatter: Tensor | None = None

    def _decode_queries(self, decoder: nn.Sequential, q: Tensor, use_basis: bool) -> Tensor:
        if not use_basis or self.basis_projection is None:
            return decoder(q).float().sum(dim=1)
        h = decoder[:-1](q)
        delta = decoder[-1](h).float().sum(dim=1)
        coords = self.basis_projection(h).float().sum(dim=1)
        return delta + coords @ self.mean_basis.float().T

    def _apply_cis(
        self,
        delta: Tensor,
        perturbation: Tensor,
        mask: Tensor,
        target_ids: Tensor,
        source_mean: Tensor,
        source_std: Tensor,
    ) -> tuple[Tensor, Tensor]:
        idx = self.target_to_panel_idx.to(target_ids.device)[target_ids.clamp_min(0)]
        valid = (target_ids >= 0) & (idx >= 0) & (~mask)
        if not bool(valid.any()):
            return delta, torch.zeros_like(delta, dtype=torch.float32)
        safe = idx.clamp_min(0)
        sm = source_mean.float().gather(1, safe)
        sd = source_std.float().gather(1, safe)
        basal = torch.stack((sm, sd, torch.log1p(sm.clamp_min(0.0))), dim=-1)
        cis = self.cis_head(perturbation, basal).squeeze(-1)
        cis = torch.where(valid, cis, torch.zeros_like(cis))
        scatter = torch.zeros_like(delta, dtype=torch.float32).scatter_add(1, safe, cis.float())
        return delta.float().scatter_add(1, safe, cis.float()), scatter

    def forward(
        self,
        population: Tensor,
        perturbation: Tensor,
        mask: Tensor,
        context_vec: Tensor,
        *,
        correction: bool = False,
        cis_ids: Tensor | None = None,
        source_mean: Tensor | None = None,
        source_std: Tensor | None = None,
    ) -> Tensor:
        self._cis_scatter = None
        q = self.query.expand(population.shape[0], -1, -1) + context_vec[:, None]
        q = q + self.population_attention(self.norms[0](q), population, population, need_weights=False)[0]
        q = q + self.perturbation_attention(
            self.norms[1](q), perturbation, perturbation, key_padding_mask=mask, need_weights=False
        )[0]

        use_corr = correction and (self.correction_output is not None)
        decoder = self.correction_output if use_corr else self.output
        out = self._decode_queries(decoder, q, use_basis=(not use_corr))

        if (
            self.cis_head is not None
            and not correction
            and cis_ids is not None
            and source_mean is not None
            and source_std is not None
        ):
            out, scatter = self._apply_cis(out, perturbation, mask, cis_ids, source_mean, source_std)
            self._cis_scatter = scatter
        return out

    def gate_values(self, perturbation: Tensor, mask: Tensor) -> Tensor:
        """Order-invariant per-gene synergy gate h_{a,b} in (0, 1)^G from [t_a + t_b, t_a * t_b]."""
        if self.synergy_gate is None:
            raise RuntimeError("synergy_gate is disabled")
        valid = ~mask
        t_sum = torch.where(valid[..., None], perturbation, torch.zeros_like(perturbation)).sum(dim=1)
        t_prod = torch.where(valid[..., None], perturbation, torch.ones_like(perturbation)).prod(dim=1)
        return torch.sigmoid(self.synergy_gate(torch.cat((t_sum, t_prod), dim=-1))).float()


class EndpointBlock(nn.Module):
    """adaLN-Zero Set Transformer block with token-concatenated self-attention and cross-attention."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(cfg.width, elementwise_affine=False) for _ in range(4)])
        self.self_attention = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
        self.population_attention = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
        self.perturbation_attention = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width),
            nn.GELU(),
            nn.Linear(4 * cfg.width, cfg.width),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 12 * cfg.width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: Tensor, condition: Tensor, context: TransportContext) -> Tensor:
        parts = self.modulation(condition).chunk(12, dim=-1)
        n_cells = x.shape[1]

        # 1. Self-attention with concatenated perturbation tokens and pooled population summary
        shift, scale, gate = parts[0:3]
        joint = torch.cat((x, context.perturbation, context.population.mean(1, keepdim=True)), dim=1)
        q = modulate(self.norms[0](joint), shift, scale)
        padding = torch.cat(
            (
                torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device),
                context.perturbation_mask,
                torch.zeros((x.shape[0], 1), dtype=torch.bool, device=x.device),
            ),
            dim=1,
        )
        x = x + gate[:, None] * self.self_attention(q, q, q, key_padding_mask=padding, need_weights=False)[0][:, :n_cells]

        # 2. Cross-attention to control population slots
        shift, scale, gate = parts[3:6]
        q = modulate(self.norms[1](x), shift, scale)
        x = x + gate[:, None] * self.population_attention(q, context.population, context.population, need_weights=False)[0]

        # 3. Cross-attention to perturbation tokens
        shift, scale, gate = parts[6:9]
        q = modulate(self.norms[2](x), shift, scale)
        x = x + gate[:, None] * self.perturbation_attention(
            q,
            context.perturbation,
            context.perturbation,
            key_padding_mask=context.perturbation_mask,
            need_weights=False,
        )[0]

        # 4. Feed-forward network
        shift, scale, gate = parts[9:12]
        q = modulate(self.norms[3](x), shift, scale)
        x = x + gate[:, None] * self.ffn(q)
        return x


class EndpointDiT(nn.Module):
    """Factor 2: Zero-preserving nonnegative base + 1-step centered cell-level residual DiT."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input = nn.Sequential(nn.Linear(cfg.n_genes, cfg.width), nn.GELU())
        self.time = TimeEmbedding(cfg.width)
        self.blocks = nn.ModuleList([EndpointBlock(cfg) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.width, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.output = nn.Linear(cfg.width, cfg.n_genes)

        # Gene-wise heterogeneity gate g_het in (0, 1)^G initialized at sigmoid(-ln 4) = 0.2
        self.heterogeneity_gate = nn.Sequential(
            nn.LayerNorm(cfg.width),
            nn.Linear(cfg.width, cfg.width),
            nn.GELU(),
            nn.Linear(cfg.width, cfg.n_genes),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.heterogeneity_gate[3].weight)
        nn.init.constant_(self.heterogeneity_gate[3].bias, -math.log(4.0))

        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, z: Tensor, t: Tensor, context: TransportContext) -> Tensor:
        h = self.input(z)
        condition = self.time(t) + context.modulation_summary
        for block in self.blocks:
            h = block(h, condition, context)
        shift, scale = self.modulation(condition).chunk(2, dim=-1)
        prediction = self.output(modulate(self.norm(h), shift, scale))

        mean_delta = context.mean_delta.detach() if self.cfg.detach_mean_in_flow else context.mean_delta

        # Eq. (4): Zero-preserving nonnegative mean-anchored base Z_base
        z_pos = z.float().clamp_min(0.0)
        mu_z = z_pos.mean(dim=1, keepdim=True)
        target_mean = (context.source_mean.float() + mean_delta.float()).clamp_min(0.0)[:, None, :]
        ratio = torch.where(
            mu_z > 1e-6,
            (target_mean / mu_z.clamp_min(1e-6)).clamp(max=self.cfg.nonneg_transport_rmax),
            torch.zeros_like(mu_z),
        )
        residual_offset = (target_mean - mu_z * ratio).clamp_min(0.0)
        z_base = z_pos * ratio + residual_offset

        # Eq. (5): Zero-mean cell-level residual modulated by g_het
        gate = self.heterogeneity_gate(context.summary).float()
        context.heterogeneity_gate = gate
        pred_centered = prediction.float() - prediction.float().mean(dim=1, keepdim=True)
        return z_base + gate[:, None, :] * pred_centered


class scFPT(nn.Module):
    """Unified Single-Cell Factorized Population Transport model (Factors 1 and 2)."""

    def __init__(
        self,
        cfg: ModelConfig,
        features: Tensor,
        available: Tensor,
        aux_features: Tensor | None = None,
        aux_available: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.population = PopulationEncoder(cfg)
        self.perturbation = PerturbationEncoder(cfg, features, available, aux_features, aux_available)
        self.context_embedding = nn.Embedding(cfg.n_contexts, cfg.width)
        self.null_population = nn.Parameter(torch.randn(cfg.slots, cfg.width) * 0.02)
        self.mean_response = MeanResponseHead(cfg)
        self.endpoint = EndpointDiT(cfg)

        # Per-context training-only control pool means for pool-anchored inference
        self.register_buffer("train_ctrl_mean", torch.zeros(cfg.n_contexts, cfg.n_genes))
        self.register_buffer("train_ctrl_mean_valid", torch.zeros(cfg.n_contexts, dtype=torch.bool))

        # Training-only reference tensors attached at train startup (not serialized in weights)
        self.train_ctrl_mean_ref: Tensor | None = None
        self.train_mean_delta_ref: Tensor | None = None
        self.single_delta_bank: Tensor | None = None
        self.single_delta_bank_valid: Tensor | None = None
        self.expose_single_deltas: bool = False

        # Optional eval-only dynamic control-pool anchor for unseen zero-shot contexts (Eq. 10)
        self.eval_dynamic_ctrl_mean: Tensor | None = None
        self.eval_dynamic_ctrl_valid: Tensor | None = None

    @torch.no_grad()
    def set_eval_dynamic_ctrl_mean(self, context_id: int, ctrl_mean: Tensor) -> None:
        """Attach an unperturbed target-context control pool mean mu_{0,c*} for zero-shot inference."""
        if self.eval_dynamic_ctrl_mean is None or self.eval_dynamic_ctrl_valid is None:
            self.eval_dynamic_ctrl_mean = torch.zeros_like(self.train_ctrl_mean)
            self.eval_dynamic_ctrl_valid = torch.zeros_like(self.train_ctrl_mean_valid)
        mu = torch.as_tensor(ctrl_mean, dtype=self.train_ctrl_mean.dtype, device=self.train_ctrl_mean.device)
        self.eval_dynamic_ctrl_mean[int(context_id)] = mu
        self.eval_dynamic_ctrl_valid[int(context_id)] = True

    def _resolve_context_embedding(self, ctx_ids: Tensor) -> Tensor:
        """Use learned context embedding for trained contexts and source centroid e_bar_src for unseen contexts."""
        emb = self.context_embedding(ctx_ids)
        if not self.training and bool(self.train_ctrl_mean_valid.any()):
            valid = self.train_ctrl_mean_valid.to(ctx_ids.device)
            mean_emb = self.context_embedding.weight[valid].mean(dim=0, keepdim=True)
            emb = torch.where(valid[ctx_ids][:, None], emb, mean_emb.expand_as(emb))
        return emb

    def _compute_mean_delta_for_eval(
        self,
        population: Tensor,
        tokens: Tensor,
        mask: Tensor,
        ctx_ids: Tensor,
        target_ids: Tensor,
        source_mean: Tensor,
        source_std: Tensor,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        """Factor-1 shift prediction with output-space source-context ensembling for unseen cell lines (Eq. 10)."""
        ctx_vec = self._resolve_context_embedding(ctx_ids)
        if self.training or not bool(self.train_ctrl_mean_valid.any()):
            return self._compute_mean_delta(population, tokens, mask, ctx_vec, target_ids, source_mean, source_std)

        valid = self.train_ctrl_mean_valid.to(ctx_ids.device)
        unseen = ~valid[ctx_ids]
        if not bool(unseen.any()):
            return self._compute_mean_delta(population, tokens, mask, ctx_vec, target_ids, source_mean, source_std)

        trained_ids = valid.nonzero(as_tuple=False).flatten().tolist()
        delta_sum: Tensor | None = None
        last_dtype = source_mean.dtype
        for c_id in trained_ids:
            e_c = self.context_embedding.weight[c_id : c_id + 1].expand(len(ctx_ids), -1)
            out_c = self._compute_mean_delta(population, tokens, mask, e_c, target_ids, source_mean, source_std)
            last_dtype = out_c[0].dtype
            delta_sum = out_c[0].float() if delta_sum is None else (delta_sum + out_c[0].float())
        ens_delta = (delta_sum / len(trained_ids)).to(last_dtype)

        if bool((~unseen).any()):
            seen_out = self._compute_mean_delta(population, tokens, mask, ctx_vec, target_ids, source_mean, source_std)
            merged = torch.where(unseen[:, None], ens_delta, seen_out[0])
            return merged, seen_out[1], seen_out[2], seen_out[3], seen_out[4], seen_out[5]
        return ens_delta, None, None, None, None, None

    def _shrink_mean_delta(self, delta: Tensor, target_ids: Tensor) -> Tensor:
        """Project trans columns onto the training SVD basis U_128 while preserving cis columns."""
        s = float(self.cfg.mean_basis_orth_scale)
        basis = getattr(self.mean_response, "mean_basis", None)
        if s >= 1.0 or basis is None or not bool(basis.abs().sum() > 0):
            return delta
        u = basis.float()
        df = delta.float()
        in_basis = (df @ u) @ u.T
        shrunk = in_basis + s * (df - in_basis)
        panel_map = getattr(self.mean_response, "target_to_panel_idx", None)
        if panel_map is not None:
            pidx = panel_map.to(target_ids.device)[target_ids.clamp_min(0)]
            hit_slot = (target_ids >= 0) & (pidx >= 0)
            if bool(hit_slot.any()):
                hits = torch.zeros(delta.shape, dtype=torch.long, device=delta.device)
                hits.scatter_add_(1, pidx.clamp_min(0), hit_slot.long())
                shrunk = torch.where(hits > 0, df, shrunk)
        return shrunk.to(delta.dtype)

    def _compute_mean_delta(
        self,
        population: Tensor,
        tokens: Tensor,
        mask: Tensor,
        context_vec: Tensor,
        target_ids: Tensor,
        source_mean: Tensor,
        source_std: Tensor,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        head = self.mean_response
        joint = head(
            population,
            tokens,
            mask,
            context_vec,
            cis_ids=target_ids,
            source_mean=source_mean,
            source_std=source_std,
        )
        joint_cis = head._cis_scatter

        if not self.cfg.additive_combo:
            return self._shrink_mean_delta(joint, target_ids), None, None, None, None, joint_cis

        valid = ~mask
        anchored = valid.sum(dim=1) >= 2
        if not bool(anchored.any()):
            return self._shrink_mean_delta(joint, target_ids), None, None, None, None, joint_cis

        n_slots = tokens.shape[1]
        additive = torch.zeros_like(joint)
        cis_total = torch.zeros_like(joint)
        single_deltas = (
            torch.zeros(joint.shape[0], n_slots, joint.shape[-1], dtype=joint.dtype, device=joint.device)
            if self.expose_single_deltas
            else None
        )
        single_mask = (
            torch.zeros(joint.shape[0], n_slots, dtype=torch.bool, device=joint.device)
            if self.expose_single_deltas
            else None
        )

        for j in range(n_slots):
            slot = valid[:, j] & anchored
            if bool(slot.any()):
                idx = slot.nonzero(as_tuple=True)[0]
                single = head(
                    population[idx],
                    tokens[idx, j : j + 1],
                    mask[idx, j : j + 1],
                    context_vec[idx],
                    cis_ids=target_ids[idx, j : j + 1],
                    source_mean=source_mean[idx],
                    source_std=source_std[idx],
                )
                additive[idx] = additive[idx] + single
                if head._cis_scatter is not None:
                    cis_total[idx] = cis_total[idx] + head._cis_scatter
                if single_deltas is not None and single_mask is not None:
                    single_deltas[idx, j] = single
                    single_mask[idx, j] = True

        joint_corr = head(population, tokens, mask, context_vec, correction=True)
        keep = anchored[:, None]

        gate: Tensor | None = None
        gate_mask: Tensor | None = None
        if head.synergy_gate is not None:
            gate = head.gate_values(tokens, mask)
            joint_corr = torch.where(keep, gate * joint_corr, joint_corr)
            gate_mask = anchored

        delta = torch.where(keep, additive + joint_corr, joint)
        cis_delta = torch.where(keep, cis_total, joint_cis) if joint_cis is not None else None
        return self._shrink_mean_delta(delta, target_ids), single_deltas, single_mask, gate, gate_mask, cis_delta

    def encode_conditions(self, conditions: TransportConditions, *, dropout: bool = False) -> TransportContext:
        z0 = conditions.controls
        ctx_ids = conditions.context_ids
        population = self.population(z0)
        if dropout and self.cfg.population_dropout > 0.0:
            dropped = torch.rand(z0.shape[0], device=z0.device) < self.cfg.population_dropout
            population = torch.where(dropped[:, None, None], self.null_population[None], population)

        tokens, mask, pert_summary = self.perturbation(conditions.target_ids, conditions.mode_ids, dropout=dropout)
        ctx_vec = self._resolve_context_embedding(ctx_ids)
        pooled_summary = population.mean(dim=1) + pert_summary + ctx_vec

        src_mean = z0.float().mean(dim=1)
        if not self.training and self.cfg.eval_ctrl_pool_anchor:
            valid_ctx = self.train_ctrl_mean_valid[ctx_ids]
            src_mean = torch.where(valid_ctx[:, None], self.train_ctrl_mean[ctx_ids].float(), src_mean)
            if self.eval_dynamic_ctrl_mean is not None and self.eval_dynamic_ctrl_valid is not None:
                dyn_valid = self.eval_dynamic_ctrl_valid.to(ctx_ids.device)[ctx_ids]
                use_dyn = (~valid_ctx) & dyn_valid
                src_mean = torch.where(
                    use_dyn[:, None],
                    self.eval_dynamic_ctrl_mean.to(ctx_ids.device)[ctx_ids].float(),
                    src_mean,
                )
        src_std = z0.float().std(dim=1, unbiased=False)

        mean_delta, single_deltas, single_mask, synergy_gate, synergy_gate_mask, cis_delta = self._compute_mean_delta_for_eval(
            population,
            tokens,
            mask,
            ctx_ids,
            conditions.target_ids,
            src_mean,
            src_std,
        )
        return TransportContext(
            population=population,
            perturbation=tokens,
            perturbation_mask=mask,
            summary=pooled_summary,
            modulation_summary=ctx_vec,
            source_mean=src_mean,
            source_std=src_std,
            mean_delta=mean_delta,
            single_deltas=single_deltas,
            single_deltas_mask=single_mask,
            synergy_gate=synergy_gate,
            synergy_gate_mask=synergy_gate_mask,
            cis_delta=cis_delta,
        )

    def predict_one_step(self, z0: Tensor, context: TransportContext) -> Tensor:
        """Direct one-step endpoint prediction starting from control cells at t = 0."""
        t0 = z0.new_zeros((z0.shape[0],))
        return self.endpoint(z0, t0, context)

    @torch.no_grad()
    def sample_bare(self, conditions: TransportConditions) -> Tensor:
        """Inference forward pass returning unclipped bare endpoint predictions Z_hat_1^{bare} [B, S, G]."""
        if self.training:
            raise RuntimeError("Call model.eval() before inference")
        context = self.encode_conditions(conditions, dropout=False)
        return self.predict_one_step(conditions.controls, context)

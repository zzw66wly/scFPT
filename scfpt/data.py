"""Data pack loading, feature alignment, and leak-free training-only reference builders."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .model import TransportConditions


def load_data_pack(path: str | Path) -> dict[str, Any]:
    """Load a preprocessed scFPT perturbation data pack (.pt)."""
    pack = torch.load(Path(path), map_location="cpu", weights_only=False)
    required = {"counts", "gene_names", "gene_vocab", "groups"}
    missing = required - set(pack.keys())
    if missing:
        raise ValueError(f"Data pack is missing required keys: {sorted(missing)}")
    return pack


def load_feature_bank(
    path: str | Path,
    gene_vocab: list[str],
    *,
    aliases_path: str | Path | None = None,
) -> tuple[Tensor, Tensor]:
    """Align a frozen perturbation embedding bank (.pt) to the data pack's target vocabulary."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    aliases: dict[str, str] = {}
    if aliases_path and str(aliases_path).strip():
        aliases = json.loads(Path(aliases_path).read_text(encoding="utf-8"))

    # Support either {gene_vocab, embeddings, available} or {gene_name: tensor} dicts
    if isinstance(payload, dict) and "embeddings" in payload and "gene_vocab" in payload:
        src_vocab = [str(k) for k in payload["gene_vocab"]]
        src_emb = torch.as_tensor(payload["embeddings"], dtype=torch.float32)
        src_avail = (
            torch.as_tensor(payload["available"], dtype=torch.bool)
            if "available" in payload
            else torch.ones(len(src_vocab), dtype=torch.bool)
        )
        index = {name: i for i, name in enumerate(src_vocab)}
        dim = int(src_emb.shape[1])
        out = torch.zeros(len(gene_vocab), dim, dtype=torch.float32)
        avail = torch.zeros(len(gene_vocab), dtype=torch.bool)
        for i, name in enumerate(gene_vocab):
            key = str(name)
            idx = index.get(key, index.get(aliases.get(key, "")))
            if idx is not None and bool(src_avail[idx]):
                out[i] = src_emb[idx]
                avail[i] = True
        return out, avail

    if isinstance(payload, dict) and len(payload) > 0:
        first_vec = next(iter(payload.values()))
        dim = int(torch.as_tensor(first_vec).numel())
        out = torch.zeros(len(gene_vocab), dim, dtype=torch.float32)
        avail = torch.zeros(len(gene_vocab), dtype=torch.bool)
        for i, name in enumerate(gene_vocab):
            key = str(name)
            vec = payload.get(key, payload.get(aliases.get(key, "")))
            if vec is not None:
                t = torch.as_tensor(vec, dtype=torch.float32).reshape(-1)
                if t.numel() == dim and bool(torch.isfinite(t).all()):
                    out[i] = t
                    avail[i] = True
        return out, avail

    raise ValueError(f"Unsupported feature bank format in {path}")


@torch.no_grad()
def _chunked_row_mean(counts: Any, rows: Tensor, n_genes: int, chunk_size: int = 4096) -> Tensor:
    idx = torch.as_tensor(rows, dtype=torch.long).cpu()
    if len(idx) == 0:
        raise ValueError("Cannot average an empty row index set")
    total = torch.zeros(n_genes, dtype=torch.float64)
    for block in idx.split(chunk_size):
        values = torch.as_tensor(counts[block], dtype=torch.float64)
        total += values.sum(dim=0)
    return (total / len(idx)).float()


@torch.no_grad()
def build_train_ctrl_means_by_context(
    data: dict[str, Any],
    train_groups: list[dict[str, Any]],
    n_contexts: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute per-context and global control means strictly from training groups."""
    counts = data["counts"]
    n_genes = len(data["gene_names"])
    means = torch.zeros(n_contexts, n_genes, dtype=torch.float32)
    valid = torch.zeros(n_contexts, dtype=torch.bool)
    by_ctx: dict[int, set[int]] = {}
    for g in train_groups:
        by_ctx.setdefault(int(g["context"]), set()).update(
            int(r) for r in torch.as_tensor(g["controls"]).tolist()
        )
    all_rows: set[int] = set()
    for ctx_id, rows in by_ctx.items():
        all_rows.update(rows)
        idx = torch.tensor(sorted(rows), dtype=torch.long)
        means[ctx_id] = _chunked_row_mean(counts, idx, n_genes)
        valid[ctx_id] = True
    global_mean = _chunked_row_mean(counts, torch.tensor(sorted(all_rows), dtype=torch.long), n_genes)
    return means, valid, global_mean


@torch.no_grad()
def attach_training_condition_means(
    data: dict[str, Any],
    train_groups: list[dict[str, Any]],
    *,
    set_size: int,
    condition_balanced: bool = True,
) -> list[dict[str, Any]]:
    """Attach full training-condition treated means and inverse chunk-frequency weights."""
    counts = data["counts"]
    n_genes = len(data["gene_names"])
    held = {
        int(r)
        for g in data["groups"]
        if g["split"] in ("val", "test")
        for r in torch.as_tensor(g["rows"]).tolist()
    }
    n_chunks = [math.ceil(len(g["rows"]) / set_size) for g in train_groups]
    total_sets = sum(n_chunks)
    out = []
    for g, nc in zip(train_groups, n_chunks):
        rows = torch.as_tensor(g["rows"], dtype=torch.long).cpu()
        if held and any(int(r) in held for r in rows.tolist()):
            raise ValueError("Leakage check failed: training group overlaps held-out rows")
        mean_target = _chunked_row_mean(counts, rows, n_genes)
        weight = (total_sets / (len(train_groups) * nc)) if condition_balanced else 1.0
        out.append({**g, "mean_target": mean_target, "mean_weight": float(weight)})
    return out


@torch.no_grad()
def compute_train_condition_deltas(
    data: dict[str, Any],
    train_groups: list[dict[str, Any]],
    ctrl_means: Tensor,
    ctrl_valid: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute per-condition training mean shifts [N_train, G] and context IDs [N_train]."""
    counts = data["counts"]
    n_genes = len(data["gene_names"])
    deltas, ctx_ids = [], []
    for g in train_groups:
        ctx = int(g["context"])
        treated = (
            g["mean_target"].float()
            if g.get("mean_target") is not None
            else _chunked_row_mean(counts, torch.as_tensor(g["rows"], dtype=torch.long), n_genes)
        )
        c_mean = (
            ctrl_means[ctx]
            if bool(ctrl_valid[ctx])
            else _chunked_row_mean(counts, torch.as_tensor(g["controls"], dtype=torch.long), n_genes)
        )
        deltas.append(treated - c_mean)
        ctx_ids.append(ctx)
    return torch.stack(deltas).float(), torch.tensor(ctx_ids, dtype=torch.long)


@torch.no_grad()
def build_train_mean_delta_ref_by_context(deltas: Tensor, ctx_ids: Tensor, n_contexts: int) -> Tensor:
    """Per-context equal-weight mean of training condition deltas [n_contexts, G]."""
    global_ref = deltas.double().mean(dim=0).float()
    refs = global_ref[None].expand(n_contexts, -1).clone()
    for ctx in range(n_contexts):
        mask = ctx_ids == ctx
        if bool(mask.any()):
            refs[ctx] = deltas[mask].double().mean(dim=0).float()
    return refs


@torch.no_grad()
def build_train_delta_basis(deltas: Tensor, components: int) -> Tensor:
    """Build orthonormal [G, components] co-expression basis U_128 via thin SVD on training deltas."""
    n_genes = deltas.shape[1]
    _, _, vh = torch.linalg.svd(deltas.double(), full_matrices=False)
    take = min(components, vh.shape[0])
    basis = vh[:take].T.contiguous()
    if take < components:
        gen = torch.Generator().manual_seed(0)
        pad = torch.randn(n_genes, components - take, dtype=torch.float64, generator=gen)
        pad = pad - basis @ (basis.T @ pad)
        q_pad, _ = torch.linalg.qr(pad)
        basis = torch.cat((basis, q_pad[:, : components - take]), dim=1)
    q, _ = torch.linalg.qr(basis)
    return q.float().contiguous()


def build_target_to_panel_idx(gene_names: list[str], gene_vocab: list[str]) -> Tensor:
    """Map each perturbation target to its panel column index by gene symbol (-1 for drugs/non-panel)."""
    pos = {str(name): i for i, name in enumerate(gene_names)}
    return torch.tensor([pos.get(str(name), -1) for name in gene_vocab], dtype=torch.long)


@torch.no_grad()
def build_single_delta_bank(
    data: dict[str, Any],
    train_groups: list[dict[str, Any]],
    n_targets: int,
) -> tuple[Tensor, Tensor]:
    """Build training-only measured single-perturbation delta bank for L_single supervision."""
    counts = data["counts"]
    n_genes = len(data["gene_names"])
    ctrl_rows = torch.unique(torch.cat([torch.as_tensor(g["controls"], dtype=torch.long).cpu() for g in train_groups]))
    ctrl_mean = _chunked_row_mean(counts, ctrl_rows, n_genes)

    bank = torch.zeros(n_targets, n_genes, dtype=torch.float32)
    valid = torch.zeros(n_targets, dtype=torch.bool)
    for g in train_groups:
        genes = list(g["genes"])
        if len(genes) != 1:
            continue
        gid = int(genes[0])
        if 0 <= gid < n_targets and not bool(valid[gid]):
            rows = torch.as_tensor(g["rows"], dtype=torch.long).cpu()
            bank[gid] = _chunked_row_mean(counts, rows, n_genes) - ctrl_mean
            valid[gid] = True
    return bank, valid


def build_epoch_plan(groups: list[dict[str, Any]], *, set_size: int, seed: int, epoch: int) -> list[tuple[int, Tensor]]:
    """Visit every training condition and treated-cell chunk once per epoch."""
    gen = torch.Generator().manual_seed(seed + 1000003 * epoch)
    plan: list[tuple[int, Tensor]] = []
    for gi in torch.randperm(len(groups), generator=gen).tolist():
        rows = torch.as_tensor(groups[gi]["rows"], dtype=torch.long).cpu()
        rows = rows[torch.randperm(len(rows), generator=gen)]
        for chunk in rows.split(set_size):
            if len(chunk) < set_size:
                pad = chunk[torch.randint(len(chunk), (set_size - len(chunk),), generator=gen)]
                chunk = torch.cat((chunk, pad), dim=0)
            plan.append((gi, chunk))
    return plan


def collate_training_batch(
    data: dict[str, Any],
    groups: list[dict[str, Any]],
    items: list[tuple[int, Tensor]],
    *,
    set_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[TransportConditions, Tensor]:
    """Assemble one batch of paired control draws, treated chunks, and condition metadata."""
    counts = data["counts"]
    max_k = max(len(groups[gi]["genes"]) for gi, _ in items)
    bsz = len(items)

    ctrl_list, tgt_list = [], []
    target_ids = torch.full((bsz, max_k), -1, dtype=torch.long)
    mode_ids = torch.zeros((bsz, max_k), dtype=torch.long)
    context_ids = torch.zeros((bsz,), dtype=torch.long)
    mean_targets, mean_weights = [], []

    for b, (gi, t_rows) in enumerate(items):
        g = groups[gi]
        c_pool = torch.as_tensor(g["controls"], dtype=torch.long).cpu()
        c_idx = c_pool[torch.randint(len(c_pool), (set_size,), generator=generator)]
        ctrl_list.append(torch.as_tensor(counts[c_idx], dtype=torch.float32))
        tgt_list.append(torch.as_tensor(counts[t_rows], dtype=torch.float32))

        genes = [int(x) for x in g["genes"]]
        target_ids[b, : len(genes)] = torch.tensor(genes, dtype=torch.long)
        mode_val = g.get("mode", 0)
        if isinstance(mode_val, (list, tuple)):
            mode_ids[b, : len(mode_val)] = torch.tensor(mode_val, dtype=torch.long)
        else:
            mode_ids[b, :] = int(mode_val)
        context_ids[b] = int(g["context"])
        if g.get("mean_target") is not None:
            mean_targets.append(g["mean_target"])
            mean_weights.append(float(g.get("mean_weight", 1.0)))

    controls = torch.stack(ctrl_list, dim=0).to(device)
    targets = torch.stack(tgt_list, dim=0).to(device)
    conditions = TransportConditions(
        controls=controls,
        target_ids=target_ids.to(device),
        mode_ids=mode_ids.to(device),
        context_ids=context_ids.to(device),
        mean_target=torch.stack(mean_targets, dim=0).to(device) if len(mean_targets) == bsz else None,
        mean_weight=torch.tensor(mean_weights, dtype=torch.float32, device=device) if len(mean_weights) == bsz else None,
    )
    return conditions, targets


def collect_train_controls(data: dict[str, Any], train_groups: list[dict[str, Any]], context_id: int) -> np.ndarray:
    """Extract unique training control cells for a given cellular context (for Stage 3 Hurdle fitting)."""
    rows = sorted(
        {
            int(r)
            for g in train_groups
            if int(g["context"]) == int(context_id)
            for r in torch.as_tensor(g["controls"]).tolist()
        }
    )
    if not rows:
        raise ValueError(f"No training control rows found for context {context_id}")
    idx = torch.tensor(rows, dtype=torch.long)
    return torch.as_tensor(data["counts"][idx], dtype=torch.float32).numpy()


def collect_context_controls(
    data: dict[str, Any],
    train_groups: list[dict[str, Any]],
    eval_groups: list[dict[str, Any]],
    context_id: int,
) -> tuple[np.ndarray, bool]:
    """Return unperturbed control cells for a context and whether it was seen during training.

    For seen contexts (few-shot), controls are drawn strictly from `train_groups`.
    For unseen zero-shot cellular contexts, unperturbed target-context controls are drawn
    from `eval_groups` (matching official STATE `map_controls=true`).
    """
    train_rows = sorted(
        {
            int(r)
            for g in train_groups
            if int(g["context"]) == int(context_id)
            for r in torch.as_tensor(g["controls"]).tolist()
        }
    )
    if train_rows:
        idx = torch.tensor(train_rows, dtype=torch.long)
        return torch.as_tensor(data["counts"][idx], dtype=torch.float32).numpy(), True

    eval_rows = sorted(
        {
            int(r)
            for g in eval_groups
            if int(g["context"]) == int(context_id)
            for r in torch.as_tensor(g["controls"]).tolist()
        }
    )
    if not eval_rows:
        raise ValueError(f"No control rows found for context {context_id} in train or eval groups")
    idx = torch.tensor(eval_rows, dtype=torch.long)
    return torch.as_tensor(data["counts"][idx], dtype=torch.float32).numpy(), False

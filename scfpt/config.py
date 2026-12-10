"""Minimal, publication-aligned configuration dataclasses for scFPT."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Architecture hyperparameters for finalized scFPT (Factors 1 and 2)."""

    n_genes: int = 2000
    n_targets: int = 1024
    n_contexts: int = 1
    n_modes: int = 1

    # Backbone dimensions (shared across all benchmarks)
    width: int = 512
    depth: int = 8
    heads: int = 8
    population_depth: int = 2
    slots: int = 64

    # Perturbation encoder (frozen primary bank + optional zero-init GenePT bank)
    feature_dim: int = 5120
    aux_feature_dim: int = 1536  # Set to 0 for chemical perturbations (ComboSciPlex)
    population_dropout: float = 0.1
    modality_dropout: float = 0.05

    # Factor 1: Gradient-isolated Trans/Cis MeanResponseHead
    mean_hidden_dim: int = 1024
    mean_num_queries: int = 8
    mean_basis_dim: int = 128
    mean_basis_orth_scale: float = 0.0  # 0.0 projects trans shifts onto U_128 while preserving cis columns
    cis_head: bool = True

    # Combinatorial decomposition (enabled on Norman and ComboSciPlex; disabled on single-gene Replogle)
    additive_combo: bool = False
    synergy_gate: bool = False

    # Factor 2: Zero-preserving nonnegative base + 1-step EndpointDiT
    detach_mean_in_flow: bool = True
    nonneg_transport_rmax: float = 2.0
    eval_ctrl_pool_anchor: bool = True


@dataclass
class LossConfig:
    """Exact training objective weights matching Supplementary Table 5."""

    # Factor 1 (L_mean)
    mean_mse_weight: float = 1.0
    mean_rel_mse_weight: float = 0.15
    mean_pearson_weight: float = 0.10
    centered_delta_dir_weight: float = 0.03
    cis_mse_weight: float = 0.10
    single_anchor_weight: float = 0.0
    synergy_gate_sparsity_weight: float = 0.0

    # Factor 2 (L_flow)
    endpoint_mse_weight: float = 1.0
    energy_weight: float = 1.0
    mmd_weight: float = 1.0
    mmd_genes: int = 1000
    gene_w1_weight: float = 1.0
    clip_mean_consistency_weight: float = 0.15
    heterogeneity_gate_sparsity_weight: float = 0.02
    proximal_residual_weight: float = 0.0

    # Centered 1-to-1 Sinkhorn OT coupling & proximal projection
    ot_epsilon: float = 0.05
    ot_iterations: int = 100
    ot_subspace_genes: int = 512
    ot_proximal_top_k: int = 512


@dataclass
class TrainConfig:
    """Training loop and optimizer settings."""

    epochs: int = 80
    batch_size: int = 64
    set_size: int = 128
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    condition_balanced_mean: bool = True
    clean_mean_context: bool = True
    device: str = "cuda"
    precision: str = "bf16"  # "bf16" or "fp32"
    seed: int = 7
    log_every: int = 25
    save_every: int = 20


@dataclass
class HurdleConfig:
    """Training-free Stage 3 Poisson-Hurdle export calibration (frozen defaults)."""

    enabled: bool = True
    gamma: float = 1.0


@dataclass
class scFPTConfig:
    """Top-level configuration container for scFPT."""

    data_path: str = "data/dataset_pack.pt"
    features_path: str = "data/esm2_features.pt"
    aux_features_path: str = ""
    feature_aliases_path: str = ""
    run_dir: str = "runs/scfpt"

    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    hurdle: HurdleConfig = field(default_factory=HurdleConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "scFPTConfig":
        paths = raw.get("paths", raw)
        return cls(
            data_path=str(paths.get("data_path", paths.get("data", cls.data_path))),
            features_path=str(paths.get("features_path", paths.get("features", cls.features_path))),
            aux_features_path=str(paths.get("aux_features_path", paths.get("aux_features", ""))),
            feature_aliases_path=str(paths.get("feature_aliases_path", paths.get("feature_aliases", ""))),
            run_dir=str(paths.get("run_dir", cls.run_dir)),
            model=ModelConfig(**raw.get("model", {})),
            loss=LossConfig(**raw.get("loss", {})),
            train=TrainConfig(**raw.get("train", {})),
            hurdle=HurdleConfig(**raw.get("hurdle", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "scFPTConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
